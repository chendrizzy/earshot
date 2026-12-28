"""measure_distortion (spec v0.4 section 3.2, phase 5 gate).

Vectors at 44.1/48/96/192 kHz against closed forms computed here (never by the detector). The real-material gate runs
the earshot-tanh AU (y = tanh(2x), memoryless, no oversampling, in-process canary of the phase 4 helper) with expected
values from scipy quad / dblquad Fourier integrals of tanh (never an FFT, never the detector):
  b_k = (2/pi) int_0^pi tanh(g A sin t) sin(k t) dt;  2-D line (m, l) = (1/2pi^2) |int int tanh(g(a sin u + b sin v))
  sin(m u + l v) du dv| (tanh is odd, so the cosine part is zero). The AU runs at the render rate with no
  oversampling, so a line collects every product that folds onto it (imd_expected; e.g. 5 x 19 kHz = 95 kHz lands on
  the 1 kHz f2-f1 line at 96 kHz).
Tuning point -20 dBFS / 48 kHz (ccif 96 kHz); HELD-OUT -6 dBFS / 96 kHz (ccif 192 kHz), marked `heldout`, read once.
Level convention: peak-sine dBFS (A = 10^(L/20)); two-tone stimuli: L is the peak of the sum.
"""
import numpy as np
import pytest
from scipy.integrate import dblquad, quad

from earshot import measure as M, render as R

RATES = (44100, 48000, 96000, 192000)
G = 2.0
TANH = "aufx:tanh:Ersh"


def b_k(k, A, g=G):
    return 2 / np.pi * quad(lambda t: np.tanh(g * A * np.sin(t)) * np.sin(k * t), 0, np.pi, limit=200,
                            epsabs=1e-15, epsrel=1e-12)[0]


def c_ml(m, l, a, b, g=G, signed=False):
    v = dblquad(lambda v, u: np.tanh(g * (a * np.sin(u) + b * np.sin(v))) * np.sin(m * u + l * v),
                0, 2 * np.pi, 0, 2 * np.pi, epsabs=1e-15, epsrel=1e-11)[0] / (2 * np.pi ** 2)
    return v if signed else abs(v)


def db(v):
    return 20 * np.log10(abs(v))


# ---- vectors -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sr", RATES)
def test_thd_vector(sr):
    A, c2, c3 = 0.5, 0.01, 0.02
    x, meta = M.tone_stimulus("thd", sr, db(A))
    r, _ = M.analyze_distortion("thd", x + c2 * x ** 2 + c3 * x ** 3, sr, meta)
    h1, h2, h3 = A + 3 * c3 * A ** 3 / 4, c2 * A ** 2 / 2, c3 * A ** 3 / 4  # 0.501875, 0.00125, 0.000625
    assert abs(r["thd_ratio"] / (np.hypot(h2, h3) / h1) - 1) <= 0.01  # 0.2785 %
    assert abs(r["harmonics"][0]["amplitude"] / h2 - 1) <= 0.01 and abs(r["harmonics"][1]["amplitude"] / h3 - 1) <= 0.01
    assert r["harmonics_counted"] == int((sr / 2) // 997) - 1  # every harmonic below Nyquist, count reported


@pytest.mark.parametrize("sr", RATES)
def test_smpte_vector(sr):
    x, meta = M.tone_stimulus("smpte", sr, db(0.5))  # 0.4 sin 60 + 0.1 sin 7k
    r, _ = M.analyze_distortion("smpte", x + 0.05 * x ** 2, sr, meta)
    L = {l["line"]: l for l in r["lines"]}
    for nm in ("f2+1f1", "f2-1f1"):
        assert abs(db(L[nm]["amplitude"]) - db(0.05 * 2 * 0.4 * 0.1 / 2)) <= 0.2  # 0.002


@pytest.mark.parametrize("sr", RATES)
def test_ccif_vector(sr):
    if sr < 96000:
        with pytest.raises(M.MeasureError, match="96 kHz"):
            M.measure_distortion("ccif", dut="stimulus", rate=sr)
        return
    x, meta = M.tone_stimulus("ccif", sr, db(0.5))  # 0.25 each
    r, _ = M.analyze_distortion("ccif", x + 0.02 * x ** 2, sr, meta)
    L = {l["line"]: l["amplitude"] for l in r["lines"]}
    for nm in ("f2-f1", "f1+f2"):
        assert abs(db(L[nm]) - db(0.02 * 0.25 * 0.25)) <= 0.2  # 0.00125


@pytest.mark.parametrize("sr", RATES)
def test_alias_square_law_exact_fold(sr):
    """Square law on f0 = 0.3 fs + 0.3 Hz: the 2nd harmonic (0.6 fs + 0.6) folds to exactly 0.4 fs - 0.6 Hz with
    amplitude c A^2 / 2; no other line."""
    f0, A, c = 0.3 * sr + 0.3, 0.5, 0.1
    x, meta = M.tone_stimulus("alias", sr, db(A), [f0])
    r, _ = M.analyze_distortion("alias", x + c * x ** 2, sr, meta)
    h2 = r["lines"][0]
    assert h2["k"] == 2 and h2["folded"] and h2["fold_order"] == 1
    assert h2["freq_hz"] == pytest.approx(sr - 2 * f0, abs=1e-6)
    assert abs(db(h2["amplitude"]) - db(c * A * A / 2)) <= 0.2 and h2["above_floor"]
    assert r["unexplained_count"] == 0, r["unexplained_lines"]


def test_alias_reports_an_unexplained_spur():
    sr = 48000
    x, meta = M.tone_stimulus("alias", sr, -6.0)
    spur = 1e-4 * np.sin(2 * np.pi * 5123.4 * np.arange(len(x)) / sr)
    r, _ = M.analyze_distortion("alias", x + spur, sr, meta)
    assert any(abs(u["freq_hz"] - 5123.4) < 1 for u in r["unexplained_lines"]), r["unexplained_lines"]


@pytest.mark.parametrize("sr", RATES)
def test_thdn_dithered_16bit_quantiser_band_matched(sr):
    """TPDF-dithered 16-bit quantiser, non-coherent tone: noise variance = D^2/12 (rounding) + D^2/6 (TPDF) = D^2/4,
    white to Nyquist; THD+N in 20 Hz-min(20 kHz, fs/2) = sqrt(D^2/4 * band/(fs/2)) / (A/sqrt 2). Within 0.5 dB."""
    rng = np.random.default_rng(sr)
    D, A = 2.0 / 2 ** 16, 0.5
    x, meta = M.tone_stimulus("thdn", sr, db(A), [1001.7])
    tpdf = (rng.random(len(x)) - rng.random(len(x))) * D
    y = np.round((x + tpdf) / D) * D
    r, _ = M.analyze_distortion("thdn", y, sr, meta)
    lo, hi = 20.0, min(20000.0, sr / 2)
    expect = np.sqrt(D * D / 4 * (hi - lo) / (sr / 2)) / (A / np.sqrt(2))
    assert abs(r["thdn_db"] - db(expect)) <= 0.5, (r["thdn_db"], db(expect))


def test_undithered_coherent_quantiser_shows_harmonic_error():
    """Labelled separately (spec): an undithered coherent tone puts quantisation error into harmonics."""
    sr, D = 48000, 2.0 / 2 ** 16
    x, meta = M.tone_stimulus("thd", sr, -40.0, [1000.0])
    r, _ = M.analyze_distortion("thd", np.round(x / D) * D, sr, meta)
    assert any(h["above_floor"] for h in r["harmonics"])


def test_thdn_of_tone_plus_white_noise():
    sr, A, s = 48000, 0.5, 1e-3
    x, meta = M.tone_stimulus("thdn", sr, db(A))
    y = x + s * np.random.default_rng(5).standard_normal(len(x))
    r, _ = M.analyze_distortion("thdn", y, sr, meta)
    assert abs(r["thdn_db"] - db(s * np.sqrt((20000 - 20) / 24000) / (A / np.sqrt(2)))) <= 0.2


# ---- tool level: labels and envelope ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", M.DISTORTION_MODES)
def test_real_material_label_in_not_measured_and_rule(mode, tmp_path):
    """Each mode states its earshot-tanh gate status and its converter THD+N limit."""
    x, meta = (M.sweep_stimulus(96000, 2.0, -20, repeats=1) if mode == "sweep_harmonics"
               else M.tone_stimulus(mode, 96000, -20))
    st = M._write_clip(x, 96000, meta)
    env = M.measure_distortion(mode, dut="clips", input=st["clip_id"], output=st["clip_id"], out_dir=str(tmp_path))
    nm = " ".join(env["not_measured"])
    assert M.CONVERTER_LABEL in env["not_measured"] and M.CONVERTER_LABEL in env["rule"]
    assert M.real_material(mode) in env["not_measured"] and M.real_material(mode) in env["rule"]
    if M.TANH_GATE[mode] is None:
        assert "real_material: none" in nm and "real_material: none" in env["rule"]
    assert env["record_id"] and env["result"]["level_convention"].startswith("peak")


def test_level_curve_and_noise_dominated_label():
    """A DUT run sweeps levels (default -60/-20/-1) and labels a noise-dominated point as THD+N."""
    env = M.measure_distortion("thd", dut="plugin", plugin=TANH, levels=[-60.0, -20.0])
    pts = {p["level_dbfs"]: p for p in env["result"]["points"]}
    assert set(pts) == {-60.0, -20.0} and [c["level_dbfs"] for c in env["result"]["curve"]] == [-60.0, -20.0]
    for p in pts.values():
        assert p["chain_noise_ratio"] == 0.0 and p["noise_dominated"] is False  # offline float: silence in, silence out
    noisy = M.measure_distortion("thd", dut="clips", output=_noisy_clip(), freqs=[997.0])
    assert "THD+N is not split" in " ".join(noisy["not_measured"])


def _noisy_clip():
    x, meta = M.tone_stimulus("thd", 48000, -60.0)
    return M._write_clip(x + 1e-3 * np.random.default_rng(2).standard_normal(len(x)), 48000, meta)["clip_id"]


def test_plugin_thd_matches_harness_render():
    """dut=plugin goes through render_plugin's helper: the tool's H3 equals the H3 of a direct render_many output."""
    from earshot import spectral as S
    x, meta = M.tone_stimulus("thd", 48000, -20.0)
    y = R.render_many(R.resolve_plugin(TANH), 48000, x[:, None], [{"block": 512}])[0]["y"][:, 0]
    a = S.line_amplitudes(M._analysis_part(y, 48000, meta), 48000, [997.0, 2991.0])["amplitudes"]
    env = M.measure_distortion("thd", dut="plugin", plugin=TANH, levels=[-20.0])
    assert env["result"]["points"][0]["harmonics"][1]["amplitude"] == pytest.approx(a[1], rel=1e-9)


# ---- earshot-tanh real-material gate -----------------------------------------------------------------------------

def tanh_thd(level, sr, mode="thd"):
    env = M.measure_distortion(mode, dut="plugin", plugin=TANH, rate=sr, levels=[level])
    p = env["result"]["points"][0]
    A = 10 ** (level / 20)
    hi = min(20000.0, sr / 2) if mode == "thdn" else sr / 2
    ks = [k for k in range(1, 400) if k * 997 <= hi]
    b = {k: b_k(k, A) for k in ks}
    thd = np.sqrt(sum(b[k] ** 2 for k in ks[1:])) / b[1]
    H = {h["line"]: h for h in p["harmonics"]}
    assert abs(db(H["H3"]["amplitude"]) - db(b[3])) <= 0.5 and H["H3"]["over_floor_db"] >= 10
    assert abs(db(H["H5"]["amplitude"]) - db(b[5])) <= 0.5 and H["H5"]["over_floor_db"] >= 10
    if mode == "thd":
        assert abs(p["thd_ratio"] / thd - 1) <= 0.02
    else:
        expect = np.hypot(thd, p["chain_noise_ratio"])  # N from the tone-free render of the same chain
        assert abs(p["thdn_db"] - db(expect)) <= 0.5
    # even harmonics: tanh is odd, b_2k = 0 -> below the floor + 10 dB
    assert all(not h["above_floor"] for h in p["harmonics"] if int(h["line"][1:]) % 2 == 0)


def imd_expected(F, f1, f2, a, b, sr, order=11):
    """Line amplitude at F of the memoryless tanh output SAMPLED at sr: every (m, l) product (m f1 + l f2 > 0, m + l
    odd since tanh is odd) whose frequency folds onto F adds its signed sine coefficient (+ if it lands on +F mod fs,
    - if on -F: sin(2 pi (n fs - F) t) = -sin(2 pi F t) at the sample times)."""
    tot = 0.0
    for m in range(-order, order + 1):
        for l in range(-order, order + 1):
            fr = m * f1 + l * f2
            if fr <= 0 or (m + l) % 2 == 0:
                continue
            sign = 1 if (fr - F) % sr == 0 else -1 if (fr + F) % sr == 0 else 0
            if sign:
                tot += sign * c_ml(m, l, a, b, signed=True)
    return abs(tot)


def tanh_imd(mode, level, sr):
    env = M.measure_distortion(mode, dut="plugin", plugin=TANH, rate=sr, levels=[level])
    p = env["result"]["points"][0]
    A = 10 ** (level / 20)
    a, b = (0.8 * A, 0.2 * A) if mode == "smpte" else (A / 2, A / 2)
    f1, f2 = int(p["f1_hz"]), int(p["f2_hz"])
    assert abs(p["f2_amplitude"] / imd_expected(f2, f1, f2, a, b, sr) - 1) <= 0.06  # 0.5 dB
    checked = 0
    for ln in p["lines"]:
        e = imd_expected(int(round(ln["freq_hz"])), f1, f2, a, b, sr)
        if ln["above_floor"]:
            assert e > 0 and abs(ln["dbfs"] - db(e)) <= 0.5, (ln, e)
            checked += 1
        elif e > 0 and ln["over_floor_db"] is not None:  # an expected line >= floor + 10 dB must have been found
            assert db(e) - (ln["dbfs"] - ln["over_floor_db"]) < 10, f"expected line not found: {ln}, {db(e)}"
    assert checked >= 2, p["lines"]


def tanh_alias(level, sr):
    env = M.measure_distortion("alias", dut="plugin", plugin=TANH, rate=sr, levels=[level])
    p = env["result"]["points"][0]
    A = 10 ** (level / 20)
    found = 0
    for ln in p["lines"]:
        e = b_k(ln["k"], A) if ln["k"] % 2 else 0.0
        if ln["excluded"]:
            continue
        if e and ln["above_floor"]:
            assert abs(ln["dbfs"] - db(e)) <= 0.5, (ln, db(e))
            found += 1
        elif e and ln["over_floor_db"] is not None and db(e) - (ln["dbfs"] - ln["over_floor_db"]) >= 10:
            raise AssertionError(f"expected fold line not found: {ln}")
    assert found >= 2 and p["unexplained_count"] == 0, p["unexplained_lines"]


def tanh_sweep(level, sr):
    """Odd orders 3 and 5 within 0.5 dB of 20log10(b_k/b_1) from 100 Hz to the fold limit. Even orders (b_2k = 0)
    must sit below the floor + 10 dB; where they do not, the mode must ship `real_material: none` (spec 3.2 [R4])."""
    env = M.measure_distortion("sweep_harmonics", dut="plugin", plugin=TANH, rate=sr, levels=[level])
    A = 10 ** (level / 20)
    even_ok = True
    for o in env["result"]["points"][0]["orders"]:
        rows = [r for r in o["third_octave"] if r["f_in_hz"] >= 100]
        if o["order"] % 2:
            e = db(b_k(o["order"], A) / b_k(1, A))
            assert max(abs(r["dbc"] - e) for r in rows) <= 0.5, (o["order"], e, rows)
        else:
            even_ok &= max(r["dbc"] for r in rows) < o["floor_dbc"] + 10
    assert even_ok or (M.TANH_GATE["sweep_harmonics"] is None
                       and "real_material: none" in " ".join(env["not_measured"]) and "real_material: none" in env["rule"])
    return even_ok


def test_tanh_thd_tuning():
    tanh_thd(-20.0, 48000)


def test_tanh_thdn_tuning():
    tanh_thd(-20.0, 48000, "thdn")


def test_tanh_smpte_tuning():
    tanh_imd("smpte", -20.0, 48000)


def test_tanh_ccif_tuning():
    tanh_imd("ccif", -20.0, 96000)


def test_tanh_alias_tuning():
    tanh_alias(-20.0, 48000)


def test_tanh_sweep_harmonics_tuning():
    tanh_sweep(-20.0, 48000)


heldout = pytest.mark.heldout


@heldout
def test_tanh_thd_heldout():
    tanh_thd(-6.0, 96000)


@heldout
def test_tanh_thdn_heldout():
    tanh_thd(-6.0, 96000, "thdn")


@heldout
def test_tanh_smpte_heldout():
    tanh_imd("smpte", -6.0, 96000)


@heldout
def test_tanh_ccif_heldout():
    tanh_imd("ccif", -6.0, 192000)


@heldout
def test_tanh_alias_heldout():
    tanh_alias(-6.0, 96000)


@heldout
def test_tanh_sweep_harmonics_heldout():
    tanh_sweep(-6.0, 96000)
