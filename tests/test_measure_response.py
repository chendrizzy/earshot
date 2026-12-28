"""measure_response tests use synthetic reference signals and optional native-plugin checks.

Reference vectors compare with closed forms and independent estimators. Tests that need the native helper are skipped
when it is not built. The BlackHole loopback check is opt-in (EARSHOT_LIVE=1).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.optimize import minimize_scalar
from scipy.signal import butter, firwin, freqz, group_delay, lfilter

from earshot import core, measure as M, render as R, spectral as S

sys.path.insert(0, os.path.dirname(__file__))
from ref import farina_sweep as FS  # noqa: E402

RATES = (24000, 44100, 48000, 96000, 192000)
LIVE = pytest.mark.skipif(os.environ.get("EARSHOT_LIVE") != "1", reason="live capture: set EARSHOT_LIVE=1")


def delay(x, n):
    return np.concatenate([np.zeros(n), x])[:len(x)]


def rows_in(res, lo=100.0, hi=10000.0):
    return [r for r in res["third_octave"] if lo <= r["fc_hz"] <= hi]


# ---- vectors (pure analysis) ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("sr", RATES)
def test_unity_reads_0_db(sr):
    """Tool default sweep_s=4 (at 2 s the shorter linear-IR gate truncates the band taper's low-end ringing: -0.07 dB
    at 40 Hz, ESS_CAVEATS; still inside the phase 5 0.1 dB bound)."""
    x, meta = M.sweep_stimulus(sr, 4.0, -20)
    r = M.analyze_response("sweep", x, x.copy(), sr, meta)["result"]
    assert r["latency_samples"] == 0
    assert max(abs(q["mag_db"]) for q in r["third_octave"]) <= 0.1  # phase 5 bound
    assert max(abs(q["mag_db"]) for q in r["third_octave"]) <= 0.01  # tighter: the phase 1 unity gate


@pytest.mark.parametrize("sr", RATES)
def test_37_sample_delay_group_delay(sr):
    x, meta = M.sweep_stimulus(sr, 2.0, -20)
    r = M.analyze_response("sweep", x, delay(x, 37), sr, meta)["result"]
    assert abs(r["latency_samples"] - 37) <= 0.01 and abs(r["constant_group_delay_samples"] - 37) <= 0.01
    assert r["third_octave"] and any(q["group_delay_ms"] is not None for q in r["third_octave"])
    for q in r["third_octave"]:
        assert q["group_delay_ms"] is None or abs(q["group_delay_ms"] * sr / 1000 - 37) <= 0.01, q
        assert abs(q["mag_db"]) <= 0.01


@pytest.mark.parametrize("sr", RATES)
def test_polynomial_dut_linear_peak_and_harmonic_advances(sr):
    """y = x + 0.1x^2 + 0.05x^3 delayed 100 samples, ESS 20 Hz-min(20 kHz, 0.45 fs), T=10 s: the linear peak sits at
    sample 100 and the order-2/3 IRs L*ln(n) before it within 1 sample (closed form L = T/ln(f2/f1))."""
    x, meta = M.sweep_stimulus(sr, 10.0, 0.0, repeats=1, noise_segment=False)  # amplitude 1, as the spec vector
    y = delay(x + 0.1 * x ** 2 + 0.05 * x ** 3, 100)
    r = M.analyze_response("sweep", x, y, sr, meta)["result"]
    assert abs(r["latency_samples"] - 100) <= 1
    L = 10.0 / np.log(meta["f2"] / 20.0)
    for h in r["harmonic_irs"][:2]:
        assert abs(h["advance_s"] - L * np.log(h["order"])) * sr <= 1, h


@pytest.mark.parametrize("sr", RATES)
def test_linear_phase_fir_peak_at_centre(sr):
    N = 101
    taps = firwin(N, 0.2 * sr / 2, fs=sr)
    x, meta = M.sweep_stimulus(sr, 2.0, -20)
    r = M.analyze_response("sweep", x, lfilter(taps, 1, x), sr, meta)["result"]
    assert abs(r["latency_samples"] - (N - 1) / 2) <= 0.01  # definition: IR main-energy peak
    mm = M.analyze_response("sweep", x, lfilter(taps, 1, x), sr, meta)
    m, gv = mm["arrays"], mm["params"]["gd_valid_hz"]
    ok = (m["freq_hz"] >= gv[0]) & (m["freq_hz"] <= min(10000, 0.15 * sr))
    ana = 20 * np.log10(np.abs(freqz(taps, 1, worN=m["freq_hz"][ok], fs=sr)[1]))
    keep = ana > -40  # the stopband's nulls are not a magnitude check
    assert np.max(np.abs(m["mag_db"][ok][keep] - ana[keep])) <= 0.1
    # phase 5 group-delay bound 0.05 ms; measured <= 0.0122 samples at the GD_GATE_CYCLES limit (96/192 kHz)
    assert np.max(np.abs(m["group_delay_samples"][ok][keep] - (N - 1) / 2)) / sr * 1000 <= 0.05


@pytest.mark.parametrize("sr", RATES)
def test_butterworth_sweep_matches_freqz_and_group_delay(sr):
    b, a = butter(2, 2000, fs=sr)
    x, meta = M.sweep_stimulus(sr, 4.0, -20)
    m = M.analyze_response("sweep", x, lfilter(b, a, x), sr, meta)
    f = m["arrays"]["freq_hz"]
    ok = (f >= 100) & (f <= min(10000, 0.95 * sr / 2))
    ana = 20 * np.log10(np.abs(freqz(b, a, worN=f[ok], fs=sr)[1]))
    assert np.max(np.abs(m["arrays"]["mag_db"][ok] - ana)) <= 0.1
    ok &= f >= m["params"]["gd_valid_hz"][0]
    gd = group_delay((b, a), w=f[ok], fs=sr)[1]
    assert np.max(np.abs(m["arrays"]["group_delay_samples"][ok] - gd)) <= 0.01  # samples


@pytest.mark.parametrize("sr", RATES)
def test_butterworth_plus_noise_h1_and_coherence_within_theory(sr):
    """2nd-order Butterworth 2 kHz + output noise var 0.09, unit-variance white input, 20 s. Theory (closed form
    here): coherence g2 = |H|^2/(|H|^2 + 0.09) (0.913 at 1 kHz, 48 kHz), H1 unbiased with 1-sigma relative error
    sqrt((1-g2)/(2 g2 n_eff)); coherence 1-sigma sqrt(2) g (1-g2)/sqrt(n_eff). Each bin near 1 kHz within 4 sigma,
    the mean over the 1 kHz third octave within 4 sigma/sqrt(bins)."""
    rng = np.random.default_rng(sr)
    b, a = butter(2, 2000, fs=sr)
    x = rng.standard_normal(20 * sr)
    y = lfilter(b, a, x) + 0.3 * rng.standard_normal(len(x))
    m = M.analyze_response("noise", x, y, sr, {"kind": "white"})
    f, n_eff = m["arrays"]["freq_hz"], m["params"]["n_eff"]
    k = int(np.argmin(np.abs(f - 1000)))
    H = np.abs(freqz(b, a, worN=[f[k]], fs=sr)[1][0])
    g2 = H ** 2 / (H ** 2 + 0.09)
    if sr == 48000:
        assert abs(g2 - 0.913) < 0.001
    sig_h = np.sqrt((1 - g2) / (2 * g2 * n_eff))
    sig_c = np.sqrt(2) * np.sqrt(g2) * (1 - g2) / np.sqrt(n_eff)
    assert abs(10 ** (m["arrays"]["mag_db"][k] / 20) / H - 1) <= 4 * sig_h
    assert abs(m["arrays"]["coherence"][k] - g2) <= 4 * sig_c
    band = min(m["result"]["third_octave"], key=lambda q: abs(q["fc_hz"] - 1000))
    assert abs(band["h1_sigma_db"] - 20 / np.log(10) * sig_h) <= 0.2 * 20 / np.log(10) * sig_h
    h = lfilter(b, a, np.r_[1.0, np.zeros(255)])
    assert abs(m["result"]["latency_samples"] - int(np.argmax(np.abs(h)))) <= 1


def test_noise_mode_removes_delay_first():
    sr = 48000
    rng = np.random.default_rng(3)
    x = rng.standard_normal(10 * sr)
    m = M.analyze_response("noise", x, 0.5 * delay(x, 480), sr, {"kind": "white"})
    assert m["params"]["delay_removed_samples"] == 480
    assert abs(m["result"]["latency_samples"] - 480) <= 0.01
    assert all(abs(q["mag_db"] + 6.0206) <= 0.01 for q in m["result"]["third_octave"] if 30 <= q["fc_hz"] <= 20000)


def test_impulse_mode_direct():
    sr = 48000
    x, meta = M.impulse_stimulus(sr, 0.5, -6.0, at_s=0.1)
    b, a = butter(2, 2000, fs=sr)
    m = M.analyze_response("impulse", x, delay(lfilter(b, a, x), 37), sr, meta)
    f = m["arrays"]["freq_hz"]
    ok = (f >= 100) & (f <= 10000)
    ana = 20 * np.log10(np.abs(freqz(b, a, worN=f[ok], fs=sr)[1]))
    assert np.max(np.abs(m["arrays"]["mag_db"][ok] - ana)) <= 0.01
    gd = group_delay((b, a), w=f[ok], fs=sr)[1] + 37
    assert np.max(np.abs(m["arrays"]["group_delay_samples"][ok] - gd)) <= 0.01


def test_lfo_gain_flagged_not_time_invariant():
    sr = 48000
    x, meta = M.sweep_stimulus(sr, 2.0, -20)
    t = np.arange(len(x)) / sr
    lfo = 1 - 0.1 * (1 + np.sin(2 * np.pi * 0.7 * t + 0.3))
    r = M.analyze_response("sweep", x, x * lfo, sr, meta)["result"]
    assert r["time_invariance"]["verdict"] == "not_time_invariant"
    r = M.analyze_response("sweep", x, 0.7 * x, sr, meta)["result"]
    assert r["time_invariance"]["verdict"] == "time_invariant_within_floor"


def test_time_invariance_floor_tracks_noise():
    """With output noise, the floor comes from the stimulus-free segment: an LTI DUT + noise is not flagged."""
    sr = 48000
    x, meta = M.sweep_stimulus(sr, 2.0, -20)
    y = delay(x, 10) + 1e-4 * np.random.default_rng(1).standard_normal(len(x))
    r = M.analyze_response("sweep", x, y, sr, meta)
    assert r["result"]["time_invariance"]["verdict"] == "time_invariant_within_floor"
    assert -90 < r["floor"]["db"] < -40


@pytest.mark.parametrize("sr", (48000, 96000))
def test_tool_matches_tikonen_port(sr):
    """Independent: the tikonen/farina_sweep port on the SAME stimulus (its unfaded sinelog, f2 = 20 kHz), Butterworth
    + 37 samples. Linear-IR peak within 1 sample and magnitude within 0.1 dB over 100 Hz-10 kHz. The tool reads the
    input clip with no sidecar, so this also checks the inferred-sweep path."""
    T, f1, f2 = 10.0, 20.0, 20000.0
    b, a = butter(2, 2000, fs=sr)
    s = FS.sinelog(FS.timebase(T, sr), T, f1, f2)
    x = np.concatenate([s, np.zeros(sr)])
    y = delay(lfilter(b, a, x), 37)
    meta = M.infer_sweep_meta(x, sr, f1, f2)
    m = M.analyze_response("sweep", x, y, sr, meta)
    band = np.geomspace(100, 10000, 200)
    ours = np.interp(np.log(band), np.log(m["arrays"]["freq_hz"]), m["arrays"]["mag_db"])
    N = len(s)
    h_t, hf_t, _ = FS.analyze_ir(y[:N], T, f1, f2, sr)
    _, hf_u, _ = FS.analyze_ir(s, T, f1, f2, sr)
    dt = lambda h: np.exp(-2j * np.pi * np.outer(band / sr, np.arange(len(h)))) @ h  # noqa: E731
    theirs = 20 * np.log10(np.abs(dt(hf_t)) / np.abs(dt(hf_u)))
    assert abs(m["result"]["latency_samples"] - (int(np.argmax(np.abs(h_t))) - (N - 1))) <= 1
    assert np.max(np.abs(ours - theirs)) < 0.1


def test_24k_sweep_stops_at_10_8_khz():
    x, meta = M.sweep_stimulus(24000, 2.0, -20)
    assert meta["f2"] == pytest.approx(10800)
    m = M.analyze_response("sweep", x, x.copy(), 24000, meta)
    assert max(q["fc_hz"] for q in m["result"]["third_octave"]) <= 10000
    assert any("sweep tops at" in s for s in m["not_measured"])


def test_wav_artifact_bytes_do_not_depend_on_write_time(tmp_path):
    """libsndfile's PEAK chunk stamps the write time: the same IR written a second apart must hash the same."""
    import time
    x = np.linspace(-0.5, 0.5, 1000)
    a = S.write_wav(tmp_path / "a.wav", x, 48000)
    time.sleep(1.1)
    assert S.write_wav(tmp_path / "b.wav", x, 48000) == a
    assert np.array_equal(sf.read(tmp_path / "b.wav", dtype="float32")[0], x.astype(np.float32))


# ---- tool level: clips, envelope, record -------------------------------------------------------------------------

def test_clip_pair_flow_and_envelope(tmp_path):
    st = M.measure_response("sweep", dut="stimulus", rate=48000, sweep_s=2.0)
    x, sr = sf.read(st["result"]["path"], dtype="float64")
    y = 0.5 * delay(x, 37)
    out = tmp_path / "out.wav"
    sf.write(out, y.astype(np.float32), sr, subtype="FLOAT")
    env = M.measure_response("sweep", dut="clips", input=st["result"]["clip_id"], output=str(out), out_dir=str(tmp_path))
    r = env["result"]
    assert abs(r["latency_samples"] - 37) <= 0.01
    assert all(abs(q["mag_db"] + 6.0206) <= 0.01 for q in r["third_octave"])
    assert r["time_invariance"]["verdict"] == "time_invariant_within_floor"
    assert env["stimulus"]["offsets"] and not env["stimulus"].get("inferred")
    assert any(a["name"] == "ir" and a["media_type"] == "audio/wav" for a in env["artifacts"])
    assert "buffer_size (a clip pair has no block axis)" in env["not_measured"]
    for k in ("ok", "record_id", "inputs", "stimulus", "conditions", "params", "result", "floor", "not_measured"):
        assert k in env or k == "ok"
    env2 = M.measure_response("sweep", dut="clips", input=st["result"]["clip_id"], output=str(out), out_dir=str(tmp_path))
    assert env2["record_id"] == env["record_id"]


def test_program_mode_is_labelled_describing_function(tmp_path):
    sr = 48000
    x, _ = M.sweep_stimulus(sr, 4.0, -20)
    x = x[:, 0] if x.ndim == 2 else x
    b, a = butter(2, 2000, fs=sr)
    pi, po = tmp_path / "in.wav", tmp_path / "out.wav"
    sf.write(pi, x.astype(np.float32), sr, subtype="FLOAT")
    sf.write(po, lfilter(b, a, x).astype(np.float32), sr, subtype="FLOAT")
    env = M.measure_response("program", dut="clips", input=str(pi), output=str(po), out_dir=str(tmp_path))
    assert env["result"]["describing_function"] is True and "DESCRIBING FUNCTION" in env["rule"]
    k = min(env["result"]["third_octave"], key=lambda q: abs(q["fc_hz"] - 1000))
    assert abs(k["mag_db"] - 20 * np.log10(abs(freqz(b, a, worN=[k["fc_hz"]], fs=sr)[1][0]))) <= 0.2
    assert "time invariance (program mode has one pass)" in env["not_measured"]


def test_short_sweep_reports_the_gate_low_limit():
    x, meta = M.sweep_stimulus(48000, 2.0, -20)
    m = M.analyze_response("sweep", x, x.copy(), 48000, meta)
    assert min(q["fc_hz"] for q in m["result"]["third_octave"]) >= 4 / 0.0502
    assert any("linear-IR gate" in s for s in m["not_measured"])
    assert any(q["group_delay_ms"] is None for q in m["result"]["third_octave"])


# ---- DUT accuracy on Apple AUs (phase 4 harness) -----------------------------------------------------------------

DELAY = {"0": 100.0, "1": 0.01, "2": 0.0, "3": 22050.0}
PMEQ = {"0": 1000.0, "1": 2.0, "2": 6.0}


@pytest.fixture(scope="module")
def helper():
    if not R.HELPER.exists():
        pytest.skip("build earshot-render before native plugin tests")


def test_audelay_latency_every_reduced_cell(helper, tmp_path):
    env = M.measure_response("sweep", dut="plugin", plugin="aufx:dely:appl", params=DELAY, matrix="reduced",
                             sweep_s=2.0, expect_delay_s=0.01, out_dir=str(tmp_path))
    r = env["result"]
    assert abs(r["latency_samples"] - 480) <= 1 and r["reported_latency"]["reported_ms"] == 0
    bm = r["block_matrix"]
    assert len(bm["cells"]) == 17 and bm["flags"] == {}, bm["flags"]
    for c in bm["cells"]:
        assert abs(c["latency_samples"] - 0.01 * c["rate"]) <= 1, c
        assert c["matrix"]["chunking"] == "within_floor", c
        assert c["max_abs_diff_db"] <= 1e-3, c  # bit-identical cells read 0; the floor is float32 rounding


def rbj_peaking(f, sr, fc, gain_db, alpha):
    A, w0 = 10 ** (gain_db / 40), 2 * np.pi * fc / sr
    return ([1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A], [1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A])


def test_pmeq_magnitude_and_group_delay_vs_freqz(helper, tmp_path):
    """Analytic RBJ peaking biquad at the SET fc and gain; Apple's Q->bandwidth mapping is undocumented, so alpha is
    fitted on the harness' raw impulse response (test_render.py's method, not this tool's output). Then this tool's
    sweep magnitude within 0.2 dB of freqz and group delay within 0.05 ms of scipy group_delay, 100 Hz-10 kHz."""
    sr = 48000
    pl = R.resolve_plugin("aufx:pmeq:appl")
    imp = R.render_many(pl, sr, R.stimulus("impulse", sr, 0.5, 1, level_dbfs=0.0), [{"block": 4096, "params": PMEQ}])[0]
    f = np.geomspace(100, 10000, 300)
    raw = S.ir_response({"ir": imp["y"][:, 0], "pre": 0}, sr, f)["mag_db"]
    fit = minimize_scalar(lambda la: np.max(np.abs(raw - 20 * np.log10(np.abs(freqz(*rbj_peaking(f, sr, 1000, 6, np.exp(la)), worN=f, fs=sr)[1])))),
                          bounds=(-8, 2), method="bounded")
    b, a = rbj_peaking(f, sr, 1000, 6, np.exp(fit.x))
    env = M.measure_response("sweep", dut="plugin", plugin="aufx:pmeq:appl", params=PMEQ, sweep_s=4.0, out_dir=str(tmp_path))
    arr = {a_["name"]: np.load(a_["path"]) for a_ in env["artifacts"] if a_["path"].endswith(".npy")}
    fa, mag, gd = arr["freq_hz"], arr["mag_db"], arr["group_delay_samples"]
    ok = (fa >= 100) & (fa <= 10000)
    assert np.max(np.abs(mag[ok] - 20 * np.log10(np.abs(freqz(b, a, worN=fa[ok], fs=sr)[1])))) <= 0.2
    ok &= fa >= env["params"]["gd_valid_hz"][0]
    assert np.max(np.abs(gd[ok] - group_delay((b, a), w=fa[ok], fs=sr)[1])) / sr * 1000 <= 0.05
    assert "buffer_size (matrix=none; pass matrix=reduced for the block matrix)" in env["not_measured"]


def test_block_dependent_latency_canary_raised_with_unaligned_null(helper, tmp_path):
    env = M.measure_response("sweep", dut="plugin", plugin="aufx:cbsz:Ersh", matrix="reduced", sweep_s=2.0,
                             out_dir=str(tmp_path))
    bm = env["result"]["block_matrix"]
    assert "block_dependent_latency" in bm["flags"]
    c = next(c for c in bm["cells"] if c["cell"] == "1@48000")
    assert "block_dependent_latency" in c["flags"]
    # the verdict uses the UNALIGNED null (shift shows), the aligned one is reported beside it
    # (None = bit-identical once aligned: the canary's only defect is the shift)
    assert c["matrix"]["chunking"] == "above_floor" and c["matrix"]["residual_db_re_signal"] > -10
    assert "aligned_residual_db_re_signal" in c["matrix"]
    al = c["matrix"]["aligned_residual_db_re_signal"]
    assert al is None or al < c["matrix"]["residual_db_re_signal"] - 60
    assert abs(c["latency_samples"] - 1) <= 1  # this tool's IR latency for the cell (the canary delays one block)


# ---- BlackHole loopback (live) -----------------------------------------------------------------------------------

@LIVE
def test_blackhole_loopback_flat_and_latency_consistent(tmp_path):
    """BlackHole 16ch (virtual, never heard; shared with other sessions, so the lead is random per run): flat within
    +-0.5 dB 100 Hz-10 kHz, latency_ms (IR peak) within 1 sample of the IR's constant group delay, floor stated, and
    the stream's reported latency_ms within 1 sample of where the stimulus is measured on the presentation timeline."""
    devs = core.list_sources("devices")["devices"]
    bh = next(d for d in devs if d["name"] == M.LOOPBACK_DEVICE)
    sr = int(bh.get("sample_rate") or bh.get("nominal_rate") or 48000)
    env = M.measure_response("sweep", dut="loopback", rate=sr, sweep_s=2.0, out_dir=str(tmp_path))
    r = env["result"]
    rows = rows_in(r)
    assert rows and max(abs(q["mag_db"]) for q in rows) <= 0.5, rows
    assert abs(r["latency_samples"] - r["constant_group_delay_samples"]) <= 1
    assert env["floor"]["db"] is not None and "loopback is the measurement floor" in " ".join(env["not_measured"])
    # the capture's reported latency_ms against the measured stimulus position (spec: latency equals IR delay)
    assert abs(env["conditions"]["loopback"]["timeline_offset_samples"]) <= 1, env["conditions"]["loopback"]


def test_cli_response_and_distortion(tmp_path):
    import json
    import subprocess
    run = lambda *a: json.loads(subprocess.run([sys.executable, "-m", "earshot.cli", *a], capture_output=True,  # noqa: E731
                                               text=True, check=True).stdout)
    st = run("response", "--dut", "stimulus", "--sweep-s", "2")
    env = run("response", "--input", st["result"]["clip_id"], "--output", st["result"]["clip_id"])
    assert env["ok"] and env["result"]["latency_samples"] == 0
    d = run("distortion", "--dut", "stimulus", "--mode", "smpte", "--levels", "-12")
    assert d["ok"] and d["stimulus"]["freqs_hz"] == [60.0, 7000.0]
