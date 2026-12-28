"""compare_clips null mode (spec v0.4 section 3.4, phase 3 gate).

The checks use deterministic 48 kHz stereo signals with broad-band noise and a low tone. Expected residuals
come from closed-form calculations, not from comparing a result to itself. Some tests round-trip the signals
through platform codecs and SoX.
"""
import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import ellip, sosfilt

from earshot.compare import compare, null_test

CLASSES = {name: name for name in ("drums", "vocal", "dense_mix", "bass", "mastered")}
SECONDS = 10.0
SOX, FFMPEG, AFCONVERT = "/opt/homebrew/bin/sox", "ffmpeg", "afconvert"
GAIN_01DB = 1.01158  # +0.1 dB: 20*log10(1.01158) = 0.0999 dB


def load(cls):
    sample_rate = 48000
    frame_count = int(SECONDS * sample_rate)
    time_s = np.arange(frame_count, dtype=np.float64) / sample_rate
    frequencies = {"drums": 70, "vocal": 180, "dense_mix": 260, "bass": 55, "mastered": 440}
    seed = sum((index + 1) * ord(character) for index, character in enumerate(cls))
    generator = np.random.default_rng(seed)
    audio = generator.normal(0, 0.05, (frame_count, 2))
    tone = 0.15 * np.sin(2 * np.pi * frequencies[cls] * time_s)
    audio[:, 0] += tone
    audio[:, 1] += 0.8 * tone
    return f32(audio), sample_rate


def f32(x):
    return x.astype(np.float32).astype(np.float64)


def fshift(x, samples):
    """Circular fractional delay (exact, band-limited)."""
    X = np.fft.rfft(x, axis=0)
    k = np.arange(X.shape[0])[:, None]
    return np.fft.irfft(X * np.exp(-2j * np.pi * k * samples / len(x)), len(x), axis=0)


def rounding_floor_db(b_exact, a):
    """Closed form: storing b_exact as float32 adds round-to-nearest error, variance spacing^2/12 per sample.
    A itself is already float32, so only B rounds. dB below A."""
    s = np.spacing(np.abs(b_exact).astype(np.float32)).astype(np.float64)
    return 10 * np.log10(np.sum(s * s / 12) / np.sum(a * a))


def parseval(a, h2):
    """sum |A_k|^2 |H_k|^2 / sum |A_k|^2 over the one-sided spectrum, h2 a function of the bin's theta."""
    A2 = np.abs(np.fft.rfft(a, axis=0)) ** 2
    th = 2 * np.pi * np.arange(A2.shape[0]) / len(a)
    return float(np.sum(A2 * h2(th)[:, None]) / np.sum(A2))


# ---- the four vectors, each on all five classes -----------------------------------------------------------------

@pytest.mark.parametrize("cls", CLASSES)
def test_scaled_copy_fitted_residual_is_the_float32_floor(cls, tmp_path):
    a, sr = load(cls)
    sf.write(tmp_path / "b.wav", (0.7 * a).astype(np.float32), sr, subtype="FLOAT")  # float32 WAV round trip
    b, _ = sf.read(tmp_path / "b.wav", dtype="float64", always_2d=True)
    r = null_test(a, b, sr)
    expect = rounding_floor_db(0.7 * a, a)
    assert r["ok"] and r["lag_samples"] == 0 and abs(r["fitted_gain"] - 0.7) < 1e-6, cls
    assert abs(r["fitted"]["db_below_a"] - expect) <= 3.0, (cls, r["fitted"], expect)
    assert abs(r["unfitted"]["db_below_a"] - 20 * np.log10(0.3)) < 0.01, cls  # B - A = -0.3 A
    assert r["kind"] == "offline: valid null" and "passes" not in r["verdict"]


@pytest.mark.parametrize("cls", CLASSES)
def test_added_white_noise_reads_minus_60_and_flat(cls, tmp_path):
    a, sr = load(cls)
    n = np.random.default_rng(11).standard_normal(a.shape)
    sigma = np.sqrt(np.mean(a * a)) * 1e-3  # planted: noise power exactly 60 dB below A's
    n *= sigma / np.sqrt(np.mean(n * n))
    r = null_test(a, a + n, sr, artifact_dir=tmp_path)
    assert abs(r["fitted"]["db_below_a"] - (-60.0)) <= 0.5, (cls, r["fitted"])
    psd = json.loads(Path(next(x["path"] for x in r["artifacts"] if x["name"] == "psd")).read_text())
    f, p = np.array(psd["f_hz"]), np.array(psd["fitted"])
    expect = a.shape[1] * 2 * sigma ** 2 / sr  # one-sided white PSD, summed over channels
    # flat: every third-octave from 200 Hz to 0.45 fs within 4 sigma of the Welch band-mean scatter. Bins in a band
    # are not independent (Hann ENBW 1.5 bins), so the variance is rel_var * 1.5 / bins.
    from earshot.spectral import welch_rel_var
    n_avg = (len(a) - 8192) // 4096 + 1
    rv = welch_rel_var("hann", 8192, 4096, n_avg)
    for c in [200 * 2 ** (i / 3) for i in range(30) if 200 * 2 ** (i / 3) * 2 ** (1 / 6) < 0.45 * sr]:
        m = (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))
        sd = np.sqrt(rv * 1.5 / m.sum())
        assert abs(p[m].mean() / expect - 1) <= 4 * sd, (cls, c, p[m].mean() / expect, sd)


def _slope(bands, key, lo, hi):
    rows = [b for b in bands if lo <= b["fc_hz"] <= hi and b[key] is not None and b["a_db"] is not None
            and b["a_db"] >= max(x["a_db"] for x in bands if x["a_db"] is not None) - 60]
    assert len(rows) >= 6, rows
    return np.polyfit(np.log2([b["fc_hz"] for b in rows]), [b[key] for b in rows], 1)[0]


@pytest.mark.parametrize("cls", CLASSES)
def test_fractional_delay_residual_rises_6db_per_octave(cls):
    a, sr = load(cls)
    d = 0.37
    r = null_test(a, f32(fshift(a, d)), sr)
    assert r["lag_samples"] == 0 and r["fractional_delay_removed"] is False
    # unfitted: B - A = (e^{-j theta d} - 1) A, |.|^2 = 4 sin^2(theta d / 2) = (2 sin(pi f d / fs))^2
    unf = 10 * np.log10(parseval(a, lambda th: 4 * np.sin(th * d / 2) ** 2))
    assert abs(r["unfitted"]["db_below_a"] - unf) <= 0.05, (cls, r["unfitted"], unf)
    # fitted: closed-form LS gain g = sum|A|^2 cos(theta d) / sum|A|^2; residual |e^{-j theta d} - g|^2
    g = parseval(a, lambda th: np.cos(th * d))
    fit = 10 * np.log10(parseval(a, lambda th: 1 - 2 * g * np.cos(th * d) + g * g))
    assert abs(r["fitted_gain"] - g) < 1e-6 and abs(r["fitted"]["db_below_a"] - fit) <= 0.05, (cls, r, g, fit)
    s_unf = _slope(r["bands"], "unfitted_minus_a_db", 100, sr / 4)
    s_fit = _slope(r["bands"], "fitted_minus_a_db", 1000, sr / 4)  # below ~1 kHz the (1-g)^2 floor flattens it
    assert abs(s_unf - 6.02) <= 1.0 and abs(s_fit - 6.02) <= 1.0, (cls, s_unf, s_fit)


@pytest.mark.parametrize("cls", CLASSES)
def test_gain_step_reads_only_in_the_unfitted_residual(cls):
    a, sr = load(cls)
    b = f32(GAIN_01DB * a)
    r = null_test(a, b, sr)
    assert abs(r["unfitted"]["db_below_a"] - 20 * np.log10(GAIN_01DB - 1)) <= 0.2, (cls, r["unfitted"])  # -38.7
    # the fitted residual removes the gain by design: it must sit at the float floor, NOT at -38.7
    assert abs(r["fitted"]["db_below_a"] - rounding_floor_db(GAIN_01DB * a, a)) <= 3.0, (cls, r["fitted"])
    assert abs(r["fitted_gain_db"] - 20 * np.log10(GAIN_01DB)) < 1e-4
    assert "unfitted residual" in r["verdict"] and f"{r['unfitted']['db_below_a']:.1f} dB below A" in r["verdict"]
    # residual over time: each 100 ms window of the unfitted residual is A's window 38.7 dB down (identity)
    c = r["level_curve"]
    assert len(c["a_dbfs"]) == int(SECONDS / 0.1)
    for ya, yu in zip(c["a_dbfs"], c["unfitted_dbfs"]):
        assert (ya is None) == (yu is None) and (ya is None or abs(yu - ya - 20 * np.log10(GAIN_01DB - 1)) < 0.02)


# ---- refusal, labels, artifacts ------------------------------------------------------------------------------

def test_different_material_and_channel_mismatch_are_refused():
    a, sr = load("vocal")
    b, _ = load("bass")
    r = null_test(a, b, sr)
    assert r["ok"] is False and "not the same material" in r["refused"]
    r = null_test(a, a[:, :1], sr)
    assert r["ok"] is False and "channel counts differ" in r["refused"]


def test_capture_null_is_labelled_alignment_floor_and_reports_wander():
    a, sr = load("drums")
    h = len(a) // 2
    b = np.concatenate([a[:h], np.concatenate([a[h - 1:h], a[h:-1]])])  # a 1-sample jump halfway: capture wander
    r = compare(a, b, sr, null=True, capture=True)["null"]
    assert r["kind"] == "capture: alignment floor, not a true null"
    assert "alignment floor, not a true null" in r["verdict"]
    assert 0.9 <= r["offset_wander_samples"] <= 1.1, r["offset_vs_time"]
    one = 10 * np.log10(parseval(a, lambda th: 4 * np.sin(th / 2) ** 2))  # a 1-sample delay error alone
    assert r["subsample_floor_db_below_a"] >= one - 0.01
    assert compare(a, b, sr, null=True)["null"]["kind"] == "offline: valid null"
    assert "null" not in compare(a, b, sr)  # opt-in


def test_core_reads_capture_sidecar_into_the_null_label(tmp_path, monkeypatch):
    from earshot import core
    monkeypatch.setattr(core, "CLIP_DIR", tmp_path)
    a, sr = load("vocal")
    a = a[: 2 * sr].astype(np.float32)
    sf.write(tmp_path / "clp_a.wav", a, sr, subtype="FLOAT")
    sf.write(tmp_path / "clp_b.wav", a, sr, subtype="FLOAT")
    (tmp_path / "clp_b.json").write_text(json.dumps({"downmixed_from": None, "time_reference": "presentation"}))
    r = core.compare_clips("clp_a", "clp_b", null=True)["null"]
    assert r["kind"].startswith("capture") and r["unfitted"]["db_below_a"] is None  # identical: digital silence
    for art in r["artifacts"]:
        assert hashlib.sha256(Path(art["path"]).read_bytes()).hexdigest() == art["sha256"]
        assert Path(art["path"]).parent == tmp_path


def test_long_level_curve_goes_to_an_artifact(tmp_path):
    sr = 8000
    a = np.random.default_rng(3).standard_normal((61 * sr, 1)) * 0.1
    r = null_test(a, a * 0.5, sr, artifact_dir=tmp_path)
    assert r["level_curve"] is None
    art = next(x for x in r["artifacts"] if x["name"] == "level_curve")
    assert len(json.loads(Path(art["path"]).read_text())["a_dbfs"]) == 610


# ---- real pairs --------------------------------------------------------------------------------------------------

def test_tools_present():
    assert Path(SOX).exists(), "sox missing at /opt/homebrew/bin/sox: the cross-check gate fails"
    assert shutil.which(FFMPEG) and shutil.which(AFCONVERT), "ffmpeg/afconvert missing: the gate fails"


@pytest.mark.parametrize("cls", CLASSES)
def test_same_file_decoded_by_soundfile_and_afconvert_nulls(cls, tmp_path):
    a, sr = load(cls)
    sf.write(tmp_path / "a.wav", a.astype(np.float32), sr, subtype="FLOAT")
    subprocess.run([AFCONVERT, "-f", "WAVE", "-d", "LEF32", str(tmp_path / "a.wav"), str(tmp_path / "b.wav")],
                   check=True, capture_output=True)
    xa, _ = sf.read(tmp_path / "a.wav", dtype="float64", always_2d=True)
    xb, srb = sf.read(tmp_path / "b.wav", dtype="float64", always_2d=True)
    assert srb == sr
    r = null_test(xa, xb, sr)
    assert r["lag_samples"] == 0 and abs(r["fitted_gain"] - 1) <= 1e-6, (cls, r["lag_samples"], r["fitted_gain"])
    for k in ("fitted", "unfitted"):  # None = digital silence, below any floor
        assert r[k]["dbfs"] is None or r[k]["dbfs"] <= -120, (cls, k, r[k])


# AAC round trip checks gain, alignment, stop-band rejection, agreement with independent band filters, and an
# independent SoX residual. The assertions check the analysis, not overall codec quality.
AAC_STOP_HZ = 22000.0
AAC_GAIN_DB, AAC_BAND_TOL_DB, AAC_STOP_DB, AAC_MAX_LAG, AAC_SOX_TOL_DB = 0.35, 0.5, 1.5, 4096, 0.5
AAC_EDGE = 8192  # the Welch Hann taper under-weights the first/last samples, where codec priming/tail residual sits
AAC_MIN_BINS = 16
AAC_ENC = [AFCONVERT, "-f", "m4af", "-d", "aac", "-b", "256000"]
AAC_DEC = [AFCONVERT, "-f", "WAVE", "-d", "LEF32"]
AAC_RULE = (f"afconvert -f m4af -d aac -b 256000 in.wav out.m4a then afconvert -f WAVE -d LEF32 out.m4a back.wav, "
            f"macOS {platform.mac_ver()[0]}, 48 kHz; stop band >= {AAC_STOP_HZ:.0f} Hz; per-band residual agrees with an "
            f"independent ellip/sosfilt third-octave filter bank (band edges +-2 Welch bins) within {AAC_BAND_TOL_DB} dB")


def _indep_band_residual_db(xa, res, sr, fc, d_lo=0.0, d_hi=0.0):
    """Third-octave band level of res re A with scipy ellip/sosfilt (NOT spectral.py / compare.py); d_lo/d_hi move the
    band edges (Hz). The filter is zero-extended past the end so it rings out: the tool's padded Welch counts every sample."""
    sos = ellip(8, 0.01, 80, [fc * 2 ** (-1 / 6) + d_lo, min(fc * 2 ** (1 / 6) + d_hi, 0.999 * sr / 2)], btype="band", fs=sr, output="sos")
    pa, pr = (np.sum(sosfilt(sos, np.pad(x, ((0, 3 * 8192), (0, 0))), axis=0) ** 2) for x in (xa, res))
    return 10 * np.log10(pr / pa)


def check_bands_against_independent(r, xa, xb, sr, tol=AAC_BAND_TOL_DB):
    """Per band with content (A within 60 dB of its loudest band): the tool's fitted residual re A equals the
    independent one at the tool's reported lag and gain. Returns the independent rows for the observation record."""
    lag, g = r["lag_samples"], r["fitted_gain"]
    ya, yb = (xa[: len(xa) - lag], xb[lag:]) if lag >= 0 else (xa[-lag:], xb[: len(xb) + lag])
    n = min(len(ya), len(yb))
    ya, yb = ya[:n], yb[:n]
    res = yb - g * ya
    top = max(x["a_db"] for x in r["bands"] if x["a_db"] is not None)
    rows = []
    for row in r["bands"]:
        if row["a_db"] is None or row["a_db"] < top - 60 or row["fitted_minus_a_db"] is None:
            continue
        if row["fc_hz"] * (2 ** (1 / 6) - 2 ** (-1 / 6)) < AAC_MIN_BINS * sr / 8192:
            continue  # tool band (Welch nperseg 8192) holds < AAC_MIN_BINS bins: +-0.5 bin edge error exceeds the tolerance
        # A band edge is only defined to the estimator's resolution: a Hann Welch bin leaks +-2 bins (half main lobe). The
        # tool must sit within tol of the range the independent filter reads when each edge moves +-2 bins.
        d = 2 * sr / 8192
        refs = [_indep_band_residual_db(ya, res, sr, row["fc_hz"], dl, dh) for dl in (-d, 0, d) for dh in (-d, 0, d)]
        lo_, hi_ = min(refs), max(refs)
        rows.append((row["fc_hz"], row["fitted_minus_a_db"], round(float(refs[4]), 2), round(float(lo_), 2), round(float(hi_), 2)))
        assert lo_ - tol <= row["fitted_minus_a_db"] <= hi_ + tol, rows[-1]
    assert rows
    return rows


def _aac_pair(cls, tmp_path):
    a, sr = load(cls)
    sf.write(tmp_path / "a.wav", a.astype(np.float32), sr, subtype="FLOAT")
    subprocess.run(AAC_ENC + [str(tmp_path / "a.wav"), str(tmp_path / "a.m4a")], check=True, capture_output=True)
    subprocess.run(AAC_DEC + [str(tmp_path / "a.m4a"), str(tmp_path / "b.wav")], check=True, capture_output=True)
    b, srb = sf.read(tmp_path / "b.wav", dtype="float64", always_2d=True)
    assert srb == sr
    return f32(a), b, sr


@pytest.mark.parametrize("cls", ["drums", "vocal", "dense_mix", "bass", "mastered"])
def test_aac_round_trip_null_is_correct(cls, tmp_path):
    a, b, sr = _aac_pair(cls, tmp_path)
    r = null_test(a, b, sr, artifact_dir=tmp_path)
    rule = f"{AAC_RULE}; class {cls}; codec/priming lag {r['lag_samples']} samples"
    assert r["ok"] and 0 <= r["lag_samples"] <= AAC_MAX_LAG, rule
    assert abs(r["fitted_gain_db"]) <= AAC_GAIN_DB, (rule, r["fitted_gain_db"])
    ta, tb = a[AAC_EDGE:-AAC_EDGE], b[AAC_EDGE:-AAC_EDGE]
    rows = check_bands_against_independent(null_test(ta, tb, sr), ta, tb, sr)
    print(f"{rule}; measured (fc_hz, tool dB re A, independent dB re A at nominal edges, min, max over edges +-2 bins): {rows}")
    psd = json.loads(Path(next(x["path"] for x in r["artifacts"] if x["name"] == "psd")).read_text())
    f = np.array(psd["f_hz"])
    m = (f >= AAC_STOP_HZ) & (f < sr / 2)  # the removed band IS the residual
    assert abs(10 * np.log10(np.sum(np.array(psd["fitted"])[m]) / np.sum(np.array(psd["a"])[m]))) <= AAC_STOP_DB, rule
    # sox cross-check of the broadband residual on the aligned pair (0.4 headroom: sox clips at full scale)
    lag = r["lag_samples"]
    ya, yb = 0.4 * a[: len(a) - lag], 0.4 * b[lag:]
    n = min(len(ya), len(yb))
    ya, yb = ya[:n], yb[:n]
    pa, pb, pr = (str(tmp_path / f"s{k}.wav") for k in "abr")
    sf.write(pa, ya.astype(np.float32), sr, subtype="FLOAT")
    sf.write(pb, yb.astype(np.float32), sr, subtype="FLOAT")
    p = subprocess.run([SOX, "-m", "-v", "1", pa, "-v", "-1", pb, pr], capture_output=True, text=True, check=True)
    assert "clip" not in p.stderr.lower(), p.stderr
    xa, _ = sf.read(pa, dtype="float64", always_2d=True)
    xb, _ = sf.read(pb, dtype="float64", always_2d=True)
    sox_res, _ = sf.read(pr, dtype="float64", always_2d=True)
    tool = null_test(xa, xb, sr)
    assert tool["lag_samples"] == 0, tool["lag_samples"]
    assert abs(tool["unfitted"]["dbfs"] - 10 * np.log10(np.mean(sox_res * sox_res))) <= AAC_SOX_TOL_DB, (rule, tool["unfitted"])


def test_independent_band_check_catches_a_plus_1db_error(tmp_path):
    """Mutation: scale the tool's band residual by +1 dB -> the independent check must fail (and pass unmutated)."""
    a, b, sr = _aac_pair("mastered", tmp_path)
    a, b = a[AAC_EDGE:-AAC_EDGE], b[AAC_EDGE:-AAC_EDGE]
    r = null_test(a, b, sr)
    check_bands_against_independent(r, a, b, sr)
    for row in r["bands"]:
        if row["fitted_minus_a_db"] is not None:
            row["fitted_minus_a_db"] += 1.0
    with pytest.raises(AssertionError):
        check_bands_against_independent(r, a, b, sr)


# ---- second null implementation: sox ------------------------------------------------------------------------------

def _zero_lag(a, b):
    n = 1 << int(np.ceil(np.log2(2 * len(a))))
    r = sum(np.fft.irfft(np.conj(np.fft.rfft(a[:, c], n)) * np.fft.rfft(b[:, c], n), n) for c in range(a.shape[1]))
    return int(np.argmax(np.abs(r))) == 0


VECTORS = {  # 0.37-sample delay excluded: sox does no fractional delay
    "scaled_0.7": lambda a: 0.7 * a,
    "gain_+0.1dB": lambda a: GAIN_01DB * a,
    "inverted_gain": lambda a: -GAIN_01DB * a,
    "noise_-60dB": lambda a: a + np.random.default_rng(5).standard_normal(a.shape) * np.sqrt(np.mean(a * a)) * 1e-3,
}


@pytest.mark.parametrize("vec", VECTORS)
@pytest.mark.parametrize("cls", CLASSES)
def test_sox_null_agrees_with_unfitted_residual(cls, vec, tmp_path):
    assert Path(SOX).exists(), "sox missing: a failed gate, not a skip"
    a, sr = load(cls)
    a = 0.4 * a  # headroom: sox clips at full scale and |a - b| reaches 2.01|a| for the inverted vector
    pa, pb, pr = (str(tmp_path / f"{k}.wav") for k in "abr")
    sf.write(pa, a.astype(np.float32), sr, subtype="FLOAT")
    sf.write(pb, VECTORS[vec](a).astype(np.float32), sr, subtype="FLOAT")
    xa, _ = sf.read(pa, dtype="float64", always_2d=True)
    xb, _ = sf.read(pb, dtype="float64", always_2d=True)
    assert _zero_lag(xa, xb), "pair not written aligned"  # before sox runs, so sox cannot hide a misalignment
    p = subprocess.run([SOX, "-m", "-v", "1", pa, "-v", "-1", pb, pr], capture_output=True, text=True, check=True)
    assert "clip" not in p.stderr.lower(), p.stderr
    res, _ = sf.read(pr, dtype="float64", always_2d=True)
    sox_db = 10 * np.log10(np.mean(res * res))
    r = null_test(xa, xb, sr)
    assert abs(r["unfitted"]["dbfs"] - sox_db) <= 0.5, (cls, vec, r["unfitted"], sox_db)
