"""analyze_spectrum tests: synthetic signals are the main fixtures; local corpus checks are optional.

Tolerances use bounds derived from theory or independent estimators. The local audio corpus is not shipped.
"""
import glob
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import find_peaks, resample_poly, spectrogram as sp_spectrogram

from earshot import spectral as S
from earshot import spectrum as M

sys.path.insert(0, os.path.dirname(__file__))
import corpus_faults as F  # noqa: E402

CORPUS = Path(__file__).parent / "corpus" / "own"
R4 = (44100, 48000, 96000, 192000)       # spectrum, peaks, tilt, noise_floor, hum
R_SG = (44100, 48000, 96000)             # spectrogram
R_LOW = (24000, 44100, 48000, 96000)     # pitch, wow_flutter
DB = 10 / np.log(10)                     # dB per unit of relative power error (small errors)


def _corpus(pattern):
    files = sorted(glob.glob(str(CORPUS / pattern)))
    if not files:
        pytest.skip("optional local audio corpus is not available")
    return files


def _librosa():
    try:
        import librosa
    except ImportError:  # the independent reference is part of the gate
        pytest.fail("librosa missing: run with `uv run --extra test-ref pytest` (test-only extra, spec phase 0)")
    return librosa


def _band_var_factor(name, nperseg, m_bins):
    """Variance of the mean of m adjacent PSD bins relative to one bin: (1/m^2) sum_{a,b} rho^2(|a-b|), rho = the
    window's spectral correlation between bins (exact for white noise)."""
    w2 = S.window(name, nperseg) ** 2
    n = np.arange(nperseg)
    rho = [abs(np.sum(w2 * np.exp(-2j * np.pi * n * k / nperseg))) / np.sum(w2) for k in range(min(m_bins, 8))]
    return (m_bins + 2 * sum((m_bins - k) * rho[k] ** 2 for k in range(1, len(rho)))) / m_bins ** 2


def _bands(f, lo, hi):
    out = []
    for fc in M.BANDS_HZ:
        a, b = fc * 2 ** (-1 / 6), fc * 2 ** (1 / 6)
        if a >= lo * (1 - 1e-9) and b <= hi * (1 + 1e-9):
            out.append((fc, (f >= a) & (f < b)))
    return out


# ---- envelope -------------------------------------------------------------------------------------------------

def test_envelope_and_record_id_ignore_paths(tmp_path):
    x = S.white(48000, 3.0, 0.1, seed=4)
    a, b = tmp_path / "a" / "n.wav", tmp_path / "b" / "n.wav"
    for p in (a, b):
        p.parent.mkdir()
        sf.write(p, x.astype(np.float32), 48000, subtype="FLOAT")
    ra = M.analyze_spectrum(str(a), "spectrum", out_dir=str(tmp_path / "oa"))
    rb = M.analyze_spectrum(str(b), "spectrum", out_dir=str(tmp_path / "ob"))
    for k in ("tool", "mode", "version", "inputs", "stimulus", "conditions", "params", "result", "floor",
              "not_measured", "artifacts", "record_id"):
        assert k in ra, k
    assert ra["inputs"]["sha256"] == [hashlib.sha256(a.read_bytes()).hexdigest()] and ra["inputs"]["rate"] == 48000
    assert ra["record_id"] == rb["record_id"]  # same audio, different paths and artifact dirs
    art = ra["artifacts"][0]
    assert hashlib.sha256(Path(art["path"]).read_bytes()).hexdigest() == art["sha256"]
    assert np.load(art["path"]).shape[0] == 2 and "Welch" in ra["floor"]["rule"]
    rc = M.analyze_spectrum(str(a), "spectrum", start_s=1.0, out_dir=str(tmp_path / "oa"))
    assert rc["record_id"] != ra["record_id"]


def test_capture_holes_are_cut_out():
    """A 10 ms zero hole in a steady tone is a phase jump: unmasked it reads as huge flutter, masked it is gone."""
    sr = 48000
    x = S.sine(sr, 6.0, 3150.0, 0.5)
    x[int(3.0 * sr):int(3.01 * sr)] = 0
    holes = [{"at_s": 3.0, "dur_ms": 10.0, "kind": "gap", "scope": "stream"}]
    raw = M.measure(x, sr, "wow_flutter", carrier_hz=3150.0)["result"]
    cut = M.measure(x, sr, "wow_flutter", holes=holes, carrier_hz=3150.0)
    # masked = exactly the measurement of the longest hole-free run (the hole padded by MASK_PAD_S)
    same = M.measure(x[:int((3.0 - M.MASK_PAD_S) * sr)], sr, "wow_flutter", carrier_hz=3150.0)["result"]
    assert cut["result"]["peak_deviation_pct"] == same["peak_deviation_pct"] and cut["params"]["masked_s"] > 0.01
    assert raw["peak_deviation_pct"] > 1000 * same["peak_deviation_pct"], (raw, same)
    # a source-scope hole (the mix stayed continuous) is not cut
    assert "masked_s" not in M.measure(x, sr, "spectrum", holes=[{**holes[0], "scope": "source"}])["params"]


# ---- spectrum -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sr", R4)
def test_spectrum_white_noise_psd_and_parseval(sr):
    var = 0.01
    x = S.white(sr, 8.0, np.sqrt(var), seed=sr)
    m = M.measure(x, sr, "spectrum")
    f, p = m["arrays"]["psd"]
    prm = m["params"]
    sel = (f >= 1000) & (f <= 10000)
    # mean of many bins: relative sd = sqrt(rel_var * band factor), exact for Gaussian white noise
    sd = np.sqrt(prm["rel_var_per_bin"] * _band_var_factor("hann", prm["nperseg"], sel.sum()))
    assert abs(p[sel].mean() / (2 * var / sr) - 1) < 4 * sd, (p[sel].mean() * sr / 2 / var, sd)
    # Parseval: sum PSD*df = mean over segments of the w^2-weighted mean square (exact), whose sd for white noise
    # is computed here from the window overlap: var_rel = 2/K^2 sum_ij c(|i-j|), c(m) = sum w^2 w^2_shift / (sum w^2)^2
    N, hop, K = prm["nperseg"], prm["hop"], prm["n_avg"]
    w2 = S.window("hann", N) ** 2
    c = [np.sum(w2[k * hop:] * w2[:N - k * hop]) / np.sum(w2) ** 2 for k in range(0, -(-N // hop))]
    vr = 2 / K ** 2 * (K * c[0] + 2 * sum((K - k) * c[k] for k in range(1, len(c))))
    tot = 10 ** (m["result"]["total_power_dbfs"] / 10)
    assert abs(tot / np.var(x) - 1) < 4 * np.sqrt(vr), (tot / np.var(x), np.sqrt(vr))


# ---- peaks ----------------------------------------------------------------------------------------------------

TONES = [(440.3, 0.5), (1234.56, 0.1), (5000.7, 0.01), (9876.5, 0.001)]


@pytest.mark.parametrize("sr", R4)
def test_peaks_multitone_amplitude_and_frequency(sr):
    x = sum(S.sine(sr, 4.0, f, a, phase=i) for i, (f, a) in enumerate(TONES)) + S.white(sr, 4.0, 1e-6, seed=1)
    m = M.measure(x, sr, "peaks")
    df = m["params"]["resolution_hz"]
    got = m["result"]["peaks"]
    assert len(got) == len(TONES), got
    for f, a in TONES:
        e = min(got, key=lambda g: abs(g["freq_hz"] - f))
        assert abs(e["freq_hz"] - f) < 0.1 * df, (f, e)  # a fraction of a bin
        assert abs(e["amplitude_dbfs"] - 20 * np.log10(a)) < 0.1, (f, e)  # spec bound (flat-top scalloping)
    assert m["result"]["peaks"][0]["amplitude"] == max(g["amplitude"] for g in got)


@pytest.mark.parametrize("sr", R4)
def test_peaks_cross_check_scipy_find_peaks(sr):
    """Independently generated multitone (other seed, other tones), one long numpy periodogram + scipy find_peaks:
    the same tones, each within one coarse (tool) bin."""
    rng = np.random.default_rng(sr + 7)
    # tones at least 100 Hz apart: closer than the main lobe they merge (a stated limit, not tested here)
    fs = np.sort(rng.uniform(200, 0.4 * sr / 2, 6))
    while np.diff(fs).min() < 100:
        fs = np.sort(rng.uniform(200, 0.4 * sr / 2, 6))
    amps = 10 ** rng.uniform(-2.5, -0.5, 6)
    n = 6 * sr
    t = np.arange(n) / sr
    x = (amps[:, None] * np.sin(2 * np.pi * fs[:, None] * t + rng.uniform(0, 6, 6)[:, None])).sum(0)
    x += 1e-6 * rng.standard_normal(n)
    X = 20 * np.log10(np.abs(np.fft.rfft(x * np.blackman(n))) + 1e-30)
    k, _ = find_peaks(X, prominence=20, height=X.max() - 50)  # np.blackman sidelobes are -58 dB
    ref = k * sr / n
    got = sorted(g["freq_hz"] for g in M.measure(x, sr, "peaks")["result"]["peaks"])
    df = sr / M.nperseg_for(sr)
    assert len(got) == len(ref) == 6, (got, ref)
    assert np.all(np.abs(np.array(got) - ref) < df), (got, ref)


# ---- tilt -----------------------------------------------------------------------------------------------------

def _shaped(sr, sec, exponent, seed):
    """Noise with power ~ f^-exponent (FFT shaping from white; 0 white, 1 pink, 2 brown)."""
    n = int(sec * sr)
    X = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / sr)
    X[0] = 0
    X[1:] /= f[1:] ** (exponent / 2)
    y = np.fft.irfft(X, n)
    return 0.1 * y / y.std()


def _slope_sd(m, band):
    """sd of the LS slope from the per-band sd of the band means (theory: rel_var and the window's bin
    correlation), propagated through the LS weights."""
    f, _p = m["arrays"]["psd"]
    prm = m["params"]
    bs = [(fc, msk) for fc, msk in _bands(f, *band) if msk.any()]
    x = np.log2([fc for fc, _ in bs])
    sd_db = np.array([DB * np.sqrt(prm["rel_var_per_bin"] * _band_var_factor("hann", prm["nperseg"], msk.sum()))
                      for _, msk in bs])
    wls = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
    return float(np.sqrt(np.sum((wls * sd_db) ** 2)))


@pytest.mark.parametrize("sr", R4)
@pytest.mark.parametrize("exponent,truth", [(0, 0.0), (1, -10 * np.log10(2)), (2, -20 * np.log10(2))])
def test_tilt_white_pink_brown(sr, exponent, truth):
    x = _shaped(sr, 40.0, exponent, seed=sr + exponent)
    m = M.measure(x, sr, "tilt")
    s = m["result"]["slope_db_per_oct"]
    sd = _slope_sd(m, (100.0, 10000.0))
    assert 4 * sd < 0.05, sd  # the clip is long enough for the gate to be meaningful
    assert abs(s - truth) < 0.05 and abs(s - truth) < 4 * sd + 1e-3, (s, truth, sd)


def _hand_tilt(x, sr, lo=100.0, hi=10000.0, n=8192):
    """Segment-averaged periodogram (numpy only, symmetric Hann, 50 % overlap) + LS line on log2 f per third
    octave: written here, not via spectral.py / scipy.welch. Channels averaged in power (the tool's stated
    convention; a mono sum would drop the side signal and read a stereo master steeper)."""
    w = np.hanning(n)
    segs = [x[i:i + n] for i in range(0, len(x) - n + 1, n // 2)]
    P = np.mean([(np.abs(np.fft.rfft((s - s.mean(0)) * w[:, None], axis=0)) ** 2).mean(1) for s in segs], axis=0)
    f = np.fft.rfftfreq(n, 1 / sr)
    pts = [(np.log2(fc), 10 * np.log10(P[msk].mean())) for fc, msk in _bands(f, lo, hi) if msk.any() and P[msk].mean() > 0]
    a = np.array(pts)
    return np.polyfit(a[:, 0], a[:, 1], 1)[0]


@pytest.mark.parametrize("cls", ["bass", "dense_mix", "mastered"])
def test_tilt_corpus_vs_hand_rolled_periodogram(cls):
    for path in _corpus(f"own_{cls}_*.wav"):
        x, sr = sf.read(path, always_2d=True)
        s = M.measure(x, sr, "tilt")["result"]["slope_db_per_oct"]
        ref = _hand_tilt(x, sr, n=M.nperseg_for(sr))
        assert abs(s - ref) < 0.3, (Path(path).name, s, ref)


# ---- hum ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sr", R4)
@pytest.mark.parametrize("mains", [60.0, 50.0])
def test_hum_closed_form(sr, mains):
    t = np.arange(int(5 * sr)) / sr
    x = 0.3 * np.sin(2 * np.pi * mains * t) + 0.001 * np.sin(2 * np.pi * 3 * mains * t)
    r = M.measure(x, sr, "hum")["result"]
    df = 1 / 4.0  # 4 s segments; the tone sits on a bin, so the parabola's offset is 0 up to rounding
    assert r["mains_hz"] == int(mains) and abs(r["f0_hz"] - mains) < 1e-6 * df, r["f0_hz"]
    h = {e["k"]: e for e in r["harmonics"]}
    assert abs(h[1]["amplitude_dbfs"] - 20 * np.log10(0.3)) < 0.1  # -10.46 dBFS, peak-sine convention
    assert abs(h[3]["amplitude_dbfs"] - (-60.0)) < 0.1
    assert M.measure(x, sr, "hum")["params"]["level_convention"] == "peak"


def test_hum_short_clip_not_measured():
    m = M.measure(S.sine(48000, 1.5, 60.0, 0.3), 48000, "hum")
    assert m["result"]["f0_hz"] is None and any("2 s" in s for s in m["not_measured"])


@pytest.mark.parametrize("cls", ["vocal", "piano_keys", "mono_instrument"])
def test_hum_planted_on_programme_material(cls):
    """Truth = the planted amplitude (corpus_faults.hum, builder's generator, not independent). Bound = worst-case
    coherent addition of the clean clip's own power inside the fundamental's lobe (measured here by numpy on the
    clean clip, not by the tool): 20*log10(1 + sqrt(bg / (A^2/2)))."""
    amp = 0.01  # -40 dBFS fundamental
    for path in _corpus(f"own_{cls}_*.wav"):
        x, sr = sf.read(path, always_2d=True)
        y, ev = F.hum(x, sr, 60.0, (amp, 0.003))
        r = M.measure(y, sr, "hum", mains_hz=60.0)["result"]
        assert r["mains_hz"] == 60 and abs(r["f0_hz"] - 60.0) < 0.05, (Path(path).name, r["f0_hz"])
        n = 4 * sr
        w = np.hanning(n)
        mono = x.mean(axis=1)
        P = np.mean([np.abs(np.fft.rfft(mono[i:i + n] * w)) ** 2 for i in range(0, len(mono) - n + 1, n // 2)], 0)
        P *= 2 / (np.sum(w * w) * sr)
        f = np.fft.rfftfreq(n, 1 / sr)
        bg = P[(f >= 59.0) & (f <= 61.0)].sum() * (f[1] - f[0])
        bound = 20 * np.log10(1 + np.sqrt(bg / (amp ** 2 / 2)))
        h1 = next(e for e in r["harmonics"] if e["k"] == 1)
        assert bound < 1.0, (Path(path).name, bound)  # the check means something on this clip
        assert abs(h1["amplitude_dbfs"] - ev[0]["amps_dbfs"][0]) <= bound + 0.01, (Path(path).name, h1, bound)


# ---- noise floor ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sr", R4)
def test_noise_floor_white_noise_median(sr):
    var = 1e-6
    x = S.white(sr, 10.0, np.sqrt(var), seed=sr + 3)
    m = M.measure(x, sr, "noise_floor")
    prm = m["params"]
    f, p = m["arrays"]["psd_median"]
    # sample median of K exponential periodogram bins: sd/mean = 1/(ln2 * sqrt(K)) (asymptotic), inflated by the
    # 50 % overlap correlation exactly as the mean is (rel_var * K), then averaged over the band's bins
    K = prm["n_avg"]
    for fc, msk in _bands(f, 1000.0, 10000.0):
        sd = np.sqrt(prm["rel_var_per_bin"] * K) / (np.log(2) * np.sqrt(K)) * np.sqrt(
            _band_var_factor("hann", prm["nperseg"], msk.sum()))
        assert abs(p[msk].mean() / (2 * var / sr) - 1) < 4 * sd, (fc, p[msk].mean() * sr / 2 / var, sd)
    assert m["result"]["gaps_digital_silence"] is False and "unweighted" in M.RULES["noise_floor"]


def test_noise_floor_corpus_sparse_quiet_gaps():
    """Gap frames picked independently: 100 ms RMS gate, the quietest 10 % of frames, mean periodogram (numpy,
    symmetric Hann) per third octave, 100 Hz - 10 kHz. floor_in_gaps within 1.5 dB, or both digital silence."""
    for path in _corpus("own_sparse_quiet_*.wav"):
        x, sr = sf.read(path, always_2d=True)
        r = M.measure(x, sr, "noise_floor")["result"]
        fr = int(0.1 * sr)
        n = len(x) // fr
        rms = np.sqrt((x[:n * fr].reshape(n, fr, -1) ** 2).mean(axis=(1, 2)))
        q = np.argsort(rms, kind="stable")[:max(1, n // 10)]
        w = np.hanning(fr)
        P = np.mean([(np.abs(np.fft.rfft((x[i * fr:(i + 1) * fr] - x[i * fr:(i + 1) * fr].mean(0)) * w[:, None],
                                         axis=0)) ** 2).mean(1) for i in q], axis=0) * 2 / (sr * np.sum(w * w))
        f = np.fft.rfftfreq(fr, 1 / sr)
        tool = {round(b["fc_hz"], 2): b["psd_db_per_hz"] for b in r["floor_in_gaps"]}
        for fc, msk in _bands(f, 100.0, 10000.0):
            ref = P[msk].mean()
            got = tool[round(fc, 2)]
            if ref == 0:
                assert got is None and r["gaps_digital_silence"], (Path(path).name, fc, got)
            else:
                assert got is not None and abs(got - 10 * np.log10(ref)) < 1.5, (Path(path).name, fc, got,
                                                                                  10 * np.log10(ref))


# ---- spectrogram ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sr", R_SG)
def test_spectrogram_log_sweep_is_a_straight_line(sr, tmp_path):
    sw = S.ess(sr, 4.0, 20.0)
    m = M.measure(sw["sweep"], sr, "spectrogram")
    prm = m["params"]
    L_db, ax = m["arrays"]["stft_db"], m["arrays"]["axes"]
    nf = int(ax[0])
    f, t = ax[1:1 + nf], ax[1 + nf:]
    df, half = prm["resolution_hz"], prm["nperseg"] / 2 / sr
    ridge = f[np.argmax(L_db[1:], axis=0) + 1]
    ok = (t - half > 0) & (t + half < sw["seconds"])
    fe = sw["f1"] * np.exp(t / sw["L"])
    ok &= (fe > 200) & (fe < 0.9 * sw["f2"])
    # bound: half a bin of quantisation + the chirp's frequency spread over half a frame (f'/f = 1/L)
    tol = df / 2 + fe * (np.exp(half / sw["L"]) - 1)
    assert ok.sum() > 20 and np.all(np.abs(ridge[ok] - fe[ok]) <= tol[ok]), np.max(np.abs(ridge[ok] - fe[ok]) - tol[ok])
    # straight line on the log axis: slope = 1/(L ln 2) octaves per second
    slope = np.polyfit(t[ok], np.log2(ridge[ok]), 1)[0]
    assert abs(slope * sw["L"] * np.log(2) - 1) < 0.01, slope
    # independent ridge: scipy.signal.spectrogram, same N/hop, its own frame times
    fs_, ts_, Sx = sp_spectrogram(sw["sweep"], sr, window="hann", nperseg=prm["nperseg"],
                                  noverlap=prm["nperseg"] - prm["hop"], mode="magnitude")
    r2 = fs_[np.argmax(Sx[1:], axis=0) + 1]
    sel = (ts_ > t[ok][0]) & (ts_ < t[ok][-1])
    mine = np.interp(ts_[sel], t, ridge)
    slope_t = fe[ok].max() / sw["L"] * prm["hop"] / sr  # Hz the sweep moves in one hop (time-grid offset)
    assert np.all(np.abs(mine - r2[sel]) <= df + slope_t), np.max(np.abs(mine - r2[sel]))
    # the PNG is written and has the stated size
    arts = M._write_artifacts({"png": m["arrays"]["png"]}, tmp_path, "sg")
    png = Path(arts[0]["path"]).read_bytes()
    w, h = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and (h, w) == (256, m["result"]["png"]["width"])


def test_spectrogram_smoke_on_real_clips(tmp_path):
    """Smoke only (spec R4): runs, PNG written, shape and time axis right. No numeric claim on real material."""
    for path in _corpus("own_dense_mix_*.wav")[:2] + _corpus("own_vocal_*.wav")[:1]:
        r = M.analyze_spectrum(path, "spectrogram", out_dir=str(tmp_path))
        info = sf.info(path)
        assert abs(r["result"]["t_s"][1] - info.duration) < 2 * r["params"]["hop_s"] + 1e-9
        assert any(a["media_type"] == "image/png" and Path(a["path"]).exists() for a in r["artifacts"])
        assert "smoke" in r["floor"]["rule"]


# ---- pitch ----------------------------------------------------------------------------------------------------

def _parabolic_bound_samples(T, h):
    """Worst-case vertex error (samples) of a 3-point parabola on the ideal YIN difference function of a sine,
    d(tau) ~ 1 - cos(2 pi (tau - T)/T), sampled on an h-sample grid (closed form, swept over the grid offset)."""
    w = 2 * np.pi / T
    worst = 0.0
    for off in np.linspace(-0.5, 0.5, 201) * h:
        g = 1 - np.cos(w * (np.array([-h, 0, h]) + off))
        worst = max(worst, abs(0.5 * h * (g[0] - g[2]) / (g[0] - 2 * g[1] + g[2]) - off))
    return worst


def _resampler_eps(sr, f):
    """Measured floor of the band-limited upsampler (not the analyzer): max |error| / A of the 8x polyphase output
    against the exact sine at the fractional positions, interior samples."""
    x = S.sine(sr, 0.2, f, 1.0, 0.3)
    xu = resample_poly(x, M.UPSAMPLE, 1, window=M.RESAMPLE_WINDOW)
    n = np.arange(len(xu)) / M.UPSAMPLE
    ex = np.sin(2 * np.pi * f * n / sr + 0.3)
    k = slice(4000, len(xu) - 4000)
    return float(np.max(np.abs(xu[k] - ex[k])))


@pytest.mark.parametrize("sr", R_LOW)
@pytest.mark.parametrize("f", [440 * 2 ** (c / 1200) for c in (0, 10, -33.3, 50)] + [1760.0])
def test_pitch_closed_form(sr, f):
    r = M.measure(S.sine(sr, 1.0, f, 0.5, 0.3), sr, "pitch")["result"]
    T = sr / f
    # bound: the parabolic vertex error on the 1/8-sample grid plus a lag shift of eps*T/(2 pi) from a relative
    # interpolation error eps (a phase error of eps rad); cents = 1200*log2(1 + dT/T)
    dT = _parabolic_bound_samples(T, 1 / M.UPSAMPLE) + _resampler_eps(sr, f) * T / (2 * np.pi)
    bound = 1200 * np.log2(1 + dT / T)
    err = 1200 * np.log2(r["f0_median_hz"] / f)
    assert abs(err) <= bound, (err, bound)
    assert r["voiced_fraction"] == 1.0


def test_pitch_noise_is_not_measured():
    m = M.measure(S.white(48000, 1.0, 0.1, seed=9), 48000, "pitch")
    assert m["result"]["f0_median_hz"] is None and any("YIN threshold" in s for s in m["not_measured"])
    assert any("polyphonic" in s for s in m["not_measured"])


def _pitch_vs_pyin(cls):
    """Every frame both call voiced (no steadiness filter): tool f0 minus librosa.pyin (different library,
    HMM-smoothed probabilistic YIN) in cents. pyin is set to see what the tool sees: frame = 2*ceil(sr/fmin), the
    tool's span; 5-cent bins (resolution 0.05: +-2.5 cents quantisation; 0.02 breaks its voicing into octave jumps on
    these clips); a tool estimate is compared at the centre of the samples it used, frame time + T/2 (yin docstring).
    Returns (diffs, per-file (n, median |d|, median signed d))."""
    librosa = _librosa()
    diffs, per = [], {}
    for path in _corpus(f"own_{cls}_*.wav"):
        x, sr = sf.read(path, always_2d=True)
        mono = x.mean(axis=1)
        t, f0, _ = M.yin(mono, sr, 50.0, 2000.0, 0.01)
        hop = int(0.01 * sr)
        p, v, _ = librosa.pyin(mono, fmin=50, fmax=2000, sr=sr, frame_length=2 * int(np.ceil(sr / 50)),
                               hop_length=hop, center=True, resolution=0.05)
        tp = np.arange(len(p)) * hop / sr
        ok = np.isfinite(f0)
        ref = np.interp(t[ok] + 0.5 / f0[ok], tp, np.where(v, p, np.nan))
        d = 1200 * np.log2(f0[ok][np.isfinite(ref)] / ref[np.isfinite(ref)])
        per[Path(path).name] = (len(d), float(np.median(np.abs(d))), float(np.median(d)))
        diffs.append(d)
    return np.concatenate(diffs), per


@pytest.mark.parametrize("cls", ["vocal", "piano_keys"])
def test_pitch_corpus_vs_pyin(cls):
    """Spec section 8 gate: median |tool - pyin| <= 5 cents over all jointly voiced frames on vocal and piano_keys
    (measured 29 Nov: vocal 3.7, piano_keys 1.7)."""
    d, per = _pitch_vs_pyin(cls)
    assert len(d) >= 20, per
    assert np.median(np.abs(d)) <= 5.0, per


def test_pitch_mono_instrument_vs_pyin_is_reported_not_gated():
    """mono_instrument is outside the section 8 5-cent claim. Measured 29 Nov: median 5.05 cents, the tool 2.6-4.8
    cents flat of pyin (and of librosa.yin, which agrees with pyin to 0.1 cent) per clip. RULES['pitch'] states it;
    this asserts only that the comparison runs on enough frames, not a bound (none is derived)."""
    d, per = _pitch_vs_pyin("mono_instrument")
    assert len(d) >= 20, per


# ---- wow & flutter --------------------------------------------------------------------------------------------

FC = 3150.0


def _fm(sr, sec, fm, dev, drift=0.0, fc=FC):
    """Carrier fc with instantaneous frequency fc + drift*t + dev*fc*cos(2 pi fm t)."""
    t = np.arange(int(sec * sr)) / sr
    return np.sin(2 * np.pi * (fc * t + drift * t * t / 2) + dev * fc / fm * np.sin(2 * np.pi * fm * t))


def _zero_crossing_dev(x, sr, fm, trim_s=0.2):
    """Second estimator, different algorithm and code path: positive zero crossings by linear interpolation ->
    periods -> frequency at each period's midpoint -> least-squares sinusoid at fm. Returns the peak deviation in Hz."""
    i = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    tz = (i + x[i] / (x[i] - x[i + 1])) / sr
    fz, tm = 1 / np.diff(tz), (tz[1:] + tz[:-1]) / 2
    k = (tm > trim_s) & (tm < tm[-1] - trim_s)
    A = np.c_[np.cos(2 * np.pi * fm * tm[k]), np.sin(2 * np.pi * fm * tm[k]), np.ones(k.sum()), tm[k]]
    c = np.linalg.lstsq(A, fz[k], rcond=None)[0]
    return float(np.hypot(c[0], c[1]))


CASES = [(0.5, 1e-4), (4.0, 1e-4), (50.0, 1e-4), (200.0, 1e-4), (0.5, 0.01), (4.0, 0.01), (50.0, 0.01)]


@pytest.mark.parametrize("sr", R_LOW)
@pytest.mark.parametrize("fm,dev", CASES)
def test_wow_flutter_planted_fm(sr, fm, dev):
    sec = 20.0 if fm < 1 else 5.0
    m = M.measure(_fm(sr, sec, fm, dev), sr, "wow_flutter", carrier_hz=FC)
    r = m["result"]
    assert r["weighting"] == "unweighted" and m["params"]["weighting"] == "unweighted"
    assert abs(r["lfo"]["deviation_pct"] / (100 * dev) - 1) < 0.01, r["lfo"]
    assert abs(r["lfo"]["rate_hz"] / fm - 1) < 0.01, r["lfo"]
    assert abs(r["total_rms_pct"] / (100 * dev / np.sqrt(2)) - 1) < 0.01, r
    band = "wow_rms_pct" if fm < M.WOW_FLUTTER_EDGE_HZ else "flutter_rms_pct"
    if fm != M.WOW_FLUTTER_EDGE_HZ:  # a component on the 4 Hz edge is split between the bands (stated in the rule)
        assert abs(r[band] / (100 * dev / np.sqrt(2)) - 1) < 0.01, r
    # mean speed over the trimmed window is the phase change over it (telescoping), closed form here
    t1, t2 = m["params"]["trim_s"], sec - m["params"]["trim_s"]
    mean_dev = dev * FC * (np.sin(2 * np.pi * fm * t2) - np.sin(2 * np.pi * fm * t1)) / (2 * np.pi * fm * (t2 - t1))
    assert abs(r["speed_error_pct"] - mean_dev / FC * 100) < 0.01 * dev * 100 + 1e-7, (r["speed_error_pct"], mean_dev)
    # the second estimator agrees within 5 % of the planted deviation (spec R3)
    if dev >= 0.003 and fm <= 50:
        assert abs(_zero_crossing_dev(_fm(sr, sec, fm, dev), sr, fm) / (dev * FC) - 1) < 0.05


@pytest.mark.parametrize("sr", R_LOW)
def test_wow_flutter_slow_drift(sr):
    """A 2 Hz/s speed ramp plus 0.1 % flutter at 50 Hz: drift reported, the flutter LFO unaffected."""
    r = M.measure(_fm(sr, 5.0, 50.0, 1e-3, drift=2.0), sr, "wow_flutter", carrier_hz=FC)["result"]
    assert abs(r["drift_hz_per_s"] / 2.0 - 1) < 0.01, r["drift_hz_per_s"]
    assert abs(r["lfo"]["deviation_pct"] / 0.1 - 1) < 0.01 and abs(r["lfo"]["rate_hz"] / 50 - 1) < 0.01, r["lfo"]


def _pyin_rel_dev(x, sr, fm, fmin, fmax, frame, hop, drift=False):
    """librosa.pyin f0 track (1-cent bins) -> least-squares sinusoid at fm -> peak deviation relative to the mean f0.
    max_transition_rate = one semitone per hop: librosa rounds its default (35.92 oct/s) to 0 semitones per frame at
    short hops, which freezes the track. Frame time = frame centre (center=False, start + frame/2)."""
    librosa = _librosa()
    p, _v, _ = librosa.pyin(x, fmin=fmin, fmax=fmax, sr=sr, frame_length=frame, hop_length=hop, resolution=0.01,
                            center=False, max_transition_rate=sr / (12 * hop))
    tp = (np.arange(len(p)) * hop + frame / 2) / sr
    ok = np.isfinite(p)
    A = np.c_[np.cos(2 * np.pi * fm * tp[ok]), np.sin(2 * np.pi * fm * tp[ok]), np.ones(ok.sum())]
    if drift:
        A = np.c_[A, tp[ok]]
    c = np.linalg.lstsq(A, p[ok], rcond=None)[0]
    assert ok.mean() > 0.95, ok.mean()
    return float(np.hypot(c[0], c[1]) / c[2])


@pytest.mark.parametrize("fm", [0.5, 4.0, 50.0])
def test_wow_flutter_vs_pyin(fm):
    """Spec R3: pyin at 1 % deviation within 5 % of the planted deviation, and the tool within 5 % of pyin, at
    fm = 0.5, 4, 50 Hz. A 64-sample frame (1.33 ms, 4.2 carrier periods) averages FM by at most
    1 - sinc(fm*64/sr) = 0.73 % at 50 Hz; pyin's default 2048-sample frame reads 50 Hz FM at 0.06-0.64x."""
    sr, dev = 48000, 0.01
    x = _fm(sr, 20.0 if fm < 1 else 4.0, fm, dev)
    pyin_dev = _pyin_rel_dev(x, sr, fm, 2000.0, 5000.0, 64, 64)
    tool = M.measure(x, sr, "wow_flutter", carrier_hz=FC)["result"]["lfo"]["deviation_pct"] / 100
    assert abs(pyin_dev / dev - 1) < 0.05 and abs(tool / pyin_dev - 1) < 0.05, (pyin_dev, tool)


def test_wow_flutter_planted_on_synthetic_held_note():
    """Compare the tool and independent estimators on a generated held tone with known FM."""
    from scipy.signal import butter, sosfiltfilt
    sr = 48000
    x = S.sine(sr, 10.0, 440.0, 0.5)
    y, _ = F.vibrato(x, sr, 4.0, 0.5)
    r = M.measure(y, sr, "wow_flutter")["result"]
    clean = M.measure(x, sr, "wow_flutter")["result"]
    mono = y.mean(axis=1)
    _t, f0s, _a = M.yin(mono, sr, 30.0, 2000.0, 0.01)
    note = float(np.nanmedian(f0s))
    fmin = note * 2 ** (-1 / 12)
    truth = 100 * _pyin_rel_dev(mono, sr, 4.0, fmin, note * 2 ** (1 / 12), 2 * int(np.ceil(sr / fmin)), 256,
                                drift=True)
    fc = r["carrier_hz"]
    part = sosfiltfilt(butter(4, [fc - 0.4 * note, fc + 0.4 * note], btype="band", fs=sr, output="sos"), mono)
    zc = 100 * _zero_crossing_dev(part, sr, 4.0, trim_s=0.5) / fc
    assert abs(r["lfo"]["rate_hz"] / 4.0 - 1) < 0.02, r["lfo"]
    assert abs(r["lfo"]["deviation_pct"] / truth - 1) < 0.05, (r["lfo"], truth)
    assert abs(zc / truth - 1) < 0.05, (zc, truth)
    assert clean["lfo"]["deviation_pct"] < 0.05, clean["lfo"]


def test_vibrato_generator_ground_truth():
    """corpus_faults.vibrato on a pure tone gives exactly the stated FM (checked by the zero-crossing estimator)."""
    sr = 48000
    x = S.sine(sr, 4.0, 1000.0, 0.5)
    y, _ = F.vibrato(x, sr, 4.0, 0.5)
    assert abs(_zero_crossing_dev(y[:, 0], sr, 4.0) / 5.0 - 1) < 0.01


# ---- surfaces: MCP and CLI ------------------------------------------------------------------------------------

def test_analyze_spectrum_over_mcp_and_cli(tmp_path):
    import asyncio
    import json
    import subprocess

    from mcp import ClientSession, StdioServerParameters, stdio_client
    sr = 48000
    t = np.arange(5 * sr) / sr
    f = tmp_path / "hum.wav"
    sf.write(f, (0.3 * np.sin(2 * np.pi * 60 * t)).astype(np.float32), sr, subtype="FLOAT")
    env = {**os.environ, "EARSHOT_CLIPS": str(tmp_path / "clips")}

    async def run():
        async with stdio_client(StdioServerParameters(command=sys.executable, args=["-m", "earshot.server"],
                                                      env=env)) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                tools = {t.name: t for t in (await s.list_tools()).tools}
                assert "analyze_spectrum" in tools and "wow_flutter" in tools["analyze_spectrum"].description
                res = await s.call_tool("analyze_spectrum", {"clip": str(f), "mode": "hum"})
                bad = await s.call_tool("analyze_spectrum", {"clip": str(f), "mode": "chroma"})
                return json.loads(res.content[0].text), json.loads(bad.content[0].text)

    r, bad = asyncio.run(run())
    assert r["ok"] and r["tool"] == "analyze_spectrum" and r["result"]["mains_hz"] == 60
    assert abs(r["result"]["harmonics"][0]["amplitude_dbfs"] - 20 * np.log10(0.3)) < 0.1
    assert not bad["ok"] and "mode must be one of" in bad["error"]
    out = subprocess.run([sys.executable, "-m", "earshot.cli", "spectrum", str(f), "--mode", "hum", "--mains-hz", "60"],
                         capture_output=True, text=True, env=env, timeout=120)
    c = json.loads(out.stdout)
    assert out.returncode == 0 and c["ok"] and c["result"]["mains_given"] and not r["result"]["mains_given"]
    assert c["result"]["f0_hz"] == r["result"]["f0_hz"] and c["inputs"]["sha256"] == r["inputs"]["sha256"]
