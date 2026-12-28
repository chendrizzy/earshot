"""spectral.py (v0.4 phase 1): every number against a closed form, an independent reference, or a bound derived
from theory in the test itself (never from the analyzer's own output).

Independent references: tests/ref/farina_sweep.py (numpy port of tikonen/farina_sweep, MIT; Octave is not
installed, spec section 3.1 R3), scipy freqz / group_delay of the reference filters, and macOS `sips` as the PNG
decoder. The port is itself checked on the unity and 37-sample-delay vectors before it is used.
"""
import os
import struct
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, freqz, group_delay, lfilter

from earshot import spectral as S

sys.path.insert(0, os.path.dirname(__file__))
from ref import farina_sweep as R  # noqa: E402

RATES = (44100, 48000, 96000, 192000)
BAND = np.geomspace(100, 10000, 200)  # phase 1 gate band


# ---- windows -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(S.WINDOWS))
def test_window_table_matches_large_n_periodic(name):
    ref = S.WINDOWS[name]
    for n in (4096, 65536):  # 4 decimals only for N >= 4096, periodic variant (spec section 2)
        p = S.window_props(name, n)
        assert round(p["enbw_bins"], 4) == ref["enbw_bins"] and round(p["cg"], 4) == round(ref["cg"], 4), (n, p)
    p = S.window_props(name, 64)  # small N: 1e-3
    assert abs(p["enbw_bins"] - ref["enbw_bins"]) < 1e-3 and abs(p["cg"] - ref["cg"]) < 1e-3, p


def test_window_table_values_are_the_published_ones():
    """The table itself, against the spec's literature values (Harris 1978 / Heinzel 2002 large-N figures)."""
    want = {"hann": (1.5000, 0.5), "hamming": (1.3628, 0.54), "blackmanharris": (2.0044, 0.3588),
            "flattop": (3.7702, 0.2156)}
    assert {k: (v["enbw_bins"], v["cg"]) for k, v in S.WINDOWS.items()} == want


# ---- Welch ---------------------------------------------------------------------------------------------------

def _freq_corr_factor(name, n):
    """1 + 2*sum_m rho_f(m): correlation of periodogram powers m bins apart, rho_f(m) = |DFT(w^2)[m]|^2/(sum w^2)^2
    (Gaussian white noise). Divides the number of independent bins when averaging across frequency."""
    w2 = S.window(name, n) ** 2
    W = np.abs(np.fft.fft(w2)) ** 2 / np.sum(w2) ** 2
    return 1 + 2 * W[1:n // 2].sum()


@pytest.mark.parametrize("average", ["mean", "median"])
def test_white_noise_psd_within_n_avg_bound(average):
    """One-sided PSD of unit-variance white noise = 2/fs. Bound: 4 sigma of the across-bin mean, sigma from the
    exact Welch averaging variance (welch_rel_var) and the window's bin-to-bin correlation. The median of
    exponential periodograms has std larger by 1/ln2 (asymptotic median variance 1/(4 f(m)^2 K), f(m)=1/2 at
    m=ln2 for Exp(1), relative to m) - stated, not tuned."""
    sr, n = 48000, 4096
    r = S.psd(S.white(sr, 60.0, seed=3), sr, nperseg=n, average=average)
    ratio = r["p"][1:-1] / (2 / sr)
    m_eff = len(ratio) / _freq_corr_factor("hann", n)
    sig_bin = np.sqrt(r["rel_var"]) * (1 / np.log(2) if average == "median" else 1)
    assert r["n_avg"] == (60 * sr - n) // (n // 2) + 1
    assert abs(ratio.mean() - 1) < 4 * sig_bin / np.sqrt(m_eff), (ratio.mean(), sig_bin)
    if average == "mean":  # the variance formula itself: sample std of the ratio vs sqrt(rel_var), 4-sigma band
        tol = 4 / np.sqrt(2 * m_eff)
        assert abs(ratio.std() / sig_bin - 1) < tol, (ratio.std(), sig_bin, tol)


def test_welch_rel_var_closed_forms():
    """No overlap: segments independent, var = 1/K. Hann 50 %: rho(1) = (sum w[n]w[n+N/2])^2/(sum w^2)^2 = 1/36
    for the periodic Hann (Welch 1967 / Harris), so var = (K + 2(K-1)/36)/K^2."""
    assert S.welch_rel_var("hann", 4096, 0, 100) == pytest.approx(1 / 100, rel=1e-12)
    k = 100
    assert S.welch_rel_var("hann", 4096, 2048, k) == pytest.approx((k + 2 * (k - 1) / 36) / k ** 2, rel=1e-9)


def test_cross_h1_and_coherence_of_a_gain():
    sr = 48000
    x = S.white(sr, 4.0, seed=1)
    c = S.cross(x, 0.5 * x, sr, nperseg=4096)
    assert np.allclose(c["h1"][1:-1], 0.5, atol=1e-12) and np.allclose(c["coherence"][1:-1], 1, atol=1e-9)


def test_stft_magnitude_scaling_on_bin():
    sr, n = 48000, 4096
    f0 = 100 * sr / n  # exactly on bin 100
    f, t, Z = S.stft(S.sine(sr, 1.0, f0, amp=0.25), sr, nperseg=n)
    k = int(np.argmin(np.abs(f - f0)))
    steady = np.abs(Z[k, 4:-4])  # frames fully inside the signal
    assert np.allclose(2 * steady, 0.25, rtol=1e-9), steady[:3]


# ---- 1/N-octave smoothing ------------------------------------------------------------------------------------

def test_smooth_octave_power_mean_matches_brute_force_and_flat():
    f = np.arange(0, 24000, 1.5)
    p = np.where(f > 0, 1 / np.maximum(f, 1e-9), 0.0)  # pink PSD
    for n in (1, 3, 6):
        sm = S.smooth_octave(f, p, n)
        k = 2 ** (1 / (2 * n))
        for i in (10, 333, 4000, 15000):
            sel = (f >= f[i] / k) & (f <= f[i] * k)
            assert sm[i] == pytest.approx(p[sel].mean(), rel=1e-12)
        # continuous 1/f mean over [f/k, fk] = ln(k^2)/(f(k-1/k)); grid bound: one bin at each edge
        i = 10000
        cont = np.log(k * k) / (f[i] * (k - 1 / k))
        assert abs(sm[i] / cont - 1) < 2 * 1.5 / (f[i] * (k - 1 / k))
    assert np.allclose(S.smooth_octave(f, np.ones_like(f), 3), 1.0)


# ---- ESS: generator vs the independent port ------------------------------------------------------------------

@pytest.mark.parametrize("sr", RATES + (24000,))
def test_ess_generator_equals_tikonen_sinelog(sr):
    """Same formula written by someone else: catches a flipped sign or a wrong L."""
    T, f1 = 2.0, 20.0
    sw = S.ess(sr, T, f1=f1, fade_s=(0, 0))
    ref = R.sinelog(R.timebase(T, sr), T, f1, sw["f2"])
    assert len(ref) == len(sw["sweep"]) and np.abs(ref - sw["sweep"]).max() < 1e-8


def test_sweep_top_and_valid_band():
    assert S.sweep_top_hz(24000) == pytest.approx(10800)
    assert S.sweep_top_hz(48000) == pytest.approx(21600)
    with pytest.raises(ValueError):
        S.ess(24000, 1.0, f2=11000)
    sw = S.ess(24000, 1.0)
    assert sw["valid_band_hz"][1] == pytest.approx(10800 * 2 ** (-1 / 12)) and sw["valid_band_hz"][1] > 10000


@pytest.mark.parametrize("sr", (48000, 96000))
def test_tikonen_port_self_check(sr):
    """Before the port is a reference: unity peak at N-1, a 37-sample delay at N-1+37, and the delay's magnitude
    over the unity's is flat (pure delay, |H| = 1) to better than the 0.1 dB it is used to judge. Its own floor
    (rectangular main-impulse cut, Farina time-domain inverse) measured 0.012 dB at 48 kHz, 0.016 dB at 96 kHz;
    at T=2 s it is 0.08-0.15 dB, which is why the cross-check runs at the spec's T=10 s."""
    T, f1, f2 = 10.0, 20.0, S.sweep_top_hz(sr)
    x = R.sinelog(R.timebase(T, sr), T, f1, f2)
    N = len(x)
    h0, hf0, _ = R.analyze_ir(x, T, f1, f2, sr)
    h1, hf1, _ = R.analyze_ir(np.concatenate([np.zeros(37), x[:-37]]), T, f1, f2, sr)
    assert np.argmax(np.abs(h0)) == N - 1 and np.argmax(np.abs(h1)) == N - 1 + 37
    m = 20 * np.log10(np.abs(_dtft(hf1, sr, BAND)) / np.abs(_dtft(hf0, sr, BAND)))
    assert np.abs(m).max() < 0.1, np.abs(m).max()


def _dtft(h, sr, freqs):
    return np.exp(-2j * np.pi * np.outer(freqs / sr, np.arange(len(h)))) @ h


def _measure(sr, T, dut, pad_s=1.0):
    sw = S.ess(sr, T)
    x = np.concatenate([sw["sweep"], np.zeros(int(pad_s * sr))])
    dec = S.deconvolve(dut(x), sw)
    return sw, dec, S.linear_ir(dec, sw)


def _delay(d):
    return lambda x: np.concatenate([np.zeros(d), x[:-d]])


# ---- ESS: closed-form vectors at every rate ------------------------------------------------------------------

@pytest.mark.parametrize("sr", RATES)
def test_ess_unity_dut_reads_0db(sr):
    """The classic normalisation bug: a unity-gain DUT must read 0 dB (+-0.01) over 100 Hz-10 kHz."""
    sw, dec, ir = _measure(sr, 5.0, lambda x: x)
    r = S.ir_response(ir, sr, BAND)
    assert np.abs(r["mag_db"]).max() < 0.01, np.abs(r["mag_db"]).max()
    assert np.argmax(np.abs(dec["h"])) == dec["zero"]


@pytest.mark.parametrize("sr", RATES)
def test_ess_37_sample_delay_group_delay(sr):
    sw, dec, ir = _measure(sr, 5.0, _delay(37))
    r = S.ir_response(ir, sr, BAND)
    assert np.abs(r["group_delay_samples"] - 37).max() < 0.01, np.abs(r["group_delay_samples"] - 37).max()
    assert np.abs(r["mag_db"]).max() < 0.01
    assert np.argmax(np.abs(dec["h"])) - dec["zero"] == 37


@pytest.mark.parametrize("sr", RATES)
def test_ess_butterworth_vs_scipy_freqz_and_group_delay(sr):
    """2nd-order Butterworth low-pass at 2 kHz: magnitude vs freqz within the unity bound (the deconvolution is
    linear, so its error on H is the unity error), group delay vs scipy group_delay(b, a) within 0.01 samples."""
    b, a = butter(2, 2000, fs=sr)
    sw, dec, ir = _measure(sr, 5.0, lambda x: lfilter(b, a, x))
    r = S.ir_response(ir, sr, BAND)
    _, H = freqz(b, a, worN=BAND, fs=sr)
    _, gd = group_delay((b, a), w=BAND, fs=sr)
    assert np.abs(r["mag_db"] - 20 * np.log10(np.abs(H))).max() < 0.01
    assert np.abs(r["group_delay_samples"] - gd).max() < 0.01


def _poly(x):
    return x + 0.1 * x ** 2 + 0.05 * x ** 3


@pytest.mark.parametrize("sr", RATES)
def test_ess_nonlinear_dut_linear_and_harmonic_peaks(sr):
    """y = x + 0.1x^2 + 0.05x^3 then a 100-sample delay, T = 10 s: linear peak at lag 100 within 1 sample, order-2
    and order-3 IR peaks within 1 sample of their L*ln(n) advance."""
    sw, dec, _ = _measure(sr, 10.0, lambda x: _delay(100)(_poly(x)))
    h, z = np.abs(dec["h"]), dec["zero"]
    assert abs(int(np.argmax(h)) - z - 100) <= 1
    for order in (2, 3):
        c = z + 100 - int(round(S.harmonic_lag_s(order, sw["L"]) * sr))
        w = int(0.01 * sr)
        assert abs(c - w + int(np.argmax(h[c - w:c + w])) - c) <= 1, order


# ---- ESS: against the tikonen port on the same stimulus ------------------------------------------------------

@pytest.mark.parametrize("sr", (48000, 96000))
@pytest.mark.parametrize("dut", ["butter_delay", "poly_delay"])
def test_ess_matches_tikonen_farina_sweep(sr, dut):
    """Same stimulus (fades off), both deconvolvers: linear-IR peak sample equal within 1, magnitude within
    0.1 dB over 100 Hz-10 kHz, T=10 s. tikonen's IR is unnormalised, so its magnitude is read relative to its own
    unity. Measured: butter 0.013/0.020 dB, poly 0.083/0.040 dB (48/96 kHz; at 48 kHz the polynomial's 3rd
    harmonic aliases above 8 kHz and the two gates admit different amounts of it, ESS_CAVEATS)."""
    T, f1 = 10.0, 20.0
    b, a = butter(2, 2000, fs=sr)
    fn = {"butter_delay": lambda x: _delay(37)(lfilter(b, a, x)), "poly_delay": lambda x: _delay(100)(_poly(x))}[dut]
    sw = S.ess(sr, T, f1=f1, fade_s=(0, 0))
    N = len(sw["sweep"])
    x = np.concatenate([sw["sweep"], np.zeros(sr)])
    dec = S.deconvolve(fn(x), sw)
    ours = S.ir_response(S.linear_ir(dec, sw), sr, BAND)["mag_db"]
    h_t, hf_t, _ = R.analyze_ir(fn(x)[:N], T, f1, sw["f2"], sr)
    _, hf_u, _ = R.analyze_ir(sw["sweep"], T, f1, sw["f2"], sr)
    theirs = 20 * np.log10(np.abs(_dtft(hf_t, sr, BAND)) / np.abs(_dtft(hf_u, sr, BAND)))
    assert abs((int(np.argmax(np.abs(dec["h"]))) - dec["zero"]) - (int(np.argmax(np.abs(h_t))) - (N - 1))) <= 1
    assert np.abs(ours - theirs).max() < 0.1, np.abs(ours - theirs).max()


# ---- tones ---------------------------------------------------------------------------------------------------

def _window_dtft(name, n, offsets_bins):
    """|W(delta)|/W(0) of the length-n window, offsets in bins (analytic DTFT, no FFT grid)."""
    w = S.window(name, n)
    k = np.arange(n)
    return np.array([abs(np.sum(w * np.exp(-2j * np.pi * d * k / n))) for d in offsets_bins]) / w.sum()


def test_harmonic_amplitudes_off_bin():
    """Harmonics at 997 Hz (off-bin, 1 s) with amplitudes 0.5, 0.05, 0.005, 5e-4. Bound per harmonic, from the
    window: energy outside the summed main lobe (worst bin offset) plus the other tones' leakage at that offset."""
    sr, f0, amps = 48000, 997.3, [0.5, 0.05, 0.005, 5e-4]
    n = sr
    x = sum(a * np.sin(2 * np.pi * (k + 1) * f0 * np.arange(n) / sr + k) for k, a in enumerate(amps))
    r = S.harmonic_amplitudes(x, sr, f0, n_harm=4)
    lobe = S.WINDOWS["blackmanharris"]["lobe_bins"]
    w = S.window("blackmanharris", n)
    # captured fraction of a tone's power by the lobe sum: the window's power spectrum summed over +-lobe bins
    grid = np.abs(np.fft.fft(w, 64 * n)) ** 2 / (n * np.sum(w * w))
    cap = min(grid[np.r_[np.arange(o, lobe * 64 + 1, 64), np.arange(64 - o, lobe * 64 + 1, 64)]].sum()
              - (grid[0] if o == 0 else 0) for o in range(64))
    for k, (got, a) in enumerate(zip(r["amplitudes"], amps)):
        leak = sum(b * _window_dtft("blackmanharris", n, [abs(j - k) * f0 - lobe])[0] * np.sqrt(2 * lobe + 1)
                   for j, b in enumerate(amps) if j != k)
        assert abs(got - a) <= a * (1 - np.sqrt(cap)) + leak + 1e-12, (k, got, a)
    assert r["level_convention"] == "peak"


@pytest.mark.parametrize("name", ["flattop", "blackmanharris"])
def test_peak_amplitude_scalloping_bound(name):
    """Off-bin sines (offset 0..0.5 bin). Bound from the window's analytic DTFT: flat-top = its worst scallop;
    BH4 = the residual of the parabolic-on-dB fit to the exact DTFT at that offset. A raw Hann peak bin at 0.5 bin
    reads 1.42 dB low, which is why it is never used."""
    sr, n, amp = 48000, 8192, 0.5
    for d in np.linspace(0, 0.5, 11):
        f = (1000 + d) * sr / n
        r = S.peak_amplitude(S.sine(sr, n / sr, f, amp=amp), sr, name=name)
        err = abs(20 * np.log10(r["amplitude"] / amp))
        W = _window_dtft(name, n, [d - 1, d, d + 1])
        if name == "flattop":
            bound = abs(20 * np.log10(W[1]))
        else:
            a0, a1, a2 = 20 * np.log10(W)
            p = 0.5 * (a0 - a2) / (a0 - 2 * a1 + a2)
            bound = abs(a1 - 0.25 * (a0 - a2) * p)
        assert err <= bound + 1e-3, (d, err, bound)  # 1e-3 dB: the image tone at -f (n=8192, f~6 kHz)
    raw_hann = 20 * np.log10(_window_dtft("hann", n, [0.5])[0])
    assert raw_hann == pytest.approx(-1.42, abs=0.01)


# ---- coverage ------------------------------------------------------------------------------------------------

def test_coverage_shrinks_to_what_the_output_excited():
    sr = 48000
    b, a = butter(8, 1000, fs=sr)
    noise = S.white(sr, 4.0, rms=1e-5, seed=9)
    y = lfilter(b, a, S.pink(sr, 4.0, seed=2)) + noise
    floor = max(S.coverage(noise, sr, -400, 20, 20000)["band_power_db"])
    c = S.coverage(y, sr, floor, 20, 20000)
    assert c["covers_hz"][0] < 25 and 1000 < c["covers_hz"][1] < 8000, c["covers_hz"]
    # Theory, not the tool: pink() puts power 0.1^2 * (1/f_k) / sum(1/f) in rfft bin k; the filter scales it by
    # |H|^2 (scipy freqz); the white noise adds 1e-10 * bins/total per band. A band is covered when that sum
    # clears floor + margin; covers_hz ends at the top edge of the last covered band of the run from 25 Hz.
    # A zero-padded (edge-step) estimator leaks the bass ~63 dB down into every band and fails this (18.1 kHz).
    fb = np.fft.rfftfreq(len(noise), 1 / sr)[1:]
    expect_db = []
    for fc in S.THIRD_OCT_HZ:
        m = (fb >= fc * 2 ** (-1 / 6)) & (fb < fc * 2 ** (1 / 6))
        _, h = freqz(b, a, worN=fb[m], fs=sr)
        expect_db.append(10 * np.log10(0.01 * np.sum(np.abs(h) ** 2 / fb[m]) / np.sum(1 / fb) + 1e-10 * m.sum() / len(fb)))
    gap = np.array(expect_db) - (floor + c["margin_db"])
    last = int(np.argmax(gap < 0)) - 1  # 2540 Hz band (8th order at 2.5 fc: -95 dB); 3200 Hz falls under the floor
    assert gap[last] > 4 and gap[last + 1] < -4, gap  # the two bands that set the edge are not knife-edge
    assert c["covers_hz"][1] == pytest.approx(S.THIRD_OCT_HZ[last] * 2 ** (1 / 6)), (c["covers_hz"], last)
    assert any(lo <= 10000 < hi for lo, hi in c["not_measured_bands_hz"])
    full = S.coverage(S.pink(sr, 4.0, seed=2) + noise, sr, floor, 20, 20000)
    assert full["not_measured_bands_hz"] == []


# ---- stimulus writer and PNG ---------------------------------------------------------------------------------

def test_write_stimulus_is_exact_float_and_padded(tmp_path, monkeypatch):
    from earshot import core
    monkeypatch.setattr(core, "CLIP_DIR", tmp_path)
    sw = S.ess(48000, 1.0)
    r = S.write_stimulus(sw["sweep"], 48000, pad_s=0.5)
    y, sr = sf.read(r["path"], dtype="float64")
    assert sr == 48000 and r["clip_id"].startswith("clp_") and len(y) == len(sw["sweep"]) + 24000
    assert np.array_equal(y[:len(sw["sweep"])], sw["sweep"].astype(np.float32)) and not y[-24000:].any()


def _sips_bmp(png, tmp_path):
    out = tmp_path / "x.bmp"
    subprocess.run(["sips", "-s", "format", "bmp", str(png), "--out", str(out)], check=True, capture_output=True)
    d = out.read_bytes()
    off, w, h, bpp = struct.unpack_from("<I", d, 10)[0], *struct.unpack_from("<iiHH", d, 18)[:2], \
        struct.unpack_from("<H", d, 28)[0]
    assert bpp == 24
    row = (w * 3 + 3) // 4 * 4
    px = np.frombuffer(d[off:off + row * abs(h)], np.uint8).reshape(abs(h), row)[:, :w * 3].reshape(abs(h), w, 3)
    return (px if h < 0 else px[::-1])[..., ::-1]  # BGR -> RGB, top-down


def test_png_decodes_with_sips(tmp_path):
    """macOS sips is the independent decoder: every pixel must round-trip exactly, RGB and grey."""
    rng = np.random.default_rng(4)
    rgb = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
    r = S.write_png(tmp_path / "rgb.png", rgb)
    assert r["media_type"] == "image/png" and len(r["sha256"]) == 64
    assert np.array_equal(_sips_bmp(tmp_path / "rgb.png", tmp_path), rgb)
    grey = rng.integers(0, 256, (11, 29), dtype=np.uint8)
    S.write_png(tmp_path / "g.png", grey)
    assert np.array_equal(_sips_bmp(tmp_path / "g.png", tmp_path), np.repeat(grey[..., None], 3, axis=2))
    with pytest.raises(ValueError):
        S.write_png(tmp_path / "bad.png", rgb.astype(np.float32))


def test_coverage_ignores_the_step_of_a_cut_off_tone():
    # c0 regression (30 Nov): a zero-padded estimator read a 100 Hz tone cut at its peak as covering up to 18 kHz
    sr, m = 48000, 2 * 48000 + 120  # 100 Hz period is 480 samples: the clip ends at the sine's peak
    noise = S.white(sr, (m + 1) / sr, rms=1e-6, seed=9)[:m]
    y = 0.5 * np.sin(2 * np.pi * 100 * np.arange(m) / sr) + noise
    floor = max(S.coverage(noise, sr, -400, 20, 20000)["band_power_db"])
    assert S.coverage(y, sr, floor, 20, 20000)["covers_hz"][1] < 1000
