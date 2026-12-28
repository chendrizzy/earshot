"""Shared Fourier-family core for the v0.4 measurement tools (pure numpy/scipy).

Windows with ENBW / coherent gain, Welch PSD / cross spectra with their exact averaging variance, STFT, 1/N-octave
power smoothing, exponential sine sweep (Farina) generator and deconvolver, stimulus generators, main-lobe
harmonic power, interpolated peak amplitude, stimulus coverage, and a hand-rolled PNG writer.
Every number here is checked in tests/test_spectral.py against closed forms, the tikonen/farina_sweep port
(tests/ref/farina_sweep.py) and scipy freqz / group_delay.
"""
from __future__ import annotations

import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import ShortTimeFFT, csd, get_window, group_delay, welch

from .compare import THIRD_OCT_HZ, _sum_bands

# Large-N reference values, PERIODIC (DFT-even) windows as scipy get_window(fftbins=True) builds them.
# enbw in bins = N*sum(w^2)/sum(w)^2; cg = mean(w). Main-lobe half width in bins (first null) for the harmonic summer.
WINDOWS = {
    "hann": {"enbw_bins": 1.5000, "cg": 0.5, "lobe_bins": 2},
    "hamming": {"enbw_bins": 1.3628, "cg": 0.54, "lobe_bins": 2},
    "blackmanharris": {"enbw_bins": 2.0044, "cg": 0.3588, "lobe_bins": 4},  # 4-term BH (BH4)
    "flattop": {"enbw_bins": 3.7702, "cg": 0.2156, "lobe_bins": 5},
}

ESS_CAVEATS = [
    "linear-IR gate spans lags +-L*ln2/2 (halfway to the order-2 IR), tapered over its outer quarters: DUT latency"
    " plus tail beyond L*ln2/4 is attenuated and beyond L*ln2/2 truncated; use a longer sweep for long tails",
    "harmonics above Nyquist alias into the IR, so sweep_harmonics and alias can disagree; both say so",
    "magnitude is valid only inside valid_band_hz (the deconvolution band taper); outside it reads the taper",
]


def window(name: str, n: int) -> np.ndarray:
    """Periodic window (the variant the WINDOWS table describes)."""
    if name not in WINDOWS:
        raise ValueError(f"window must be one of {sorted(WINDOWS)}")
    return get_window(name, n, fftbins=True)


def window_props(name: str, n: int) -> dict:
    """ENBW (bins) and coherent gain of the actual length-n window, not the table."""
    w = window(name, n)
    return {"enbw_bins": float(n * np.sum(w * w) / np.sum(w) ** 2), "cg": float(w.mean())}


def welch_rel_var(name: str, nperseg: int, noverlap: int, n_avg: int) -> float:
    """Exact relative variance of a Welch PSD bin (not DC/Nyquist) for Gaussian white noise, mean averaging.
    Segments m hops apart correlate by rho(m) = |sum w[n] w[n+m*hop]|^2 / (sum w^2)^2 (Isserlis), so
    var/mean^2 = (1/K^2) * sum_{i,j} rho(|i-j|)."""
    w, hop = window(name, nperseg), nperseg - noverlap
    s = np.sum(w * w)
    rho = [np.sum(w[m * hop:] * w[:nperseg - m * hop]) ** 2 / s ** 2 for m in range(1, min(n_avg, -(-nperseg // hop)))]
    return float((n_avg + 2 * sum((n_avg - m) * r for m, r in enumerate(rho, 1))) / n_avg ** 2)


def psd(x, sr: int, nperseg: int = 8192, name: str = "hann", average: str = "mean") -> dict:
    """One-sided Welch PSD (units^2/Hz), 50 % overlap. average='median' for a noise floor (scipy bias-corrects it);
    on program material the median reads quiet gaps, so callers name it floor_in_gaps."""
    x = np.asarray(x, dtype=np.float64)
    nperseg = min(nperseg, x.shape[0])
    f, p = welch(x, fs=sr, window=name, nperseg=nperseg, noverlap=nperseg // 2, average=average, axis=0)
    n_avg = (x.shape[0] - nperseg) // (nperseg - nperseg // 2) + 1
    return {"f": f, "p": p, "n_avg": n_avg, "nperseg": nperseg, "window": name,
            "enbw_bins": window_props(name, nperseg)["enbw_bins"], "resolution_hz": sr / nperseg,
            "rel_var": welch_rel_var(name, nperseg, nperseg // 2, n_avg)}


def cross(x, y, sr: int, nperseg: int = 8192, name: str = "hann") -> dict:
    """H1 = Pxy/Pxx and magnitude-squared coherence from the same Welch segments (mean averaging)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    nperseg = min(nperseg, len(x))
    kw = dict(fs=sr, window=name, nperseg=nperseg, noverlap=nperseg // 2)
    f, pxx = welch(x, **kw)
    _, pyy = welch(y, **kw)
    _, pxy = csd(x, y, **kw)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"f": f, "h1": pxy / pxx, "coherence": np.abs(pxy) ** 2 / (pxx * pyy), "pxx": pxx, "pyy": pyy,
                "n_avg": (len(x) - nperseg) // (nperseg - nperseg // 2) + 1}


def stft(x, sr: int, nperseg: int = 4096, hop: int | None = None, name: str = "hann"):
    """(f, t, Z) magnitude-scaled STFT: a sine of amplitude A on a bin centre reads |Z| = A/2 (A for one-sided x2)."""
    s = ShortTimeFFT(window(name, nperseg), hop or nperseg // 4, fs=sr, scale_to="magnitude", fft_mode="onesided")
    return s.f, s.t(len(x)), s.stft(np.asarray(x, dtype=np.float64))


def smooth_octave(f, p, n: int = 3) -> np.ndarray:
    """1/n-octave smoothing in the POWER domain: each bin becomes the mean power over [f*2^(-1/2n), f*2^(1/2n)].
    Bins at f<=0 are left as they are."""
    f, p = np.asarray(f, dtype=np.float64), np.asarray(p, dtype=np.float64)
    c = np.concatenate([[0.0], np.cumsum(p)])
    k = 2 ** (1 / (2 * n))
    lo, hi = np.searchsorted(f, f / k, "left"), np.searchsorted(f, f * k, "right")
    out = p.copy()
    ok = f > 0
    out[ok] = (c[hi] - c[lo])[ok] / (hi - lo)[ok]
    return out


# ---- exponential sine sweep (Farina) -------------------------------------------------------------------------

def sweep_top_hz(sr: int) -> float:
    """Highest sweep frequency: min(0.45*fs, 0.95*Nyquist) (= 0.45*fs), so the band never reaches the
    anti-alias roll-off; at 24 kHz (Bluetooth call mode) that is 10.8 kHz."""
    return min(0.45 * sr, 0.95 * sr / 2)


def ess(sr: int, seconds: float, f1: float = 20.0, f2: float | None = None, fade_s=(0.0, 0.005)) -> dict:
    """s(t) = sin(2 pi f1 L (e^{t/L} - 1)), L = T/ln(f2/f1), t = n/sr for n in [0, round(T*sr)].
    fade_s: half-Hann fade-in/out lengths (s). The sweep starts at phase 0 so no fade-in is needed by default;
    the 5 ms fade-out removes the end step and only touches the top f2*(1-e^{-0.005/L}) of the band, inside the
    1/12-octave top taper of `valid_band_hz`."""
    f2 = sweep_top_hz(sr) if f2 is None else f2
    if not 0 < f1 < f2 <= sweep_top_hz(sr):
        raise ValueError(f"need 0 < f1 < f2 <= {sweep_top_hz(sr):.1f} Hz at {sr} Hz")
    L = seconds / np.log(f2 / f1)
    t = np.arange(int(round(seconds * sr)) + 1) / sr
    s = np.sin(2 * np.pi * f1 * L * (np.exp(t / L) - 1))
    for i, d in enumerate(fade_s):
        m = int(round(d * sr))
        if m:
            ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(m) / m)
            if i == 0:
                s[:m] *= ramp
            else:
                s[-m:] *= ramp[::-1]
    return {"sweep": s, "L": L, "f1": f1, "f2": f2, "seconds": seconds, "sr": sr, "fade_s": list(fade_s),
            "valid_band_hz": [f1 * 2 ** ESS_TAPER_OCT[0], f2 * 2 ** -ESS_TAPER_OCT[1]], "caveats": ESS_CAVEATS}


# Band taper of the deconvolution (octaves at the bottom, top): raised cosine in log f from 0 at f1/f2 to 1.
ESS_TAPER_OCT = (0.5, 1 / 12)


def harmonic_lag_s(order: int, L: float) -> float:
    """The order-n IR sits L*ln(n) seconds BEFORE the linear IR."""
    return L * np.log(order)


def deconvolve(y, sw: dict) -> dict:
    """IR = IFFT(Y/S * W): spectral division by the sweep's own DFT, W a log-frequency raised-cosine band taper
    (ESS_TAPER_OCT). Not Farina's time-domain inverse (reversed sweep * e^{-t/L}): that is a stationary-phase
    approximation of 1/S whose residual, measured here at 48 kHz with T=5 s, is 0.013 dB and 0.14 samples of
    group-delay ripple at 100 Hz, which fails the spec's own unity/37-sample gates. Division keeps the ESS
    time-frequency map, so harmonic IRs still land L*ln(n) before lag 0, and a unity DUT reads exactly W.
    nfft >= len(y)+len(s)-1 (linear, no wrap); index `zero` is lag 0 and the negative lags (harmonics) precede it.
    y must carry a silent tail >= the DUT tail (pad it when recording)."""
    y = np.asarray(y, dtype=np.float64)
    s, sr = sw["sweep"], sw["sr"]
    n = len(y) + len(s) - 1
    nfft = 1 << (n - 1).bit_length()
    f = np.fft.rfftfreq(nfft, 1 / sr)
    S = np.fft.rfft(s, nfft)
    with np.errstate(divide="ignore"):
        lf = np.log2(np.where(f > 0, f, 1.0))
    lo, hi = np.log2(sw["f1"]), np.log2(sw["f2"])
    a, b = ESS_TAPER_OCT
    W = np.clip(np.minimum((lf - lo) / a, (hi - lf) / b), 0, 1)
    W = np.where(f > 0, 0.5 - 0.5 * np.cos(np.pi * W), 0.0)
    H = np.zeros_like(S)
    ok = W > 0
    H[ok] = np.fft.rfft(y, nfft)[ok] / S[ok] * W[ok]
    zero = len(s) - 1
    return {"h": np.roll(np.fft.irfft(H, nfft), zero)[:n], "zero": zero}


def linear_ir(dec: dict, sw: dict) -> dict:
    """Gate the linear IR halfway to its neighbours: lags [-g/2, +g/2), g = L*ln2*sr (the order-2 distance), flat
    over the middle half and half-Hann tapered over the outer quarters. Symmetric about lag 0 so the gate adds no
    phase of its own to a zero-phase IR (measured: a rectangular [-g/2, +g) gate leaves 0.47 samples of group-delay
    error at 100 Hz on a unity DUT, 44.1 kHz, T=5 s; this gate 0.002). The DUT latency plus its tail must fit in
    g/4 to be unattenuated (ESS_CAVEATS). Returns the segment and `pre` (samples before lag 0): delay = index - pre."""
    half = int(harmonic_lag_s(2, sw["L"]) * sw["sr"]) // 2
    q = half // 2
    w = np.ones(2 * half)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(q) / q)
    w[:q], w[-q:] = ramp, ramp[::-1]
    z = dec["zero"]
    return {"ir": dec["h"][z - half:z + half] * w, "pre": half}


def ir_response(ir: dict, sr: int, freqs) -> dict:
    """Magnitude (dB) and group delay (samples, lag-0 referenced) of a gated IR at freqs (Hz).
    Group delay from scipy group_delay on the IR polynomial, never differentiated wrapped phase."""
    freqs = np.asarray(freqs, dtype=np.float64)
    h = ir["ir"]
    X = np.exp(-2j * np.pi * np.outer(freqs / sr, np.arange(len(h)))) @ h
    _, gd = group_delay((h, [1.0]), w=freqs, fs=sr)
    return {"mag_db": 20 * np.log10(np.abs(X)), "group_delay_samples": gd - ir["pre"],
            "phase_rad": np.angle(X * np.exp(2j * np.pi * freqs / sr * ir["pre"]))}  # lag-0 referenced


# ---- generators ----------------------------------------------------------------------------------------------

def sine(sr: int, seconds: float, freq: float, amp: float = 1.0, phase: float = 0.0) -> np.ndarray:
    return amp * np.sin(2 * np.pi * freq * np.arange(int(round(seconds * sr))) / sr + phase)


def white(sr: int, seconds: float, rms: float = 1.0, seed: int = 0) -> np.ndarray:
    return rms * np.random.default_rng(seed).standard_normal(int(round(seconds * sr)))


def pink(sr: int, seconds: float, rms: float = 0.1, seed: int = 0) -> np.ndarray:
    """1/f power (-3 dB/octave), FFT-shaped from white noise, DC removed, scaled to rms."""
    n = int(round(seconds * sr))
    X = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / sr)
    X[0] = 0
    X[1:] /= np.sqrt(f[1:])
    y = np.fft.irfft(X, n)
    return rms * y / np.sqrt(np.mean(y * y))


def impulse(sr: int, seconds: float, at: int = 0, amp: float = 1.0) -> np.ndarray:
    x = np.zeros(int(round(seconds * sr)))
    x[at] = amp
    return x


def write_wav(path, x, sr: int) -> str:
    """32-bit float WAV whose bytes depend only on the samples: libsndfile's PEAK chunk carries a write-time
    timestamp (seconds), so two writes of the same audio a second apart hashed differently. It is zeroed here.
    Returns the file's sha256."""
    sf.write(str(path), np.asarray(x, np.float32), sr, subtype="FLOAT")
    b = bytearray(Path(path).read_bytes())
    i = b.find(b"PEAK", 12)
    if i >= 0:
        b[i + 12:i + 16] = b"\0\0\0\0"  # 'PEAK', size, version, then the uint32 timestamp
        Path(path).write_bytes(bytes(b))
    return hashlib.sha256(bytes(b)).hexdigest()


def write_stimulus(x, sr: int, pad_s: float = 0.0) -> dict:
    """Write a stimulus as a new clip (32-bit float WAV, no quantisation, no normalisation), with pad_s of
    trailing silence for the DUT tail and the order-2 advance."""
    from .core import _new_clip  # core imports the capture stack; keep it out of pure-DSP imports
    x = np.asarray(x, dtype=np.float64)
    x = np.concatenate([x, np.zeros((int(round(pad_s * sr)),) + x.shape[1:])])
    clip_id, path = _new_clip()
    sha = write_wav(path, x, sr)
    return {"clip_id": clip_id, "path": str(path), "sample_rate": sr, "duration_s": len(x) / sr, "sha256": sha}


# ---- tones: harmonic power and peak amplitude ----------------------------------------------------------------

def line_amplitudes(x, sr: int, freqs, name="blackmanharris", lobe_bins: int | None = None) -> dict:
    """Peak amplitude of a sinusoid at each frequency from the power summed over its main lobe: for a sine of
    amplitude A, sum_lobe |X|^2 = A^2/4 * N * sum(w^2) (Parseval on the shifted window), independent of where the
    tone falls between bins. None where the lobe would reach DC or Nyquist. name may also be a scipy window tuple
    such as ("kaiser", 38.0), with its lobe_bins given."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    w = get_window(name, n, fftbins=True) if isinstance(name, tuple) else window(name, n)
    P = np.abs(np.fft.rfft(x * w)) ** 2
    lobe, df = lobe_bins or WINDOWS[name]["lobe_bins"], sr / n
    out = []
    for fr in freqs:
        c = fr / df
        if c - lobe <= 0 or c + lobe >= len(P) - 1:
            out.append(None)
            continue
        lo, hi = int(np.ceil(c - lobe)), int(np.floor(c + lobe))
        out.append(float(np.sqrt(4 * P[lo:hi + 1].sum() / (n * np.sum(w * w)))))
    return {"amplitudes": out, "level_convention": "peak", "window": name, "resolution_hz": df, "lobe_bins": lobe}


def harmonic_amplitudes(x, sr: int, f0: float, n_harm: int = 10, name: str = "blackmanharris") -> dict:
    """line_amplitudes at k*f0, k=1..n_harm, stopping at the first harmonic whose lobe reaches Nyquist."""
    r = line_amplitudes(x, sr, [k * f0 for k in range(1, n_harm + 1)], name)
    a = r["amplitudes"]
    r["amplitudes"] = a[:a.index(None)] if None in a else a
    return r


def peak_amplitude(x, sr: int, name: str = "flattop", fmin: float = 0.0) -> dict:
    """Largest sinusoid above fmin: amplitude and frequency. flattop: bin magnitude / coherent gain (scalloping is
    the flat-top's own, ~0.01 dB). blackmanharris: parabolic interpolation on the dB magnitude of the peak and its
    neighbours, then coherent-gain correction. Never the raw peak bin of a Hann window (up to 1.42 dB low)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    w = window(name, n)
    M = np.abs(np.fft.rfft(x * w)) * 2 / np.sum(w)
    k0 = max(1, int(np.ceil(fmin * n / sr)))
    k = k0 + int(np.argmax(M[k0:-1]))
    if name == "flattop":
        d, a = 0.0, M[k]
    else:
        a0, a1, a2 = 20 * np.log10(M[k - 1:k + 2])
        d = 0.5 * (a0 - a2) / (a0 - 2 * a1 + a2)
        a = 10 ** ((a1 - 0.25 * (a0 - a2) * d) / 20)
    return {"amplitude": float(a), "rms": float(a / np.sqrt(2)), "freq_hz": float((k + d) * sr / n),
            "level_convention": "peak", "window": name}


# ---- stimulus coverage ---------------------------------------------------------------------------------------

def band_power(y, sr: int, edges) -> np.ndarray:
    """compare._band_power (the tapered LEVEL estimator: _band_energy's zero-padded edge step leaks bass into every
    band) with nperseg scaled to the rate (~5.9 Hz bins at every rate): a fixed 8192 leaves the 25-31 Hz band
    without a bin at 96 kHz and up to 89 Hz uncovered at 192 kHz."""
    y = np.asarray(y, dtype=np.float64).reshape(len(y), -1)
    n = min(1 << int(round(np.log2(8192 * sr / 48000))), len(y))
    f, p = welch(y, fs=sr, nperseg=n, axis=0)
    return _sum_bands(f, p, sr, edges)


def coverage(y, sr: int, floor_db: float, f_lo: float, f_hi: float, margin_db: float = 3.0) -> dict:
    """Which third-octave bands of [f_lo, f_hi] the DUT OUTPUT actually excited: band power above floor_db +
    margin_db. covers_hz is the longest contiguous covered run; every other band is not_measured.
    (margin 3 dB is a builder-proposed starting value, spec section 11.)"""
    edges = [(c * 2 ** (-1 / 6), c * 2 ** (1 / 6)) for c in THIRD_OCT_HZ if f_lo <= c <= min(f_hi, sr / 2 / 2 ** (1 / 6))]
    if not edges:
        return {"covers_hz": None, "not_measured_bands_hz": []}
    p = band_power(y, sr, edges)
    ok = p > floor_db + margin_db
    best, run, start = (0, 0), 0, 0
    for i, v in enumerate(ok):
        run, start = (run + 1, start) if v else (0, i + 1)
        if run > best[1] - best[0]:
            best = (start, i + 1)
    covers = None if best == (0, 0) else [edges[best[0]][0], edges[best[1] - 1][1]]
    nm = [list(e) for i, e in enumerate(edges) if not best[0] <= i < best[1]]
    return {"covers_hz": covers, "not_measured_bands_hz": nm, "band_power_db": [float(v) for v in p],
            "floor_db": floor_db, "margin_db": margin_db}


# ---- PNG -----------------------------------------------------------------------------------------------------

def write_png(path, img) -> dict:
    """8-bit grey (HxW) or RGB (HxWx3) PNG, filter 0 on every row, zlib-compressed. No Pillow/matplotlib."""
    a = np.asarray(img)
    if a.dtype != np.uint8 or a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[2] != 3):
        raise ValueError("img must be uint8 HxW or HxWx3")
    h, w = a.shape[:2]

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = np.concatenate([np.zeros((h, 1), np.uint8), a.reshape(h, -1)], axis=1).tobytes()
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2 if a.ndim == 3 else 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    Path(path).write_bytes(data)
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "media_type": "image/png"}
