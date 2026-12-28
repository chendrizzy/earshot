"""analyze_spectrum (v0.4 phase 2): one tool, eight modes, on any clip id or audio file.

spectrum | peaks | tilt | hum | noise_floor | spectrogram | pitch | wow_flutter. Built on spectral.py (pure numpy/scipy).
Every mode returns the shared v0.4 result envelope (spec section 2); raw curves go to artifact files (sha256 listed),
the reply carries third-octave or decimated data plus scalars. Each mode's `floor.rule` explains its method and limits. Capture holes (scope "stream", +-5 ms) are cut out before measuring: a sample
drop reads as a click in a spectrum and as flutter in a frequency track.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, resample_poly

from . import spectral as S
from .analysis import MASK_PAD_S

VERSION = "0.4.0"
MODES = ("spectrum", "peaks", "tilt", "hum", "noise_floor", "spectrogram", "pitch", "wow_flutter")
BANDS_HZ = [25 * 2 ** (i / 3) for i in range(31)]  # exact base-2 third octaves (compare.THIRD_OCT_HZ, extended)
BH4_SIDELOBE_DB = 92.0  # highest sidelobe of the 4-term Blackman-Harris window: below this a peak may be leakage
MAINS_TOL_HZ = 0.2  # grid frequency stays within +-0.2 Hz of nominal outside emergencies (memory, spec section 11)
WOW_FLUTTER_EDGE_HZ = 4.0
FLUTTER_TOP_HZ = 200.0

RULES = {
    "spectrum": "Welch PSD (Hann, 50 % overlap, mean, per-segment mean removed), channels averaged in power; validated: "
                "white-noise PSD = 2*var/fs within the n_avg bound and Parseval (sum PSD*df = variance) at 44.1/48/96/192 "
                "kHz",
    "peaks": "find_peaks on the Blackman-Harris Welch PSD (dB), prominence prominence_db, nothing within 92 dB "
             "(the window's sidelobe level) below the largest peak; frequency by parabolic refine on dB, amplitude from "
             "the main-lobe power sum (scalloping-free); validated on synthetic multitones only (closed form and a "
             "scipy find_peaks cross-check at 44.1/48/96/192 kHz): no real-material numeric truth",
    "tilt": "least-squares line of 10*log10(mean PSD per third octave) vs log2(f) over band_hz; validated on white, "
            "pink and brown noise at 44.1/48/96/192 kHz",
    "hum": "50 and 60 Hz harmonic combs on a Blackman-Harris Welch PSD (window_s segments); f0 = the comb with the larger "
           "excess, refined within +-0.2 Hz by the comb (summed PSD at k*f0 minus neighbours); each harmonic = main-lobe power minus the median density of the bins 5..20 "
           "away on both sides; validated on closed-form hum (0.3 and 0.001 peak) at 44.1/48/96/192 kHz and on hum "
           "planted into synthetic noise",
    "noise_floor": "per third octave, unweighted: median_floor = median-averaged Welch PSD (Hann, scipy bias-corrected; "
                   "the floor of stationary noise) and floor_in_gaps = mean periodogram of the quietest gap_fraction "
                   "(10 %) of Welch segments (on programme material the median reads the music, not the gaps); "
                   "validated on synthetic white noise at 44.1/48/96/192 kHz; digital-silence gaps are null",
    "spectrogram": "STFT magnitude (Hann, nperseg/hop stated), channels averaged in power, log-frequency PNG; numeric "
                   "evidence = a log sweep's ridge (straight line on the log axis, and the same ridge as "
                   "scipy.signal.spectrogram) at 44.1/48/96 kHz; on real clips a smoke test only",
    "pitch": "YIN (difference function, cumulative-mean normalised, threshold 0.1, descend to the local minimum), lag "
             "refined on an 8x band-limited upsampled difference function with a parabolic vertex; one f0 per frame. "
             "Synthetic stable pitches and known vibrato are checked at several sample rates; no independent human "
             "pitch-label set ships with the package.",
    "wow_flutter": "analytic band-pass around the carrier (flat to +-flutter_top_hz, on a held note narrowed to 0.4x "
                   "its YIN f0 so one partial is in the band, and to fc/2), instantaneous frequency from the "
                   "phase increment, mean speed removed, % of carrier; unweighted (no IEC 60386 / AES6 weighting); wow "
                   "< 4 Hz, flutter 4-200 Hz (RMS from the deviation spectrum, a component on the 4 Hz edge is split); "
                   "lfo = the deviation spectrum's peak (rate, peak deviation from the main-lobe power); validated: "
                   "planted FM at 0.5/4/50/200 Hz and slow drift at 24/44.1/48/96 kHz, a zero-crossing period tracker "
                   "and synthetic FM test signals at several rates",
}

NOT_MEASURED_BASE = {
    "spectrum": ["weighted (A/BS.468) levels"],
    "peaks": ["peaks closer than the main lobe (8 bins) merge; amplitudes of overlapping lobes add",
              "real-material peak truth (synthetic only)"],
    "tilt": [],
    "hum": ["hum above n_harm harmonics", "buzz character (only harmonic levels)"],
    "noise_floor": ["BS.468 / A weighting (unweighted only)", "noise character (hiss vs buzz)"],
    "spectrogram": ["numeric levels on real material (smoke tested only)"],
    "pitch": ["polyphonic pitch (YIN tracks one f0 per frame)", "f0 outside [fmin, fmax]"],
    "wow_flutter": ["IEC 60386 / AES6 weighted wow and flutter (unweighted only)",
                    "wow/flutter of anything but a steady tone or held note"],
}


class SpectrumError(ValueError):
    pass


def _db(p, ref=1.0):
    p = float(p)
    return 10 * np.log10(p / ref) if p > 0 else None


def nperseg_for(sr: int, base: int = 8192) -> int:
    """A power of two giving about the same resolution (~5.9 Hz at base 8192) at every rate."""
    return int(2 ** round(np.log2(base * sr / 48000)))


def _runs(n: int, sr: int, holes) -> list[tuple[int, int]]:
    """Sample ranges free of scope-'stream' capture holes (each padded by MASK_PAD_S)."""
    cuts = sorted((max(0, int((h["at_s"] - MASK_PAD_S) * sr)),
                   min(n, int(np.ceil((h["at_s"] + h.get("dur_ms", 0) / 1000 + MASK_PAD_S) * sr))))
                  for h in holes or [] if h.get("scope", "stream") == "stream")
    out, a = [], 0
    for c0, c1 in cuts:
        if c0 > a:
            out.append((a, c0))
        a = max(a, c1)
    if a < n:
        out.append((a, n))
    return out


def _welch(x, sr, runs, nperseg, name, average="mean"):
    """Welch PSD over every hole-free run long enough for one segment, every channel; combined by segment count
    (channels averaged in power)."""
    acc, n_avg, rv = None, 0, []
    for a, b in runs:
        if b - a < nperseg:
            continue
        for c in range(x.shape[1]):
            r = S.psd(x[a:b, c], sr, nperseg=nperseg, name=name, average=average)
            acc = r["p"] * r["n_avg"] if acc is None else acc + r["p"] * r["n_avg"]
            n_avg += r["n_avg"]
            rv.append(r["rel_var"] / x.shape[1])
            f = r["f"]
    if acc is None:
        raise SpectrumError(f"no hole-free stretch of {nperseg / sr:.2f} s (one analysis segment)")
    return f, acc / n_avg, {"nperseg": nperseg, "window": name, "n_avg": n_avg, "hop": nperseg - nperseg // 2,
                            "resolution_hz": sr / nperseg, "enbw_bins": S.window_props(name, nperseg)["enbw_bins"],
                            "rel_var_per_bin": float(np.mean(rv)) if len(rv) == 1 else float(1 / np.sum(1 / np.array(rv)))}


def _top_hz(sr):
    return 0.95 * sr / 2


def _bands(f, p, lo_hz, hi_hz):
    """Third-octave bands [fc*2^-1/6, fc*2^1/6) lying wholly inside [lo_hz, hi_hz]: (fc, mean density, power)."""
    df = f[1] - f[0]
    out = []
    for fc in BANDS_HZ:
        lo, hi = fc * 2 ** (-1 / 6), fc * 2 ** (1 / 6)
        if lo < lo_hz * (1 - 1e-9) or hi > hi_hz * (1 + 1e-9):
            continue
        m = (f >= lo) & (f < hi)
        if m.any():
            out.append((fc, float(p[m].mean()), float(p[m].sum() * df), int(m.sum())))
    return out


def _mono(x):
    return x.mean(axis=1)


def _longest(runs):
    return max(runs, key=lambda r: r[1] - r[0])


# ---- modes ---------------------------------------------------------------------------------------------------

def _spectrum(x, sr, runs, nperseg=None, window="hann", **_):
    f, p, prm = _welch(x, sr, runs, nperseg or nperseg_for(sr), window)
    df = f[1] - f[0]
    bands = _bands(f, p, 20.0, _top_hz(sr))
    res = {"total_power_dbfs": _db(p.sum() * df), "units": "PSD in FS^2/Hz (one-sided); dBFS = 10*log10(power)",
           "bands": [{"fc_hz": round(fc, 2), "psd_db_per_hz": _db(d), "power_dbfs": _db(pw)} for fc, d, pw, _ in bands]}
    return prm, res, [], {"psd": np.vstack([f, p])}


def _peaks(x, sr, runs, nperseg=None, prominence_db=10.0, max_peaks=50, **_):
    name = "blackmanharris"
    f, p, prm = _welch(x, sr, runs, nperseg or nperseg_for(sr), name)
    df, lobe = f[1] - f[0], S.WINDOWS[name]["lobe_bins"]
    with np.errstate(divide="ignore"):
        db = 10 * np.log10(np.maximum(p, 1e-300))
    top = int(np.searchsorted(f, _top_hz(sr)))
    k, props = find_peaks(db[:top], prominence=prominence_db, height=db[1:top].max() - BH4_SIDELOBE_DB)
    out = []
    for i, k0 in enumerate(k):
        if k0 < 1 or k0 + 1 >= len(db):
            continue
        a0, a1, a2 = db[k0 - 1:k0 + 2]
        d = 0.5 * (a0 - a2) / (a0 - 2 * a1 + a2)
        c = k0 + d
        lob = slice(max(0, int(np.ceil(c - lobe))), int(np.floor(c + lobe)) + 1)
        amp = float(np.sqrt(2 * p[lob].sum() * df))
        out.append({"freq_hz": float(c * df), "amplitude": amp, "amplitude_dbfs": 20 * np.log10(amp),
                    "prominence_db": float(props["prominences"][i])})
    out.sort(key=lambda e: -e["amplitude"])
    prm.update(prominence_db=prominence_db, level_convention="peak")
    nm = [f"peaks beyond the {max_peaks} largest"] if len(out) > max_peaks else []
    return prm, {"peaks": out[:max_peaks], "n_found": len(out)}, nm, {"psd": np.vstack([f, p])}


def _tilt(x, sr, runs, nperseg=None, band_hz=(100.0, 10000.0), **_):
    lo, hi = float(band_hz[0]), float(band_hz[1])
    nm = []
    if hi > _top_hz(sr):
        nm.append(f"tilt above {_top_hz(sr):.0f} Hz (0.95*Nyquist); band capped")
        hi = _top_hz(sr)
    f, p, prm = _welch(x, sr, runs, nperseg or nperseg_for(sr), "hann")
    b = [e for e in _bands(f, p, lo, hi) if e[1] > 0]
    if len(b) < 3:
        raise SpectrumError(f"tilt needs >= 3 third-octave bands with signal inside {lo:.0f}-{hi:.0f} Hz")
    xo = np.log2([e[0] for e in b])
    y = 10 * np.log10([e[1] for e in b])
    A = np.c_[xo, np.ones_like(xo)]
    (slope, icpt), *_r = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ [slope, icpt]
    se = float(np.sqrt(resid @ resid / (len(y) - 2) / np.sum((xo - xo.mean()) ** 2)))
    prm["band_hz"] = [lo, hi]
    return prm, {"slope_db_per_oct": float(slope), "slope_se_db_per_oct": se, "n_bands": len(b),
                 "bands": [{"fc_hz": round(e[0], 2), "psd_db_per_hz": float(v)} for e, v in zip(b, y)]}, nm, \
        {"psd": np.vstack([f, p])}


def _hum(x, sr, runs, window_s=4.0, n_harm=20, mains_hz=None, **_):
    a, b = _longest(runs)
    if (b - a) / sr < 2.0:
        return {"window_s": window_s}, {"f0_hz": None}, ["hum (needs >= 2 s of hole-free audio)"], {}
    name = "blackmanharris"
    nper = min(int(round(min(max(window_s, 3.0), 5.0) * sr)), b - a)
    f, p, prm = _welch(x, sr, runs, nper, name)
    df, lobe = f[1] - f[0], S.WINDOWS[name]["lobe_bins"]
    top = _top_hz(sr) - 20 * df

    def harm(fk):
        c = fk / df
        lob = np.arange(int(np.ceil(c - lobe)), int(np.floor(c + lobe)) + 1)
        nb = np.concatenate([np.arange(int(c) - 20, int(c) - 4), np.arange(int(c) + 6, int(c) + 21)])
        bg = float(np.median(p[nb[nb > 0]]))
        lp = float(p[lob].sum())
        return lp, bg, len(lob)

    combs = {}
    for base in ((float(mains_hz),) if mains_hz else (50.0, 60.0)):
        ks = [k for k in range(1, n_harm + 1) if k * base * 1.01 < top]
        # f0 from the comb: the f0 within +-MAINS_TOL_HZ maximising the summed PSD (interpolated, so the peak is
        # sharp; power domain, so the strongest hum harmonic leads) minus each harmonic's neighbour median, on a grid
        # of df/(4*K), parabola on the best point
        step = df / (4 * max(ks))
        grid = base + step * np.arange(-int(MAINS_TOL_HZ / step), int(MAINS_TOL_HZ / step) + 1)
        score = np.array([np.interp(k * grid, f, p) - harm(k * base)[1] for k in ks]).sum(axis=0)
        i = int(np.clip(np.argmax(score), 1, len(grid) - 2))
        s0, s1, s2 = score[i - 1:i + 2]
        den = s0 - 2 * s1 + s2
        f0 = float(grid[i] + (0.5 * (s0 - s2) / den * step if den < 0 else 0.0))
        hs = [harm(k * f0) for k in ks]
        excess = _db(sum(h[0] for h in hs) / max(sum(h[1] * h[2] for h in hs), 1e-300))
        combs[base] = (f0, ks, hs, excess)
    base = max(combs, key=lambda k: combs[k][3] if combs[k][3] is not None else -np.inf)
    f0, ks, hs, _e = combs[base]
    harmonics = []
    for k, (lp, bg, nl) in zip(ks, hs):
        pw = max(0.0, (lp - bg * nl) * df)  # main-lobe power minus the neighbours' density over the lobe
        amp = np.sqrt(2 * pw)
        harmonics.append({"k": k, "freq_hz": k * f0, "amplitude_dbfs": 20 * np.log10(amp) if amp > 0 else None,
                          "above_neighbours_db": _db(lp / max(bg * nl, 1e-300))})
    prm.update(level_convention="peak", n_harm=n_harm)
    nm = [f"hum harmonics above {top:.0f} Hz"] if len(ks) < n_harm else []
    return prm, {"f0_hz": f0, "mains_hz": int(base), "comb_excess_db": {str(int(b)): c[3] for b, c in combs.items()},
                 "mains_given": bool(mains_hz),
                 "harmonics": harmonics}, nm, {"psd": np.vstack([f, p])}


def _segments(x, runs, nperseg, name):
    """Periodogram of every non-overlapping segment (so a fraction of segments is that fraction of the clip's time;
    mean removed; no edge padding, which would read as a quiet gap), channels averaged in power: (|X|^2[seg, bin], w)."""
    w = S.window(name, nperseg)
    hop = nperseg
    out = []
    for a, b in runs:
        for s0 in range(a, b - nperseg + 1, hop):
            seg = x[s0:s0 + nperseg]
            seg = (seg - seg.mean(axis=0)) * w[:, None]
            out.append((np.abs(np.fft.rfft(seg, axis=0)) ** 2).mean(axis=1))
    if not out:
        raise SpectrumError(f"no hole-free stretch of {nperseg} samples (one analysis segment)")
    return np.array(out), w


def _noise_floor(x, sr, runs, nperseg=None, gap_fraction=0.1, **_):
    nper = nperseg or nperseg_for(sr, 4096)
    f, p, prm = _welch(x, sr, runs, nper, "hann", average="median")
    P, w = _segments(x, runs, nper, "hann")
    P = P * 2 / (sr * np.sum(w * w))
    e = P.sum(axis=1)
    n_gap = max(1, int(round(gap_fraction * len(P))))
    gaps = np.argsort(e, kind="stable")[:n_gap]
    pg = P[gaps].mean(axis=0)
    df = f[1] - f[0]
    m = (f >= 20) & (f <= _top_hz(sr))

    def bands(q):
        return [{"fc_hz": round(fc, 2), "psd_db_per_hz": _db(d), "power_dbfs": _db(pw)}
                for fc, d, pw, _ in _bands(f, q, 20.0, _top_hz(sr))]

    prm.update(average="median (stationary floor); mean of the quietest gap_fraction of segments (floor_in_gaps)",
               gap_fraction=gap_fraction, n_gap_segments=n_gap)
    res = {"median_floor": bands(p), "median_broadband_dbfs": _db(p[m].sum() * df),
           "floor_in_gaps": bands(pg), "broadband_dbfs": _db(pg[m].sum() * df),
           "gaps_digital_silence": bool(not pg.any()), "band_hz": [20.0, _top_hz(sr)]}
    return prm, res, [], {"psd_median": np.vstack([f, p]), "psd_gaps": np.vstack([f, pg])}


def _spectrogram(x, sr, runs, nperseg=None, hop=None, height=256, max_width=1024, range_db=100.0, **_):
    a, b = _longest(runs)
    nper = nperseg or nperseg_for(sr, 4096)
    hop = hop or nper // 4
    pw = None
    for c in range(x.shape[1]):
        f, t, Z = S.stft(x[a:b, c], sr, nperseg=nper, hop=hop)
        pw = np.abs(2 * Z) ** 2 if pw is None else pw + np.abs(2 * Z) ** 2  # 2|Z| = peak amplitude
    pw /= x.shape[1]
    t = t + a / sr
    with np.errstate(divide="ignore"):
        L = 10 * np.log10(np.maximum(pw, 1e-30))
    fl, fh = max(20.0, f[1]), _top_hz(sr)
    rows = np.geomspace(fh, fl, height)  # top row = highest frequency
    ri = np.clip(np.round(rows / (f[1] - f[0])).astype(int), 0, len(f) - 1)
    img = L[ri]
    if img.shape[1] > max_width:  # max-pool columns so short events survive
        k = -(-img.shape[1] // max_width)
        pad = (-img.shape[1]) % k
        img = np.pad(img, ((0, 0), (0, pad)), constant_values=-300).reshape(height, -1, k).max(axis=2)
    top = float(L.max())
    g = np.clip((img - (top - range_db)) / range_db, 0, 1)
    ridge_i = np.argmax(L[1:], axis=0) + 1
    sel = np.linspace(0, len(t) - 1, min(64, len(t))).round().astype(int)
    prm = {"nperseg": nper, "hop": hop, "window": "hann", "resolution_hz": sr / nper, "hop_s": hop / sr,
           "level_convention": "peak"}
    res = {"shape": [int(L.shape[0]), int(L.shape[1])], "t_s": [float(t[0]), float(t[-1])],
           "png": {"height": height, "width": int(g.shape[1]), "f_axis": "log", "f_hz": [fh, fl], "range_db": range_db,
                   "top_dbfs": top},
           "ridge": [{"t_s": float(t[i]), "f_hz": float(f[ridge_i[i]])} for i in sel]}
    return prm, res, [], {"png": (g * 255).round().astype(np.uint8), "stft_db": L.astype(np.float32),
                          "axes": np.concatenate([[len(f)], f, t])}


def _yin_frames(x, sr, fmin, fmax, hop):
    """Frame starts, integration window W and max lag for YIN on x."""
    tmax = int(np.ceil(sr / fmin))
    return np.arange(0, len(x) - 2 * tmax - 1, hop), tmax, tmax


UPSAMPLE = 8
RESAMPLE_WINDOW = ("kaiser", 12.0)  # scipy's default beta 5 leaves ~0.04 cent of interpolation error; 12: ~0.002


def yin(x, sr, fmin=50.0, fmax=2000.0, hop_s=0.01, threshold=0.1):
    """Per-frame f0 (nan = unvoiced) and aperiodicity (min of the normalised difference). Frame time = centre of
    the integration window; an estimate at period T uses samples up to W + T, so it describes the
    moment T/2 later (at most W/2 = 1/(2 fmin))."""
    x = np.asarray(x, dtype=np.float64)
    starts, W, tmax = _yin_frames(x, sr, fmin, fmax, max(1, int(round(hop_s * sr))))
    tmin = max(2, int(np.floor(sr / fmax)))
    if len(starts) == 0:
        raise SpectrumError(f"pitch needs > {2 * tmax / sr:.3f} s of audio for fmin {fmin} Hz")
    xu = resample_poly(x, UPSAMPLE, 1, window=RESAMPLE_WINDOW)
    nfft = 1 << (W + tmax - 1).bit_length() + 1
    f0 = np.full(len(starts), np.nan)
    ap = np.full(len(starts), np.nan)
    cs = np.concatenate([[0.0], np.cumsum(x * x)])
    j = np.arange(W)
    for s0 in range(0, len(starts), 256):
        st = starts[s0:s0 + 256]
        seg = x[st[:, None] + np.arange(W + tmax)]
        r = np.fft.irfft(np.conj(np.fft.rfft(seg[:, :W], nfft)) * np.fft.rfft(seg, nfft), nfft)[:, :tmax + 1]
        e0 = cs[st + W] - cs[st]
        et = cs[st[:, None] + W + np.arange(tmax + 1)] - cs[st[:, None] + np.arange(tmax + 1)]
        d = np.maximum(e0[:, None] + et - 2 * r, 0)
        cm = np.cumsum(d[:, 1:], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            dn = np.concatenate([np.ones((len(st), 1)), d[:, 1:] * np.arange(1, tmax + 1) / cm], axis=1)
        for i, s in enumerate(st):
            if e0[i] <= 0 or not np.isfinite(dn[i, tmin:]).all():
                continue
            row = dn[i]
            below = np.flatnonzero(row[tmin:tmax] < threshold)
            ap[s0 + i] = float(row[tmin:tmax].min())
            if not len(below):
                continue
            k = tmin + int(below[0])
            while k + 1 < tmax and row[k + 1] < row[k]:
                k += 1
            # refine on the band-limited 8x upsampled raw difference function, lags k-1 .. k+1 in 1/8 steps
            base = UPSAMPLE * (s + j)
            lags = UPSAMPLE * k + np.arange(-UPSAMPLE, UPSAMPLE + 1)
            du = ((xu[base][None, :] - xu[base[None, :] + lags[:, None]]) ** 2).sum(axis=1)
            m = int(np.clip(np.argmin(du), 1, len(lags) - 2))
            a0, a1, a2 = du[m - 1:m + 2]
            den = a0 - 2 * a1 + a2
            delta = 0.5 * (a0 - a2) / den if den > 0 else 0.0
            f0[s0 + i] = sr / ((lags[m] + delta) / UPSAMPLE)
    return (starts + W / 2) / sr, f0, ap


def _pitch(x, sr, runs, fmin=50.0, fmax=2000.0, hop_s=0.01, threshold=0.1, **_):
    nm = []
    if fmax > _top_hz(sr) / 2:
        fmax = _top_hz(sr) / 2
        nm.append(f"f0 above {fmax:.0f} Hz at this rate")
    ts, fs, aps = [], [], []
    for a, b in runs:
        if b - a <= 2 * int(np.ceil(sr / fmin)) + 1:
            continue
        t, f0, ap = yin(_mono(x[a:b]), sr, fmin, fmax, hop_s, threshold)
        ts.append(t + a / sr), fs.append(f0), aps.append(ap)
    if not ts:
        raise SpectrumError("pitch: no hole-free stretch long enough for fmin")
    t, f0, ap = np.concatenate(ts), np.concatenate(fs), np.concatenate(aps)
    v = np.isfinite(f0)
    prm = {"fmin_hz": fmin, "fmax_hz": fmax, "hop_s": hop_s, "threshold": threshold, "upsample": UPSAMPLE,
           "n_frames": int(len(f0))}
    if not v.any():
        nm.append("pitch: no frame below the YIN threshold (polyphonic, noise or silence)")
        return prm, {"f0_median_hz": None, "voiced_fraction": 0.0}, nm, {"track": np.vstack([t, f0, ap])}
    med = float(np.median(f0[v]))
    sel = np.flatnonzero(v)[np.linspace(0, v.sum() - 1, min(100, int(v.sum()))).round().astype(int)]
    return prm, {"f0_median_hz": med, "cents_re_a440": 1200 * np.log2(med / 440.0),
                 "f0_p10_p90_hz": [float(np.percentile(f0[v], 10)), float(np.percentile(f0[v], 90))],
                 "voiced_fraction": float(v.mean()), "aperiodicity_median": float(np.nanmedian(ap[v])),
                 "track": [{"t_s": float(t[i]), "f0_hz": float(f0[i])} for i in sel]}, nm, \
        {"track": np.vstack([t, f0, ap])}


def instantaneous_frequency(x, sr, fc, flat_hz):
    """Analytic band-pass (flat to fc +- flat_hz, raised-cosine taper of flat_hz/4 each side) and the instantaneous
    frequency from the phase increment between samples (at n + 1/2). Returns (f_inst, taper_hz)."""
    n = len(x)
    X = np.fft.fft(x)
    f = np.fft.fftfreq(n, 1 / sr)
    tw = flat_hz / 4
    u = np.clip((np.abs(f - fc) - flat_hz) / tw, 0, 1)
    H = np.where(f > 0, 0.5 + 0.5 * np.cos(np.pi * u), 0.0) * 2
    xa = np.fft.ifft(X * H)
    return np.angle(xa[1:] * np.conj(xa[:-1])) * sr / (2 * np.pi), tw


def _wow_flutter(x, sr, runs, carrier_hz=None, flutter_top_hz=FLUTTER_TOP_HZ, **_):
    a, b = _longest(runs)
    y = _mono(x[a:b])
    nm = []
    fc = float(carrier_hz) if carrier_hz else S.peak_amplitude(y, sr, "blackmanharris", fmin=20.0)["freq_hz"]
    # the band must hold ONE partial: on a held note (no carrier_hz) the partials sit f0 apart (YIN), so the band is
    # limited to 0.4*f0 (flat + its 1/4 taper stays inside f0/2); fc/2 keeps the instantaneous frequency positive
    # and image-free. A given carrier_hz is a test tone: its FM sidebands must not narrow the band.
    note = None
    if not carrier_hz:
        _t, f0s, _a = yin(y, sr, 30.0, min(2000.0, _top_hz(sr) / 2), 0.05)
        note = float(np.median(f0s[np.isfinite(f0s)])) if np.isfinite(f0s).any() else None
    flat = min(flutter_top_hz, fc / 2, 0.4 * note if note else np.inf)
    if flat < flutter_top_hz:
        nm.append(f"flutter above {flat:.1f} Hz (carrier {fc:.0f} Hz" + (f", note f0 {note:.1f} Hz" if note else "")
                  + " is too low for the full band)")
    if fc + flat * 1.25 > _top_hz(sr):
        return {"carrier_hz": fc}, {"carrier_hz": fc}, nm + [
            f"wow_flutter: carrier band reaches past 0.95*Nyquist ({_top_hz(sr):.0f} Hz)"], {}
    fi, tw = instantaneous_frequency(y, sr, fc, flat)
    trim = int(np.ceil(4 / tw * sr))  # band-pass edge transients
    fi = fi[trim:-trim]
    if len(fi) < sr:
        raise SpectrumError("wow_flutter needs >= 1 s after trimming the band-pass edges")
    tt = (np.arange(len(fi)) + trim + 0.5) / sr
    mean = float(fi.mean())
    d = fi - mean
    drift = float(np.polyfit(tt, fi, 1)[0])
    name = "blackmanharris"
    w = S.window(name, len(d))
    dw = (d - np.sum(w * d) / np.sum(w)) * w
    P = np.abs(np.fft.rfft(dw)) ** 2 * 2 / (sr * np.sum(w * w))  # one-sided density, Hz^2/Hz
    ff = np.fft.rfftfreq(len(d), 1 / sr)
    dfr, lobe = ff[1], S.WINDOWS[name]["lobe_bins"]
    # search and sum to flat + one main lobe, so a component on the flutter top keeps its whole lobe
    k_lo, k_hi = 2 * lobe, int(np.floor(flat / dfr)) + lobe
    if k_hi <= k_lo + 1:
        raise SpectrumError("wow_flutter: clip too short to resolve modulation below the flutter top")
    with np.errstate(divide="ignore"):
        dbs = 10 * np.log10(np.maximum(P[k_lo:k_hi + 1], 1e-300))
    k = k_lo + int(np.argmax(dbs))
    if k_lo < k < k_hi:
        a0, a1, a2 = 10 * np.log10(np.maximum(P[k - 1:k + 2], 1e-300))
        dl = 0.5 * (a0 - a2) / (a0 - 2 * a1 + a2)
    else:
        dl = 0.0
    c = k + dl
    lob = slice(max(1, int(np.ceil(c - lobe))), int(np.floor(c + lobe)) + 1)
    lfo_dev = float(np.sqrt(2 * P[lob].sum() * dfr))

    def band_rms(f_lo, f_hi):
        m = (ff > 0) & (ff >= f_lo) & (ff < f_hi)
        return float(np.sqrt(P[m].sum() * dfr))

    pct = 100 / fc
    wow, flut, tot = band_rms(0, WOW_FLUTTER_EDGE_HZ), band_rms(WOW_FLUTTER_EDGE_HZ, (k_hi + 0.5) * dfr), \
        band_rms(0, (k_hi + 0.5) * dfr)
    prm = {"carrier_hz": fc, "flat_band_hz": flat, "taper_hz": tw, "trim_s": trim / sr, "deviation_resolution_hz": dfr,
           "lfo_min_rate_hz": k_lo * dfr, "weighting": "unweighted", "window": name}
    res = {"weighting": "unweighted", "carrier_hz": fc, "mean_speed_hz": mean,
           "speed_error_pct": (mean - fc) / fc * 100 if carrier_hz else None,
           "wow_rms_pct": wow * pct, "flutter_rms_pct": flut * pct, "total_rms_pct": tot * pct,
           "peak_deviation_pct": float(np.abs(d).max()) * pct, "drift_hz_per_s": drift,
           "lfo": {"rate_hz": float(c * dfr), "deviation_hz": lfo_dev, "deviation_pct": lfo_dev * pct}}
    if not carrier_hz:
        nm.append("speed error (no carrier_hz given: the carrier is the strongest peak)")
    return prm, res, nm, {"deviation_hz": np.vstack([tt, d])}


_MODE_FN = {"spectrum": _spectrum, "peaks": _peaks, "tilt": _tilt, "hum": _hum, "noise_floor": _noise_floor,
            "spectrogram": _spectrogram, "pitch": _pitch, "wow_flutter": _wow_flutter}


def measure(x, sr: int, mode: str, holes=None, **params) -> dict:
    """Pure measurement on an (n,) or (n, ch) float array: {params, result, not_measured, arrays}."""
    if mode not in _MODE_FN:
        raise SpectrumError(f"mode must be one of {', '.join(MODES)}")
    x = np.asarray(x, dtype=np.float64)
    x = x[:, None] if x.ndim == 1 else x
    runs = _runs(len(x), sr, holes)
    if not runs:
        raise SpectrumError("the whole selection is inside capture holes")
    prm, res, nm, arrays = _MODE_FN[mode](x, sr, runs, **{k: v for k, v in params.items() if v is not None})
    masked = len(x) - sum(b - a for a, b in runs)
    if masked:
        prm["masked_s"] = masked / sr
    return {"params": prm, "result": res, "not_measured": NOT_MEASURED_BASE[mode] + nm, "arrays": arrays}


def _record_id(env: dict) -> str:
    """sha256 of the canonical envelope without timestamps, paths or clip ids (artifact sha256 kept)."""
    from .core import to_json
    e = {k: v for k, v in env.items() if k not in ("record_id", "artifacts")}
    e["inputs"] = {k: v for k, v in env["inputs"].items() if k != "clip_ids"}
    e["artifact_sha256"] = [a["sha256"] for a in env["artifacts"]]
    return hashlib.sha256(to_json(e, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _write_artifacts(arrays: dict, out_dir: Path, stem: str) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arts = []
    for name, a in arrays.items():
        if name == "png":
            arts.append({**S.write_png(out_dir / f"{stem}_{name}.png", a), "name": name})
            continue
        p = out_dir / f"{stem}_{name}.npy"
        np.save(p, a)
        arts.append({"name": name, "path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                     "media_type": "application/x-npy", "shape": list(a.shape)})
    return arts


def analyze_spectrum(clip: str, mode: str = "spectrum", start_s: float | None = None, end_s: float | None = None,
                     channels: list[int] | None = None, out_dir: str | None = None, **params) -> dict:
    """Clip-level entry (MCP/CLI): read the clip or file, mask its capture holes, measure, wrap in the envelope."""
    from . import core
    x, sr = core._read(clip, start_s, end_s)
    if channels is not None:
        if not channels or any(c < 0 or c >= x.shape[1] for c in channels):
            raise core.EarshotError(f"channels {channels} out of range for a {x.shape[1]}-channel clip (0-based)")
        x = x[:, list(channels)]
    cap = core._sidecar(clip)
    holes = core._holes_in_selection(cap.get("capture_holes") or [], start_s or 0, len(x) / sr)
    try:
        m = measure(x, sr, mode, holes=holes, **params)
    except SpectrumError as e:
        raise core.EarshotError(str(e))
    path = core.resolve(clip)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    env = {"tool": "analyze_spectrum", "mode": mode, "version": VERSION,
           "inputs": {"clip_ids": [clip], "sha256": [sha], "rate": sr, "channels": int(x.shape[1]),
                      "duration_s": len(x) / sr, "start_s": start_s, "end_s": end_s, "channels_selected": channels},
           "stimulus": None, "conditions": None, "params": m["params"], "result": m["result"],
           "floor": {"db": None, "rule": RULES[mode]}, "not_measured": m["not_measured"]}
    if mode == "noise_floor":
        env["floor"]["db"] = m["result"]["broadband_dbfs"]
    if cap.get("downmixed_from") or cap.get("upmixed_from"):
        env["absolute_level_valid"] = False
    stem = f"{Path(path).stem}_{mode}_{hashlib.sha256(json.dumps([sha, start_s, end_s, channels, mode, sorted(params.items(), key=str)], default=str).encode()).hexdigest()[:8]}"
    env["artifacts"] = _write_artifacts(m["arrays"], Path(out_dir) if out_dir else core.CLIP_DIR / "artifacts", stem)
    env["record_id"] = _record_id(env)
    return env
