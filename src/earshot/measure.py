"""measure_response and measure_distortion (spec v0.4 sections 3.1, 3.2; phase 5).

A device under test (`dut`) is one of:
  clips     an input (stimulus) clip and the output clip it produced (pure Python, no audio device);
  loopback  play the stimulus into a virtual device (BlackHole 16ch) while capturing that device, then measure;
  plugin    render the stimulus offline through an Audio Unit with the phase 4 harness (render.py);
  stimulus  only write the stimulus clip (its layout goes in the clip's sidecar) to play anywhere, then use clips.
Built on spectral.py (ESS deconvolution by spectral division, Welch H1, main-lobe line sums). Every result is the
shared v0.4 envelope; raw curves and the IR go to artifact files (sha256 listed). Never a pass/fail.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks, get_window, hilbert

from . import spectral as S
from .compare import THIRD_OCT_HZ
from .core import EarshotError

VERSION = "0.4.0"
RESPONSE_MODES = ("sweep", "noise", "impulse", "program")
DISTORTION_MODES = ("thd", "thdn", "smpte", "ccif", "alias", "sweep_harmonics")
DUTS = ("clips", "loopback", "plugin", "stimulus")
LOOPBACK_DEVICE = "BlackHole 16ch"
FLOOR_MARGIN_DB = 3.0      # spec section 4: +3 dB over a measured floor (builder-proposed, section 11)
# Linear-IR gate validity (the gate truncates the deconvolution band taper's low-end ringing). Measured on unity,
# 37-sample delay and 2 kHz Butterworth at 24/48/192 kHz, T = 2/4/10 s: magnitude within 0.01 dB needs 3.95 periods
# of f inside the flat gate, group delay within 0.01 samples needs 17.2. Bands below are not reported. Read afterwards
# (not retuned) on a 101-tap linear-phase FIR at 96/192 kHz, T=2: 0.012 samples at the 18-period limit.
MAG_GATE_CYCLES = 4.0
GD_GATE_CYCLES = 18.0
UNC_LIMIT_DB = 1.0         # H1 bins whose 2-sigma magnitude interval exceeds +-1 dB are not_measured (builder-proposed)
LINE_OVER_FLOOR_DB = 10.0  # spec section 3.2 gate: a line counts when >= 10 dB above the floor
SETTLE_S = 0.25            # tone lead-in discarded before analysis (DUT start-up transient)
SEARCH_BETA = 38.0         # Kaiser window for the unexplained-line search: sidelobes below double precision
KAISER = ("kaiser", SEARCH_BETA)
KAISER_LOBE = 13           # first null of Kaiser(38) at sqrt(1 + (38/pi)^2) = 12.1 bins
SEARCH_DR_DB = 200.0       # the search ignores anything > 200 dB under the strongest bin (measured double-precision
                           # leakage of this window/FFT outside the main lobe: -226 to -245 dB re the peak)
ALIAS_K_MAX = 50           # alias: fold lines listed for harmonics 2..50
NOISE_ONLY_RULE = "noise_dominated: in-band noise >= THD, so the point reads as THD+N (spec section 3.2)"

CONVERTER_LABEL = ("real_material: none for converter THD+N (no hardware loopback validation is included; "
                   "no hardware THD+N has been compared with a datasheet)")
# earshot-tanh real-material gate (spec section 3.2 [R4]) per mode: None = not passed -> `real_material: none` in
# not_measured, the rule string and the MCP tool description. Set from tests/test_measure_distortion.py: tuning
# -20 dBFS / 48 kHz (ccif 96 kHz), held-out -6 dBFS / 96 kHz (ccif 192 kHz) read once on 2026-11-30, expected values
# from scipy quad/dblquad integrals of tanh(2x) with every folded product summed.
_HELD = "held-out -6 dBFS/96 kHz read once 2026-11-30"
TANH_GATE = {
    "thd": f"{_HELD}: H3, H5 within 0.5 dB and THD within 2 % of the quad integrals",
    "thdn": f"{_HELD}: THD+N within 0.5 dB of sqrt(THD^2 + N^2), N from a tone-free render",
    "smpte": f"{_HELD}: every line >= floor + 10 dB within 0.5 dB of the 2-D integral, none missing",
    "ccif": "held-out -6 dBFS/192 kHz read once 2026-11-30: every line >= floor + 10 dB within 0.5 dB of the 2-D "
            "integral (folded products included), none missing",
    "alias": f"{_HELD}: every fold line >= floor + 10 dB within 0.5 dB of b_k, none missing, 0 unexplained lines",
    # odd orders 3 and 5 read within 0.02 dB of 20log10(b_k/b_1) at the tuning point, but even orders (b_2k = 0)
    # read up to -60 dBc (tuning; order 2 near f_in 8 kHz: aliased odd harmonics smear across the order-2 gate) and
    # -96 dBc (held-out), far above the floor + 10 dB (-165 dBc): the spec clause fails, so this mode ships none
    "sweep_harmonics": None,
}


def real_material(mode: str) -> str:
    g = TANH_GATE[mode]
    return (f"real_material: earshot-tanh AU gate passed ({g})" if g else
            "real_material: none (the earshot-tanh AU gate has not passed for this mode)")


RESPONSE_RULES = {
    "sweep": "exponential sine sweep (Farina), IR by spectral division with a log-frequency band taper (spectral.py), "
             "linear IR gated halfway to the order-2 IR; latency = IR main-energy peak (parabolic refine), constant "
             "group delay = median scipy group_delay over the covered band; time_invariance = two identical sweeps' "
             "linear IRs nulled against 2x the noise IR (stimulus-free segment) + 3 dB. Validated: unity, 37-sample "
             "delay, N-tap FIR, polynomial DUT harmonic advances, Butterworth (freqz) at 24/44.1/48/96/192 kHz and the "
             "tikonen farina_sweep port; Apple AUDelay/AUParametricEQ rendered live",
    "noise": "H1 = Pxy/Pxx (Welch, Hann, 50 % overlap) after removing the integer cross-correlation delay; coherence "
             "from the same segments; per-bin 1-sigma magnitude uncertainty 8.686*sqrt((1-g2)/(2 g2 n_eff)) dB, n_eff "
             "from the exact Welch variance; bins whose 2-sigma interval exceeds +-1 dB are not_measured. Validated: "
             "2 kHz Butterworth + output noise (var 0.09) at 24/44.1/48/96/192 kHz against the coherence/H1 theory",
    "impulse": "the output divided by the input impulse amplitude, from the impulse sample on (lags before it kept as "
               "pre); same latency and group-delay definitions as sweep. Validated on pure delays and FIRs",
    "program": "H1 on arbitrary programme material: a PROGRAM-DEPENDENT DESCRIBING FUNCTION, biased by input noise; "
               "for a compressor it describes the programme, not the device. Same estimator as noise",
}
DISTORTION_RULES = {
    "thd": "THD = sqrt(sum_{k>=2} A_k^2)/A_1 of a bin-coherent tone (default 997 Hz), A_k from the 4-term Blackman-"
           "Harris main-lobe power sum (+-4 bins), harmonics below min(band top, Nyquist) only, count reported; peak-"
           "sine level convention (0 dBFS = full-scale sine peak). Vector: y=x+0.01x^2+0.02x^3 at A=0.5 -> 0.2785 %",
    "thdn": "THD+N = in-band rms from a Kaiser(38) periodogram with the fundamental's main lobe removed (a spectral "
            "notch, +-13 bins; no analogue notch Q), divided by the fundamental's rms; band 20 Hz-min(20 kHz, Nyquist) (AES17 20 kHz limit is from "
            "memory: check against the standard), unweighted. Vector: TPDF-dithered 16-bit quantiser, band-matched SNR",
    "smpte": "60 Hz + 7 kHz at 4:1 (peak-sum level); sidebands 7k +- n*60 (n=1..3) in dB re the 7 kHz line; IMD = "
             "sqrt(sum sidebands^2)/A(7k). Vector: 0.4 sin60 + 0.1 sin7k, y=x+0.05x^2 -> both n=1 sidebands 0.002",
    "ccif": "19 + 20 kHz equal amplitude (needs >= 96 kHz so f1+f2 is below Nyquist); lines f2-f1, f1+f2, 2f1-f2, "
            "2f2-f1 in dB re the 19 kHz line. Vector: A=0.25 each, y=x+0.02x^2 -> f2-f1 and f1+f2 lines 0.00125",
    "alias": "incommensurate tone (default 11000.3 Hz); each harmonic k=2..50 listed at its fold |k f - n fs| with fold "
             "order n, amplitude from a Kaiser(38) main-lobe sum (+-13 bins); lines within 26 bins (two lobes; the "
             "spec's 3 bins is for BH4) of each other or of an unfolded harmonic are excluded and listed; lines are "
             "counted above the median-bin floor + 10 dB; unexplained lines = Kaiser(beta 38) main-lobe energy peaks above "
             "their median + 10 dB (floor no lower than 200 dB under the strongest bin) not within a main lobe of any listed line. Vector: square law -> exact fold frequencies",
    "sweep_harmonics": "per-order dBc from the ESS harmonic IRs (order k gated halfway to its neighbours at L ln k before "
                       "lag 0): 20log10(|H_k(k f)|/|H_1(f)|) per input frequency f, read only for f <= 0.8 fs/(2k) and "
                       "inside the deconvolution band; a memoryless device gives 20log10(b_k/b_1) flat. Orders under "
                       "the noise-IR floor + 10 dB are below_floor",
}
COMMON_NOT_MEASURED = ["perceived quality (these are measurements, not listening)"]
RESPONSE_NOT_MEASURED = {
    "sweep": ["harmonic distortion (use measure_distortion sweep_harmonics)"],
    "noise": ["nonlinear contributions are folded into the H1 estimate as uncorrelated output"],
    "impulse": ["level-dependent behaviour (one impulse level)", "time invariance (one impulse)"],
    "program": ["device response independent of the programme (describing function only)",
                "time invariance (program mode has one pass)"],
}
DISTORTION_NOT_MEASURED = [
    "envelope- and level-dependent distortion beyond the levels run (single-tone THD is not_covered for dynamics)",
    CONVERTER_LABEL,
]


class MeasureError(EarshotError):
    pass


def _db20(v):
    return None if v is None or v <= 0 else float(20 * np.log10(v))


def _db10(v):
    return None if v is None or v <= 0 else float(10 * np.log10(v))


def _amp(level_dbfs: float) -> float:
    """Peak-sine convention: 0 dBFS = a full-scale sine's peak."""
    return float(10 ** (level_dbfs / 20))


# ---- stimuli (pure) ------------------------------------------------------------------------------------------------

def sweep_stimulus(sr: int, seconds: float = 4.0, level_dbfs: float = -20.0, f1: float = 20.0, f2: float | None = None,
                   gap_s: float = 1.0, repeats: int = 2, noise_segment: bool = True, jitter_s: float = 0.0):
    """[noise segment (silence, one segment long)] + jitter + repeats x (sweep + gap). The silent segment gives the
    noise IR (floor); two identical sweeps give the time-invariance null; gap_s must cover the DUT tail."""
    f2 = min(20000.0, S.sweep_top_hz(sr)) if f2 is None else f2
    sw = S.ess(sr, seconds, f1, f2)
    s = _amp(level_dbfs) * sw["sweep"]
    gap = int(round(gap_s * sr))
    seg = len(s) + gap
    pre = (seg if noise_segment else 0) + int(round(jitter_s * sr))
    x = np.zeros(pre + repeats * seg)
    offsets = [pre + i * seg for i in range(repeats)]
    for o in offsets:
        x[o:o + len(s)] = s
    meta = {"kind": "ess", "f1": f1, "f2": f2, "seconds": seconds, "level_dbfs": level_dbfs, "L": sw["L"],
            "offsets": offsets, "seg_len": seg, "sweep_len": len(s), "noise_offset": 0 if noise_segment else None,
            "gap_s": gap_s, "jitter_s": jitter_s, "level_convention": "peak"}
    return x, meta


def noise_stimulus(sr: int, seconds: float = 10.0, level_dbfs: float = -20.0, seed: int = 0):
    """White noise at level_dbfs RMS."""
    return S.white(sr, seconds, rms=_amp(level_dbfs), seed=seed), {
        "kind": "white", "seconds": seconds, "level_dbfs": level_dbfs, "seed": seed, "level_convention": "rms"}


def impulse_stimulus(sr: int, seconds: float = 1.0, level_dbfs: float = 0.0, at_s: float = 0.0):
    at = int(round(at_s * sr))
    return S.impulse(sr, seconds, at=at, amp=_amp(level_dbfs)), {
        "kind": "impulse", "at": at, "amp": _amp(level_dbfs), "seconds": seconds, "level_dbfs": level_dbfs}


TONE_DEFAULTS = {"thd": [997.0], "thdn": [997.0], "smpte": [60.0, 7000.0], "ccif": [19000.0, 20000.0],
                 "alias": [11000.3]}


def tone_stimulus(mode: str, sr: int, level_dbfs: float, freqs=None, seconds: float = 2.0):
    """thd/thdn: one tone; smpte: f1 + f2 at 4:1; ccif: f1 + f2 equal; alias: one tone. level_dbfs is the PEAK of
    the sum (peak-sine convention). SETTLE_S of lead-in is discarded by the analysis."""
    freqs = list(freqs or TONE_DEFAULTS[mode])
    A = _amp(level_dbfs)
    amps = [0.8 * A, 0.2 * A] if mode == "smpte" else [A / 2, A / 2] if mode == "ccif" else [A]
    n = int(round((SETTLE_S + seconds) * sr))
    t = np.arange(n) / sr
    x = sum(a * np.sin(2 * np.pi * f * t) for a, f in zip(amps, freqs))
    return x, {"kind": "tones", "mode": mode, "freqs_hz": freqs, "amplitudes": amps, "level_dbfs": level_dbfs,
               "settle_s": SETTLE_S, "seconds": seconds, "level_convention": "peak (sum of tones)"}


# ---- response analysis (pure) --------------------------------------------------------------------------------------

def _ir_peak(h: np.ndarray, pre: int) -> float:
    """Main-energy lag of an IR: argmax |h| with a parabolic refine on |h| (samples, relative to lag 0)."""
    a = np.abs(h)
    k = int(np.argmax(a))
    d = 0.0
    if 0 < k < len(a) - 1:
        den = a[k - 1] - 2 * a[k] + a[k + 1]
        d = 0.5 * (a[k - 1] - a[k + 1]) / den if den else 0.0
    return float(k + d - pre)


def _thirds(f, mag_db, gd, lo, hi, extra=None):
    """Third-octave rows inside [lo, hi]: power-mean magnitude and median group delay of the grid points in band."""
    rows = []
    for fc in THIRD_OCT_HZ:
        a, b = fc * 2 ** (-1 / 6), fc * 2 ** (1 / 6)
        if a < lo or b > hi:
            continue
        m = (f >= a) & (f < b)
        if not m.any():
            continue
        row = {"fc_hz": fc, "mag_db": round(float(10 * np.log10(np.mean(10 ** (mag_db[m] / 10)))), 4)}
        if gd is not None:
            row["group_delay_ms"] = None  # filled by caller with sr
            row["_gd"] = float(np.median(gd[m]))
        for k, v in (extra or {}).items():
            row[k] = round(float(np.mean(v[m])), 4)
        rows.append(row)
    return rows


def _gd_rows(rows, sr):
    for r in rows:
        if "_gd" in r:
            g = r.pop("_gd")
            r["group_delay_ms"] = None if np.isnan(g) else round(g / sr * 1000, 5)
    return rows


def sweep_ir(x, y, sr, meta, i=0):
    """Deconvolve segment i (the stimulus' own samples as the sweep, so a scaled or faded sweep divides out)."""
    o, seg, n = meta["offsets"][i], meta["seg_len"], meta["sweep_len"]
    sw = {"sweep": x[o:o + n], "sr": sr, "f1": meta["f1"], "f2": meta["f2"], "L": meta["L"]}
    ys = np.zeros(seg)
    part = y[o:o + seg]
    ys[:len(part)] = part
    return sw, S.deconvolve(ys, sw)


def _noise_ir(x, y, sr, meta, sw):
    o = meta.get("noise_offset")
    if o is None:
        return None
    seg = meta["seg_len"]
    ys = np.zeros(seg)
    part = y[o:o + seg]
    ys[:len(part)] = part
    return S.deconvolve(ys, sw)


def response_sweep(x, y, sr, meta, grid_n=1024):
    sw, dec = sweep_ir(x, y, sr, meta, 0)
    lin = S.linear_ir(dec, sw)
    e1 = float(np.sum(lin["ir"] ** 2))
    if e1 == 0:
        raise MeasureError("the output carries no response to the sweep (digital silence)")
    lo, hi = S.ess(sr, meta["seconds"], meta["f1"], meta["f2"])["valid_band_hz"]
    flat_s = (int(S.harmonic_lag_s(2, meta["L"]) * sr) // 2) // 2 / sr
    gate_lo, gd_lo = MAG_GATE_CYCLES / flat_s, GD_GATE_CYCLES / flat_s
    lo_taper = lo
    lo = max(lo, gate_lo)
    # noise IR (stimulus-free segment through the same deconvolution) -> floor; else the float32 rounding of y
    ndec = _noise_ir(x, y, sr, meta, sw)
    o, seg = meta["offsets"][0], meta["seg_len"]
    yseg = y[o:o + seg]
    s32 = np.spacing(np.abs(yseg).astype(np.float32)).astype(np.float64)
    rounding_db = _db10(float(np.sum(s32 * s32 / 12)) / max(float(np.sum(yseg * yseg)), 1e-300))
    noise_db = None
    if ndec is not None:
        nl = S.linear_ir(ndec, sw)
        noise_db = _db10(float(np.sum(nl["ir"] ** 2)) / e1)
    floor_db = max(v for v in (noise_db, rounding_db, -300.0) if v is not None)
    # coverage: third-octave power of the output segment vs the noise segment's loudest band
    nb = None
    if meta.get("noise_offset") is not None:
        no = meta["noise_offset"]
        edges = [(c * 2 ** (-1 / 6), c * 2 ** (1 / 6)) for c in THIRD_OCT_HZ if lo <= c <= hi]
        nseg = y[no:no + seg]
        if edges and np.any(nseg):
            nb = float(np.max(S.band_power(nseg, sr, edges)))
    cov = S.coverage(yseg, sr, nb if nb is not None else -300.0, lo, hi)
    f = np.geomspace(lo, hi, grid_n)
    rsp = S.ir_response(lin, sr, f)
    if cov["covers_hz"]:
        clo, chi = cov["covers_hz"]
        f_ok = (f >= max(lo, clo)) & (f <= min(hi, chi))
    else:
        f_ok = np.zeros_like(f, bool)
    lat = _ir_peak(lin["ir"], lin["pre"])
    g_ok = f_ok & (f >= gd_lo)
    cgd = float(np.median(rsp["group_delay_samples"][g_ok])) if g_ok.any() else None
    gd_arr = np.where(f >= gd_lo, rsp["group_delay_samples"], np.nan)
    rows = _gd_rows(_thirds(f[f_ok], rsp["mag_db"][f_ok], gd_arr[f_ok],
                            max(lo, cov["covers_hz"][0]) if cov["covers_hz"] else lo,
                            min(hi, cov["covers_hz"][1]) if cov["covers_hz"] else hi), sr)
    # harmonic IR positions (order 2..5): measured advance of the order-k peak vs L ln k
    harm = []
    zero, L = dec["zero"], meta["L"]
    for k in range(2, 6):
        c = zero - L * np.log(k) * sr
        half = L * np.log((k + 1) / k) * sr / 2
        a, b = int(np.ceil(c - half)), int(np.floor(c + half))
        if a < 0:
            break
        seg_h = dec["h"][a:b + 1]
        # envelope peak: an even-order IR is a phase-shifted pulse (x^2 -> -cos 2phi) whose |h| splits around centre
        pk = a + _ir_peak(np.abs(hilbert(seg_h)), 0)
        harm.append({"order": k, "advance_s": round(float((zero + lat - pk) / sr), 6),
                     "expected_advance_s": round(float(L * np.log(k)), 6),
                     "level_db_re_linear": _db20(float(np.max(np.abs(seg_h))) / float(np.max(np.abs(lin["ir"]))))})
    # time invariance: second sweep's linear IR nulled against the first
    ti = {"verdict": None, "rule": "linear IRs of two identical sweeps nulled; residual energy re IR vs floor + 3 dB"}
    if len(meta["offsets"]) >= 2 and len(y) >= meta["offsets"][1] + meta["sweep_len"]:
        _, dec2 = sweep_ir(x, y, sr, meta, 1)
        lin2 = S.linear_ir(dec2, sw)
        r_db = _db10(float(np.sum((lin2["ir"] - lin["ir"]) ** 2)) / e1)
        fl = (noise_db + 10 * np.log10(2) if noise_db is not None else rounding_db or -300.0) + FLOOR_MARGIN_DB
        fl = max(fl, (rounding_db or -300.0) + FLOOR_MARGIN_DB)
        ti.update({"residual_db_re_ir": r_db, "floor_db": round(float(fl), 2),
                   "verdict": "time_invariant_within_floor" if r_db is None or r_db <= fl else "not_time_invariant"})
    else:
        ti["verdict"] = "not_measured: one sweep (stimulus has no second sweep)"
    nm = [] if cov["covers_hz"] else ["no band excited above the floor"]
    if gate_lo > lo_taper:
        nm.append(f"magnitude below {gate_lo:.1f} Hz: the linear-IR gate ({flat_s * 1000:.1f} ms flat) holds fewer "
                  f"than {MAG_GATE_CYCLES:g} periods (use a longer sweep_s)")
    nm.append(f"group delay below {gd_lo:.1f} Hz (fewer than {GD_GATE_CYCLES:g} periods in the flat gate)")
    nm += [f"band {a:.0f}-{b:.0f} Hz: output not above the floor" for a, b in cov["not_measured_bands_hz"]]
    hi_nm = 0.95 * sr / 2
    if meta["f2"] < 20000 and S.sweep_top_hz(sr) < 20000:
        nm.append(f"above {hi:.0f} Hz (sweep tops at {meta['f2']:.0f} Hz at {sr} Hz; 0.95*Nyquist = {hi_nm:.0f} Hz)")
    return {
        "params": {"f1": meta["f1"], "f2": meta["f2"], "sweep_s": meta["seconds"], "L": meta["L"],
                   "nfft": int(1 << (2 * meta["seg_len"] - 2).bit_length()), "gate_half_s": int(
                       S.harmonic_lag_s(2, meta["L"]) * sr) // 2 / sr, "valid_band_hz": [lo, hi],
                   "caveats": S.ESS_CAVEATS, "level_convention": "peak",
                   "mag_valid_hz": [max(lo, cov["covers_hz"][0]) if cov["covers_hz"] else lo, hi],
                   "gd_valid_hz": [max(gd_lo, lo), hi]},
        "result": {"latency_samples": round(lat, 4), "latency_ms": round(lat / sr * 1000, 5),
                   "constant_group_delay_samples": None if cgd is None else round(cgd, 4),
                   "constant_group_delay_ms": None if cgd is None else round(cgd / sr * 1000, 5),
                   "third_octave": rows, "harmonic_irs": harm, "time_invariance": ti,
                   "covers_hz": cov["covers_hz"]},
        "floor": {"db": round(float(floor_db), 2), "rule": "noise IR (deconvolved stimulus-free segment) energy re the "
                  "linear IR, or the float32 rounding of the output when that segment is digital silence or absent"},
        "not_measured": nm,
        "arrays": {"freq_hz": f, "mag_db": rsp["mag_db"], "phase_rad": rsp["phase_rad"],
                   "group_delay_samples": rsp["group_delay_samples"]},
        "ir": lin["ir"], "ir_pre": lin["pre"]}


def _xcorr_lag(x, y) -> int:
    """Integer lag of y vs x (positive = y later) from the FFT cross-correlation peak."""
    n = len(x) + len(y) - 1
    nfft = 1 << (n - 1).bit_length()
    c = np.fft.irfft(np.conj(np.fft.rfft(x, nfft)) * np.fft.rfft(y, nfft), nfft)
    k = int(np.argmax(np.abs(c)))
    return k if k < nfft // 2 else k - nfft


def response_h1(x, y, sr, meta, nperseg=None, mode="noise"):
    nperseg = nperseg or 1 << int(round(np.log2(sr / 48000 * 8192)))
    lag = _xcorr_lag(x, y)
    if lag >= 0:
        xa, ya = x[:len(x) - lag], y[lag:]
    else:
        xa, ya = x[-lag:], y[:len(y) + lag]
    m = min(len(xa), len(ya))
    xa, ya = xa[:m], ya[:m]
    if not np.any(xa) or not np.any(ya):
        raise MeasureError("input or output is digital silence")
    c = S.cross(xa, ya, sr, nperseg)
    n_eff = 1 / S.welch_rel_var("hann", min(nperseg, m), min(nperseg, m) // 2, c["n_avg"])
    g2 = np.clip(c["coherence"], 1e-12, 1.0)
    sig_db = 20 / np.log(10) * np.sqrt((1 - g2) / (2 * g2 * n_eff))
    f, H = c["f"], c["h1"]
    ok = (f > 0) & (f <= 0.95 * sr / 2) & np.isfinite(H) & (2 * sig_db <= UNC_LIMIT_DB)
    mag = 20 * np.log10(np.maximum(np.abs(H), 1e-300))
    # IR of the H1 estimate (circular, centred) for latency and group delay (never differentiated phase)
    Hc = np.where(np.isfinite(H), H, 0)
    h = np.roll(np.fft.irfft(Hc, len(c["pxx"]) * 2 - 2), nperseg // 2)
    ir = {"ir": h, "pre": nperseg // 2}
    lat = lag + _ir_peak(h, nperseg // 2)
    fpos = f[ok]
    gd = S.ir_response(ir, sr, fpos)["group_delay_samples"] + lag if ok.any() else np.array([])
    cgd = float(np.median(gd)) if len(gd) else None
    rows = _gd_rows(_thirds(fpos, mag[ok], gd, 0, sr / 2, {"coherence": g2[ok], "h1_sigma_db": sig_db[ok]}), sr) \
        if ok.any() else []
    bad = int(np.sum((f > 0) & (f <= 0.95 * sr / 2) & ~ok))
    nm = RESPONSE_NOT_MEASURED[mode][:]
    if bad:
        nm.append(f"{bad} bins whose 2-sigma H1 interval exceeds +-{UNC_LIMIT_DB} dB (low coherence or few averages)")
    return {
        "params": {"nperseg": nperseg, "window": "hann", "overlap": 0.5, "n_avg": c["n_avg"], "n_eff": round(n_eff, 2),
                   "resolution_hz": sr / nperseg, "delay_removed_samples": lag},
        "result": {"latency_samples": round(lat, 4), "latency_ms": round(lat / sr * 1000, 5),
                   "constant_group_delay_samples": None if cgd is None else round(cgd, 4),
                   "constant_group_delay_ms": None if cgd is None else round(cgd / sr * 1000, 5),
                   "third_octave": rows, "describing_function": mode == "program",
                   "time_invariance": {"verdict": "not_measured: one pass"}},
        "floor": {"db": None, "rule": "per-bin H1 uncertainty from coherence and n_eff (h1_sigma_db)"},
        "not_measured": nm,
        "arrays": {"freq_hz": f, "mag_db": mag, "phase_rad": np.angle(Hc), "coherence": g2, "h1_sigma_db": sig_db},
        "ir": h, "ir_pre": nperseg // 2, "_h1": H}


def response_impulse(x, y, sr, meta, grid_n=1024):
    at = int(np.argmax(np.abs(x)))
    amp = float(x[at])
    pre = min(at, int(0.01 * sr))
    h = y[at - pre:] / amp
    ir = {"ir": h, "pre": pre}
    lat = _ir_peak(h, pre)
    f = np.geomspace(20, 0.95 * sr / 2, grid_n)
    rsp = S.ir_response(ir, sr, f)
    cgd = float(np.median(rsp["group_delay_samples"]))
    rows = _gd_rows(_thirds(f, rsp["mag_db"], rsp["group_delay_samples"], 20, 0.95 * sr / 2), sr)
    return {"params": {"impulse_at": at, "impulse_amp": amp, "ir_len": len(h)},
            "result": {"latency_samples": round(lat, 4), "latency_ms": round(lat / sr * 1000, 5),
                       "constant_group_delay_samples": round(cgd, 4),
                       "constant_group_delay_ms": round(cgd / sr * 1000, 5), "third_octave": rows,
                       "time_invariance": {"verdict": "not_measured: one impulse"}},
            "floor": {"db": None, "rule": "none: an impulse response carries no separate noise estimate"},
            "not_measured": RESPONSE_NOT_MEASURED["impulse"][:],
            "arrays": {"freq_hz": f, "mag_db": rsp["mag_db"], "phase_rad": rsp["phase_rad"],
                       "group_delay_samples": rsp["group_delay_samples"]},
            "ir": h, "ir_pre": pre}


def analyze_response(mode, x, y, sr, meta, **kw):
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    if mode == "sweep":
        return response_sweep(x, y, sr, meta)
    if mode in ("noise", "program"):
        return response_h1(x, y, sr, meta, kw.get("nperseg"), mode)
    if mode == "impulse":
        return response_impulse(x, y, sr, meta)
    raise MeasureError(f"mode must be one of {', '.join(RESPONSE_MODES)}")


def infer_sweep_meta(x, sr, f1=20.0, f2=None) -> dict:
    """A sweep input clip without an earshot sidecar: one sweep from the first non-zero sample to the last."""
    nz = np.flatnonzero(x)
    if not len(nz):
        raise MeasureError("input clip is digital silence")
    o, e = int(nz[0]), int(nz[-1])
    f2 = min(20000.0, S.sweep_top_hz(sr)) if f2 is None else f2
    seconds = (e - o) / sr
    return {"kind": "ess", "f1": f1, "f2": f2, "seconds": seconds, "L": seconds / np.log(f2 / f1), "offsets": [o],
            "seg_len": len(x) - o, "sweep_len": e - o + 1, "noise_offset": None, "inferred": True}


# ---- distortion analysis (pure) ------------------------------------------------------------------------------------

def _spectrum_floor(y, sr, exclude_hz, name="blackmanharris", lobe=None):
    """Line floor as the amplitude a main-lobe sum would read: the larger of (a) the median periodogram bin outside
    every listed line's lobe, summed over a lobe, and (b) the float32 rounding of the output, all of its power as
    one sine (with coherent periodic stimuli rounding error is periodic too, so it forms LINES, not a noise floor:
    measured -188 dBFS IM lines on a -20 dBFS earshot-tanh render, 30 dB over the median bin)."""
    n = len(y)
    w = get_window(name, n, fftbins=True) if isinstance(name, tuple) else S.window(name, n)
    P = np.abs(np.fft.rfft(y * w)) ** 2
    lobe = lobe or S.WINDOWS[name]["lobe_bins"]
    keep = np.ones(len(P), bool)
    keep[:lobe + 1] = False
    keep[-lobe - 1:] = False
    for fr in exclude_hz:
        c = int(round(fr * n / sr))
        keep[max(0, c - lobe - 1):c + lobe + 2] = False
    med = float(np.median(P[keep])) if keep.any() else 0.0
    q = np.spacing(np.abs(y).astype(np.float32)).astype(np.float64)
    return max(float(np.sqrt(4 * (2 * lobe + 1) * med / (n * np.sum(w * w)))), float(np.sqrt(2 * np.mean(q * q / 12))))


def _analysis_part(y, sr, meta):
    a = int(round(meta.get("settle_s", 0) * sr))
    n = int(round(meta["seconds"] * sr))
    if len(y) < a + n:
        raise MeasureError(f"output is {len(y) / sr:.3f} s; the analysis needs {(a + n) / sr:.3f} s")
    return y[a:a + n]


def _line(name, fr, a, ref, floor):
    return {"line": name, "freq_hz": round(float(fr), 4), "amplitude": a, "dbfs": _db20(a),
            "db_re_ref": None if a is None or ref is None else _db20(a / ref),
            "over_floor_db": None if a is None or not floor else _db20(a / floor),
            "above_floor": bool(a is not None and floor is not None and (floor == 0 or a / floor >= 10 ** (LINE_OVER_FLOOR_DB / 20)))}


def _inband_ms(y, sr, lo, hi, notch_hz=None):
    """Mean square in [lo, hi] from a Kaiser(38) periodogram (white-noise unbiased: / (N sum w^2)), with the notch
    frequency's main lobe (+-13 bins) removed."""
    n = len(y)
    w = get_window(KAISER, n, fftbins=True)
    P = np.abs(np.fft.rfft(y * w)) ** 2
    fb = np.fft.rfftfreq(n, 1 / sr)
    m = (fb >= lo) & (fb <= hi) & (fb > 0) & (fb < sr / 2)
    if notch_hz is not None:
        m &= np.abs(fb - notch_hz) > KAISER_LOBE * sr / n
    return float(2 * np.sum(P[m]) / (n * np.sum(w * w)))


def distortion_thd(y, sr, meta, band_hz=None, thdn=False):
    yy = _analysis_part(y, sr, meta)
    f0 = meta["freqs_hz"][0]
    lo, hi = band_hz or ((20.0, min(20000.0, sr / 2)) if thdn else (0.0, sr / 2))
    ks = [k for k in range(1, 10_000) if k * f0 <= hi]
    amps = S.line_amplitudes(yy, sr, [k * f0 for k in ks])["amplitudes"]
    ks, amps = [k for k, a in zip(ks, amps) if a is not None], [a for a in amps if a is not None]
    if not amps or ks[0] != 1:
        raise MeasureError(f"fundamental {f0} Hz is outside the analysable band")
    a1 = amps[0]
    floor = _spectrum_floor(yy, sr, [k * f0 for k in ks])
    lines = [_line(f"H{k}", k * f0, a, a1, floor) for k, a in zip(ks, amps)]
    thd = float(np.sqrt(sum(a * a for a in amps[1:])) / a1)
    above = int(np.floor((sr / 2) / f0)) - len(ks)
    out = {"fundamental_hz": f0, "fundamental_amplitude": a1, "fundamental_dbfs": _db20(a1),
           "thd_ratio": thd, "thd_pct": 100 * thd, "thd_db": _db20(thd), "harmonics": lines[1:],
           "harmonics_counted": len(ks) - 1, "harmonics_below_nyquist_not_counted": max(0, above),
           "band_hz": [lo, hi]}
    # THD+N: in-band rms with the fundamental's main lobe removed, re the fundamental rms
    # Kaiser(38) for the notch: BH4's skirt summed over the band reads about -85 dB on a non-coherent tone (measured
    # on the dithered 16-bit vector), the Kaiser's below -220 dB
    ms = _inband_ms(yy, sr, lo, hi, f0)
    out["thdn_ratio"] = float(np.sqrt(ms) / (a1 / np.sqrt(2)))
    out["thdn_db"] = _db20(out["thdn_ratio"])
    out["thdn_pct"] = 100 * out["thdn_ratio"]
    out["thdn_band_hz"] = [lo, hi]
    out["floor_amplitude"] = floor
    return out, floor


def distortion_imd(mode, y, sr, meta):
    yy = _analysis_part(y, sr, meta)
    f1, f2 = meta["freqs_hz"]
    if mode == "smpte":
        names = [(f"f2+{k}f1", f2 + k * f1) for k in (1, 2, 3)] + [(f"f2-{k}f1", f2 - k * f1) for k in (1, 2, 3)]
        names += [(f"{k}f1", k * f1) for k in (2, 3)]
        ref_f = f2
    else:
        if f1 + f2 >= 0.95 * sr / 2:
            raise MeasureError(f"ccif needs f1+f2 ({f1 + f2:.0f} Hz) below 0.95*Nyquist: use >= 96 kHz")
        names = [("f2-f1", f2 - f1), ("f1+f2", f1 + f2), ("2f1-f2", 2 * f1 - f2), ("2f2-f1", 2 * f2 - f1)]
        ref_f = f1
    fr = [f1, f2] + [v for _, v in names]
    amps = S.line_amplitudes(yy, sr, fr)["amplitudes"]
    floor = _spectrum_floor(yy, sr, fr)
    ref = amps[fr.index(ref_f)]
    lines = [_line(nm, f, a, ref, floor) for (nm, f), a in zip(names, amps[2:])]
    side = [l["amplitude"] for l in lines if l["line"].startswith(("f2+", "f2-")) or mode == "ccif"]
    imd = float(np.sqrt(sum(a * a for a in side if a is not None)) / ref) if ref else None
    return {"f1_hz": f1, "f2_hz": f2, "f1_amplitude": amps[0], "f2_amplitude": amps[1], "reference_line_hz": ref_f,
            "lines": lines, "imd_ratio": imd, "imd_db": _db20(imd)}, floor


def fold(f, sr):
    """Frequency a component at f lands on after sampling at sr, and its fold order n (|f - n sr|)."""
    n = int(np.round(f / sr))
    return abs(f - n * sr), n


def distortion_alias(y, sr, meta, k_max=ALIAS_K_MAX):
    yy = _analysis_part(y, sr, meta)
    f0 = meta["freqs_hz"][0]
    nyq = sr / 2
    n = len(yy)
    df = sr / n
    rows = []
    for k in range(1, k_max + 1):
        fz, order = fold(k * f0, sr)
        rows.append({"k": k, "true_hz": k * f0, "freq_hz": round(fz, 4), "fold_order": order, "folded": k * f0 > nyq})
    # Kaiser(38) line sums: a fold can land next to the fundamental, where BH4's skirt reads -125 dBc 29 bins away
    amps = S.line_amplitudes(yy, sr, [r["freq_hz"] for r in rows], KAISER, KAISER_LOBE)["amplitudes"]
    floor = _spectrum_floor(yy, sr, [r["freq_hz"] for r in rows], KAISER, KAISER_LOBE)
    a1 = amps[0]
    excluded = []
    sep = max(3, 2 * KAISER_LOBE) * df  # spec: 3 bins; two Kaiser lobe sums overlap closer than 2 lobes
    for i, r in enumerate(rows):
        near = [j for j, q in enumerate(rows) if j != i and abs(q["freq_hz"] - r["freq_hz"]) <= sep
                and (q["folded"] or r["folded"])]
        if r["folded"] and near:
            excluded.append({"k": r["k"], "near_k": [rows[j]["k"] for j in near]})
        r.update(_line(f"H{r['k']}", r["freq_hz"], amps[i], a1, floor))
        r["excluded"] = bool(r["folded"] and near)
    # unexplained lines: Kaiser(38) periodogram peaks over the floor + 10 dB outside every listed line's main lobe
    w = get_window(KAISER, n, fftbins=True)
    # a line is main-lobe ENERGY (the same measure as the listed lines): sum each bin's lobe, so single-bin noise
    # peaks (chi^2 2 dof: P(> 10x mean) = 4.5e-5 per bin, dozens per spectrum) do not read as lines
    Pk = np.convolve(np.abs(np.fft.rfft(yy * w)) ** 2, np.ones(2 * KAISER_LOBE + 1), mode="same")
    # a listed line's lobe sum reaches 2 lobes out (its own lobe + the summing window): exclude that much around it
    lobe_k = 2 * KAISER_LOBE
    keep = np.ones(len(Pk), bool)
    for r in rows:
        c = int(round(r["freq_hz"] / df))
        keep[max(0, c - lobe_k):c + lobe_k + 1] = False
    keep[:lobe_k + 1] = False  # DC lobe (a DC offset is not a spur)
    medk = max(float(np.median(Pk[keep])) if keep.any() else 0.0, float(Pk.max()) * 10 ** (-SEARCH_DR_DB / 10),
               floor ** 2 / 4 * n * float(np.sum(w * w)))  # the line floor (rounding) as a lobe energy
    thr = medk * 10 ** (LINE_OVER_FLOOR_DB / 10)
    pk, _ = find_peaks(np.where(keep, Pk, 0.0), height=thr if thr > 0 else None, distance=lobe_k)
    unexplained = [{"freq_hz": round(float(p * df), 3), "db_over_floor": _db10(float(Pk[p]) / medk) if medk else None}
                   for p in pk[np.argsort(-Pk[pk])][:20]]
    return {"fundamental_hz": f0, "fundamental_amplitude": a1, "lines": rows[1:], "excluded": excluded,
            "unexplained_lines": unexplained, "unexplained_count": int(len(pk)), "resolution_hz": df}, floor


def distortion_sweep_harmonics(x, y, sr, meta, orders=(2, 3, 4, 5), n_freq=400):
    sw, dec = sweep_ir(x, y, sr, meta, 0)
    lin = S.linear_ir(dec, sw)
    lo, hi = S.ess(sr, meta["seconds"], meta["f1"], meta["f2"])["valid_band_hz"]
    zero, L = dec["zero"], meta["L"]
    ndec = _noise_ir(x, y, sr, meta, sw)
    floor_rule = "noise IR of the stimulus-free segment, gated like order k"
    o = meta.get("noise_offset")
    if ndec is not None and not np.any(y[o:o + meta["seg_len"]]):
        # digital silence there (an offline render): the floor is the float32 rounding of the swept output, modelled
        # as white noise of the same variance (seeded) through the same deconvolution and gate
        yseg = y[meta["offsets"][0]:meta["offsets"][0] + meta["seg_len"]]
        q = np.spacing(np.abs(yseg).astype(np.float32)).astype(np.float64)
        nz = np.random.default_rng(0).standard_normal(meta["seg_len"]) * np.sqrt(np.mean(q * q / 12))
        ndec = S.deconvolve(nz, sw)
        floor_rule = "float32 rounding of the output (white, same variance) through the same deconvolution and gate"

    def gated(h, k):
        c = zero - L * np.log(k) * sr
        half = int(L * np.log((k + 1) / k) * sr / 2)
        q = half // 2
        a = int(round(c)) - half
        if a < 0:
            return None
        w = np.ones(2 * half)
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(q) / q)
        w[:q], w[-q:] = ramp, ramp[::-1]
        return {"ir": h[a:a + 2 * half] * w, "pre": int(round(c)) - a}

    out = []
    for k in orders:
        top = min(0.8 * sr / (2 * k), hi / k)
        g = gated(dec["h"], k)
        if g is None or top <= lo:
            out.append({"order": k, "readable_hz": None, "verdict": "not_measured: no readable band"})
            continue
        fin = np.geomspace(lo, top, n_freq)
        hk = np.abs(np.exp(-2j * np.pi * np.outer(k * fin / sr, np.arange(len(g["ir"])))) @ g["ir"])
        h1 = 10 ** (S.ir_response(lin, sr, fin)["mag_db"] / 20)
        dbc = 20 * np.log10(np.maximum(hk, 1e-300) / h1)
        fl = None
        if ndec is not None:
            gn = gated(ndec["h"], k)
            nk = np.abs(np.exp(-2j * np.pi * np.outer(k * fin / sr, np.arange(len(gn["ir"])))) @ gn["ir"])
            fl = float(np.median(20 * np.log10(np.maximum(nk, 1e-300) / h1)))
        med = float(np.median(dbc))
        rows = [{"f_in_hz": r["fc_hz"], "dbc": r["mag_db"]} for r in _thirds(fin, dbc, None, lo, top)]
        out.append({"order": k, "readable_hz": [round(lo, 2), round(top, 2)], "median_dbc": round(med, 3),
                    "min_dbc": round(float(dbc.min()), 3), "max_dbc": round(float(dbc.max()), 3),
                    "floor_dbc": None if fl is None else round(fl, 2), "third_octave": rows,
                    "verdict": "below_floor" if fl is not None and med < fl + LINE_OVER_FLOOR_DB else "measured"})
    return {"orders": out, "fold_rule": "order k read only for f <= 0.8*fs/(2k)",
            "floor_rule": floor_rule if ndec is not None else "none: the input has no stimulus-free segment"}, None


def analyze_distortion(mode, y, sr, meta, x=None, band_hz=None):
    y = np.asarray(y, np.float64)
    if mode in ("thd", "thdn"):
        return distortion_thd(y, sr, meta, band_hz, thdn=mode == "thdn")
    if mode in ("smpte", "ccif"):
        return distortion_imd(mode, y, sr, meta)
    if mode == "alias":
        return distortion_alias(y, sr, meta)
    if mode == "sweep_harmonics":
        if x is None:
            raise MeasureError("sweep_harmonics needs the input sweep")
        return distortion_sweep_harmonics(np.asarray(x, np.float64), y, sr, meta)
    raise MeasureError(f"mode must be one of {', '.join(DISTORTION_MODES)}")


# ---- DUT plumbing ---------------------------------------------------------------------------------------------------

def _mono(x):
    x = np.asarray(x, np.float64)
    return x if x.ndim == 1 else x[:, 0]


def _read_clip(clip):
    from . import core
    x, sr = core._read(clip, None, None)
    return x, sr, hashlib.sha256(core.resolve(clip).read_bytes()).hexdigest()


def _write_clip(x, sr, meta=None) -> dict:
    """A new float32 clip; `meta` (the stimulus layout) goes in its sidecar so dut=clips can read it back."""
    from . import core
    st = S.write_stimulus(x, sr)
    if meta is not None:
        (core.CLIP_DIR / f"{st['clip_id']}.json").write_text(json.dumps({"earshot_stimulus": meta}, default=float))
    return st


def _stimulus_meta(clip) -> dict | None:
    from . import core
    try:
        return core._sidecar(clip).get("earshot_stimulus")
    except (OSError, ValueError):
        return None


def _loopback(x, sr, device=LOOPBACK_DEVICE):
    """Play x into `device` (a virtual device; never the default output) while capturing device:<device>. Per-run
    random lead (BlackHole is shared with other sessions), the capture located by cross-correlation; returns the
    aligned output (same length as x) and timing facts."""
    from . import core
    st = _write_clip(x, sr)
    s = core.open_stream(f"device:{device}", ring_s=min(600, len(x) / sr + 30))
    sid = s["stream_id"]
    try:
        time.sleep(0.2 + int.from_bytes(os.urandom(2), "big") / 65535 * 0.6)
        pl = core.play_to_device(device, st["clip_id"])
        time.sleep(1.0)  # the ring must hold the whole window (a snapshot reaching into the future comes back short)
        snap = core.snapshot(sid, from_unix=pl["started_unix"] - 0.3, to_unix=pl["started_unix"] + len(x) / sr + 0.7)
    finally:
        core.close_stream(sid)
    y, ysr = sf.read(snap["path"], dtype="float64", always_2d=True)
    if ysr != sr:
        raise MeasureError(f"{device} captured at {ysr} Hz, stimulus at {sr} Hz: rerun with rate={ysr}")
    y = y[:, int(np.argmax(np.sum(y * y, axis=0)))]
    if not np.any(y):
        raise MeasureError(f"{device} capture is digital silence (Microphone permission for the capture, or nothing "
                           "played)")
    lag = _xcorr_lag(x, y)
    out = np.zeros(len(x))
    part = y[max(lag, 0):max(lag, 0) + len(x)]
    out[max(-lag, 0):max(-lag, 0) + len(part)] = part[:len(x) - max(-lag, 0)]
    rep = snap.get("latency_ms") or 0.0
    # where the stimulus sits in the capture vs where play's started_unix and the stream's reported latency put it
    # (both presentation-time stamps): the measured check of the capture's latency_ms against a loopback
    expect = (pl["started_unix"] - snap["start_unix"]) * sr + rep * sr / 1000 if snap.get("start_unix") else None
    return out, {"device": device, "capture_clip": snap.get("clip_id"), "capture_offset_samples": lag,
                 "started_unix": pl.get("started_unix"), "stimulus_clip": st["clip_id"],
                 "capture_latency_ms_reported": rep,
                 "timeline_offset_samples": None if expect is None else round(lag - expect, 3),
                 "timeline_rule": "capture index of the stimulus (cross-correlation) minus (play started_unix - "
                                  "snapshot start_unix) * rate minus the reported latency_ms; 0 = the reported "
                                  "latency is the measured one (stamps are not sample-exact)",
                 "note": "the capture is aligned to the stimulus by cross-correlation: the response's latency_ms is "
                         "the residual after that alignment; the timeline check is timeline_offset_samples"}


def _render(pl, x, sr, block, params, variable_seed=1, timeout_s=300):
    from . import render as R
    r = R.render_many(pl, sr, x[:, None], [{"block": block, "seed": variable_seed, "params": params}], timeout_s)[0]
    if not r.get("ok"):
        raise MeasureError(f"render failed: {r.get('outcome') or r.get('error') or r.get('unsupported')}")
    return r["y"][:, 0], {k: v for k, v in r.items() if k != "y"}


def _record(env: dict, arrays: dict | None, out_dir, stem: str, ir=None, sr=None) -> dict:
    from . import core
    from .spectrum import _record_id, _write_artifacts
    d = Path(out_dir) if out_dir else core.CLIP_DIR / "artifacts"
    arts = _write_artifacts(arrays or {}, d, stem)
    if ir is not None:
        p = d / f"{stem}_ir.wav"
        arts.append({"name": "ir", "path": str(p), "sha256": S.write_wav(p, ir, sr),
                     "media_type": "audio/wav"})
    env["artifacts"] = arts
    volatile = {"clip_id", "path", "capture_clip", "stimulus_clip", "started_unix", "render_wall_s",
                "capture_latency_ms_reported", "capture_offset_samples", "timeline_offset_samples"}

    def strip(v):
        if isinstance(v, dict):
            return {k: strip(w) for k, w in v.items() if k not in volatile}
        return [strip(w) for w in v] if isinstance(v, list) else v
    env["record_id"] = _record_id(strip(env))
    return env


def _inputs(x, sr, clip_ids=(), sha=None):
    x32 = np.ascontiguousarray(np.asarray(x, np.float32))
    return {"clip_ids": [c for c in clip_ids if c], "sha256": sha or [hashlib.sha256(x32.tobytes()).hexdigest()],
            "rate": sr, "channels": 1, "duration_s": len(x32) / sr}


def _stem(tool, mode, key):
    return f"{tool}_{mode}_{hashlib.sha256(json.dumps(key, default=str, sort_keys=True).encode()).hexdigest()[:10]}"


# ---- measure_response -------------------------------------------------------------------------------------------

def _response_stimulus(mode, sr, sweep_s, level_dbfs, f1, f2, seconds, seed, jitter_s=0.0, noise_segment=True,
                       repeats=2):
    if mode == "sweep":
        return sweep_stimulus(sr, sweep_s, level_dbfs, f1, f2, jitter_s=jitter_s, noise_segment=noise_segment,
                              repeats=repeats)
    if mode == "noise":
        return noise_stimulus(sr, seconds, level_dbfs, seed)
    if mode == "impulse":
        return impulse_stimulus(sr, seconds, level_dbfs if level_dbfs is not None else 0.0)
    raise MeasureError("program mode needs input=<clip of programme material>")


def _plugin_matrix(pl, plugin, mode, matrix, params, sweep_s, level_dbfs, f1, f2, seconds, seed, variable_seed,
                   expect_delay_s, allow_protected, timeout_s):
    """Per-cell response (this tool) + the section 4 block-matrix verdicts (delegated to render_plugin matrix)."""
    from . import render as R
    cells = R.reduced_cells() if matrix == "reduced" else R.full_cells()
    by_rate: dict[int, list] = {}
    for b, r in cells:
        by_rate.setdefault(r, []).append(b)
    out = []
    for r, blocks in by_rate.items():
        x, meta = _response_stimulus(mode, r, sweep_s, level_dbfs, f1, f2, seconds, seed, noise_segment=False,
                                     repeats=1)
        rs = R.render_many(pl, r, x[:, None], [{"block": b, "seed": variable_seed, "params": params}
                                               for b in [R.REF_BLOCK] + blocks], timeout_s)
        if not rs[0].get("ok"):
            out += [{"cell": f"{b}@{r}", "outcome": rs[0].get("outcome") or "error"} for b in blocks]
            continue
        ref = analyze_response(mode, x, rs[0]["y"][:, 0], r, meta)
        ref_rows = {q["fc_hz"]: q["mag_db"] for q in ref["result"]["third_octave"]}
        for b, res in zip(blocks, rs[1:]):
            cell = {"cell": f"{b}@{r}", "block": b, "rate": r}
            if not res.get("ok"):
                cell.update({"outcome": res.get("outcome") or "error", "flags": [res.get("outcome") or "error"]})
                out.append(cell)
                continue
            y = res["y"][:, 0]
            flags = []
            if not np.all(np.isfinite(y)):
                cell.update({"flags": ["nan_or_inf"], "latency_ms": None})
                out.append(cell)
                continue
            m = analyze_response(mode, x, y, r, meta)
            lat, lat_ref = m["result"]["latency_samples"], ref["result"]["latency_samples"]
            if abs(lat - lat_ref) > R.LATENCY_TOL_SAMPLES or res["latency_s"] != rs[0]["latency_s"]:
                flags.append("block_dependent_latency")
            diff = [{"fc_hz": q["fc_hz"], "diff_db": round(q["mag_db"] - ref_rows[q["fc_hz"]], 4)}
                    for q in m["result"]["third_octave"] if q["fc_hz"] in ref_rows]
            cell.update({"latency_samples": lat, "latency_ms": m["result"]["latency_ms"],
                         "reported_latency_s": res["latency_s"],
                         "response_diff_db_vs_4096": diff,
                         "max_abs_diff_db": max((abs(d["diff_db"]) for d in diff), default=None),
                         "flags": flags,
                         "note": "magnitude difference is alignment-free; a block_dependent_latency cell's null "
                                 "verdict comes from the unaligned residual of the block matrix"})
            out.append(cell)
    bm = R._render_plugin(plugin, "matrix", params=params, matrix=matrix, variable_seed=variable_seed,
                          expect_delay_s=expect_delay_s, allow_protected=allow_protected, timeout_s=timeout_s)["result"]
    verd = {c["cell"]: c for c in bm["cells"]}
    for c in out:
        v = verd.get(c["cell"], {})
        # aligned_residual_db_re_signal is present only on a lag-flagged cell; None there = bit-identical once aligned
        c["matrix"] = {k: v[k] for k in ("chunking", "residual_db_re_signal", "aligned_residual_db_re_signal",
                                         "residual_class", "lag_vs_reference_samples", "flags", "outcome") if k in v}
        for f in v.get("flags") or []:
            if f not in c.setdefault("flags", []):
                c["flags"].append(f)
    flags = {}
    for c in out:
        for f in c.get("flags", []):
            flags.setdefault(f, []).append(c["cell"])
    return {"cells": out, "flags": flags, "floors": bm["floors"], "classifier_rule": bm["classifier_rule"],
            "rule": "per cell: this tool's response at that block/rate vs the 4096-block render at the same rate "
                    "(dB per third octave); verdicts (chunking residual vs run-to-run floor, unaligned; residual "
                    "class; latency flags) delegated to render_plugin matrix (spec section 4)"}


def measure_response(mode: str = "sweep", dut: str = "clips", input: str | None = None, output: str | None = None,
                     plugin: str | None = None, params: dict | None = None, rate: int = 48000, block: int | str = 512,
                     matrix: str = "none", level_dbfs: float = -20.0, sweep_s: float = 4.0, f1: float = 20.0,
                     f2: float | None = None, seconds: float = 10.0, seed: int = 0, nperseg: int | None = None,
                     device: str = LOOPBACK_DEVICE, variable_seed: int = 1, expect_delay_s: float = 0.0,
                     allow_protected: bool = False, timeout_s: float = 300, out_dir: str | None = None) -> dict:
    if mode not in RESPONSE_MODES:
        raise MeasureError(f"mode must be one of {', '.join(RESPONSE_MODES)}")
    if dut not in DUTS:
        raise MeasureError(f"dut must be one of {', '.join(DUTS)}")
    conditions = {"dut": dut}
    extra_nm = []
    clip_ids, sha = [], None
    if dut == "stimulus":
        x, meta = _response_stimulus(mode, rate, sweep_s, level_dbfs, f1, f2, seconds, seed)
        st = _write_clip(x, rate, meta)
        return {"tool": "measure_response", "mode": mode, "version": VERSION, "stimulus": meta,
                "result": {"clip_id": st["clip_id"], "path": st["path"], "sha256": st["sha256"],
                           "next": "play it through the device, capture the output, then dut=clips input=<this "
                                   "clip_id> output=<captured clip>"}}
    if dut == "clips":
        if not input or not output:
            raise MeasureError("dut=clips needs input (stimulus clip) and output (the DUT's output clip)")
        x2, sr, sx = _read_clip(input)
        y2, sry, sy = _read_clip(output)
        if sr != sry:
            raise MeasureError(f"input {sr} Hz vs output {sry} Hz: clips are never resampled for a response")
        x, y = _mono(x2), _mono(y2)
        meta = _stimulus_meta(input) or ({"kind": "clip"} if mode != "sweep" else infer_sweep_meta(x, sr, f1, f2))
        if meta.get("kind") == "ess" and mode != "sweep":
            raise MeasureError("input is an earshot sweep: use mode=sweep")
        clip_ids, sha = [input, output], [sx, sy]
        conditions["note"] = "clip pair: channel 0 of each"
        extra_nm.append("buffer_size (a clip pair has no block axis)")
    else:
        sr = rate
        if mode == "program":
            if not input:
                raise MeasureError("program mode needs input=<clip of programme material>")
            x2, sr0, sx = _read_clip(input)
            if sr0 != rate:
                raise MeasureError(f"{input} is at {sr0} Hz: pass rate={sr0} (never resampled)")
            x, meta, clip_ids, sha = _mono(x2), {"kind": "clip", "clip": input}, [input], [sx]
        else:
            x, meta = _response_stimulus(mode, sr, sweep_s, level_dbfs, f1, f2, seconds, seed,
                                         jitter_s=0.0)
        if dut == "loopback":
            y, lb = _loopback(x, sr, device)
            conditions["loopback"] = lb
            extra_nm += ["buffer_size (a loopback has no block axis)",
                         "the loopback is the measurement floor, not a DUT accuracy proof",
                         "Bluetooth codec low-pass/resample paths (not in a virtual-device loop)"]
        else:
            if not plugin:
                raise MeasureError("dut=plugin needs plugin=<type:subtype:manufacturer or .component path>")
            from . import render as R
            pl = R.resolve_plugin(plugin, allow_protected)
            y, rmeta = _render(pl, x, sr, block, params, variable_seed, timeout_s)
            conditions.update({"host": "earshot-render (offline, float32)", "plugin": pl, "params": params or {},
                               "block": block, "rate": sr, "render": rmeta})
            if not np.all(np.isfinite(y)):
                raise MeasureError("plugin output carries NaN/Inf: no response (render_plugin flags nan_or_inf)")
    m = analyze_response(mode, x, y, sr, meta, nperseg=nperseg)
    res = m["result"]
    if dut == "plugin":
        rep = conditions["render"]["latency_s"]
        res["reported_latency"] = {"reported_ms": rep * 1000, "measured_ms": res["latency_ms"],
                                   "difference_samples": round(res["latency_samples"] - rep * sr - expect_delay_s * sr,
                                                               4)}
        if matrix in ("reduced", "full"):
            res["block_matrix"] = _plugin_matrix(pl, plugin, mode, matrix, params, sweep_s, level_dbfs, f1, f2,
                                                 seconds, seed, variable_seed, expect_delay_s, allow_protected,
                                                 timeout_s)
        else:
            extra_nm.append("buffer_size (matrix=none; pass matrix=reduced for the block matrix)")
    env = {"tool": "measure_response", "mode": mode, "version": VERSION,
           "inputs": _inputs(x, sr, clip_ids, sha), "stimulus": meta, "conditions": conditions,
           "params": m["params"], "result": res, "floor": m["floor"], "rule": RESPONSE_RULES[mode],
           "not_measured": COMMON_NOT_MEASURED + RESPONSE_NOT_MEASURED[mode] + m["not_measured"] + extra_nm}
    env["not_measured"] = list(dict.fromkeys(env["not_measured"]))
    stem = _stem("response", mode, [env["inputs"]["sha256"], dut, plugin, params, block, rate])
    return _record(env, m["arrays"], out_dir, stem, ir=m["ir"], sr=sr)


# ---- measure_distortion ---------------------------------------------------------------------------------------

def _distortion_stimulus(mode, sr, level_dbfs, freqs, seconds, sweep_s, f1, f2):
    if mode == "sweep_harmonics":
        return sweep_stimulus(sr, sweep_s, level_dbfs, f1, f2, repeats=1)
    if mode == "ccif" and sr < 96000:
        raise MeasureError("ccif needs >= 96 kHz (f1+f2 = 39 kHz must sit below Nyquist)")
    return tone_stimulus(mode, sr, level_dbfs, freqs, seconds)


def _tone_free(meta, sr):
    n = len(tone_stimulus(meta["mode"], sr, -20.0, meta["freqs_hz"], meta["seconds"])[0])
    return np.zeros(n)


def measure_distortion(mode: str = "thd", dut: str = "clips", output: str | None = None, input: str | None = None,
                       plugin: str | None = None, params: dict | None = None, rate: int = 48000,
                       block: int | str = 512, levels: list[float] | None = None, freqs: list[float] | None = None,
                       seconds: float = 2.0, sweep_s: float = 4.0, f1: float = 20.0, f2: float | None = None,
                       band_hz: list[float] | None = None, device: str = LOOPBACK_DEVICE, variable_seed: int = 1,
                       allow_protected: bool = False, timeout_s: float = 300, out_dir: str | None = None) -> dict:
    if mode not in DISTORTION_MODES:
        raise MeasureError(f"mode must be one of {', '.join(DISTORTION_MODES)}")
    if dut not in DUTS:
        raise MeasureError(f"dut must be one of {', '.join(DUTS)}")
    conditions = {"dut": dut}
    nm = COMMON_NOT_MEASURED + DISTORTION_NOT_MEASURED + [real_material(mode)]
    if dut == "stimulus":
        lv = (levels or [-20.0])[0]
        x, meta = _distortion_stimulus(mode, rate, lv, freqs, seconds, sweep_s, f1, f2)
        st = _write_clip(x, rate, meta)
        return {"tool": "measure_distortion", "mode": mode, "version": VERSION, "stimulus": meta,
                "result": {"clip_id": st["clip_id"], "path": st["path"], "sha256": st["sha256"]}}
    points, clip_ids, sha = [], [], None
    if dut == "clips":
        if not output:
            raise MeasureError("dut=clips needs output (the DUT's output clip)")
        y2, sr, sy = _read_clip(output)
        meta = (_stimulus_meta(input) if input else None) or _stimulus_meta(output)
        x = None
        if input:
            x2, srx, sx = _read_clip(input)
            x = _mono(x2)
            sha = [sx, sy]
        if meta is None:
            if mode == "sweep_harmonics":
                if x is None:
                    raise MeasureError("sweep_harmonics on clips needs input=<the sweep clip>")
                meta = infer_sweep_meta(x, sr, f1, f2)
            else:
                meta = {"kind": "tones", "mode": mode, "freqs_hz": list(freqs or TONE_DEFAULTS[mode]),
                        "settle_s": 0.0, "seconds": len(y2) / sr, "level_dbfs": None,
                        "note": "no earshot stimulus sidecar: the whole output clip is analysed"}
        elif meta.get("kind") == "tones":
            meta = {**meta, "freqs_hz": list(freqs or meta["freqs_hz"])}
        if mode == "ccif" and sr < 96000:
            raise MeasureError("ccif needs >= 96 kHz (f1+f2 = 39 kHz must sit below Nyquist)")
        r, floor = analyze_distortion(mode, _mono(y2), sr, meta, x=x, band_hz=band_hz)
        points.append({"level_dbfs": meta.get("level_dbfs"), **r})
        clip_ids = [input, output]
        sha = sha or [sy]
        xin = x if x is not None else _mono(y2)
        stim = meta
        nm.append("noise floor of the chain (a clip pair carries no tone-free render): THD+N is not split into THD and N")
    else:
        sr = rate
        levels = levels or [-60.0, -20.0, -1.0]
        stim = {"levels_dbfs": levels}
        pl = None
        if dut == "plugin":
            if not plugin:
                raise MeasureError("dut=plugin needs plugin=<type:subtype:manufacturer or .component path>")
            from . import render as R
            pl = R.resolve_plugin(plugin, allow_protected)
            conditions.update({"host": "earshot-render (offline, float32)", "plugin": pl, "params": params or {},
                               "block": block, "rate": sr})
        else:
            conditions["device"] = device
            nm += ["Bluetooth codec paths (not in a virtual-device loop)"]

        def run(x):
            if dut == "plugin":
                return _render(pl, x, sr, block, params, variable_seed, timeout_s)[0]
            y, lb = _loopback(x, sr, device)
            conditions.setdefault("loopback", []).append(lb)
            return y

        xin = None
        for lv in levels:
            x, meta = _distortion_stimulus(mode, sr, lv, freqs, seconds, sweep_s, f1, f2)
            xin = x if xin is None else xin
            y = run(x)
            if not np.all(np.isfinite(y)):
                points.append({"level_dbfs": lv, "error": "NaN/Inf in the DUT output"})
                continue
            r, floor = analyze_distortion(mode, y, sr, meta, x=x, band_hz=band_hz)
            pt = {"level_dbfs": lv, **r}
            if mode in ("thd", "thdn"):
                # chain floor: a tone-free run through the same chain, in the same band, re this point's fundamental
                yz = run(_tone_free(meta, sr))
                lo, hi = r["thdn_band_hz"]
                ms = _inband_ms(_analysis_part(yz, sr, meta), sr, lo, hi)
                N = float(np.sqrt(ms) / (r["fundamental_amplitude"] / np.sqrt(2)))
                pt["chain_noise_ratio"] = N
                pt["chain_noise_db"] = _db20(N)
                pt["chain_noise_rule"] = ("tone-free render/capture of the same chain, same band, re the fundamental "
                                          "rms; misses signal-dependent noise (dither, modulation noise)")
                pt["noise_dominated"] = bool(N >= r["thd_ratio"])
                if pt["noise_dominated"]:
                    pt["label"] = NOISE_ONLY_RULE
            points.append(pt)
        stim.update({k: v for k, v in meta.items() if k not in ("level_dbfs",)})
    res = {"points": points, "level_convention": "peak-sine dBFS (0 dBFS = full-scale sine peak; tones: peak of the sum)"}
    if mode in ("thd", "thdn"):
        res["curve"] = [{"level_dbfs": p["level_dbfs"], "thd_pct": p.get("thd_pct"), "thdn_pct": p.get("thdn_pct")}
                        for p in points]
    env = {"tool": "measure_distortion", "mode": mode, "version": VERSION,
           "inputs": _inputs(xin, sr, clip_ids, sha), "stimulus": stim, "conditions": conditions,
           "params": {"window": "blackmanharris", "lobe_bins": S.WINDOWS["blackmanharris"]["lobe_bins"],
                      "band_hz": band_hz, "level_convention": "peak"},
           "result": res,
           "floor": {"db": None, "rule": "per point: median periodogram bin outside the listed lines, as a main-lobe "
                                         "amplitude (floor_amplitude / over_floor_db); thd/thdn on a DUT also a "
                                         "tone-free chain run (chain_noise_db)"},
           "rule": DISTORTION_RULES[mode] + "; " + real_material(mode) + "; " + CONVERTER_LABEL,
           "not_measured": list(dict.fromkeys(nm))}
    stem = _stem("distortion", mode, [env["inputs"]["sha256"], dut, plugin, params, block, rate, levels])
    return _record(env, None, out_dir, stem)
