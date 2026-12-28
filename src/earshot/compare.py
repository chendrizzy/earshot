"""A/B comparison of two clips (or two time ranges of one clip): level, tone, width, dynamics, timing, polarity.

Each result reports its rule and its limits. Synthetic tests check the calculations; no audio corpus ships with the package.
"""
from __future__ import annotations

import hashlib
import json
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, welch

from .analysis import CORR_SIGN_MIN, _as_2d, _runs, crest_db, loudness  # analysis owns the one crest definition

BANDS_HZ = [(20, 60), (60, 250), (250, 500), (500, 2000), (2000, 4000), (4000, 6000), (6000, 20000)]
BAND_NAMES = ["sub", "bass", "low_mid", "mid", "upper_mid", "presence", "air"]
WIDTH_BANDS_HZ = {"low": (20, 200), "mid": (200, 2000), "high": (2000, 20000)}
# ISO third-octave centres; their median B-minus-A delta is the one broadband gain removed from bands_db, so a
# change confined to a few bands reads alone (a total-power reference spreads it as opposite moves everywhere).
THIRD_OCT_HZ = [25 * 2 ** (i / 3) for i in range(30)]  # 25 Hz .. 16 kHz
# A third-octave band joins that median only if it is within this of the loudest band on both sides; below it
# Ignore bands near the noise floor; encoded sources may contain little energy near Nyquist.
REF_FLOOR_DB = 60.0
# The spectrum alone cannot tell a broad EQ from (the complementary EQ + a gain), so the reference is chosen by
# evidence: no gain is removed (raw B-A) when at least REF_RUN adjacent third-octaves (one octave) are unchanged
# within REF_TOL_DB; otherwise the median third-octave delta is removed and named.
REF_TOL_DB, REF_RUN = 0.5, 3
# Loudness: "matched" only within 0.1 LU (A/B preference is biased by a few tenths of a dB even below the
# detection JND); 0.5 / 1.0 LU bound the detection JND (literature, UNVERIFIED; docs/research.md).
LU_MATCHED, LU_INAUDIBLE, LU_AUDIBLE = 0.1, 0.5, 1.0
CAPTURE_LU = 0.2  # tolerance for a capture's loudness versus its source
# Crest and loudness-range changes are reported as measurements, not quality verdicts.
DYN_DB = 1.0
WIDTH_DB = 1.0    # side/mid change for a wider/narrower line (no published threshold; docs/DESIGN.md)
# |aligned per-channel correlation| needed before offset and polarity are stated as facts.
MIN_SIMILARITY = 0.3
MAX_OFFSET_S = 0.5
SILENT_RMS = 1e-10  # -200 dBFS: below this a channel is silence (protocol)


def _db10(p: float) -> float | None:
    return float(10 * np.log10(p)) if p > 0 and np.isfinite(p) else None


def _r(v, n=2):
    return None if v is None or not np.isfinite(v) else round(float(v), n)


def _band_power(x: np.ndarray, sr: int, edges) -> np.ndarray:
    """Steady band LEVEL of a clip (dB, channel power summed, so anti-phase content cannot cancel first): the mean
    of Hann-windowed Welch segments. The taper hides the clip's start/end, which is what an excerpt needs: cut
    mid-waveform, its edges are a step whose broadband leakage scales with the low end, so a 6 dB bass boost on
    sub-heavy bass excerpts read +2.2..2.5 dB in the upper bands under the zero-padded estimator."""
    n = min(8192, len(x))
    f, p = welch(x, fs=sr, nperseg=n, axis=0)
    return _sum_bands(f, p, sr, edges)


def _band_energy(x: np.ndarray, sr: int, edges) -> np.ndarray:
    """Band ENERGY per sample of a whole signal, zero-extended (dB, channel-summed): every sample counts alike,
    the first and last included. For null residuals, whose error is bursty and sits at the edges (codec priming
    and tail); the Hann taper of _band_power would under-weight exactly that. Not for excerpt levels (see there)."""
    n = min(8192, len(x))
    hop = n - n * 3 // 4
    pad = n - hop  # zeros so every sample sits under the full overlapped-window stack: Hann^2 at 75% sums to a constant
    f, p = welch(np.pad(x, ((pad, pad), (0, 0))), fs=sr, nperseg=n, noverlap=n - hop, axis=0)
    p = p * (1 + (len(x) + 2 * pad - n) // hop) * hop / len(x)  # mean over segments -> sum, per sample: edges weigh like the interior
    return _sum_bands(f, p, sr, edges)


def _sum_bands(f, p, sr, edges) -> np.ndarray:
    p = p.sum(axis=1) * (f[1] - f[0])  # PSD x bin width: band power, so SILENT_DB below is a power level
    out = [p[(f >= lo) & (f < min(hi, sr / 2))].sum() for lo, hi in edges]
    return 10 * np.log10(np.maximum(out, 1e-30))


SILENT_DB = 20 * np.log10(SILENT_RMS)  # a band below this on either side is silence there: no band delta


def _bands(a, b, sr):
    """(bands_db, reference gain, reference kind): B minus A per named band, after removing the reference.
    A band silent on either side is None (no delta from silence); both sides silent overall: (None, None, None)."""
    if min(np.sqrt(np.mean(a * a)), np.sqrt(np.mean(b * b))) <= SILENT_RMS:
        return None, None, None
    nyq = sr / 2
    third = [(c * 2 ** -(1 / 6), c * 2 ** (1 / 6)) for c in THIRD_OCT_HZ if c * 2 ** (1 / 6) <= nyq]
    ta, tb = _band_power(a, sr, third), _band_power(b, sr, third)
    ok = (ta >= ta.max() - REF_FLOOR_DB) & (tb >= tb.max() - REF_FLOOR_DB) & (ta > SILENT_DB) & (tb > SILENT_DB)
    d3 = tb - ta
    run = max((int(e - s) for s, e in _runs(ok & (np.abs(d3) <= REF_TOL_DB))), default=0)
    if run >= REF_RUN or not ok.any():
        ref, kind = 0.0, "none"
    else:
        ref, kind = float(np.median(d3[ok])), "median"
    named = [(lo, hi) for lo, hi in BANDS_HZ if lo < nyq]
    pa, pb = _band_power(a, sr, named), _band_power(b, sr, named)
    return {n: round(float(y - x - ref), 2) if min(x, y) > SILENT_DB else None
            for n, x, y in zip(BAND_NAMES, pa, pb)}, ref, kind


def _width(x: np.ndarray, sr: int) -> dict | None:
    """Correlation, side/mid and mono fold-down loss of ch1/ch2, broadband and per band. None for mono."""
    if x.shape[1] < 2:
        return None

    x = x - x.mean(axis=0)  # as analysis.stereo: a DC offset otherwise reads as correlation

    def stats(l, r):
        el, er = float(np.sum(l * l)), float(np.sum(r * r))
        if el == 0 or er == 0:
            return {"correlation": None, "side_to_mid_db": None, "mono_sum_loss_db": None}
        em, es = float(np.sum((l + r) ** 2)) / 4, float(np.sum((l - r) ** 2)) / 4
        return {
            "correlation": round(float(np.sum(l * r) / np.sqrt(el * er)), 3),
            "side_to_mid_db": _r(_db10(es) - _db10(em)) if es > 0 and em > 0 else None,
            # dB lost by (L+R)/2 vs the mean channel level (analysis convention): 0 = mono, 3 = uncorrelated
            "mono_sum_loss_db": _r(-_db10(2 * em / (el + er))) if em > 0 else None,
        }

    out = stats(x[:, 0], x[:, 1])
    out["bands"] = {}
    for name, (lo, hi) in WIDTH_BANDS_HZ.items():
        if lo >= 0.45 * sr:
            continue
        sos = butter(4, [lo, min(hi, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
        y = sosfilt(sos, x[:, :2], axis=0)
        out["bands"][name] = stats(y[:, 0], y[:, 1])
    return out


DYN_KEYS = ("crest_db", "lra_lu", "plr_db", "short_term_max_lufs", "momentary_max_lufs")


def _align(a, b, sr):
    """Normalised cross-correlation per channel pair. Lag = argmax of the summed |r| (an inverted copy peaks
    negative) with a parabolic sub-sample fit; the per-channel correlation at that integer lag gives polarity
    (sign) and similarity (size). Plain, not GCC-PHAT: PHAT weights empty bins like full ones and can be unstable
    on sparse or bass-heavy material."""
    pairs = list(zip(a.T, b.T)) if a.shape[1] == b.shape[1] else [(a.mean(axis=1), b.mean(axis=1))]
    # a channel silent in both clips carries no evidence: it is left out (similarity None), not scored 0
    live = [max(np.sqrt(np.mean(x * x)), np.sqrt(np.mean(y * y))) > SILENT_RMS for x, y in pairs]
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    m = min(int(MAX_OFFSET_S * sr), n // 2 - 1)
    mag = np.zeros(2 * m + 1)
    for (x, y), on in zip(pairs, live):
        if not on:
            continue
        r = np.fft.irfft(np.conj(np.fft.rfft(x, n)) * np.fft.rfft(y, n), n)
        mag += np.abs(np.concatenate([r[-m:], r[: m + 1]])) / (np.sqrt(np.sum(x * x) * np.sum(y * y)) + 1e-30)
    k = int(np.argmax(mag))  # lags -m..+m
    frac = 0.0
    if 0 < k < len(mag) - 1:
        den = mag[k - 1] - 2 * mag[k] + mag[k + 1]
        frac = 0.5 * (mag[k - 1] - mag[k + 1]) / den if den else 0.0
    sharp = float(mag[k]) / max(1, sum(live))  # normalised correlation at the peak, 0-1
    lag = k - m
    sim = []
    for (x, y), on in zip(pairs, live):
        if not on:
            sim.append(None)
            continue
        xs, ys = (x[: len(x) - lag], y[lag:]) if lag >= 0 else (x[-lag:], y[: len(y) + lag])
        L = min(len(xs), len(ys))
        xs, ys = xs[:L], ys[:L]
        den = np.sqrt(np.sum(xs * xs) * np.sum(ys * ys))
        sim.append(float(np.sum(xs * ys) / den) if den > 0 else 0.0)
    return (lag + frac) / sr, min(1.0, sharp), sim, len(pairs) == 1 and a.shape[1] > 1


def resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Band-limited polyphase resample of the whole clip (one stateful pass, no per-chunk edges)."""
    g = gcd(int(sr_from), int(sr_to))
    return resample_poly(x, int(sr_to) // g, int(sr_from) // g, axis=0)


# ---- null test (compare(null=True)) --------------------------------------------------------------------------
NULL_CURVE_S = 0.1     # residual level curve resolution
NULL_CURVE_MAX = 600   # longer curves (> 60 s) go to an artifact file, not the reply
NULL_WIN_S = 1.0       # windowed offset-vs-time
NULL_SEARCH = 8        # samples searched around the global integer alignment per window
NULL_RULE = ("null: integer-lag alignment (_align, plain normalised cross-correlation), one least-squares gain over "
             "all channels, subtract. Synthetic tests cover gain, additive noise, fractional delay and codec round trips.")
NULL_NOT_MEASURED = [
    "fractional delay is not removed: a sub-sample offset stays in both residuals (subsample_floor_db_below_a says "
    "how much of the residual it explains)",
    "per-channel gain or polarity (one gain over all channels; a single-channel flip shows as residual)",
    "time-varying gain; time-varying delay only as offset_vs_time (1 s windows, +-8 samples)",
    "raw residual PSD curves without an artifact directory (the MCP/CLI path writes them as the psd artifact)",
    "perceived difference: a residual level is a measurement, not a listening verdict",
]


def _delay_floor(x: np.ndarray, sr: int, d: float) -> float | None:
    """Residual (dB below x) that a pure delay error of d samples leaves: sum |X|^2 4 sin^2(pi f d / sr) / sum |X|^2."""
    if d == 0:
        return None
    X = np.abs(np.fft.rfft(x, axis=0)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)[:, None]
    e = float(np.sum(X))
    return _db10(float(np.sum(X * 4 * np.sin(np.pi * f * d / sr) ** 2)) / e) if e > 0 else None


def _offsets(xa, xb, sr, lag):
    """Per NULL_WIN_S window of the aligned pair: local offset (samples, parabolic peak of the channel-summed
    cross-correlation within +-NULL_SEARCH), added to the global integer lag. None where a side is silent or the
    window does not correlate (|r| < MIN_SIMILARITY)."""
    w, k = int(NULL_WIN_S * sr), NULL_SEARCH
    out = []
    for i in range(0, len(xa) - w + 1, w):
        a, b = xa[i + k:i + w - k], xb[i:i + w]
        ea, eb = float(np.sum(a * a)), float(np.sum(b * b))
        if min(np.sqrt(ea / a.size), np.sqrt(eb / b.size)) <= SILENT_RMS:
            out.append({"t_s": round(i / sr, 3), "offset_samples": None})
            continue
        r = np.array([np.sum(a * b[j:j + len(a)]) for j in range(2 * k + 1)]) / np.sqrt(ea * eb)
        m = np.abs(r)
        j = int(np.argmax(m))
        if m[j] < MIN_SIMILARITY:
            out.append({"t_s": round(i / sr, 3), "offset_samples": None})
            continue
        frac = 0.0
        if 0 < j < 2 * k:
            den = m[j - 1] - 2 * m[j] + m[j + 1]
            frac = 0.5 * (m[j - 1] - m[j + 1]) / den if den else 0.0
        out.append({"t_s": round(i / sr, 3), "offset_samples": round(lag + j - k + frac, 3)})
    return out


def _curve(x, sr):
    n = int(NULL_CURVE_S * sr)
    return [_r(_db10(float(np.mean(x[i:i + n] ** 2)))) for i in range(0, len(x) - n + 1, n)]


def null_test(a, b, sr: int, capture: bool = False, resampled: bool = False, artifact_dir=None) -> dict:
    """B minus A after alignment and one LS gain. Returns the FITTED residual (B - g*A) and the UNFITTED residual
    (B - A, integer-aligned only, no gain and no polarity correction) as dBFS and dB below A, a 100 ms level curve,
    third-octave residual-minus-A bands (Welch, channel power), fitted gain/delay and offset-vs-time. Verdicts use the
    unfitted residual. Captures are not sample-exact (~1 sample wander): their residual is labelled an alignment
    floor, not a true null. Refused below MIN_SIMILARITY or when channel counts differ."""
    a, b = _as_2d(np.asarray(a, dtype=np.float64)), _as_2d(np.asarray(b, dtype=np.float64))
    base = {"mode": "null", "rule": NULL_RULE, "not_measured": NULL_NOT_MEASURED}
    if a.shape[1] != b.shape[1]:
        return {**base, "ok": False, "refused": f"channel counts differ ({a.shape[1]} vs {b.shape[1]}): no null"}
    off, sharp, sim, _ = _align(a, b, sr)
    live = [s for s in sim if s is not None]
    if not live or min(abs(s) for s in live) < MIN_SIMILARITY:
        return {**base, "ok": False, "refused": f"A and B are not the same material (aligned correlation "
                f"{[None if s is None else round(s, 3) for s in sim]}, |r| below {MIN_SIMILARITY}): no null"}
    lag = int(round(off * sr))  # positive = B later
    xa, xb = (a[:len(a) - lag], b[lag:]) if lag >= 0 else (a[-lag:], b[:len(b) + lag])
    n = min(len(xa), len(xb))
    xa, xb = xa[:n], xb[:n]
    ea = float(np.sum(xa * xa))
    g = float(np.sum(xa * xb)) / ea
    res = {"unfitted": xb - xa, "fitted": xb - g * xa}

    def level(r):
        p = float(np.mean(r * r))
        return {"dbfs": _r(_db10(p)), "db_below_a": _r(_db10(float(np.sum(r * r)) / ea))}

    nyq = sr / 2
    edges = [(c * 2 ** (-1 / 6), c * 2 ** (1 / 6)) for c in THIRD_OCT_HZ if c * 2 ** (1 / 6) <= nyq]
    pa = _band_energy(xa, sr, edges)  # residual and A on the same every-sample basis
    bands = []
    for c, (lo, hi), p in zip([c for c in THIRD_OCT_HZ if c * 2 ** (1 / 6) <= nyq], edges, pa):
        bands.append({"fc_hz": round(c, 1), "a_db": _r(p) if p > SILENT_DB else None})
    for kind, r in res.items():
        for row, p, q in zip(bands, pa, _band_energy(r, sr, edges)):
            row[f"{kind}_minus_a_db"] = _r(q - p) if p > SILENT_DB and q > SILENT_DB else None
    offs = _offsets(xa, xb, sr, lag)
    ov = [o["offset_samples"] for o in offs if o["offset_samples"] is not None]
    sub = off * sr - lag
    wander = (max(ov) - min(ov)) if ov else 0.0
    curves = {"a_dbfs": _curve(xa, sr), "unfitted_dbfs": _curve(res["unfitted"], sr), "fitted_dbfs": _curve(res["fitted"], sr)}
    artifacts = []

    def artifact(name, obj):
        data = json.dumps(obj).encode()
        h = hashlib.sha256(data).hexdigest()
        path = Path(artifact_dir) / f"null_{name}_{h[:12]}.json"
        path.write_bytes(data)
        artifacts.append({"name": name, "path": str(path), "sha256": h, "media_type": "application/json"})

    if artifact_dir is not None:  # raw curves stay out of the reply (context safety)
        Path(artifact_dir).mkdir(parents=True, exist_ok=True)
        seg = min(8192, n)
        psd = {k: welch(x, fs=sr, nperseg=seg, axis=0)[1].sum(axis=1).tolist()
               for k, x in (("a", xa), ("unfitted", res["unfitted"]), ("fitted", res["fitted"]))}
        artifact("psd", {"f_hz": np.fft.rfftfreq(seg, 1 / sr).tolist(), "nperseg": seg, "window": "hann",
                         "units": "power/Hz summed over channels", **psd})
        if len(curves["a_dbfs"]) > NULL_CURVE_MAX:
            artifact("level_curve", {"hop_s": NULL_CURVE_S, **curves})
            curves = None
    out = {
        **base, "ok": True,
        "kind": ("capture: alignment floor, not a true null" if capture else "offline: valid null"),
        "unfitted": level(res["unfitted"]), "fitted": level(res["fitted"]),
        "fitted_gain": round(g, 9), "fitted_gain_db": _r(20 * np.log10(abs(g)), 6) if g else None,
        "fitted_polarity": "inverted" if g < 0 else "normal",
        "fitted_delay_samples": round(off * sr, 3), "lag_samples": lag, "fractional_delay_removed": False,
        "overlap_s": round(n / sr, 3),
        "subsample_floor_db_below_a": _r(_delay_floor(xa, sr, abs(sub) + (wander if capture else 0.0))),
        "offset_vs_time": offs, "offset_wander_samples": round(wander, 3),
        "bands": bands, "level_curve": curves, "level_curve_hop_s": NULL_CURVE_S, "artifacts": artifacts,
        "resampled": resampled,
    }
    u, f = out["unfitted"], out["fitted"]
    txt = lambda v: "digital silence" if v["db_below_a"] is None else f"{v['db_below_a']:.1f} dB below A ({v['dbfs']:.1f} dBFS)"  # noqa: E731
    v = (f"unfitted residual (B - A, lag {lag} samples) {txt(u)}; fitted (gain {out['fitted_gain_db']:+.4f} dB, "
         f"{out['fitted_polarity']}) {txt(f)}")
    if capture:
        v = ("capture null: alignment floor, not a true null (captures wander ~1 sample, here "
             f"{wander:.2f}): " + v + (f"; a delay error of that size alone leaves {out['subsample_floor_db_below_a']} dB"
                                       if out["subsample_floor_db_below_a"] is not None else ""))
    if resampled:
        v += "; resampled, so not null-test grade"
    out["verdict"] = v
    return out


def _mix_label(m: dict | None) -> str:
    if m and m.get("downmixed_from"):
        cd = m.get("channels_dropped")
        return f"a mixdown of {m['downmixed_from']} channels ({'unknown' if cd is None else cd} dropped)"
    if m and m.get("upmixed_from"):  # a 1-ch output folded up to the stereo mixdown: the fold gain is not reported
        return f"an upmix of {m['upmixed_from']} channel(s)"
    if m and "downmixed_from" not in m:  # capture metadata without the label: unknown, not "not a mixdown"
        return "of unknown mixdown (its capture metadata has no downmixed_from)"
    return "not a mixdown"


def compare(a: np.ndarray, b: np.ndarray, sr: int, sr_b: int | None = None, resample_to: int | None = None,
            same_capture: bool | None = None, layout: str | None = None,
            mixdown: tuple[dict | None, dict | None] = (None, None), null: bool = False, capture: bool = False,
            artifact_dir=None) -> dict:
    """B relative to A. sr_b: B's rate when it differs from A's; then resample_to must be given (opt-in,
    labelled) or this refuses. same_capture: True when A and B are ranges of one capture, False for two
    captures (adds the capture-error note), None when unknown. layout: BS.1770 channel layout for loudness
    (analysis.loudness). mixdown: each side's capture label {downmixed_from, channels_dropped} (None = not a
    mixdown); a mixdown has an unknown gain, so across differently-mixed sides no level verdict is given.

    offset_ms: positive = B is later than A (B's content arrives offset_ms after A's).
    null: add `null` (null_test on the same, possibly resampled, arrays); capture labels it an alignment floor."""
    a, b = _as_2d(a), _as_2d(b)
    sr_b = sr if sr_b is None else sr_b
    resampled = None
    if sr_b != sr or (resample_to and resample_to != sr):
        if not resample_to:
            raise ValueError(f"sample rates differ ({sr} vs {sr_b}); pass resample_to to resample explicitly")
        method = "scipy.signal.resample_poly (polyphase FIR, Kaiser beta 5, whole clip)"
        resampled = [{"side": side, "from": int(r), "to": int(resample_to), "method": method}
                     for side, r in (("a", sr), ("b", sr_b)) if r != resample_to]
        a = resample(a, sr, resample_to) if sr != resample_to else a
        b = resample(b, sr_b, resample_to) if sr_b != resample_to else b
        sr = int(resample_to)

    # analysis.loudness raises ValueError for a layout that does not fit; same for both sides
    la, lb = loudness(a, sr, layout), loudness(b, sr, layout)
    fin = lambda v: v is not None and np.isfinite(v)  # noqa: E731
    mix_a, mix_b = (_mix_label(m) for m in mixdown)
    level_refused = mix_a != mix_b
    for lo, lab in ((la, mix_a), (lb, mix_b)):  # always explicit: true only on a side known not to be a mix
        lo["absolute_level_valid"] = lab == "not a mixdown"
    ia, ib = la.get("integrated_lufs"), lb.get("integrated_lufs")
    d_lu = ib - ia if fin(ia) and fin(ib) and not level_refused else None
    tpa, tpb = la.get("true_peak_dbtp"), lb.get("true_peak_dbtp")
    d_tp = tpb - tpa if fin(tpa) and fin(tpb) and not level_refused else None
    ca, cb = crest_db(a), crest_db(b)
    va, vb = {**{k: la.get(k) for k in DYN_KEYS[1:]}, "crest_db": ca}, {**{k: lb.get(k) for k in DYN_KEYS[1:]}, "crest_db": cb}
    d_dyn = {k: _r(vb[k] - va[k]) if fin(va[k]) and fin(vb[k]) else None for k in DYN_KEYS}
    if level_refused:
        d_dyn["plr_db"] = None  # PLR is gain-free, but true peak and LUFS of a mixdown are not the source's
    wa, wb = _width(a, sr), _width(b, sr)
    bands, ref_gain, ref_kind = _bands(a, b, sr)
    off, sharp, sim, downmixed = _align(a, b, sr)
    live = [s for s in sim if s is not None]
    similar = bool(live) and all(abs(s) >= MIN_SIMILARITY for s in live)
    verdict, notes = [], []

    # 1. level: always lead with the match gain, unless the two sides went through different mixdowns
    if level_refused:
        verdict.append(f"level not compared: A is {mix_a}, B is {mix_b}; a mixdown's gain is unknown (a 16 ch device "
                       "was measured 18 dB low), so a LUFS or true-peak difference would not be the source's. "
                       "Capture both sides through the same path to compare level")
    elif d_lu is not None:
        adj = "louder" if d_lu > 0 else "quieter"
        lead = f"match_gain_db_for_b {-d_lu:+.2f} dB"
        if abs(d_lu) < LU_MATCHED:
            verdict.append(f"{lead}: loudness matched within {LU_MATCHED} LU (B {d_lu:+.2f} LU)")
        elif abs(d_lu) < LU_INAUDIBLE:
            verdict.append(f"{lead}: B {d_lu:+.2f} LU, below the detection threshold but not matched; "
                           "apply it before judging tone or width")
        elif abs(d_lu) < LU_AUDIBLE:
            verdict.append(f"{lead}: B is {abs(d_lu):.2f} LU {adj}, borderline audible; apply it before judging")
        else:
            verdict.append(f"{lead}: B is {abs(d_lu):.2f} LU {adj}, audible level difference; "
                           "apply it before judging")
        if a.shape[1] != b.shape[1]:  # BS.1770 sums channel power: the same signal as dual-mono reads +3.01 LU
            verdict[-1] += (f" (channel counts differ, A {a.shape[1]} ch, B {b.shape[1]} ch: loudness is BS.1770, "
                            "which sums channel power, so the same signal as dual-mono reads +3.01 LU above mono; "
                            "this is part of the difference)")
        if same_capture is not True and abs(d_lu) < 2 * CAPTURE_LU:
            who = "A and B are different captures" if same_capture is False else "if A and B are different captures"
            notes.append(f"{who}: each capture's loudness can be off by ~{CAPTURE_LU} LU, so B {d_lu:+.2f} LU is "
                         "within capture error; compare two ranges of one capture, or offline bounces")
        if mix_a != "not a mixdown":
            notes.append(f"both sides are {mix_a}: the level difference holds (same path), absolute levels "
                         "(LUFS, dBFS, true peak) are not the source's")
    else:
        verdict.append("loudness not comparable (one side is silent or shorter than 0.4 s)")

    # 2. polarity (leads the verdict when it fires); only channels with signal count
    pol = None
    names = ["L", "R"] if len(sim) == 2 else [f"ch{i + 1}" for i in range(len(sim))]  # L/R only for a stereo pair
    if similar:
        inv = {i: s < 0 for i, s in enumerate(sim) if s is not None}
        if all(inv.values()):
            pol = "inverted"
        elif not any(inv.values()):
            pol = "normal"
        else:
            pol = ", ".join(f"{names[i]} inverted" for i, v in inv.items() if v)
        if pol != "normal":
            verdict.insert(0, f"B is polarity-{pol} relative to A")
    single_flip = pol not in (None, "normal", "inverted")
    silent = [names[i] if len(sim) > 1 else "the channel" for i, s in enumerate(sim) if s is None]
    if silent and not downmixed:
        notes.append(f"{', '.join(silent)} silent in A and B: left out of similarity, offset and polarity"
                     + ("; stereo facts use the first two channels, so pass channels= (0-based) to compare the "
                        "channels with signal" if len(sim) > 2 else ""))

    # 3. dynamics. Crest and LRA, not PLR: K-weighting discounts bass. EQ can also reshape peaks, so the line
    # says so when the tone changed too.
    big = [f"{nm} {d:+.1f} dB" for nm, d in (bands or {}).items() if d is not None and abs(d) >= 1]
    eq_too = "; tone changed too, so EQ can account for part of it" if big else ""
    for key, label, unit in (("crest_db", "crest factor", "dB"), ("lra_lu", "loudness range", "LU")):
        v = d_dyn[key]
        if v is not None and abs(v) >= DYN_DB:
            what = ("lower (limiting, clipping, saturation or compression)" if v < 0 else "higher (more dynamic)")
            verdict.append(f"B {label} {v:+.1f} {unit}: {what}{eq_too}")

    # 4. width: never from non-finite numbers, a one-channel polarity flip, or a correlation sign inside the noise
    width_delta = None
    if wa and wb:
        keys = ("correlation", "side_to_mid_db", "mono_sum_loss_db")

        def dd(x, y, k):
            return _r(y[k] - x[k], 3 if k == "correlation" else 2) if x[k] is not None and y[k] is not None else None

        width_delta = {k: dd(wa, wb, k) for k in keys}
        width_delta["bands"] = {nm: {k: dd(wa["bands"][nm], wb["bands"][nm], k) for k in keys}
                                for nm in wb["bands"] if nm in wa["bands"]}
        ca_, cb_ = ({nm: s["correlation"] for nm, s in w["bands"].items()} for w in (wa, wb))
        flips = [nm for nm in width_delta["bands"] if ca_[nm] is not None and cb_[nm] is not None
                 and min(ca_[nm], cb_[nm]) <= -CORR_SIGN_MIN and max(ca_[nm], cb_[nm]) >= CORR_SIGN_MIN]
        wide = {nm: v["side_to_mid_db"] for nm, v in width_delta["bands"].items()
                if v["side_to_mid_db"] is not None and abs(v["side_to_mid_db"]) >= WIDTH_DB}
        if single_flip:
            pass  # the width change is the polarity flip reported above
        elif flips:
            verdict.append("B phase change, correlation changes sign in " + ", ".join(
                f"{nm} ({ca_[nm]:+.2f} -> {cb_[nm]:+.2f})" for nm in flips) + "; check mono compatibility")
        elif wide:  # per band: broadband side/mid is bass-dominated (a mono bass boost read as "narrower")
            verdict.append("B width differs (side/mid): " + ", ".join(
                f"{nm} {'wider' if d > 0 else 'narrower'} {d:+.1f} dB" for nm, d in wide.items())
                + ("; tone changed too, so EQ on mono or side content can account for it" if big else ""))
        for side, w in (("A", wa), ("B", wb)):
            heavy = [nm for nm, s in w["bands"].items()
                     if s["correlation"] is not None and s["correlation"] <= -CORR_SIGN_MIN]
            if heavy:
                loss = ", ".join(f"{nm} {w['bands'][nm]['mono_sum_loss_db']} dB"
                                 if w["bands"][nm]["mono_sum_loss_db"] is not None else f"{nm} cancels fully"
                                 for nm in heavy)
                notes.append(f"{side} is side-heavy (correlation <= -{CORR_SIGN_MIN}) in {', '.join(heavy)}: an L+R "
                             f"mono fold-down loses more than uncorrelated content would (mono_sum_loss_db {loss}; "
                             "0 = mono, 3 = uncorrelated, ~4 at -0.2 with equal channel levels). "
                             "Bands and loudness here use channel power and do not cancel.")

    # 5. tone
    if big:
        ref_txt = (f" (after removing a broadband {ref_gain:+.1f} dB: no octave is unchanged, so this cannot be told "
                   "from a broad EQ with no gain change; bands_db + band_reference_gain_db is the raw change)"
                   if ref_kind == "median" and abs(ref_gain) >= 0.05 else "")
        verdict.append("tonal balance differs: " + ", ".join(big) + ref_txt)

    if bands is None:
        notes.append("tonal balance not compared: one side is silent (below -200 dBFS)")
    elif None in bands.values():
        notes.append("bands silent on one side have no band delta (null): " + ", ".join(
            nm for nm, d in bands.items() if d is None))
    if not similar:
        shown = ", ".join("silent" if s is None else f"{s:+.2f}" for s in sim)
        notes.append(f"A and B are not the same material (aligned correlation {shown}, "
                     f"|r| below {MIN_SIMILARITY}): offset and polarity are not reported")
    if downmixed:
        notes.append("channel counts differ: offset and polarity measured on the channel mean")
    if resampled:
        sides = ", ".join(f"{x['side']} from {x['from']}" for x in resampled)
        notes.append(f"resampled to {sr} Hz on request ({sides}; {resampled[0]['method']}); not null-test grade")

    out = {
        "a": {"loudness": la, "crest_db": ca, "stereo": wa, "mixdown": mix_a},
        "b": {"loudness": lb, "crest_db": cb, "stereo": wb, "mixdown": mix_b},
        "level_comparable": not level_refused,
        "delta": {
            "loudness_lu": _r(d_lu),
            "true_peak_db": _r(d_tp),
            "dynamics": d_dyn,
            "stereo": width_delta,
            "bands_db": bands,
            "band_reference_gain_db": _r(ref_gain),
            "band_reference": ref_kind,
        },
        "match_gain_db_for_b": _r(-d_lu) if d_lu is not None else None,
        "polarity": pol,
        "similarity": [None if s is None else round(s, 3) for s in sim],
        "offset_ms": round(off * 1000, 3) if similar else None,
        "offset_confidence": round(sharp, 2),
        "resampled": resampled,
        "verdict": verdict,
        "notes": notes + [
            "bands_db = B minus A per band (channel power). band_reference 'none': at least one octave of "
            "third-octave bands is unchanged within 0.5 dB, so no gain is removed and bands_db is the raw change. "
            "'median': every octave moved, so the median third-octave difference (band_reference_gain_db) is "
            "removed as a broadband gain; a broad EQ plus a gain cannot be told from the complementary EQ, so "
            "read bands_db + band_reference_gain_db as the raw change.",
            "offset_ms: positive = B is later than A. It is content alignment (cross-correlation per channel, "
            "+-500 ms); for two separate live captures it reflects when each capture started, not plugin latency.",
            "crest_db: per channel, sample peak over RMS with DC removed from both, the max over channels. "
            "lra_lu, plr_db, short_term_max_lufs and momentary_max_lufs are analysis.loudness facts (in loudness).",
        ],
    }
    if null:
        out["null"] = null_test(a, b, sr, capture=capture, resampled=bool(resampled), artifact_dir=artifact_dir)
    return out
