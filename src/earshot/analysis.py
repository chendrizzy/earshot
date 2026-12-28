"""Measured facts from a clip: loudness, peaks, clipping, clicks, dropouts, DC, stereo width and phase.

Every detector reports its rule and calibration material so a caller knows what "none found" means;
analyze() also lists what is NOT measured (distortion, aliasing, ...), so an absent fact never reads as clean.
Input: float array, shape (frames,) or (frames, channels), full scale = 1.0.
"""
from __future__ import annotations

import numpy as np
import pyloudnorm as pyln
from scipy.signal import correlate, resample_poly

# Detector settings (reported back in every result).
# Clicks are candidate transients, not confirmed faults. Periodicity and local context help reject musical attacks.
CLIP_LEVEL = 0.999          # |x| at or above this counts as "at full scale" (a fact, not a clipping verdict)
CLIP_MIN_RUN = 3            # >= 3 bit-identical samples = a plateau
# A clipping candidate uses a full-scale plateau, its length and its edge steps; it is not a sound-quality verdict.
CLIP_FLAT_MIN = 0.1         # -20 dBFS: plateaus quieter than this are not judged (quantised quiet crests)
CLIP_EDGE_STEPS = 8.0
CLICK_K = 8.0               # LPC residual must exceed K x local residual RMS
CLICK_LOCAL_S = 0.005       # local RMS window each side
CLICK_GAP_S = 0.001         # excluded around the sample (click ringing)
CLICK_LPC_ORDER = 16
CLICK_BLOCK_S = 0.0107      # ~512 frames at 48k; short blocks stay stationary
CLICK_PITCH_WIN_S = 0.050   # +-50 ms around a spike: 3 periods of the lowest pitch (30 Hz)
CLICK_PITCH_MIN_HZ, CLICK_PITCH_MAX_HZ = 30.0, 2000.0
CLICK_PITCH_MIN_R = 0.5     # normalised autocorrelation at the period: below = not periodic
CLICK_PITCH_TOL = 0.02      # +-2 % of the period (vibrato, non-integer periods)
CLICK_PITCH_MULTIPLES = 2   # also 2 periods away: detuned unison saws can line up every 2nd cycle
CLICK_REPEAT_FRAC = 0.5     # a spike this big one period away = the waveform's own edge
DROPOUT_FLOOR = 10 ** (-80 / 20)   # |x - DC| below -80 dBFS = "no signal"
DROPOUT_MIN_S = 0.0005      # 0.5 ms: under one 32-frame buffer at 48 kHz
DROPOUT_EDGE_S = 0.001      # the 1 ms next to the gap ...
DROPOUT_ABRUPT_DB = 20.0    # ... is within 20 dB of the 50 ms around it on BOTH sides: a cut, not a fade
DROPOUT_CONTEXT_S = 0.050
DROPOUT_CONTEXT_DB = -50.0  # both neighbours must be louder than this
JUMP_WINDOW_S = 1.5         # compare this much audio before vs after each point
JUMP_HOP_S = 0.05
# A correlation sign is a fact (side-heavy, phase change) only beyond +-0.2. This avoids phase claims from small,
# uncorrelated differences; callers should inspect the band context before treating a negative value as a fault.
CORR_SIGN_MIN = 0.2
STEREO_PHASE_WARN = -CORR_SIGN_MIN  # one rule with compare: a negative correlation is a phase fact only from -0.2


DB_FLOOR = 1e-10  # -200 dBFS: below this a level is float noise (a DC of 1e-17 is not -329 dBFS), reported as null


def _db(x: float) -> float:
    return float(20 * np.log10(x)) if x > DB_FLOOR else float("-inf")


def _db_arr(x: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return 20 * np.log10(x)


def _as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x[:, None] if x.ndim == 1 else x


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end_exclusive) of each True run."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


# BS.1770-4 channel weights for declared layouts; with no layout every channel weighs 1 (an interface's
# inputs 3-5 are just more inputs, not surrounds). LFE is excluded (weight 0).
LAYOUT_WEIGHTS = {
    "mono": [1.0], "stereo": [1.0, 1.0],
    "5.0": [1.0, 1.0, 1.0, 1.41, 1.41],                       # L R C Ls Rs
    "5.1": [1.0, 1.0, 1.0, 0.0, 1.41, 1.41],                  # L R C LFE Ls Rs
    # BS.1770-4: +1.5 dB only for 60-120 deg (side surrounds); rear surrounds at 135-150 deg weigh 1.0.
    "7.1": [1.0, 1.0, 1.0, 0.0, 1.41, 1.41, 1.0, 1.0],        # L R C LFE Lss Rss Lrs Rrs
}
TP_OVERSAMPLE = 4
TP_HALF = 10 * TP_OVERSAMPLE  # resample_poly's default filter half-length (output samples)


def _k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    """K-weighted copy (BS.1770 pre-filter + RLB), filtered along time for every channel."""
    from scipy.signal import lfilter

    y = x
    for f in pyln.Meter(sr)._filters.values():  # pyloudnorm's coefficients; its own apply_filter runs on axis -1
        y = f.passband_gain * lfilter(f.b, f.a, y, axis=0)
    return y


def _weights(n_ch: int, layout: str | None) -> tuple[np.ndarray, str]:
    if layout is not None:
        w = LAYOUT_WEIGHTS.get(layout)
        if w is None or len(w) != n_ch:
            raise ValueError(f"layout {layout!r} does not fit {n_ch} channels (known: {sorted(LAYOUT_WEIGHTS)})")
        return np.array(w), layout
    return np.ones(n_ch), ("unit weights (no layout declared)" if n_ch > 2 else "stereo" if n_ch == 2 else "mono")


def _block_lufs(p: np.ndarray, sr: int, block_s: float, hop_s: float) -> np.ndarray:
    """Loudness of every block_s window every hop_s from weighted K-power p (per frame)."""
    c = np.concatenate([[0.0], np.cumsum(p)])
    w, h = int(round(block_s * sr)), int(round(hop_s * sr))
    if len(p) < w:
        return np.array([])
    st = np.arange(0, len(p) - w + 1, h)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -0.691 + 10 * np.log10(np.maximum(c[st + w] - c[st], 0) / w)


def _gated_mean(l: np.ndarray, rel_lu: float) -> tuple[float, np.ndarray]:
    """BS.1770 / Tech 3342 gating: -70 LUFS absolute, then rel_lu below the power mean of what passed."""
    g = l[l >= -70]
    if not len(g):
        return float("-inf"), g
    rel = 10 * np.log10(np.mean(10 ** (g / 10))) + rel_lu
    g = g[g > rel]
    return (float(10 * np.log10(np.mean(10 ** (g / 10)))) if len(g) else float("-inf")), g


def _true_peak(x: np.ndarray) -> tuple[np.ndarray, int]:
    """Per-channel 4x true peak and the number of inter-sample overs (runs above 0 dBTP).

    The first and last TP_HALF oversampled points depend on the zero padding outside the clip (a clip cut
    mid-waveform rings there), so they are not used; the sample peak bounds the edges instead.
    """
    tp, overs = np.abs(x).max(axis=0), 0
    if len(x) > 4 * TP_HALF:
        y = np.abs(resample_poly(x, TP_OVERSAMPLE, 1, axis=0))[TP_HALF:-TP_HALF]
        tp = np.maximum(tp, y.max(axis=0))
        overs = sum(len(_runs(y[:, c] > 1.0)) for c in range(y.shape[1]))
    return tp, overs


def loudness(x: np.ndarray, sr: int, layout: str | None = None) -> dict:
    """Integrated loudness (BS.1770-4), true peak, momentary/short-term max, LRA (EBU Tech 3342), PLR."""
    x = _as_2d(x)
    w, wname = _weights(x.shape[1], layout)
    k = _k_weight(x, sr)
    p = (k * k) @ w
    blocks = _block_lufs(p, sr, 0.4, 0.1)
    integrated, _ = _gated_mean(blocks, -10.0)
    short = _block_lufs(p, sr, 3.0, 0.1)
    _, st_gated = _gated_mean(short, -20.0)
    lra = float(np.percentile(st_gated, 95) - np.percentile(st_gated, 10)) if len(st_gated) else None
    tp, overs = _true_peak(x)
    tp_db = _db(float(tp.max()))
    r = lambda v: round(v, 2) if v is not None and np.isfinite(v) else None
    return {
        "integrated_lufs": round(integrated, 2),  # -inf (null in JSON) = silent or shorter than 0.4 s
        "momentary_max_lufs": r(float(blocks.max())) if len(blocks) else None,
        "short_term_max_lufs": r(float(short.max())) if len(short) else None,
        "lra_lu": r(lra),
        "sample_peak_dbfs": round(_db(float(np.max(np.abs(x)))), 2),
        "true_peak_dbtp": round(tp_db, 2),
        "true_peak_overs": int(overs),
        "plr_db": r(tp_db - integrated) if np.isfinite(integrated) else None,
        "channel_weights": wname,
        "rule": "BS.1770-4 gated integrated loudness; momentary 400 ms / short-term 3 s max; LRA per EBU Tech 3342 "
                "(3 s blocks, -20 LU relative gate, P95-P10; null under 3 s); true peak 4x oversampled (can "
                "under-read by ~0.1 dB at 44.1/48 kHz; clip edges bounded by the sample peak); overs = runs above "
                "0 dBTP; PLR = true peak - integrated.",
    }


def _k_weighted_power(x: np.ndarray, sr: int) -> np.ndarray:
    """Per-frame K-weighted power summed over channels (BS.1770, all channel weights 1)."""
    y = _k_weight(x, sr)
    return np.sum(y * y, axis=1)


def loudness_jumps(x: np.ndarray, sr: int, top: int = 3) -> dict:
    """Largest level steps: K-weighted loudness of JUMP_WINDOW_S before vs after each point.

    Long windows average over beats, so a drum pattern does not read as a jump.
    """
    x = _as_2d(x)
    win, hop = int(JUMP_WINDOW_S * sr), int(JUMP_HOP_S * sr)
    if len(x) < 2 * win:
        return {"window_s": JUMP_WINDOW_S, "largest_steps": [], "note": f"clip shorter than {2*JUMP_WINDOW_S:g} s"}
    c = np.concatenate([[0.0], np.cumsum(_k_weighted_power(x, sr))])

    def lufs(a, b):
        p = (c[b] - c[a]) / (b - a)
        return -0.691 + 10 * np.log10(p) if p > 0 else -np.inf

    steps = []
    for n in range(win, len(x) - win + 1, hop):
        a, b = lufs(n - win, n), lufs(n, n + win)
        if a > -70 and b > -70:  # BS.1770 absolute gate
            steps.append((abs(b - a), b - a, n / sr))
    steps.sort(reverse=True)
    picked: list[tuple] = []
    for st in steps:  # top steps at least one window apart
        if all(abs(st[2] - p[2]) >= JUMP_WINDOW_S for p in picked):
            picked.append(st)
        if len(picked) == top:
            break
    return {
        "window_s": JUMP_WINDOW_S,
        "largest_steps": [{"at_s": round(t, 2), "delta_lu": round(float(d), 2)} for _, d, t in picked],
    }


CLIP_GRAIN_WIN_S = 0.050    # the grain is read from +-50 ms around each plateau: a limiter's gain moves slower


def _quant_step(a: np.ndarray) -> float:
    """The material's fixed-point grain, else 0 (float material).

    16/24-bit files: the exact grid. Off that grid, a fixed-point source after a gain change (a fader, a limiter's
    slow gain) is still a lattice of gain x LSB: every gap between distinct values is a whole multiple (within 1 %)
    of the smallest one, once gaps of a few float32 steps (rounding of the gain itself) are set aside. So the edge
    test does not change when the material is scaled."""
    for bits in (16, 24):
        g = a * 2.0 ** (bits - 1)
        if np.array_equal(g, np.round(g)):
            return 2.0 ** -(bits - 1)
    d = np.diff(np.unique(a).astype(np.float64))
    d = d[d > 4 * float(np.spacing(np.float32(np.abs(a).max())))]
    if len(d) < 16:
        return 0.0
    g = float(d.min())
    one = np.abs(d / g - 1) < 0.01
    g = float(d[one].mean())  # mean of the one-grain gaps: float32 rounding averages out
    r = d / g
    return g if np.all(np.abs(r - np.round(r)) < 0.01) else 0.0


def _flat_tops(a: np.ndarray, sr: int) -> list[tuple[int, int, float]]:
    """(start, end_exclusive, |level|) of each clip plateau in one channel.

    A plateau is >= CLIP_MIN_RUN bit-identical samples at a local extreme of |x|, at |x| >= CLIP_FLAT_MIN,
    entered and left by a step >= CLIP_EDGE_STEPS x the material's quantisation step. A smooth crest can
    repeat a value for a few samples only within one or two steps of it; a clipped waveform arrives steeply.
    """
    w = int(CLIP_GRAIN_WIN_S * sr)
    same = np.concatenate([[False], a[1:] == a[:-1]])
    out = []
    for s, e in _runs(same):
        s -= 1  # the run marks repeats; the plateau starts one sample earlier
        v = abs(float(a[s]))
        if e - s < CLIP_MIN_RUN or s < 1 or e >= len(a) or v < CLIP_FLAT_MIN:
            continue
        before, after = abs(float(a[s - 1])), abs(float(a[e]))
        grid = _quant_step(a[max(0, s - w): e + w])
        q = max(grid, float(np.spacing(np.float32(v))))  # float material: one float32 step at this level
        if v - before >= CLIP_EDGE_STEPS * q and v - after >= CLIP_EDGE_STEPS * q:
            out.append((int(s), int(e), v))
    return out


def _clip_stats(events: list[dict]) -> dict:
    """The clipping summary from its events (also re-run after capture holes are masked out)."""
    lv = [round(e["level_dbfs"], 1) for e in events]
    common = [float(v) for v, _ in sorted(zip(*np.unique(lv, return_counts=True)), key=lambda t: -t[1])[:3]] if lv else []
    return {
        "clipped_runs": len(events),
        "clipped_samples": int(sum(e["samples"] for e in events)),
        "first_at_s": [e["at_s"] for e in events[:10]],
        "flat_top_levels_dbfs": common,  # most frequent plateau levels: < 0 dBFS = clipped, then turned down
        "channels": sorted({e["channel"] for e in events}),
    }


def clipping(x: np.ndarray, sr: int, max_report: int = 10) -> dict:
    """Clipping as flat tops at ANY level (a clip that was later turned down is still flat), reported with
    their level; and, as separate facts, samples at or over full scale (a hot float signal is not clipped)."""
    x = _as_2d(x)
    runs = sorted((s, e, c) for c in range(x.shape[1]) for s, e, _ in _flat_tops(x[:, c], sr))
    hot = np.any(np.abs(x) >= CLIP_LEVEL, axis=1)
    fs_runs = [(s, e) for s, e in _runs(hot) if e - s >= CLIP_MIN_RUN]
    events = [{"at_s": round(s / sr, 4), "length_ms": round((e - s) / sr * 1000, 3), "samples": int(e - s),
               "channel": int(c), "level_dbfs": round(_db(abs(float(x[s, c]))), 2)} for s, e, c in runs]
    return {
        **_clip_stats(events),
        "events": events[:max_report],
        "at_full_scale_runs": len(fs_runs),  # >= 3 samples at |x| >= 0.999: near full scale, NOT proof of clipping
        "over_full_scale_samples": int(np.sum(np.abs(x) > 1.0)),  # float overs: clip on fixed-point export
        "rule": f"flat top = >= {CLIP_MIN_RUN} bit-identical samples at a local extreme, |x| >= {_db(CLIP_FLAT_MIN):.0f} "
                f"dBFS, entered and left by >= {CLIP_EDGE_STEPS:g} quantisation steps (the grain is measured within +-50 ms, so a gain change does not alter the verdict). Not detected: clipping below -20 dBFS, clipping later filtered/resampled (no longer "
                "flat), clipping that barely grazes its level (edge step < the threshold). at_full_scale_runs is "
                "the old 0.999 proximity count and is not a clipping verdict.",
    }


def _levinson(r: np.ndarray, order: int) -> np.ndarray:
    """Batched Levinson-Durbin: rows of autocorrelation r[:, 0..order] -> predictor coefficients."""
    r = r.copy()
    r[:, 0] = r[:, 0] * (1.0 + 1e-6) + 1e-20  # tiny ridge keeps pure tones and silence stable
    a = np.zeros((len(r), order))
    err = r[:, 0].copy()
    for i in range(order):
        acc = r[:, i + 1] - np.sum(a[:, :i] * r[:, i:0:-1], axis=1) if i else r[:, 1].copy()
        k = acc / err
        a_prev = a[:, :i].copy()
        a[:, i] = k
        if i:
            a[:, :i] = a_prev - k[:, None] * a_prev[:, ::-1]
        err = err * (1.0 - k * k)
    return a


def _local_rms(res: np.ndarray, w: int, g: int) -> np.ndarray:
    """Larger of the residual RMS over [n-w, n-g) and over (n+g, n+w]: the neighbourhood without the event."""
    e = np.concatenate([[0.0], np.cumsum(res * res)])
    n = np.arange(len(res))
    lo_a, lo_b = np.clip(n - w, 0, len(res)), np.clip(n - g, 0, len(res))
    hi_a, hi_b = np.clip(n + g + 1, 0, len(res)), np.clip(n + w + 1, 0, len(res))
    floor = 1e-7  # ~ -140 dBFS: keeps pure digital silence from dividing by zero
    # The louder side, not the pooled mean: an attack's noisy after-side must not dilute its neighbourhood.
    before = (e[lo_b] - e[lo_a]) / np.maximum(lo_b - lo_a, 1)
    after = (e[hi_b] - e[hi_a]) / np.maximum(hi_b - hi_a, 1)
    return np.sqrt(np.maximum(before, after)) + floor


def _click_order(sr: int) -> int:
    """LPC order covering ~333 us at any rate (16 at 48 kHz), so the predictor sees the same time span."""
    return int(np.clip(round(CLICK_LPC_ORDER * sr / 48000), 8, 64))


def _lpc_residual(ch: np.ndarray, sr: int) -> np.ndarray:
    """Short-term LPC residual (~0.33 ms predictor, ~10.7 ms blocks) of one channel: the signal whitened, so
    what is left is what a short predictor cannot model (spikes, and echoes longer than the predictor)."""
    blk = int(CLICK_BLOCK_S * sr)
    hop = blk // 2
    q = hop // 2
    order = _click_order(sr)
    res_full = np.zeros_like(ch)
    if len(ch) < blk:
        return res_full
    # One residual for the whole channel: each half-overlapped block fills its middle
    # half, so every sample has full LPC history and the local RMS sees both sides.
    frames = np.lib.stride_tricks.sliding_window_view(ch, blk)[::hop]
    frames = frames - frames.mean(axis=1, keepdims=True)
    spec = np.fft.rfft(frames, 2 * blk, axis=1)
    acf = np.fft.irfft(spec * np.conj(spec), axis=1)[:, : order + 1]  # batched autocorrelation
    coef = _levinson(acf, order)  # (blocks, order), all blocks at once
    res = frames.copy()
    for k in range(1, order + 1):  # residual e[n] = x[n] - sum a_k x[n-k]
        res[:, k:] -= coef[:, k - 1 : k] * frames[:, :-k]
    res[:, :order] = 0.0  # warm-up samples have no full history
    res[acf[:, 0] <= 1e-12] = 0.0    # silent blocks
    for j, st in enumerate(range(0, len(ch) - blk + 1, hop)):
        a = 0 if st == 0 else q
        b = blk if st + blk + hop > len(ch) else q + hop
        res_full[st + a : st + b] = res[j, a:b]
    return res_full


def _click_score(ch: np.ndarray, sr: int) -> np.ndarray:
    """Per-sample |LPC residual| / local residual RMS for one channel (0 where not scored)."""
    res_full = _lpc_residual(ch, sr)
    if len(ch) < int(CLICK_BLOCK_S * sr):
        return res_full
    score = np.abs(res_full) / _local_rms(res_full, int(CLICK_LOCAL_S * sr), int(CLICK_GAP_S * sr))
    edge = int(CLICK_LOCAL_S * sr)  # no neighbourhood on one side: clip edges are not scored
    score[:edge] = 0.0
    score[len(ch) - edge:] = 0.0
    return score


def _period(ch: np.ndarray, n: int, sr: int) -> int | None:
    """Signal period (samples) around n from the normalised autocorrelation, or None if not periodic."""
    w = int(CLICK_PITCH_WIN_S * sr)
    lo, hi = max(2, int(sr / CLICK_PITCH_MAX_HZ)), int(sr / CLICK_PITCH_MIN_HZ)
    a = int(np.clip(n - w, 0, max(0, len(ch) - 2 * w)))  # near a clip edge, slide the window inside
    b = min(len(ch), a + 2 * w)
    seg = ch[a:b] - np.mean(ch[a:b])
    if len(seg) < 3 * hi:
        return None
    r = np.fft.irfft(np.abs(np.fft.rfft(seg, 2 * len(seg))) ** 2)[: 2 * hi + 1]
    if r[0] <= 0:
        return None
    r = r / r[0] * len(seg) / (len(seg) - np.arange(2 * hi + 1))  # unbiased: long lags are not penalised
    rr = r[lo : hi + 2]
    peaks = np.flatnonzero((rr[1:-1] >= rr[:-2]) & (rr[1:-1] >= rr[2:])) + 1  # local maxima only
    if not len(peaks):
        return None
    best = float(rr[peaks].max())
    if best < CLICK_PITCH_MIN_R:
        return None
    k = lo + int(peaks[rr[peaks] >= 0.9 * best][0])  # the first strong peak: the fundamental, not 2-3 periods
    # Periodic = it repeats for more than one cycle. A click and its echo also correlate at their spacing,
    # but not at twice it.
    return k if r[k] >= CLICK_PITCH_MIN_R and r[2 * k] >= CLICK_PITCH_MIN_R else None


def _repeats_at_period(ch: np.ndarray, score: np.ndarray, n: int, sr: int) -> bool:
    """True if the spike at n has a like spike one signal period before or after: the waveform's own
    discontinuity (saw reset, glottal pulse, clipped guitar edge), not a one-off click.

    ch must have the spikes themselves interpolated out (_despiked): the period is the waveform's, so a
    train of clicks (a buffer-boundary glitch every 512 frames) cannot make its own period and hide itself."""
    p = _period(ch, n, sr)
    if p is None:
        return False
    for k in range(1, CLICK_PITCH_MULTIPLES + 1):  # unison/detuned voices can line up only every 2nd period
        tol = max(2, int(CLICK_PITCH_TOL * k * p))
        for m in (n - k * p, n + k * p):
            a, b = max(0, m - tol), min(len(score), m + tol + 1)
            if b > a and float(score[a:b].max()) >= CLICK_REPEAT_FRAC * score[n]:
                return True
    return False


def _despiked(ch: np.ndarray, spikes: np.ndarray) -> np.ndarray:
    """ch with every sample within 2 of a spike replaced by the line across it."""
    bad = np.convolve(spikes, np.ones(5), "same") > 0
    if not bad.any() or bad.all():
        return ch
    i = np.arange(len(ch))
    out = ch.copy()
    out[bad] = np.interp(i[bad], i[~bad], ch[~bad])
    return out


CLICK_TRAIN_TOL = 2         # frames: a train's members sit on k x period + phase within this
CLICK_TRAIN_MIN = 4
# A longer train grid can match rhythm, so only buffer-sized runs count as capture faults.
CLICK_TRAIN_BUFFER_MAX = 4096


def _train(pos: np.ndarray) -> dict | None:
    """A regular grid in the click positions (frames): the most common interval N, and the clicks on one phase
    of it. Buffer-boundary glitches land every N frames even when some are hidden under loud attacks."""
    if len(pos) < CLICK_TRAIN_MIN:
        return None
    t = CLICK_TRAIN_TOL

    def within(v, ref):  # how many of sorted ref lie within +-t of each v
        return np.searchsorted(ref, v + t, "right") - np.searchsorted(ref, v - t, "left")

    d = np.diff(pos)
    ds = np.sort(d)
    near = within(d, ds)
    if near.max() < CLICK_TRAIN_MIN - 1:
        return None
    # rounded mean of the matching intervals: a detection jitter of +-1 frame averages out (int(median) of an
    # even count such as 23999 and 24000 truncated a 24000-frame beat grid to 23999)
    N = int(np.rint(np.mean(d[np.abs(d - d[int(np.argmax(near))]) <= t])))
    ph = np.sort(pos % N)
    wrap = np.concatenate([ph - N, ph, ph + N])  # the phase is circular
    hits = within(ph, wrap)
    best, on = int(ph[int(np.argmax(hits))]), int(hits.max())
    if on < max(CLICK_TRAIN_MIN, len(pos) / 2):
        return None
    return {"period_frames": N, "count": on, "phase_frames": best}


def clicks(x: np.ndarray, sr: int, max_report: int = 20, mask_period_s: float | None = None) -> dict:
    """Impulsive discontinuities: LPC prediction residual far above its local level.

    Tones are predictable, so their residual is tiny; noisy sounds (drums, cymbals)
    raise the residual for many ms, so the local RMS rises with them. A click or a
    sample step is a single-sample spike in the residual, far above both sides.
    Spikes that repeat one signal period away are the waveform's own edges and are dropped.
    Detection limit: a click must exceed CLICK_K x the local residual RMS, so the same
    click is easier to find in tonal passages than under cymbals or noise.
    """
    x = _as_2d(x)
    events: dict[int, float] = {}
    periodic = 0
    for c in range(x.shape[1]):
        ch = x[:, c]
        score = _click_score(ch, sr)
        cand = np.flatnonzero(score > CLICK_K)
        clean = _despiked(ch, score > CLICK_K)
        # local maxima only (a click rings for a sample or two)
        for n in cand:
            n = int(n)
            if score[n] < score[max(0, n - 2): n + 3].max():
                continue
            if _repeats_at_period(clean, score, n, sr):
                periodic += 1
                continue
            events[n] = max(events.get(n, 0.0), float(score[n]))
    # Merge hits within 2 ms into one event (a click rings for a few samples).
    merged: list[tuple[int, float]] = []
    gap = int(0.002 * sr)
    for n in sorted(events):
        if merged and n - merged[-1][0] <= gap:
            if events[n] > merged[-1][1]:
                merged[-1] = (merged[-1][0], events[n])
        else:
            merged.append((n, events[n]))
    times = np.array([n / sr for n, _ in merged])
    out = {}
    if mask_period_s and len(times):
        # Expected clicks (e.g. the test signal's own click train) sit on one grid: k * period + phase.
        tol = 0.002
        r = np.mod(times, mask_period_s)
        dist = lambda ph: np.abs((r - ph + mask_period_s / 2) % mask_period_s - mask_period_s / 2)
        # Several trains may share the period (dry clicks + a delayed copy): mask every phase that holds
        # at least a third of the clip's grid slots.
        need = max(3, int(len(x) / sr / mask_period_s / 3))
        on_grid, phases = np.zeros(len(times), bool), []
        while True:
            free = r[~on_grid]
            if not len(free):
                break
            ph = max(free, key=lambda p: int(np.sum((dist(p) <= tol) & ~on_grid)))
            hit = (dist(ph) <= tol) & ~on_grid
            if hit.sum() < need:
                break
            on_grid |= hit
            phases.append(round(float(ph), 4))
        merged = [m for m, g in zip(merged, on_grid) if not g]
        out["expected"] = {"count": int(on_grid.sum()), "period_s": mask_period_s, "phases_s": phases}
    else:
        tr = _train(np.array([n for n, _ in merged]))
        if tr:
            out["train"] = {**tr, "period_s": round(tr["period_frames"] / sr, 6)}
            buf = tr["period_frames"] <= CLICK_TRAIN_BUFFER_MAX
            out["train"]["buffer_sized"] = buf
            out["note"] = (f"{tr['count']} of the clicks form a regular train every {tr['period_frames']} frames "
                           f"({tr['period_frames'] / sr:.4f} s): " + (
                               "the signature of a buffer underrun or boundary glitch (the period is then the IO "
                               "buffer size), unless the program itself clicks at that rate (pass mask_click_period_s)"
                               if buf else "longer than any IO buffer: the program's own clicks on its beat or a test "
                               "signal's train (pass mask_click_period_s), or a slow periodic glitch"))
    return {
        "count": len(merged),
        "events": [{"at_s": round(n / sr, 4), "strength": round(v, 1)} for n, v in merged[:max_report]],
        "periodic_rejected": periodic,
        **out,
        "count_meaning": "impulsive events (spikes in the prediction residual), NOT confirmed faults: many are "
                         "musical attacks. Read a nonzero count as a list of places to listen; a 'train' (clicks on "
                         "one frame grid) is the strong fault signature.",
        "rule": f"LPC({_click_order(sr)}, ~0.33 ms) residual > {CLICK_K:g} x the louder side's residual RMS within "
        f"±{CLICK_LOCAL_S*1000:g} ms; spikes with a like spike (>= {CLICK_REPEAT_FRAC:g} x) 1-{CLICK_PITCH_MULTIPLES} "
        "periods of the waveform (measured with the spikes interpolated out, so a click train cannot supply its "
        "own period) away are the waveform's own edges (periodic_rejected); first/last "
        f"{CLICK_LOCAL_S*1000:g} ms not scored. train = >= {CLICK_TRAIN_MIN} and >= half the clicks on one grid of "
        f"N frames +-{CLICK_TRAIN_TOL} (buffer-boundary glitches; planted 1-sample trains are tested; "
        f"buffer-sized events are capped at {CLICK_TRAIN_BUFFER_MAX} frames). A click no larger than the waveform's "
        "own per-cycle edges (a saw's reset) is "
        "masked by them.",
    }


def _rms_db(v: np.ndarray) -> float:
    return _db(float(np.sqrt(np.mean(v * v)))) if len(v) else float("-inf")


def dropouts(x: np.ndarray, sr: int, max_report: int = 20) -> dict:
    """Holes on ANY channel: a stretch at the channel's DC level (digital zero after DC removal) or holding
    one value, cut abruptly out of loud audio. Musical silences fade into the gap; holes are cut."""
    x = _as_2d(x)
    ctx, edge = int(DROPOUT_CONTEXT_S * sr), max(2, int(DROPOUT_EDGE_S * sr))
    min_len = max(2, int(round(DROPOUT_MIN_S * sr)))
    found = []
    for c in range(x.shape[1]):
        a = x[:, c] - x[:, c].mean()
        held = np.concatenate([[False], a[1:] == a[:-1]])
        quiet = np.abs(a) < DROPOUT_FLOOR
        for s, e in _runs(quiet | held):
            if held[s] and not quiet[s]:
                s -= 1  # a held run starts one sample before its first repeat
            if e - s < min_len or s < ctx or e + ctx > len(a):
                continue
            if not quiet[s] and abs(a[s]) > abs(a[s - 1]) and abs(a[s]) > abs(a[e]):
                continue  # a held value at a local extreme is a flat top: clipping() reports it
            before, after = _rms_db(a[s - ctx : s]), _rms_db(a[e : e + ctx])
            if before <= DROPOUT_CONTEXT_DB or after <= DROPOUT_CONTEXT_DB:
                continue
            cut_in, cut_out = _rms_db(a[s - edge : s]) - before, _rms_db(a[e : e + edge]) - after
            if cut_in > -DROPOUT_ABRUPT_DB and cut_out > -DROPOUT_ABRUPT_DB:  # one cut edge only: +27 false alarms on saw synths
                found.append({"at_s": round(s / sr, 4), "length_ms": round((e - s) / sr * 1000, 3), "channel": c,
                              "kind": "zero" if quiet[s] or x[s, c] == 0 else "held"})
    found.sort(key=lambda f: f["at_s"])
    events: list[dict] = []  # the same hole on several channels is one event
    for f in found:
        last = events[-1] if events else None
        if last and abs(f["at_s"] - last["at_s"]) < 0.0005 and f["kind"] == last["kind"]:
            last["channels"].append(f.pop("channel"))
        else:
            f["channels"] = [f.pop("channel")]
            events.append(f)
    return {
        "count": len(events),
        "events": events[:max_report],
        "rule": f">= {DROPOUT_MIN_S*1000:g} ms on any channel at its DC level (|x - mean| < -80 dBFS) or holding one "
                f"value, with {DROPOUT_CONTEXT_S*1000:g} ms neighbours above {DROPOUT_CONTEXT_DB:g} dBFS RMS and both "
                f"edges cut (the {DROPOUT_EDGE_S*1000:g} ms next to the gap within {DROPOUT_ABRUPT_DB:g} dB of its "
                "neighbourhood). Musical silences may fade in or out. Holes "
                "landing where the music itself is quiet, and repeated (stuttered) buffers, are not detected.",
    }


STEREO_BANDS_HZ = [("low", 0, 200), ("mid", 200, 2000), ("high", 2000, None)]


def _band(x: np.ndarray, sr: int, lo: float, hi: float | None) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    if lo <= 0:
        sos = butter(4, hi, "lowpass", fs=sr, output="sos")
    elif hi is None or hi >= sr / 2:
        sos = butter(4, lo, "highpass", fs=sr, output="sos")
    else:
        sos = butter(4, [lo, hi], "bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def _corr(l: np.ndarray, r: np.ndarray) -> float | None:
    el, er = float(np.dot(l, l)), float(np.dot(r, r))
    return round(float(np.dot(l, r) / np.sqrt(el * er)), 3) if el > 0 and er > 0 else None


def stereo(x: np.ndarray, sr: int | None = None, pair: tuple[int, int] = (0, 1)) -> dict | None:
    """Width and phase of the first two channels of x, after removing each channel's DC (a DC offset otherwise
    reads as correlation or anti-phase). With sr: per-band correlation (<200 Hz, 200-2k, >2k). pair names
    those two channels (0-based indices in the capture) in the notes. mono_sum_loss_db: positive = dB lost."""
    x = _as_2d(x)
    if x.shape[1] < 2:
        return None
    l, r = x[:, 0] - x[:, 0].mean(), x[:, 1] - x[:, 1].mean()
    el, er = float(np.sum(l * l)), float(np.sum(r * r))
    if el == 0 or er == 0:
        silent = [i for i, e in zip(pair, (el, er)) if e == 0]
        what = (f"both channels {pair[0]} and {pair[1]} are silent" if len(silent) == 2
                else f"channel {silent[0]} of the pair {pair[0]}-{pair[1]} is silent")
        return {"correlation": None, "side_to_mid_db": None, "balance_db": None, "mono_sum_loss_db": None,
                "channels": list(pair), "note": f"{what} (0-based indices): pass channels= to measure another pair"}
    corr = float(np.sum(l * r) / np.sqrt(el * er))
    mid, side = (l + r) / 2, (l - r) / 2
    em, es = float(np.sum(mid * mid)), float(np.sum(side * side))
    out = {
        "channels": list(pair),
        # +1 = mono, 0 = uncorrelated (wide), < 0 = phasey / out of phase
        "correlation": round(corr, 3),
        "side_to_mid_db": round(10 * np.log10(es / em), 2) if es > 0 and em > 0 else None,  # null: no side or no mid
        "balance_db": round(10 * np.log10(el / er), 2),  # + = left louder
        # how much quieter the mono fold-down (L+R)/2 is than the stereo average: 0 = mono, 3 = uncorrelated
        "mono_sum_loss_db": round(-10 * np.log10(em / ((el + er) / 2)), 2) if em > 0 else None,
    }
    if es == 0:
        out["note"] = "L = R: mono"
    elif em == 0:
        out["note"] = "L = -R: cancels completely in mono"
    if sr:
        lr = np.stack([l, r], axis=1)
        out["band_correlation"] = {}
        for name, lo, hi in STEREO_BANDS_HZ:
            if hi is not None and hi >= sr / 2:
                continue
            b = _band(lr, sr, lo, hi)
            out["band_correlation"][name] = _corr(b[:, 0], b[:, 1])
    warn = [k for k, v in [("broadband", out["correlation"])] + list(out.get("band_correlation", {}).items())
            if v is not None and v <= STEREO_PHASE_WARN]
    if warn:
        out["phase_warning"] = (f"correlation at or below {STEREO_PHASE_WARN:g} in {', '.join(warn)}: polarity or phase "
                                "problem, content cancels in mono")
    return out



# --- Flams: two onsets close together in one signal (e.g. dry + delayed copy of a transient)
ONSET_W_S = 0.001           # energy window before vs after each sample
ONSET_RISE_DB = 6.0         # onset = after/before energy rise of at least this
ONSET_CONTEXT_S = 0.030     # ... and a rise over the mean of the previous 30 ms ...
ONSET_CONTEXT_RISE_DB = 10.0  # ... of at least this (noise beds swell ~6 dB at random; attacks rise 15+)
ONSET_REFRACTORY_S = 0.005
ONSET_FLOOR_DB = -50.0      # ignore onsets quieter than this (dBFS, after-window RMS)
ONSET_HP_HZ = 1000.0        # high-pass: transients, not bass/tones
FLAM_MIN_S, FLAM_MAX_S = 0.0015, 0.050
# Audibility bands for an onset pair (literature defaults, UNVERIFIED; see docs/research.md):
# Under ~10 ms the sum of the two paths is a comb filter: notches every 1000/gap_ms Hz, the first at half that.
FLAM_BANDS_MS = [(2, "fused in time, comb-filtered (hollow/phasey tone)"), (10, "image shift / comb colouring"),
                 (20, "audible smear"), (float("inf"), "audible flam / echo")]
FLAM_COMB_MAX_MS = 10.0


def _onset_curves(x: np.ndarray, sr: int):
    """Per-sample (index n, 1 ms rise dB, 30 ms-context rise dB, level dBFS) on the HP signal."""
    from scipy.signal import butter, sosfilt

    x = _as_2d(x)
    y = sosfilt(butter(2, ONSET_HP_HZ, "highpass", fs=sr, output="sos"), x, axis=0)
    e = np.concatenate([[0.0], np.cumsum(np.sum(y * y, axis=1) / x.shape[1])])
    w = max(1, int(ONSET_W_S * sr))
    n = np.arange(w, len(x) - w)
    before = (e[n] - e[n - w]) / w
    after = (e[n + w] - e[n]) / w
    rise = 10 * np.log10((after + 1e-12) / (before + 1e-12))
    level = 10 * np.log10(after + 1e-12)
    cw = int(ONSET_CONTEXT_S * sr)
    ctx = (e[n] - e[np.maximum(n - cw, 0)]) / np.minimum(n, cw)  # beating/vibrato rises locally, not vs 30 ms
    ctx_rise = 10 * np.log10((after + 1e-12) / (ctx + 1e-12))
    return n, rise, ctx_rise, level


def _peak_after(rise: np.ndarray, i: int, w: int) -> int:
    """Index of the strongest rise within w samples from i: the attack's own time, for all onsets alike."""
    return i + int(np.argmax(rise[i : i + w + 1]))


def onsets(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Onset sample indices, their rise (dB) and level (dBFS), at ~0.1 ms resolution."""
    n, rise, ctx_rise, level = _onset_curves(x, sr)
    cand = np.flatnonzero((rise >= ONSET_RISE_DB) & (ctx_rise >= ONSET_CONTEXT_RISE_DB) & (level >= ONSET_FLOOR_DB))
    # One onset per attack: after one, ignore candidates for ONSET_REFRACTORY_S (flam gaps come from
    # the self-match in flams(), not from onset spacing).
    keep, last = [], -10**12
    ref = int(ONSET_REFRACTORY_S * sr)
    for i in cand:
        if n[i] - last >= ref:
            keep.append(i)
            last = n[i]
    w = max(1, int(ONSET_W_S * sr))
    keep = np.array([_peak_after(rise, i, w) for i in keep], dtype=int)
    return n[keep] if len(keep) else keep, rise[keep], level[keep]


FLAM_WIN_S = 0.030          # signal after each onset used for the self-match
FLAM_MIN_R = 0.2            # normalised self-match at the gap (equal copies give ~0.5)
FLAM_ISOLATION = 1.6        # peak must beat every other lag by this factor (rejects ringing/periodic)


def _flam_at(y: np.ndarray, o: int, sr: int) -> tuple[float, float] | None:
    """Delayed-copy search after onset o: (gap in samples, normalised match) or None."""
    w = int(FLAM_WIN_S * sr)
    lo, hi = int(FLAM_MIN_S * sr), int(FLAM_MAX_S * sr)
    a0 = max(0, o - int(0.001 * sr))
    if a0 + w + hi + 1 > len(y):
        return None
    ref = y[a0 : a0 + w]
    seg = y[a0 : a0 + w + hi]  # lags 0..hi
    num = correlate(seg, ref, "valid", method="fft")  # lag 0..hi
    e = np.concatenate([[0.0], np.cumsum(seg * seg)])
    den = np.sqrt(np.sum(ref * ref) * (e[w : w + hi + 1] - e[: hi + 1])) + 1e-20
    r = num / den
    k = lo + int(np.argmax(r[lo:]))
    if r[k] < FLAM_MIN_R:
        return None
    guard = max(2, int(0.0005 * sr))
    others = np.concatenate([r[lo : max(lo, k - guard)], r[k + guard + 1 :]])
    if len(others) and r[k] < FLAM_ISOLATION * np.max(np.abs(others)):
        return None
    frac = 0.0
    if 0 < k < len(r) - 1:
        den2 = r[k - 1] - 2 * r[k] + r[k + 1]
        frac = 0.5 * (r[k - 1] - r[k + 1]) / den2 if den2 else 0.0
    return k + frac, float(r[k])


FLAM_SECOND_BELOW_DB = 15.0  # second onset may be at most this much quieter than the first


def _second_onset(n, rise, level, i0: int, sr: int) -> int | None:
    """A second attack 1.5-50 ms after onset index i0 (1 ms rise only: it may sit on the first one's tail)."""
    lo, hi = int(FLAM_MIN_S * sr), int(FLAM_MAX_S * sr)
    seg = slice(i0 + lo, min(len(n), i0 + hi + 1))
    first_level = float(np.max(level[i0 : i0 + int(0.005 * sr)]))  # the attack's level, not its first instant
    ok = np.flatnonzero((rise[seg] >= ONSET_RISE_DB) & (level[seg] >= max(ONSET_FLOOR_DB, first_level - FLAM_SECOND_BELOW_DB)))
    if not len(ok):
        return None
    return _peak_after(rise, seg.start + int(ok[0]), max(1, int(ONSET_W_S * sr)))


def _refine_gap(env: np.ndarray, o: int, gap: float, sr: int) -> float:
    """Gap by matching the two attacks' 5 ms envelopes (+-1.5 ms around the coarse gap)."""
    a0, a1, d = o - int(0.001 * sr), o + int(0.004 * sr), int(0.0015 * sr)
    if a0 < 0 or a1 + int(gap) + d + 1 >= len(env):
        return gap
    a = env[a0:a1]
    ks = np.arange(int(gap) - d, int(gap) + d + 1)
    ks = ks[ks >= int(FLAM_MIN_S * sr)]
    r = np.array([np.dot(a, env[a0 + k : a1 + k]) / (np.linalg.norm(a) * np.linalg.norm(env[a0 + k : a1 + k]) + 1e-20) for k in ks])
    i = int(np.argmax(r))
    frac = 0.0
    if 0 < i < len(r) - 1:
        den = r[i - 1] - 2 * r[i] + r[i + 1]
        frac = 0.5 * (r[i - 1] - r[i + 1]) / den if den else 0.0
    return float(ks[i] + frac)


# Delayed copy (clip-level evidence for a flam / echo / comb): the whitened signal's autocorrelation has an
# isolated, non-periodic peak at the copy's lag. Sustained periodic notes can resemble a delayed copy, so the
# detector also checks peak isolation and periodicity.
COPY_BLOCK_S = 0.200        # autocorrelation per 200 ms block, each block normalised, then averaged
COPY_HP_HZ = 1000.0         # bass is too self-similar at 1.5-50 ms lags to whiten with a 0.33 ms predictor
COPY_MIN_R = 0.15           # mean normalised peak; a single copy g gives g/(1+g^2): 0.15 = a copy ~16 dB down
COPY_ISOLATION = 1.3        # peak / largest other lag in 1.5-50 ms
COPY_PERIODIC = 0.5         # a peak at 2x the lag above this share of it = the waveform's period, not a copy
COPY_LAG_TOL_S = 0.0005     # an onset pair within 0.5 ms of the copy's lag localises the copy
# A filtered copy can repeat each attack's envelope at one lag. Periodic notes and repeated musical hits can also match.
COPY_ENV_SHARE, COPY_ENV_MIN, COPY_ENV_TOL_S = 0.6, 6, 0.00025


def _copy_lag(x: np.ndarray, sr: int) -> dict | None:
    """Clip-level delayed copy: lag (samples, sub-sample) and strength, or None."""
    from scipy.signal import butter, sosfilt

    m = sosfilt(butter(2, COPY_HP_HZ, "highpass", fs=sr, output="sos"), np.mean(x, axis=1))
    e = _lpc_residual(m, sr)
    B, L = int(COPY_BLOCK_S * sr), int(2 * FLAM_MAX_S * sr)
    acc, nb = np.zeros(L + 1), 0
    for s in range(0, len(e) - B, B):
        r = np.fft.irfft(np.abs(np.fft.rfft(e[s : s + B], 2 * B)) ** 2)[: L + 1]
        if r[0] > 1e-12:
            acc += r / r[0] * B / (B - np.arange(L + 1))  # unbiased: long lags are not penalised
            nb += 1
    if not nb:
        return None
    R = acc / nb
    lo, hi, g = int(FLAM_MIN_S * sr), int(FLAM_MAX_S * sr), max(2, int(0.0005 * sr))
    seg = R[lo : hi + 1]
    peaks = np.flatnonzero((seg[1:-1] >= seg[:-2]) & (seg[1:-1] >= seg[2:])) + 1 + lo
    for k in sorted(peaks, key=lambda k: -R[k])[:3]:
        if R[k] < COPY_MIN_R:
            break
        others = np.concatenate([R[lo : max(lo, k - g)], R[k + g + 1 : hi + 1]])
        iso = float(R[k] / np.max(np.abs(others))) if len(others) else float("inf")
        twice = float(R[2 * k - 2 : 2 * k + 3].max())
        if iso >= COPY_ISOLATION and twice <= COPY_PERIODIC * R[k]:
            den = R[k - 1] - 2 * R[k] + R[k + 1]
            frac = 0.5 * (R[k - 1] - R[k + 1]) / den if den else 0.0
            r = float(R[k])
            gain = (1 - np.sqrt(max(0.0, 1 - 4 * r * r))) / (2 * r)  # invert r = g / (1 + g^2)
            return {"lag": k + frac, "strength": round(r, 3), "isolation": round(iso, 2),
                    "copy_db": round(_db(gain), 1) if r < 0.5 else 0.0}
    return None


def flams(x: np.ndarray, sr: int, max_report: int = 20) -> dict:
    """Delayed copies (dry + delayed path: flam, echo, comb), 1.5-50 ms.

    The claim rests on the clip-level copy evidence (_copy_lag), which needs no transients. Onset pairs are
    reported as events only where their gap matches that lag (they localise the copy); other pairs of
    attacks close in time are musical double hits and only counted (double_attacks), never a fault.
    """
    from scipy.signal import butter, sosfilt, sosfiltfilt

    x = _as_2d(x)
    y = sosfilt(butter(2, ONSET_HP_HZ, "highpass", fs=sr, output="sos"), np.mean(x, axis=1))
    env = np.sqrt(np.maximum(sosfiltfilt(butter(2, 1000, fs=sr, output="sos"), y * y), 0))  # attack envelope
    n, rise, _, level = _onset_curves(x, sr)
    idx, _, _ = onsets(x, sr)
    copy = _copy_lag(x, sr)
    cands, skip_until, firsts = [], -1, 0
    for o in idx:
        if o < skip_until:
            continue  # the second attack itself, already reported
        firsts += 1
        f = _flam_at(y, int(o), sr)
        if f is not None:
            gap, match, method = f[0], round(f[1], 2), "copy"
        else:
            i0 = int(o) - int(n[0])
            j = _second_onset(n, rise, level, i0, sr)
            if j is None:
                continue
            gap, match, method = _refine_gap(env, int(o), float(n[j] - n[i0]), sr), None, "onsets"
        cands.append({"at_s": round(o / sr, 4), "gap_ms": round(gap / sr * 1000, 3), "method": method, "match": match})
        skip_until = int(o + gap + 0.002 * sr)

    def verdict(ms):
        v = {"verdict": next(v for lim, v in FLAM_BANDS_MS if ms < lim)}
        if ms < FLAM_COMB_MAX_MS:
            v["first_notch_hz"] = round(500.0 / ms, 1)  # equal-polarity copy; notches every 1000/ms Hz
        return v

    pairs, dc, tol = [], None, COPY_LAG_TOL_S * 1000
    if copy:
        lag_ms = copy.pop("lag") / sr * 1000
        dc = {"gap_ms": round(lag_ms, 3), "evidence": "waveform (whitened autocorrelation)", **copy}
    elif len(cands) >= COPY_ENV_MIN:
        g = np.array([p["gap_ms"] for p in cands])
        near = [np.abs(g - v) <= COPY_ENV_TOL_S * 1000 for v in g]
        best = near[int(np.argmax([m.sum() for m in near]))]
        t = np.array([p["at_s"] for p in cands])[best]
        # A periodic waveform chains: attack, attack one period later, the next pair two periods on. A copy
        # does not (the copy has no copy of its own), so a chained share like the waveform test's is refused.
        chained = np.sum([np.any(np.abs(t - (a + 2 * np.median(g[best]) / 1000)) <= COPY_LAG_TOL_S) for a in t])
        if best.sum() >= max(COPY_ENV_MIN, COPY_ENV_SHARE * firsts) and chained <= COPY_PERIODIC * best.sum():
            lag_ms, tol = float(np.median(g[best])), COPY_ENV_TOL_S * 1000
            dc = {"gap_ms": round(lag_ms, 3), "evidence": "attack envelopes (filtered copy)",
                  "share_of_attacks": round(float(best.sum()) / firsts, 2)}
    if dc:
        dc.update(verdict(lag_ms))
        pairs = [{**p, **verdict(p["gap_ms"])} for p in cands if abs(p["gap_ms"] - lag_ms) <= tol]
    gaps = [p["gap_ms"] for p in pairs]
    return {
        "delayed_copy": dc,
        "onsets": int(len(idx)),
        "pairs": len(pairs),
        "median_gap_ms": round(float(np.median(gaps)), 3) if gaps else None,
        "events": pairs[:max_report],
        "double_attacks": len(cands) - len(pairs),
        "rule": f"delayed copy = the {COPY_HP_HZ:g} Hz high-passed, LPC-whitened signal's autocorrelation (mean of "
                f"{COPY_BLOCK_S*1000:g} ms blocks) has a peak in {FLAM_MIN_S*1000:g}-{FLAM_MAX_S*1000:g} ms of >= "
                f"{COPY_MIN_R:g} (a copy up to ~16 dB down), >= {COPY_ISOLATION:g} x every other lag, and not "
                f"periodic (peak at 2x the lag <= {COPY_PERIODIC:g} x it); or, for a filtered copy, >= "
                f"{COPY_ENV_SHARE:.0%} of onsets (>= {COPY_ENV_MIN}) paired at one gap +-{COPY_ENV_TOL_S*1000:g} ms "
                "ms. events = onset pairs whose gap matches the copy's lag (where it is heard). "
                "double_attacks = other attack pairs 1.5-50 ms apart: musical double hits (flams played, layered "
                "samples), NOT a fault. NOT detected: gaps under "
                f"{FLAM_MIN_S*1000:g} ms (a pure comb filter: listen for hollow tone), a copy present in under about "
                "a third of the clip, a copy with nothing above 1 kHz. Verdict bands are literature defaults; "
                f"first_notch_hz given under {FLAM_COMB_MAX_MS:g} ms.",
    }


BUMP_WIN_S = 0.010          # RMS envelope window
BUMP_HOP_S = 0.001
BUMP_BASE_S = 0.150         # baseline = median envelope within +-150 ms ...
BUMP_GUARD_S = 0.030        # ... excluding +-30 ms around the point
BUMP_MIN_DB = 0.5           # report deviations at least this big ...
BUMP_MIN_LEN_S = 0.005      # ... lasting at least this long
BUMP_STEADY_DB = 2.0        # baseline P5-P95 range above this = material too dynamic to judge
BUMP_CLIP_STEADY = 0.90      # share of the clip within +-1 dB of its median level, else not a test signal
BUMP_MAX_DB = 6.0           # a run peaking above this is a hit/onset, not a crossfade bump
BUMP_SIGMAS = 4.0           # report only deviations above this many envelope-jitter sigmas


def level_bumps(x: np.ndarray, sr: int, max_report: int = 20) -> dict:
    x = _as_2d(x)
    win, hop = int(BUMP_WIN_S * sr), max(1, int(BUMP_HOP_S * sr))
    c = np.concatenate([[0.0], np.cumsum(np.mean(x * x, axis=1))])
    starts = np.arange(0, len(x) - win, hop)
    if len(starts) < 2:
        return {"events": [], "steady": None, "note": "clip too short"}
    env = 10 * np.log10((c[starts + win] - c[starts]) / win + 1e-15)
    b, g = int(BUMP_BASE_S / BUMP_HOP_S), int(BUMP_GUARD_S / BUMP_HOP_S)
    from scipy.ndimage import median_filter, percentile_filter

    fp = np.ones(2 * b + 1, dtype=bool)
    fp[b - g : b + g + 1] = False  # baseline excludes the point's own neighbourhood
    dev = env - median_filter(env, footprint=fp, mode="nearest")
    spread = percentile_filter(env, 95, footprint=fp, mode="nearest") - percentile_filter(env, 5, footprint=fp, mode="nearest")
    dev[:b] = dev[-b:] = np.nan  # no full baseline at the clip edges
    live = env > -70
    clip_steady = float(np.mean(np.abs(env[live] - np.median(env[live])) <= 1.0)) if live.any() else 0.0
    if clip_steady < BUMP_CLIP_STEADY:
        return {"count": 0, "events": [], "steady_fraction": round(clip_steady, 3), "min_detectable_db": None,
                "note": "not a steady signal, so bumps cannot be told apart from the music. To test a crossfade, "
                        "play a steady tone (finest, ~0.5 dB) or pink noise through the chain while switching."}
    valid = ~np.isnan(dev)
    steady = valid & (spread <= BUMP_STEADY_DB) & (env > -70)
    # Envelope jitter on this clip (noise has some, a tone ~none): robust sigma of dev where steady.
    sd = dev[steady]
    sigma = float(1.4826 * np.median(np.abs(sd - np.median(sd)))) if len(sd) else 0.0
    floor_db = max(BUMP_MIN_DB, BUMP_SIGMAS * sigma)
    events = []
    for sign, kind in [(1, "bump"), (-1, "dip")]:
        for s, e in _runs(steady & (sign * np.nan_to_num(dev) >= floor_db)):
            if (e - s) * BUMP_HOP_S >= BUMP_MIN_LEN_S and np.max(np.abs(dev[s:e])) <= BUMP_MAX_DB:
                k = s + int(np.argmax(sign * dev[s:e]))
                events.append({"type": kind, "at_s": round((starts[k] + win / 2) / sr, 4),
                               "peak_db": round(float(dev[k]), 2),
                               "length_ms": round((e - s) * BUMP_HOP_S * 1000 + BUMP_WIN_S * 1000, 1)})
    events.sort(key=lambda ev: ev["at_s"])
    steady_frac = float(steady.sum() / max(1, valid.sum()))
    out = {
        "count": len(events),
        "events": events[:max_report],
        "steady_fraction": round(steady_frac, 3),
        "min_detectable_db": round(floor_db, 2),
        "rule": f"{BUMP_WIN_S*1000:g} ms RMS vs median of +-{BUMP_BASE_S*1000:g} ms; >= max({BUMP_MIN_DB:g} dB, "
                f"{BUMP_SIGMAS:g} x envelope jitter) for >= {BUMP_MIN_LEN_S*1000:g} ms; only where baseline "
                f"P5-P95 <= {BUMP_STEADY_DB:g} dB; runs peaking above {BUMP_MAX_DB:g} dB are hits, not bumps. "
                "A tone gives the finest floor; noise jitters.",
    }
    if steady_frac < 0.5:
        out["note"] = "material too dynamic for bump detection; play a steady signal (pink noise or a tone)"
    return out


def _envelope_db(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """BUMP_WIN_S RMS envelope (dB) every BUMP_HOP_S, and each window's centre time (s)."""
    win, hop = int(BUMP_WIN_S * sr), max(1, int(BUMP_HOP_S * sr))
    c = np.concatenate([[0.0], np.cumsum(np.mean(x * x, axis=1))])
    starts = np.arange(0, max(0, len(x) - win), hop)
    return 10 * np.log10((c[starts + win] - c[starts]) / win + 1e-15), (starts + win / 2) / sr


SWITCH_SEARCH_S = (-0.1, 0.4)   # the switch's effect is looked for in [t-0.1, t+0.4] ...
SWITCH_SIDE_S = 0.5             # ... against 0.5 s of steady level on each side of that


def bumps_at(x: np.ndarray, sr: int, times_s: list[float]) -> dict:
    """Per switch time (e.g. a logged mode/A-B change): level step, bump above both sides, dip below both."""
    x = _as_2d(x)
    env, tc = _envelope_db(x, sr)
    out = []
    for t in times_s:
        s0, s1 = t + SWITCH_SEARCH_S[0], t + SWITCH_SEARCH_S[1]
        before = env[(tc >= s0 - SWITCH_SIDE_S) & (tc < s0)]
        after = env[(tc > s1) & (tc <= s1 + SWITCH_SIDE_S)]
        mid_mask = (tc >= s0) & (tc <= s1)
        mid = env[mid_mask]
        ev = {"at_s": t}
        if len(before) < 50 or len(after) < 50 or not len(mid):
            out.append({**ev, "note": "not enough audio around this time"})
            continue
        spread = max(np.subtract(*np.percentile(before, [95, 5])), np.subtract(*np.percentile(after, [95, 5])))
        mb, ma = float(np.median(before)), float(np.median(after))
        jitter = np.concatenate([before - mb, after - ma])
        floor_db = max(BUMP_MIN_DB, BUMP_SIGMAS * 1.4826 * float(np.median(np.abs(jitter))))
        bump, dip = float(mid.max()) - max(mb, ma), min(mb, ma) - float(mid.min())
        ev.update({
            "step_db": round(ma - mb, 2),
            "bump_db": round(bump, 2) if bump >= floor_db else None,
            "bump_at_s": round(float(tc[mid_mask][np.argmax(mid)]), 4) if bump >= floor_db else None,
            "dip_db": round(-dip, 2) if dip >= floor_db else None,
            "dip_at_s": round(float(tc[mid_mask][np.argmin(mid)]), 4) if dip >= floor_db else None,
            "min_detectable_db": round(floor_db, 2),
            "steady": bool(spread <= BUMP_STEADY_DB),
        })
        if not ev["steady"]:
            ev["note"] = "level not steady on one side; use a tone or noise for bump checks"
        out.append(ev)
    return {
        "switches": out,
        "rule": f"{BUMP_WIN_S*1000:g} ms RMS; step = median {SWITCH_SIDE_S:g} s after minus before the window "
                f"[t{SWITCH_SEARCH_S[0]:+g}, t{SWITCH_SEARCH_S[1]:+g}] s; bump/dip = beyond BOTH sides by >= "
                f"max({BUMP_MIN_DB:g} dB, {BUMP_SIGMAS:g} x jitter)",
    }


DC_FLAG_DBFS = -40.0        # 1 % of full scale, judged on the STEADY offset (median of 1 s window means)
DC_WIN_S = 1.0              # >= 20 cycles of the lowest musical note: asymmetric bass averages out in a window
# Calibration tests distinguish a constant offset from changing low-frequency content.
NOISE_WIN_S = 0.050
NOISE_PERCENTILE = 10
MASK_PAD_S = 0.005          # an event within 5 ms of a capture hole is the capture's, not the program's
NOT_MEASURED = [
    "distortion / THD / intermodulation",
    "aliasing, imaging and other spectral spurs",
    "noise character (hiss, hum, buzz) beyond the noise floor level (analyze_spectrum mode=hum / noise_floor measures "
    "mains hum and the floor in gaps)",
    "repeated or stuttered buffers (a copied block reads as normal audio)",
    "self-delay / comb filtering under 1.5 ms; a delayed copy present in under about a third of the clip, with "
    "nothing above 1 kHz, or on sustained periodic notes whose period sits near the copy's lag (see flams.rule)",
    "clipping that was later filtered or resampled (no longer flat)",
    "wow, flutter and pitch drift (analyze_spectrum mode=wow_flutter / pitch measures them on a steady tone or held "
    "note)",
    "absolute polarity (only L vs R polarity, via correlation)",
    "pumping, compression and limiter artefacts",
    "perceived quality: these are measurements, not listening",
]


def crest_db(x: np.ndarray) -> float | None:
    """Crest factor: per channel, sample peak over RMS with that channel's DC removed from both; the max over
    channels (dB). None when every channel is silent. The one definition analyze and compare report."""
    x = _as_2d(x)
    ac = x - x.mean(axis=0)
    peak, rms = np.abs(ac).max(axis=0), np.sqrt(np.mean(ac * ac, axis=0))
    c = [_db(float(p)) - _db(float(r)) for p, r in zip(peak, rms) if r > DB_FLOOR]
    return round(max(c), 2) if c else None


def _levels(x: np.ndarray, sr: int) -> dict:
    """Per-channel DC, peak, RMS and crest (DC removed for RMS/crest), and the clip's noise floor."""
    dc = x.mean(axis=0)
    ac = x - dc
    rms = np.sqrt(np.mean(ac * ac, axis=0))
    peak = np.abs(x).max(axis=0)
    w = int(NOISE_WIN_S * sr)
    floor = None
    if len(x) >= w:
        c = np.concatenate([[0.0], np.cumsum(np.mean(ac * ac, axis=1))])
        win = (c[w::w] - c[:-w:w][: len(c[w::w])]) / w
        win = win[win > DB_FLOOR**2]  # digital silence has no noise floor to read
        if len(win):
            floor = round(10 * np.log10(np.percentile(win, NOISE_PERCENTILE)), 1)
    dw = int(DC_WIN_S * sr)
    steady = (np.median(x[: len(x) // dw * dw].reshape(-1, dw, x.shape[1]).mean(axis=1), axis=0)
              if len(x) >= 3 * dw else dc)  # under 3 windows: the whole-clip mean is all there is
    steady_db = [_db(abs(float(v))) for v in steady]
    return {
        "dc": {"dbfs": [round(_db(abs(float(v))), 1) for v in dc], "value": [round(float(v), 6) for v in dc],
               "steady_dbfs": [round(v, 1) for v in steady_db],
               "offset": bool(max(steady_db) > DC_FLAG_DBFS),
               "rule": f"value/dbfs = mean per channel; steady_dbfs = median of {DC_WIN_S:g} s window means (an "
                       f"offset is constant; asymmetric bass is not); offset flagged when steady > {DC_FLAG_DBFS:g} "
                       "dBFS. Removed before stereo, dropout and crest figures. Changing low-frequency content is not "
                       "a DC offset. Below -200 dBFS = null."},
        "per_channel": [{"peak_dbfs": round(_db(float(peak[c])), 2), "rms_dbfs": round(_db(float(rms[c])), 2)}
                        for c in range(x.shape[1])],
        "crest_db": crest_db(x),
        "crest_rule": "per channel: sample peak / RMS, DC removed from both; max over channels",
        "noise_floor_dbfs": floor,
        "noise_floor_rule": f"P{NOISE_PERCENTILE} of {NOISE_WIN_S*1000:g} ms RMS windows (all channels, DC removed, "
                            "digital-silence windows skipped): the quiet level of THIS clip, which is the program's "
                            "own quiet passages when it has no pauses. Window power is the mean over channels, so a "
                            "silent channel pulls it down: one silent channel of a stereo pair reads 3 dB below the "
                            "same signal as mono (pass channels= to measure only the live ones).",
    }


def _mask(res: dict, count_key: str, holes: list[dict], span) -> list[dict]:
    """Move events overlapping a capture hole (+-MASK_PAD_S) out of res into the returned list."""
    keep, moved = [], []
    for ev in res.get("events", []):
        t0, t1 = span(ev)
        hit = any(t0 - MASK_PAD_S <= h["at_s"] + h.get("dur_ms", 0) / 1000 and h["at_s"] <= t1 + MASK_PAD_S
                  for h in holes)
        (moved if hit else keep).append(ev)
    res["events"] = keep
    if count_key in res:
        res[count_key] -= len(moved)
    return moved


def _json_safe(v):
    """Silence and 'no data' as None (JSON null), numpy scalars as Python numbers."""
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def analyze(x: np.ndarray, sr: int, switch_times_s: list[float] | None = None,
            mask_click_period_s: float | None = None, capture_holes: list[dict] | None = None,
            layout: str | None = None, max_report: int = 20, channels: list[int] | None = None) -> dict:
    """All facts for one clip.

    capture_holes ([{at_s, dur_ms, kind, scope?, source?, cause?}], clip-relative): scope "stream" (default) is a
    discontinuity in the captured stream itself, and detector events overlapping one go to capture_artefacts, out
    of the counts. Scope "source" means one sub-source (a tab's audio context) was omitted or late while the mix
    stayed continuous: it is reported under sources_missing and masks nothing, except the join point (hole end) of
    cause "late_join", where the source entered the mix mid-waveform.
    channels: 0-based channel indices to measure (e.g. [4, 5] for the programme on inputs 5-6 of a 16-ch
    capture); every fact uses only those, stereo the first two of them. layout must fit the selection."""
    x = _as_2d(x)
    n_all = int(x.shape[1])
    if channels is not None:
        channels = [int(c) for c in channels]
        if not channels or any(c < 0 or c >= n_all for c in channels):
            raise ValueError(f"channels {channels} out of range for a {n_all}-channel clip (0-based)")
        x = x[:, channels]
    chans = channels if channels is not None else list(range(n_all))
    holes = capture_holes or []
    stream_holes = [h for h in holes if h.get("scope", "stream") == "stream"]
    # a late-joining source enters the mix mid-waveform at its hole's end: that join step is capture-made, so the
    # join point (+-MASK_PAD_S) masks like a stream hole; the span before it holds the other sources' real audio
    stream_holes += [{"at_s": h["at_s"] + h.get("dur_ms", 0) / 1000, "dur_ms": 0} for h in holes
                     if h.get("scope", "stream") == "source" and h.get("cause") == "late_join"]
    missing = [{"source": h.get("source"), "at_s": h["at_s"], "dur_ms": h.get("dur_ms", 0), "cause": h.get("cause")}
               for h in holes if h.get("scope", "stream") == "source"]
    big = 10**9
    res = {
        "clipping": clipping(x, sr, max_report=big),
        "clicks": clicks(x, sr, max_report=big, mask_period_s=mask_click_period_s),
        "dropouts": dropouts(x, sr, max_report=big),
        "flams": flams(x, sr, max_report=big),
        "level_bumps": level_bumps(x, sr, max_report=big),
    }
    spans = {
        "clipping": ("clipped_runs", lambda e: (e["at_s"], e["at_s"] + e["length_ms"] / 1000)),
        "clicks": ("count", lambda e: (e["at_s"], e["at_s"])),
        "dropouts": ("count", lambda e: (e["at_s"], e["at_s"] + e["length_ms"] / 1000)),
        "flams": ("pairs", lambda e: (e["at_s"], e["at_s"] + e["gap_ms"] / 1000)),
        "level_bumps": ("count", lambda e: (e["at_s"] - e["length_ms"] / 2000, e["at_s"] + e["length_ms"] / 2000)),
    }
    artefacts = []
    for det, (key, span) in spans.items():
        if stream_holes:
            artefacts += [{"detector": det, **ev} for ev in _mask(res[det], key, stream_holes, span)]
        if det == "clipping":
            res[det].update(_clip_stats(res[det]["events"]))  # samples, levels and channels of what is left
            for ev in res[det]["events"]:
                ev["channel"] = chans[ev["channel"]]
            res[det]["channels"] = [chans[c] for c in res[det]["channels"]]
        res[det]["events"] = res[det].get("events", [])[:max_report]
    extra = {"switches": bumps_at(x, sr, switch_times_s)} if switch_times_s else {}
    if missing:
        extra["sources_missing"] = missing
        extra["sources_warning"] = (
            f"{len(missing)} sub-source span(s) were left out of the mix (see sources_missing: cause 'rate' = a page "
            "audio context at another sample rate, 'suspended' = a context that never ran, e.g. autoplay-suspended, "
            "'late_join' = a source's first frames, heard before its recorder was ready). The mixed stream is "
            "continuous, so only a late join's entry point masks events (they go to capture_artefacts); the facts "
            "describe only the sources that were captured. Remedy: start the page's audio (or match its rate) and "
            "reopen the stream, then capture again.")
    out = {
        "duration_s": round(len(x) / sr, 3),
        "sample_rate": sr,
        "channels": n_all,
        "loudness": loudness(x, sr, layout=layout),
        "levels": _levels(x, sr),
        "loudness_jumps": loudness_jumps(x, sr),
        **res,
        "stereo": stereo(x, sr, pair=tuple(chans[:2])) if len(chans) >= 2 else None,
        **extra,
        "capture_holes": holes,
        "capture_artefacts": artefacts,
        "not_measured": NOT_MEASURED,
    }
    if channels is not None:
        out["channels_measured"] = chans
    if len(chans) > 2:
        out["stereo_note"] = (f"stereo facts use channels {chans[0]} and {chans[1]} (0-based) of {n_all}; pass "
                              "channels= to choose the pair")
    return _json_safe(out)
