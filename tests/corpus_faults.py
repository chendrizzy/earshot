"""Deterministic planted faults with exact ground truth, for any audio (n, ch) float array.

Every function returns (audio_float32_2d, events). Nothing here is random, so a result is reproducible.
Events are plain dicts with "kind" and a "t_s" (clip-relative seconds) where the fault is localised.
"""
import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d


def _2d(x):
    x = np.asarray(x, dtype=np.float32)
    return (x[:, None] if x.ndim == 1 else x).copy()


def _db(v):
    return 20 * np.log10(max(float(v), 1e-12))


def _rms_db(seg):
    return _db(np.sqrt(np.mean(np.square(seg, dtype=np.float64)))) if len(seg) else -240.0


def clicks(x, sr, times_s, db):
    """Add a 1-sample impulse of amplitude 10**(db/20) (dBFS, positive polarity) on every channel at each time."""
    y = _2d(x); ev = []
    amp = 10 ** (db / 20)
    for t in times_s:
        n = int(round(t * sr))
        w = int(0.05 * sr)
        ev.append({"kind": "click", "t_s": n / sr, "sample": n, "db": db,
                   "local_rms_db": round(_rms_db(x[max(0, n - w): n + w]), 1)})
        y[n, :] += amp
    return y, ev


def zero_holes(x, sr, times_s, ms):
    """Zero every channel for `ms` milliseconds starting at each time (a capture dropout)."""
    y = _2d(x); ev = []
    n_len = max(1, int(round(ms * sr / 1000)))
    w = int(0.05 * sr)
    for t in times_s:
        n = int(round(t * sr))
        before, after = _rms_db(x[max(0, n - w): n]), _rms_db(x[n + n_len: n + n_len + w])
        y[n: n + n_len, :] = 0.0
        # audible = the surroundings are loud enough that 'gone' is a fault (> -50 dBFS RMS in 50 ms each side)
        ev.append({"kind": "hole", "t_s": n / sr, "dur_ms": ms, "samples": n_len,
                   "neighbour_rms_db": round(min(before, after), 1), "audible": min(before, after) > -50.0})
    return y, ev


def clip_then_turn_down(x, sr, t0_s, t1_s, gain_db=-3.0, drive_db=6.0):
    """Hard-clip [t0,t1] at full scale after driving it `drive_db` above its own peak, then turn it down by
    `gain_db`. Real-world 'clipped bounce, gained down': the flat tops sit at 10**(gain_db/20), not at 0 dBFS."""
    y = _2d(x)
    a, b = int(t0_s * sr), int(t1_s * sr)
    peak = float(np.abs(y[a:b]).max())
    seg = y[a:b] * (10 ** (drive_db / 20) / max(peak, 1e-9))  # section peak lands at +drive_db re full scale
    clipped = np.clip(seg, -1.0, 1.0)
    n_clipped = int(np.sum(np.abs(seg) >= 1.0))
    y[a:b] = clipped * 10 ** (gain_db / 20)
    return y, [{"kind": "clip_turned_down", "t_s": t0_s, "t_end_s": t1_s, "flat_top_level": 10 ** (gain_db / 20),
                "clipped_samples": n_clipped, "audible": n_clipped >= 3}]


def brickwall_limit(x, sr, ceiling_db=-0.1, drive_db=6.0, lookahead_ms=5.0):
    """Clean lookahead brickwall limiter: gain computed from a look-ahead peak envelope, min-filtered then averaged
    over the same window so the applied gain never exceeds the instantaneous requirement (peak <= ceiling, no
    clipping). Ground truth: this audio is NOT clipped."""
    y = _2d(x) * np.float32(10 ** (drive_db / 20))
    c = 10 ** (ceiling_db / 20)
    env = np.abs(y).max(axis=1).astype(np.float64)
    g = np.minimum(1.0, c / np.maximum(env, 1e-12))
    size = 2 * int(lookahead_ms * sr / 1000) + 1
    g = uniform_filter1d(minimum_filter1d(g, size, mode="nearest"), size, mode="nearest")
    y = (y * g[:, None]).astype(np.float32)
    assert float(np.abs(y).max()) <= c * (1 + 1e-6), "limiter let a peak through"
    return y, [{"kind": "limited_clean", "t_s": 0.0, "ceiling_db": ceiling_db, "peak_db": round(_db(np.abs(y).max()), 3),
                "min_gain_db": round(_db(g.min()), 2)}]


def dc_offset(x, value=0.02):
    y = _2d(x) + np.float32(value)
    return y, [{"kind": "dc", "t_s": 0.0, "value": value, "db": round(_db(abs(value)), 1)}]


def polarity_flip(x, channel=1):
    y = _2d(x)
    if y.shape[1] < 2:
        return y, []
    y[:, channel] *= -1
    return y, [{"kind": "polarity_flip", "t_s": 0.0, "channel": channel}]


def delayed_copy(x, sr, ms, gain_db=-3.0):
    """y = x + g * x delayed by `ms` (fractional ms are rounded to whole samples; the exact delay is reported).
    Whole-file comb / flam on every transient."""
    y = _2d(x)
    d = int(round(ms * sr / 1000))
    out = y.copy()
    out[d:] += np.float32(10 ** (gain_db / 20)) * y[:-d]
    return out, [{"kind": "delayed_copy", "t_s": 0.0, "delay_ms": d / sr * 1000, "delay_samples": d, "gain_db": gain_db}]


def level_steps(x, sr, times_s, db):
    """Abrupt 1-sample gain step of `db` at each time (cumulative if several)."""
    y = _2d(x); ev = []
    for t in times_s:
        n = int(round(t * sr))
        y[n:] *= np.float32(10 ** (db / 20))
        ev.append({"kind": "level_step", "t_s": n / sr, "db": db})
    return y, ev


def hard_clip(x, level=0.7):
    """Clip every sample to +-level. Events summarise the flat-top runs (>= 3 identical samples at +-level)."""
    y = np.clip(_2d(x), -level, level)
    hot = np.any(np.abs(y) >= level, axis=1).astype(np.int8)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], hot, [0]])))
    runs = [(s, e) for s, e in zip(edges[::2], edges[1::2]) if e - s >= 3]
    return y, [{"kind": "hard_clip", "t_s": 0.0, "level": level, "n_runs": len(runs),
                "first_run_samples": [int(s) for s, _ in runs[:20]], "samples": int(sum(e - s for s, e in runs))}]


def hum(x, sr, f0=60.0, amps=(0.003, 0.001)):
    """Add mains hum: harmonic k (1-based) of f0 with PEAK amplitude amps[k-1], sine phase 0, every channel."""
    y = _2d(x)
    t = np.arange(len(y)) / sr
    h = sum(a * np.sin(2 * np.pi * (k + 1) * f0 * t) for k, a in enumerate(amps))
    y += h[:, None].astype(np.float32)
    return y, [{"kind": "hum", "t_s": 0.0, "f0_hz": f0, "amps": list(amps),
                "amps_dbfs": [round(_db(a), 3) for a in amps]}]


def vibrato(x, sr, rate_hz, dev_pct, taps=64, beta=10.0):
    """Frequency-modulate the whole clip like a wobbly tape: y(t) = x(t - tau(t)), tau(t) = A sin(2 pi rate t) with
    A = dev_pct/100 / (2 pi rate), so every partial's instantaneous frequency is f*(1 - tau'(t)): a peak deviation of
    exactly dev_pct % at rate_hz. Band-limited fractional read (Kaiser-windowed sinc, `taps` taps), never a sample
    jump; the first/last taps/2 samples read zeros beyond the clip."""
    y = _2d(x).astype(np.float64)
    n = len(y)
    A = dev_pct / 100 / (2 * np.pi * rate_hz)
    pos = np.arange(n) - A * sr * np.sin(2 * np.pi * rate_hz * np.arange(n) / sr)
    half = taps // 2
    pad = np.concatenate([np.zeros((half + 1, y.shape[1])), y, np.zeros((half + 1, y.shape[1]))])
    k = np.arange(-half + 1, half + 1)
    win = np.kaiser(taps, beta)
    out = np.empty_like(y)
    for a in range(0, n, 65536):
        p = pos[a:a + 65536]
        i0 = np.floor(p).astype(int)
        frac = p - i0
        h = np.sinc(k[None, :] - frac[:, None]) * win[None, :]
        idx = i0[:, None] + k[None, :] + half + 1
        out[a:a + 65536] = np.einsum("nk,nkc->nc", h, pad[idx])
    return out.astype(np.float32), [{"kind": "vibrato", "t_s": 0.0, "rate_hz": rate_hz, "dev_pct": dev_pct}]
