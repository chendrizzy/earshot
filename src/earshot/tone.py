"""Tone words for a clip: what a mix engineer would say about it ("harsh", "muddy", "dark", "lo-fi"...).

Two independent layers, so one can check the other:
- measured: each word is a band level against the clip's OWN spectral tilt (a straight line fitted to the
  log-log spectrum), so a word means "this band stands N dB proud of where this clip's tilt puts it".
  Always available; numbers, not opinions.
- heard: a CLAP audio-text model (laion/larger_clap_music_and_speech) scores the clip against contrast pairs
  ("a harsh sound" vs "a smooth sound"). Optional extra `tone`; absent -> heard is null with the reason.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly, welch

# word: (lo_hz, hi_hz, direction, threshold_db). direction +1 = band too loud, -1 = band missing.
BANDS = {
    "boomy": (40, 120, +1, 4.0),
    "thin": (100, 300, -1, 5.0),
    "muddy": (200, 500, +1, 3.0),
    "boxy": (500, 1000, +1, 3.0),
    "honky": (1000, 2000, +1, 3.0),
    "harsh": (2000, 5000, +1, 3.0),
    "sibilant": (5000, 9000, +1, 4.0),
    "airy": (10000, 16000, +1, 3.0),
}
TYPICAL_SLOPE = -4.5  # dB/octave of a balanced full mix (pink is -3); bright above -3, dark below -6

PAIRS = {  # word: (positive prompt, contrast prompt)
    "harsh": ("a harsh, piercing, fatiguing sound", "a smooth, gentle sound"),
    "muddy": ("a muddy, cloudy, unclear sound", "a clear, defined sound"),
    "boomy": ("a boomy sound with too much low end", "a tight, controlled low end"),
    "thin": ("a thin sound with no body", "a full sound with body"),
    "bright": ("a bright, crisp sound", "a dark, dull sound"),
    "warm": ("a warm, rich, analog sound", "a cold, sterile, digital sound"),
    "dry": ("a dry sound with no reverb", "a sound with lots of reverb and room"),
    "distorted": ("a distorted, saturated, crunchy sound", "a clean, undistorted sound"),
    "lo-fi": ("a lo-fi, vintage, degraded recording", "a pristine hi-fi recording"),
    "punchy": ("a punchy sound with strong transients", "a soft sound with weak transients"),
    "compressed": ("a heavily compressed, squashed sound", "a dynamic, uncompressed sound"),
}


def _mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim == 2 else x


def _profile(x: np.ndarray, sr: int):
    """Third-octave levels (dB) from 30 Hz to 18 kHz, plus the straight-line tilt fitted through them."""
    m = _mono(x).astype(np.float64)
    f, p = welch(m, sr, nperseg=8192)
    keep = (f >= 30) & (f <= min(18000, sr / 2 * 0.95)) & (p > 0)
    f, db = f[keep], 10 * np.log10(p[keep])
    edges = 30 * 2 ** np.arange(0, np.log2(18000 / 30) + 1 / 3, 1 / 3)
    cf, cdb = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (f >= lo) & (f < hi)
        if s.any():  # averaged per third so the many high bins do not dominate the fit
            cf.append(np.sqrt(lo * hi)); cdb.append(10 * np.log10(np.mean(10 ** (db[s] / 10))))
    cf, cdb = np.array(cf), np.array(cdb)
    slope, icpt = np.polyfit(np.log2(cf), cdb, 1)
    return cf, cdb, float(slope), cdb - (slope * np.log2(cf) + icpt)


def _band_words(cf, dev, thr_scale=1.0, both_ways=False):
    bands, words = {}, []
    for w, (lo, hi, d, thr) in BANDS.items():
        s = (cf >= lo) & (cf < hi)
        if not s.any():
            continue
        v = float(np.mean(dev[s]))
        bands[w] = round(v, 1)
        if d * v >= thr * thr_scale or (both_ways and abs(v) >= thr * thr_scale):
            words.append({"word": w if d * v > 0 else f"less {w}", "db": round(v, 1), "band_hz": [lo, hi]})
    return bands, words


def measured(x: np.ndarray, sr: int, kind: str = "mix", reference: tuple[np.ndarray, int] | None = None) -> dict:
    """kind: "mix" (a full mix or bus) or "instrument" (one source). A solo instrument has its own natural
    spectral shape (a piano is "boxy" against a mix tilt), so for kind="instrument" words need a reference:
    the same kind of source that sounds right to you. reference: (audio, sr) to compare against."""
    if not np.any(_mono(x)):
        return {"words": [], "bands_db": {}, "note": "silent clip"}
    cf, cdb, slope, resid = _profile(x, sr)
    if reference is not None:
        rcf, rcdb, rslope, _ = _profile(*reference)
        n = min(len(cf), len(rcf))
        mid = (cf[:n] >= 100) & (cf[:n] <= 8000)
        d = (cdb[:n] - cdb[:n][mid].mean()) - (rcdb[:n] - rcdb[:n][mid].mean())  # level-matched difference
        bands, words = _band_words(cf[:n], d, both_ways=True)
        ds = slope - rslope
        if abs(ds) >= 1.0:
            words.append({"word": "brighter" if ds > 0 else "darker", "slope_diff_db_per_oct": round(ds, 2)})
        return {"words": words, "bands_db_vs_reference": bands, "slope_diff_db_per_oct": round(ds, 2),
                "rule": "band level minus the reference's, after matching both on 100 Hz-8 kHz; a word fires at the "
                        "band's threshold either way ('less muddy' = that band is below the reference)."}
    bands, words = _band_words(cf, resid)
    top = float(cf[cdb >= cdb.max() - 40].max())
    out = {"bands_db": bands, "slope_db_per_oct": round(slope, 2), "bandwidth_hz": round(top)}
    if kind != "mix":
        return {**out, "words": [], "note": "one instrument and no reference: band numbers only. Its natural shape is "
                                            "not a fault; pass a reference of the same kind of source for words."}
    if slope > TYPICAL_SLOPE + 1.5:
        words.append({"word": "bright", "slope_db_per_oct": round(slope, 2)})
    elif slope < TYPICAL_SLOPE - 1.5:
        words.append({"word": "dark", "slope_db_per_oct": round(slope, 2)})
    if top < 10000:
        words.append({"word": "lo-fi", "bandwidth_hz": round(top)})
    return {**out, "words": words,
            "rule": "bands_db = band level minus this mix's own fitted tilt (third-octave averaged); a word fires at "
                    "its threshold (muddy/harsh/boxy/honky/airy +3 dB, boomy/sibilant +4, thin -5). bright/dark = tilt "
                    "vs -4.5 dB/oct +-1.5. lo-fi = nothing within 40 dB of the peak above 10 kHz. No independent public test set or human-label calibration is included."}


_clap = None


def _load_clap():
    global _clap
    if _clap is None:
        import torch  # noqa: F401  (optional extra `tone`)
        from transformers import ClapModel, ClapProcessor
        name = "laion/larger_clap_music_and_speech"
        _clap = (ClapModel.from_pretrained(name).eval(), ClapProcessor.from_pretrained(name))
    return _clap


def _emb(o):  # transformers 5 returns an output object; 4.x returned the tensor
    return o if hasattr(o, "norm") else o.pooler_output


def heard(x: np.ndarray, sr: int, words: list[str] | None = None) -> dict:
    try:
        import torch
        model, proc = _load_clap()
    except ImportError as e:
        return {"scores": None, "reason": f"CLAP not installed ({e.name}); `uv sync --extra tone`"}
    m = _mono(x).astype(np.float32)
    if sr != 48000:
        m = resample_poly(m, 48000, sr).astype(np.float32)
    # CLAP sees 10 s windows; average the embedding over up to 3 windows spread over the clip
    win = 48000 * 10
    starts = np.linspace(0, max(0, len(m) - win), num=min(3, max(1, len(m) // win))).astype(int)
    chunks = [m[s:s + win] for s in starts]
    use = {w: PAIRS[w] for w in (words or PAIRS) if w in PAIRS}
    texts = [t for pos, neg in use.values() for t in (pos, neg)]
    with torch.no_grad():
        a = proc(audio=chunks, sampling_rate=48000, return_tensors="pt")
        ae = _emb(model.get_audio_features(**a))
        ae = torch.nn.functional.normalize(ae, dim=-1).mean(0, keepdim=True)
        ae = torch.nn.functional.normalize(ae, dim=-1)
        t = proc(text=texts, return_tensors="pt", padding=True)
        te = torch.nn.functional.normalize(_emb(model.get_text_features(**t)), dim=-1)
        sims = (ae @ te.T)[0] * 20  # fixed display scale; not a calibrated probability
    scores = {}
    for i, w in enumerate(use):
        pair = sims[2 * i:2 * i + 2]
        scores[w] = round(float(torch.softmax(pair, 0)[0]), 2)
    return {"scores": dict(sorted(scores.items(), key=lambda kv: -kv[1])), "model": "laion/larger_clap_music_and_speech",
            "rule": "each score = P(positive prompt) vs its contrast prompt, 0..1; 0.5 = no lean. A learned model's "
                    "opinion, not a measurement: trust it where it agrees with `measured`."}


def describe(x: np.ndarray, sr: int, words: list[str] | None = None, use_clap: bool = True, kind: str = "mix",
             reference: tuple[np.ndarray, int] | None = None) -> dict:
    out = {"measured": measured(x, sr, kind, reference)}
    out["heard"] = heard(x, sr, words) if use_clap else {"scores": None, "reason": "use_clap false"}
    out["not_measured"] = ["notes, key, chords, instruments (not in this tool)",
                           "reverb amount is only in `heard` (dry), not measured",
                           "stereo width: use analyze_clip's stereo facts (the model hears mono)",
                           "masking between tracks: capture tracks separately and compare their bands_db"]
    return out
