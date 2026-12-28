"""Judgment ledger: the owner's A/B verdicts next to earshot's metrics, and how often Claude's metric call matches.

Claude cannot hear. To earn trust in its audio calls, it predicts from compare_clips metrics BEFORE the owner
speaks (predict), the owner's verdict is recorded next to the same metrics (record), and report() gives the
agreement rate per word. Only a verdict with an earlier prediction for the same pair (same file hashes) counts
as blind; any other verdict is scored "retro" (predicted from its stored metrics after the fact) and kept apart.
One JSONL file: EARSHOT_LEDGER, default ~/Library/Application Support/earshot/judgments.jsonl.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

from . import core

SIDES = ("a", "b", "same")
SAME_DB = 0.25  # guess, not calibrated: a word metric within +-0.25 dB (or LU) is called "same"
# word: (metric paths in compare's delta, averaged; what it means). Positive = B has more of the word.
WORDS = {
    "body": ([("bands_db", "low_mid")], "low_mid band (B minus A, broadband gain removed)"),
    "warm": ([("bands_db", "bass"), ("bands_db", "low_mid")], "mean of bass and low_mid bands"),
    "mid": ([("bands_db", "mid")], "mid band"),
    "presence": ([("bands_db", "presence")], "presence band"),
    "forward": ([("bands_db", "upper_mid"), ("bands_db", "presence")], "mean of upper_mid and presence bands"),
    "bright": ([("bands_db", "presence"), ("bands_db", "air")], "mean of presence and air bands"),
    "air": ([("bands_db", "air")], "air band"),
    "wide": ([("stereo", "side_to_mid_db")], "side-to-mid ratio, broadband"),
    "punch": ([("dynamics", "crest_db")], "crest factor (peak over RMS)"),
    "loud": ([("loudness_lu",)], "integrated loudness"),
}
ALIASES = {"airy": "air", "open": "air", "spacious": "wide", "spread": "wide", "width": "wide", "full": "body",
           "dynamic": "punch", "louder": "loud"}
# A side's rule is stated once in every prediction, so a later reader knows what the call was based on.
RULE = (f"word -> one compare_clips metric (B minus A); |value| < {SAME_DB} -> 'same' (threshold is a guess, "
        "not calibrated against listening); preference is not predicted (taste is not measured)")
def path() -> str:
    return os.environ.get("EARSHOT_LEDGER", str(Path.home() / "Library/Application Support/earshot/judgments.jsonl"))


def _sha(f: str) -> str:
    h = hashlib.sha256()
    with open(core.resolve(f), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pair(a: str, b: str) -> tuple[str, dict]:
    sha = {"a": _sha(a), "b": _sha(b)}
    return hashlib.sha256(f"{sha['a']}:{sha['b']}".encode()).hexdigest()[:16], sha


def _metrics(a: str, b: str) -> dict:
    r = core.compare_clips(a, b)
    keep = {k: r.get(k) for k in ("delta", "match_gain_db_for_b", "similarity", "level_comparable")}
    return json.loads(core.to_json(keep))  # plain JSON numbers, exactly as stored


def _read() -> tuple[list[dict], list[int]]:
    """(entries, 1-based numbers of lines that are not a JSON object): a torn line is reported, never fatal."""
    p = Path(path())
    out, bad = [], []
    for n, line in enumerate(p.read_text().splitlines() if p.exists() else [], 1):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except ValueError:
            e = None
        if isinstance(e, dict) and e.get("kind") in ("prediction", "verdict"):
            out.append(e)
        else:
            bad.append(n)
    return out, bad


def _entries() -> list[dict]:
    return _read()[0]


def _append(e: dict) -> dict:
    p = Path(path())
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0, os.SEEK_END)
        if fh.tell():  # a torn last line (crash mid-write) must not swallow this entry
            fh.seek(fh.tell() - 1)
            lead = "" if fh.read(1) == "\n" else "\n"
        else:
            lead = ""
        fh.write(lead + json.dumps(e) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return e


def _word(w: str) -> str:
    w = w.strip().lower()
    return ALIASES.get(w, w)


def _get(d, keys):
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def _calls(delta: dict) -> dict:
    out = {}
    for w, (paths, meaning) in WORDS.items():
        vals = [_get(delta, p) for p in paths]
        if any(v is None for v in vals):  # a missing metric (mono, silent band) is unknown, not "same"
            out[w] = {"more": None, "db": None, "metric": meaning}
            continue
        v = round(sum(vals) / len(vals), 2)
        out[w] = {"more": "same" if abs(v) < SAME_DB else ("b" if v > 0 else "a"), "db": v, "metric": meaning}
    return out


def predict(a: str, b: str) -> dict:
    """Claude's call from metrics, logged before the owner speaks so the later verdict is scored blind."""
    pid, sha = _pair(a, b)
    m = _metrics(a, b)
    return _append({"kind": "prediction", "ts": time.time(), "pair_id": pid, "a": a, "b": b, "sha256": sha,
                    "calls": _calls(m["delta"]), "preference": None, "rule": RULE, "metrics": m})


def record(a: str, b: str, owner_words: str, calls: dict | None = None, preference: str | None = None,
           context=None) -> dict:
    """The owner's verdict. calls: {word: 'a'|'b'|'same'} = which side has more of the word, in the owner's ears.
    preference: 'a'|'b'|'same'|None. Blind only if predict() ran earlier for the same two files."""
    calls = {_word(w): s for w, s in (calls or {}).items()}
    if any(s not in SIDES for s in calls.values()):
        raise ValueError(f"calls values must be one of {SIDES}")
    if preference not in (*SIDES, None):
        raise ValueError(f"preference must be one of {SIDES} or null")
    if not (owner_words or "").strip() and not calls and preference is None:
        raise ValueError("an empty verdict: give owner_words, calls or a preference")
    pid, sha = _pair(a, b)
    same = [e for e in _entries() if e.get("pair_id") == pid]
    # blind = a prediction made before the owner gave ANY verdict on this pair (a later one never counts)
    prior = [e for e in same if e.get("kind") == "prediction"
             and not any(v.get("kind") == "verdict" and v.get("ts", 0) <= e.get("ts", 0) for v in same)]
    return _append({"kind": "verdict", "ts": time.time(), "pair_id": pid, "a": a, "b": b, "sha256": sha,
                    "owner_words": owner_words, "calls": calls, "preference": preference, "context": context,
                    "blind": bool(prior), "prediction_ts": prior[-1]["ts"] if prior else None,
                    "metrics": _metrics(a, b)})


def report() -> dict:
    """Agreement per word: blind (prediction logged first) and retro (predicted after the verdict) kept apart."""
    es, corrupt = _read()
    preds = {e.get("ts"): e for e in es if e["kind"] == "prediction"}
    out = {"verdicts": 0, "rule": RULE, "ledger": path(), "corrupt_lines": corrupt, "invalid": []}
    for k in ("blind", "retro"):
        out[k] = {"verdicts": 0, "words": {}, "unscored_words": {}, "rows": []}
    for v in (e for e in es if e["kind"] == "verdict"):
        out["verdicts"] += 1
        try:
            k = "blind" if v["blind"] else "retro"
            claude = preds[v["prediction_ts"]]["calls"] if v["blind"] else _calls(v["metrics"]["delta"])
            calls = dict(v["calls"])
        except (KeyError, TypeError):  # hand-edited line or its prediction removed: shown, not scored
            out["invalid"].append(v.get("pair_id"))
            continue
        sec = out[k]
        sec["verdicts"] += 1
        row = {"pair_id": v["pair_id"], "context": v.get("context"), "owner_words": v["owner_words"], "words": {}}
        for w, owner in calls.items():
            c = claude.get(w)
            if c is None or c["more"] is None:
                sec["unscored_words"][w] = sec["unscored_words"].get(w, 0) + 1
                continue
            s = sec["words"].setdefault(w, {"agree": 0, "total": 0})
            s["agree"] += c["more"] == owner
            s["total"] += 1
            row["words"][w] = {"owner": owner, "claude": c["more"], "db": c["db"]}
        sec["rows"].append(row)
    for k in ("blind", "retro"):
        for s in out[k]["words"].values():
            s["rate"] = round(s["agree"] / s["total"], 3)
    return out


def replay(tol: float = 0.011) -> dict:
    """Recompute every verdict's metrics from its files; list any whose file hash or numbers moved."""
    bad, n = [], 0

    def diff(x, y, at):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in x.keys() | y.keys():
                yield from diff(x.get(k), y.get(k), f"{at}.{k}")
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for i, (p, q) in enumerate(zip(x, y)):
                yield from diff(p, q, f"{at}[{i}]")
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if abs(x - y) > tol:
                yield f"{at}: stored {x}, now {y}"
        elif x != y:
            yield f"{at}: stored {x!r}, now {y!r}"

    for v in (e for e in _entries() if e["kind"] == "verdict"):
        n += 1
        try:
            _, sha = _pair(v["a"], v["b"])
        except (OSError, core.EarshotError) as e:
            bad.append({"pair_id": v.get("pair_id"), "reason": f"file missing: {e}"})
            continue
        if sha != v["sha256"]:
            bad.append({"pair_id": v["pair_id"], "reason": "sha256 changed: a file is not the one judged"})
            continue
        d = list(diff(v["metrics"], _metrics(v["a"], v["b"]), "metrics"))
        if d:
            bad.append({"pair_id": v["pair_id"], "reason": "metrics moved", "diffs": d[:20]})
    return {"checked": n, "mismatches": bad}
