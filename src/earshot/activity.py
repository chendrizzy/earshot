"""Per-client identity, idempotency keys and an activity log for mutating / capturing calls.

The client name is the lease holder name the daemon already uses (EARSHOT_CLIENT, set by `earshot --client`, else
<argv0>:<pid>); an explicit `client` argument only names the log file and the idempotency scope, it does not change
who holds a stream lease. No roles: every agent is the owner's, the safety flags stay the guard.
"""
from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
from pathlib import Path

from .core import EarshotError, to_json

IDEMPOTENCY_TTL_S = float(os.environ.get("EARSHOT_IDEMPOTENCY_TTL_S", "600"))
IDEMPOTENCY_MAX = 64            # entries kept; oldest dropped first
LOG_MAX_AGE_H = float(os.environ.get("EARSHOT_ACTIVITY_MAX_AGE_H", "720"))  # 0 disables the age limit
LOG_MAX_MB = float(os.environ.get("EARSHOT_ACTIVITY_MAX_MB", "50"))         # whole dir; 0 disables the size limit
LOG_FILE_MB = 5                 # a client's file rotates to <client>.jsonl.1 past this (one generation kept)

_lock = threading.Lock()
_store: dict[tuple[str, str], tuple[float, str, dict]] = {}  # (client, key) -> (stored_at, signature, result)
_last_prune = 0.0


def log_dir() -> Path:  # read at call time so tests can point it elsewhere
    return Path(os.environ.get("EARSHOT_ACTIVITY") or Path.home() / "Library/Application Support/earshot/activity")


def client_name(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    from . import daemon  # lazy: daemon imports core
    return os.environ.get("EARSHOT_CLIENT") or daemon.client_id() or "anonymous"


def safe_name(client: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", client)[:64].strip(".") or "anonymous"


def _summ(v):
    if isinstance(v, str):
        return v[:200]
    if isinstance(v, (list, tuple)):
        return [_summ(x) for x in v[:20]]
    if isinstance(v, (int, float, bool)) or v is None:
        return v
    return str(v)[:200]


def prune_logs(max_age_h: float = LOG_MAX_AGE_H, max_mb: float = LOG_MAX_MB, now: float | None = None) -> dict:
    """Drops log files older than max_age_h, then the oldest until the directory is under max_mb."""
    now = time.time() if now is None else now
    files = []
    for f in log_dir().glob("*.jsonl*"):
        try:
            st = f.stat()
        except FileNotFoundError:
            continue
        files.append((st.st_mtime, st.st_size, f))
    files.sort(key=lambda x: x[0])
    total, removed = sum(x[1] for x in files), 0
    for mtime, size, f in files:
        if (max_age_h > 0 and now - mtime > max_age_h * 3600) or (max_mb > 0 and total > max_mb * 1e6):
            f.unlink(missing_ok=True)
            total -= size
            removed += 1
    return {"removed": removed, "kept_mb": round(total / 1e6, 1)}


def _append(client: str, entry: dict) -> None:
    global _last_prune
    d = log_dir()
    d.mkdir(mode=0o700, parents=True, exist_ok=True)  # args can hold paths, tab URLs, device names: owner-only
    path = d / f"{safe_name(client)}.jsonl"
    if path.exists() and path.stat().st_size > LOG_FILE_MB * 1e6:
        path.replace(path.with_name(path.name + ".1"))
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a") as f:
        f.write(to_json(entry) + "\n")
    if time.time() - _last_prune >= 60:
        _last_prune = time.time()
        prune_logs()


def call(tool: str, fn, *a, client: str | None = None, idempotency_key: str | None = None, **kw) -> dict:
    """Run fn(*a, **kw), log it, and (with idempotency_key) replay the first result for the same client + key within
    the TTL. The same key with different arguments is an error. Failed calls are logged but never remembered."""
    who = client_name(client)
    sig = json.dumps([tool, a, kw], sort_keys=True, default=str)
    t0 = time.time()
    replay, outcome, res = False, "ok", None
    try:
        if idempotency_key:
            now = time.time()
            with _lock:
                for k in [k for k, v in _store.items() if now - v[0] > IDEMPOTENCY_TTL_S]:
                    del _store[k]
                hit = _store.get((who, idempotency_key))
            if hit:
                if hit[1] != sig:
                    raise EarshotError(f"idempotency_key {idempotency_key!r} was already used with different arguments")
                replay, res = True, {**copy.deepcopy(hit[2]), "idempotent_replay": True}
        if not replay:
            res = fn(*a, **kw)
            if tool == "close_stream":  # a replayed open_stream must never hand back a stream that is already closed
                sid = a[0] if a else kw.get("stream_id")
                with _lock:
                    for k in [k for k, v in _store.items() if isinstance(v[2], dict) and v[2].get("stream_id") == sid]:
                        del _store[k]
            if idempotency_key:
                with _lock:
                    _store[(who, idempotency_key)] = (time.time(), sig, copy.deepcopy(res))
                    while len(_store) > IDEMPOTENCY_MAX:
                        del _store[min(_store, key=lambda k: _store[k][0])]
        return res
    except Exception:
        outcome = "error"
        raise
    finally:
        try:
            _append(who, {"time": t0, "client": who, "tool": tool,
                          "args": {**({"args": _summ(a)} if a else {}), **{k: _summ(v) for k, v in kw.items() if v is not None}},
                          "idempotency_key": idempotency_key, "outcome": outcome,
                          "duration_ms": round((time.time() - t0) * 1000), "idempotent_replay": replay})
        except Exception:  # a log write never fails the call it describes
            pass


def read(client: str | None = None, tool: str | None = None, limit: int = 50) -> dict:
    """Most recent entries (oldest first), optionally for one client and / or one tool."""
    if limit < 1:
        raise EarshotError("limit must be >= 1")
    d = log_dir()
    pat = f"{safe_name(client)}.jsonl*" if client else "*.jsonl*"
    entries = []
    for f in d.glob(pat) if d.is_dir() else []:
        for line in f.read_text(errors="replace").splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if (not client or e.get("client") == client) and (not tool or e.get("tool") == tool):
                entries.append(e)
    entries.sort(key=lambda e: e.get("time", 0))
    return {"entries": entries[-limit:], "matched": len(entries), "dir": str(d)}
