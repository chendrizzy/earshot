"""Client for earshotd (`earshot-capture serve`): newline-delimited JSON over a unix socket."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from . import core


def sock_path() -> str:
    # read at call time so tests can point each process at a private daemon
    return os.environ.get("EARSHOT_SOCK") or str(Path.home() / "Library/Application Support/earshot/earshotd.sock")


def client_id() -> str:
    # the CLI sets EARSHOT_CLIENT so `earshot open` and a later `earshot close` are the same lease holder
    return os.environ.get("EARSHOT_CLIENT") or f"{Path(sys.argv[0]).name or 'python'}:{os.getpid()}"


def _roundtrip(path: str, req: dict, timeout: float) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(path)
        s.sendall((json.dumps(req) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                raise ConnectionError("daemon closed the connection")
            buf += chunk
    finally:
        s.close()
    return json.loads(buf)


# socket -> (pid, helper stat signature) of a daemon we already replaced for this helper build: if the replacement still
# differs, warn instead of restarting forever. Keyed by the signature so a LATER rebuild is judged afresh.
_replaced: dict[str, tuple] = {}


def _helper_sig() -> tuple | None:
    try:
        st = core.HELPER.resolve().stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def binary_matches(binary_id) -> bool:
    """Does the daemon's ping `binary_id` (its executable's path + mtime + size) describe the HELPER on disk now?

    Accepts the daemon's dict {path, mtime_ns, size}, or a string "path|mtime|size" (mtime in ns or s); both are
    compared field by field, never as substrings. Callers handle a missing binary_id separately: it is unknown, not different."""
    try:
        st = core.HELPER.resolve().stat()
    except OSError:
        return True  # no helper on disk to compare with; ensure_daemon reports that separately
    if not binary_id:
        return False
    paths = {str(core.HELPER), str(core.HELPER.resolve())}
    if isinstance(binary_id, dict):  # the daemon's format: {path (realpath), mtime_ns, size}
        return (str(binary_id.get("path")) in paths and binary_id.get("size") == st.st_size
                and binary_id.get("mtime_ns") == st.st_mtime_ns)
    parts = str(binary_id).rsplit("|", 2)
    if len(parts) != 3:
        return False
    path, mtime, size = parts
    return (path in paths and size == str(st.st_size)
            and mtime in {str(st.st_mtime_ns), str(int(st.st_mtime)), str(round(st.st_mtime))})


# A new process's first Core Audio call took 2.6-5.1 s under load (measured 30 Nov 2026), and the daemon answers
# ping only after it: 5 s failed cold starts.
START_S = 15.0


def _spawn() -> subprocess.Popen:
    log_dir = Path.home() / "Library/Logs/earshot"
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "earshotd.log", "ab") as log:
        return subprocess.Popen([str(core.HELPER), "serve"], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                         start_new_session=True)  # a racing second `serve` exits on the daemon's own lock


def _ping(path: str, wait_s: float = 0.0) -> dict | None:
    deadline = time.time() + wait_s
    while True:
        try:
            return _roundtrip(path, {"cmd": "ping"}, 2)
        except (OSError, ValueError):
            if time.time() >= deadline:
                return None
            time.sleep(0.05)


def ensure_daemon() -> list[str]:
    """Connect to a daemon built from the current helper binary, starting (or replacing) one if needed.

    Nobody listening: spawn `HELPER serve` detached, wait up to 5 s. A daemon whose binary_id is not HELPER's is
    stale (after `swift build` the old one keeps serving): with no open streams it is shut down and replaced; with
    streams open it is left alone and a warning comes back (returned list, also added to call() results)."""
    path = sock_path()
    ping = _ping(path)
    if ping is None:
        if not core.HELPER.exists():
            raise core.EarshotError(f"capture helper not built: {core.HELPER}. Run `swift build -c release` in capture/.")
        proc = _spawn()
        ping = _ping(path, START_S)
        if ping is None:
            proc.terminate()  # it may still come up later and sit orphaned on its socket until the idle exit
            raise core.EarshotError(f"earshotd did not start within {START_S:.0f} s; see {Path.home() / 'Library/Logs/earshot/earshotd.log'}")
    pid = ping.get("pid")
    if binary_matches(ping.get("binary_id")):  # one stat per call: a long-lived MCP server must notice a rebuild
        return []
    if not ping.get("binary_id"):  # built before the field: we cannot tell it differs, so never kill it on a guess
        return [f"earshotd (pid {pid}, version {ping.get('version')}) does not report binary_id, so it cannot be compared "
                f"with {core.HELPER}; if it predates the last build, run `earshot daemon stop` (it restarts on the next call)"]
    stale = f"earshotd (pid {pid}, version {ping.get('version')}) runs a different binary than {core.HELPER}"
    if ping.get("streams"):
        return [f"{stale}; it holds {ping['streams']} open stream(s), so it was not restarted: close them, then run "
                "`earshot daemon stop`"]
    if _replaced.get(path) == (pid, _helper_sig()):
        return [f"{stale}; it was already replaced once for this build and still differs"]
    try:
        _roundtrip(path, {"cmd": "shutdown"}, 5)
    except (OSError, ValueError):
        pass
    gone = time.time() + 3
    while _ping(path) is not None and time.time() < gone:
        time.sleep(0.05)
    if _ping(path) is not None:
        return [f"{stale}; shutdown did not stop it"]
    proc = _spawn()
    ping = _ping(path, START_S)
    if ping is None:
        proc.terminate()
        raise core.EarshotError(f"earshotd did not restart within {START_S:.0f} s; see {Path.home() / 'Library/Logs/earshot/earshotd.log'}")
    _replaced[path] = (ping.get("pid"), _helper_sig())
    return [] if binary_matches(ping.get("binary_id")) else [
        f"replacement earshotd (pid {ping.get('pid')}) still reports a binary_id that does not match {core.HELPER}"]


def call(cmd: str, timeout: float = 30, autostart: bool = True, **args) -> dict:
    """One request; raises EarshotError on {ok:false} or an unreachable daemon."""
    args = {k: v for k, v in args.items() if v is not None}
    args.setdefault("client", client_id())
    warnings = ensure_daemon() if autostart else []
    try:
        r = _roundtrip(sock_path(), {"id": 1, "cmd": cmd, **args}, timeout)
    except (OSError, ValueError) as e:
        raise core.EarshotError(f"earshotd unreachable at {sock_path()}: {e}")
    if not r.get("ok"):
        raise core.EarshotError(r.get("error", f"{cmd} failed"))
    r.pop("id", None)
    r.pop("ok", None)
    if warnings:
        r["warnings"] = warnings
    return r
