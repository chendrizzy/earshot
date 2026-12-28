"""Row 36: per-client activity log, idempotency keys, client-name sanitising. Offline: no daemon, no audio."""
import json
import os
import time

import pytest

from earshot import activity
from earshot.core import EarshotError


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("EARSHOT_ACTIVITY", str(tmp_path / "act"))
    monkeypatch.setenv("EARSHOT_CLIENT", "agent-a")
    activity._store.clear()
    return tmp_path / "act"


def _lines(d, name):
    return [json.loads(x) for x in (d / f"{name}.jsonl").read_text().splitlines()]


class Fake:
    def __init__(self):
        self.n = 0

    def __call__(self, source, ring_s=30):
        self.n += 1
        return {"stream_id": self.n, "source": source}


def test_replay_returns_first_result_and_does_not_redo_work():
    f = Fake()
    a = activity.call("open_stream", f, "system", ring_s=5, idempotency_key="k1")
    b = activity.call("open_stream", f, "system", ring_s=5, idempotency_key="k1")
    assert f.n == 1 and b["stream_id"] == a["stream_id"] and b["idempotent_replay"] is True
    assert "idempotent_replay" not in a  # the stored first result is not mutated by the replay
    activity.call("open_stream", f, "system", ring_s=5, idempotency_key="k2")  # another key works again
    assert f.n == 2


def test_same_key_other_args_is_an_error_and_other_client_is_separate():
    f = Fake()
    activity.call("open_stream", f, "system", idempotency_key="k")
    with pytest.raises(EarshotError, match="different arguments"):
        activity.call("open_stream", f, "app:Music", idempotency_key="k")
    assert f.n == 1
    activity.call("open_stream", f, "app:Music", idempotency_key="k", client="agent-b")  # own scope
    assert f.n == 2


def test_failed_call_is_not_remembered_and_is_logged(isolated):
    def boom():
        raise EarshotError("nope")
    with pytest.raises(EarshotError):
        activity.call("capture_many", boom, idempotency_key="k")
    assert activity.call("capture_many", lambda: {"x": 1}, idempotency_key="k") == {"x": 1}
    assert [e["outcome"] for e in _lines(isolated, "agent-a")] == ["error", "ok"]


def test_ttl_expires_the_key(monkeypatch):
    f = Fake()
    activity.call("open_stream", f, "system", idempotency_key="k")
    monkeypatch.setattr(activity, "IDEMPOTENCY_TTL_S", -1)
    activity.call("open_stream", f, "system", idempotency_key="k")
    assert f.n == 2


def test_log_line_fields(isolated):
    f = Fake()
    activity.call("open_stream", f, "system", ring_s=5, idempotency_key="k")
    activity.call("open_stream", f, "system", ring_s=5, idempotency_key="k")
    first, second = _lines(isolated, "agent-a")
    assert {"time", "client", "tool", "args", "idempotency_key", "outcome", "duration_ms", "idempotent_replay"} <= set(first)
    assert first["client"] == "agent-a" and first["tool"] == "open_stream" and first["outcome"] == "ok"
    assert first["args"] == {"args": ["system"], "ring_s": 5} and first["idempotent_replay"] is False
    assert second["idempotent_replay"] is True and isinstance(first["duration_ms"], int)


def test_log_failure_does_not_fail_the_call(monkeypatch, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv("EARSHOT_ACTIVITY", str(blocker / "sub"))  # a path under a file: cannot be created
    assert activity.call("open_stream", Fake(), "system") == {"stream_id": 1, "source": "system"}


def test_client_name_sanitised_for_the_filename(isolated):
    for bad in ("../../x", "a/b:c d", "", "..."):
        n = activity.safe_name(bad)
        assert "/" not in n and ":" not in n and not n.startswith(".") and n
    activity.call("open_stream", Fake(), "system", client="earshot-mcp:123/../x")
    assert [p.name for p in isolated.iterdir()] == ["earshot-mcp_123_.._x.jsonl"]
    assert activity.read(client="earshot-mcp:123/../x")["matched"] == 1  # the real name stays in the entry


def test_read_filters_and_limit():
    f = Fake()
    for c in ("agent-a", "agent-b"):
        activity.call("open_stream", f, "system", client=c)
        activity.call("close_stream", f, "system", client=c)
    assert activity.read()["matched"] == 4
    assert {e["client"] for e in activity.read(client="agent-b")["entries"]} == {"agent-b"}
    assert {e["tool"] for e in activity.read(tool="close_stream")["entries"]} == {"close_stream"}
    r = activity.read(limit=1)
    assert len(r["entries"]) == 1 and r["matched"] == 4
    with pytest.raises(EarshotError):
        activity.read(limit=0)


def test_prune_removes_old_logs_and_enforces_size(isolated):
    activity.call("open_stream", Fake(), "system", client="old")
    activity.call("open_stream", Fake(), "system", client="new")
    old = isolated / "old.jsonl"
    t = time.time() - 40 * 86400
    os.utime(old, (t, t))
    r = activity.prune_logs(max_age_h=720, max_mb=0)
    assert r["removed"] == 1 and not old.exists() and (isolated / "new.jsonl").exists()
    big = isolated / "big.jsonl"
    big.write_text("x" * 2_000_000)
    os.utime(big, (time.time() - 100, time.time() - 100))
    assert activity.prune_logs(max_age_h=0, max_mb=1)["removed"] == 1 and not big.exists()  # oldest first


def test_open_key_is_forgotten_when_its_stream_closes(isolated):
    """A replayed open_stream must not return a stream that close_stream already closed."""
    f = Fake()
    a = activity.call("open_stream", f, "system", idempotency_key="k")
    activity.call("close_stream", lambda sid: {"closed": sid}, a["stream_id"])
    b = activity.call("open_stream", f, "system", idempotency_key="k")
    assert f.n == 2 and b["stream_id"] != a["stream_id"] and "idempotent_replay" not in b
    assert oct((isolated / "agent-a.jsonl").stat().st_mode & 0o777) == "0o600"
