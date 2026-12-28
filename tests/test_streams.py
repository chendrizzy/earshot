"""v0.3 multi-stream: daemon client + core + MCP tools against a real earshotd on a private socket.

Non-live tests need no audio. Nothing here mutes the owner's apps: `system` is only opened unmuted (read-only),
and muted taps are only on afplay processes this file starts. Live tests (EARSHOT_LIVE=1) play muted afplay tones
(or into BlackHole 16ch) and need System Audio Recording permission.
"""
import asyncio
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest
import soundfile as sf
from mcp import ClientSession, StdioServerParameters, stdio_client

from earshot import core, daemon

LIVE = pytest.mark.skipif(os.environ.get("EARSHOT_LIVE") != "1", reason="live capture: set EARSHOT_LIVE=1")
SR = 48000


@pytest.fixture
def sock(monkeypatch, tmp_path):
    """A private daemon: own socket, own tab port, own clip dir. Auto-started by the client."""
    d = tempfile.mkdtemp(prefix="esT-", dir="/tmp")  # unix socket paths are limited to ~103 bytes
    path = f"{d}/d.sock"
    monkeypatch.setenv("EARSHOT_SOCK", path)
    monkeypatch.setenv("EARSHOT_TAB_PORT", str(48000 + os.getpid() % 1000))
    monkeypatch.setenv("EARSHOT_LEASE_TTL_S", "900")
    monkeypatch.setenv("EARSHOT_CLIPS", str(tmp_path / "clips"))  # MCP server subprocesses read it at import
    monkeypatch.setattr(core, "CLIP_DIR", tmp_path / "clips")
    yield path
    try:
        daemon.call("shutdown", autostart=False, timeout=5)
    except core.EarshotError:
        pass


@pytest.fixture
def quiet(tmp_path):
    """A running afplay of digital silence: a tap only delivers frames while some process outputs audio
    (a tap on an idle `system` fires no callbacks: docs/DESIGN.md §9.7). Taps use mute=True, so nothing is heard."""
    f = tmp_path / "quiet.wav"
    sf.write(f, np.zeros((SR * 60, 2), dtype=np.float32), SR, subtype="FLOAT")
    p = subprocess.Popen(["afplay", str(f)])
    time.sleep(0.5)
    yield f"pid:{p.pid}"
    p.kill()
    p.wait()


def err(fn, *a, **kw) -> str:
    with pytest.raises(core.EarshotError) as e:
        fn(*a, **kw)
    return str(e.value)


# ---- unit: protocol, errors, auto-start ------------------------------------------------------------

def test_autostart_ping_and_shutdown(sock):
    assert not os.path.exists(sock)
    with pytest.raises(core.EarshotError):
        daemon.call("ping", autostart=False)
    r = daemon.call("ping")  # spawns the daemon
    assert r["version"] == "0.4.0" and r["streams"] == 0 and r["socket"] == sock
    assert daemon.binary_matches(r["binary_id"]), (r["binary_id"], core.HELPER)  # the daemon we spawned is the helper on disk
    assert oct(os.stat(sock).st_mode & 0o777) == "0o600"
    assert daemon.call("ping", autostart=False)["pid"] == r["pid"]  # second call reuses it
    daemon.call("shutdown")
    deadline = time.time() + 5
    while os.path.exists(sock) and time.time() < deadline:
        time.sleep(0.05)
    assert not os.path.exists(sock)


def test_concurrent_autostart_spawns_one_daemon(sock):
    """Four clients race a cold start: all must reach the same single daemon (no unlink-before-bind fight)."""
    go = time.time() + 1.5  # common start line, so the pings really collide
    code = ("import time,sys;from earshot import daemon;time.sleep(max(0,float(sys.argv[1])-time.time()));"
            "print(daemon.call('ping')['pid'])")
    ps = [subprocess.Popen([sys.executable, "-c", code, str(go)], stdout=subprocess.PIPE, text=True) for _ in range(4)]
    pids = {p.communicate(timeout=60)[0].strip() for p in ps}
    assert all(p.returncode == 0 for p in ps), pids
    assert len(pids) == 1 and pids != {""}, pids
    assert daemon.call("ping", autostart=False)["pid"] == int(pids.pop())


def test_sources_and_error_paths(sock):
    s = core.list_sources("devices")
    assert s["devices"] and "apps" not in s
    assert "apps" in core.list_sources("apps") and core.list_sources("tabs")["tabs"] == []
    assert "kind must be" in err(core.list_sources, "nope")
    assert "unknown cmd" in err(daemon.call, "frobnicate")
    assert "source is required" in err(daemon.call, "open")
    assert "ring_s" in err(core.open_stream, "system", ring_s=0.5)
    assert "ring_s" in err(core.open_stream, "system", ring_s=601)
    assert "unknown source" in err(core.open_stream, "bogus")
    assert "needs a number" in err(core.open_stream, "pid:abc")
    assert "no audio process" in err(core.open_stream, "pid:999999")
    assert "needs at least one item" in err(core.open_stream, "system-except:")
    assert "needs at least one item" in err(core.open_stream, "system-except:1,,2")
    assert "no audio process matches '999999'" in err(core.open_stream, "system-except:999999")
    assert "no audio process matches 'no.such.app-xyz'" in err(core.open_stream, "system-except:no.such.app-xyz")
    assert "no device matches" in err(core.open_stream, "device:no-such-device-xyz")
    assert "unknown source" in err(core.open_stream, "tab:b1")  # tab needs <browser>:<tab id>
    assert "no stream 42" in err(core.levels, 42)
    assert "no stream 42" in err(core.close_stream, 42)
    assert "tab must be" in err(core.route_tab, "system")
    assert core.streams()["streams"] == []  # none of the failures leaked a stream


def test_bad_args_on_a_real_stream(sock):
    sid = core.open_stream("system", ring_s=5)["stream_id"]  # unmuted: read-only
    assert "give last_s" in err(core.snapshot, sid)
    assert "give last_s" in err(core.snapshot, sid, last_s=1, from_unix=1, to_unix=2)
    assert "give last_s" in err(core.snapshot, sid, from_unix=1)
    assert "last_s must be > 0" in err(core.snapshot, sid, last_s=-1)
    now = time.time()
    assert "after from_unix" in err(core.snapshot, sid, from_unix=now, to_unix=now - 1)
    assert "seconds must be" in err(core.record_stream, sid, 0)
    assert "ring_s" in err(core.record_stream, sid, 6)  # more than the ring holds
    assert "until must be" in err(core.wait_for, sid, until="eventually")
    assert "out must be an absolute path" in err(daemon.call, "snapshot", stream_id=sid, last_s=1, out="rel.wav")
    assert "window_s must be > 0" in err(core.levels, sid, window_s=0)


def test_silent_stream_snapshot_record_levels_and_close(sock, quiet):
    o = core.open_stream(quiet, ring_s=5, mute=True)
    assert o["shared"] is False and o["kind"] == "app" and o["rate"] > 0
    time.sleep(1.0)
    s = core.snapshot(o["stream_id"], last_s=0.5)
    assert s["clip_id"].startswith("clp_") and s["source"] == quiet and abs(s["duration_s"] - 0.5) < 0.05
    assert core.resolve(s["clip_id"]).exists() and (core.CLIP_DIR / f"{s['clip_id']}.json").exists()
    meta = json.loads((core.CLIP_DIR / f"{s['clip_id']}.json").read_text())
    assert meta["clip_id"] == s["clip_id"] and meta["start_unix"] == s["start_unix"]
    r = core.record_stream(o["stream_id"], 0.5)
    assert abs(r["duration_s"] - 0.5) < 0.05 and r["start_unix"] > s["start_unix"]
    assert core.levels(o["stream_id"])["frames"] > 0
    w = core.wait_for(o["stream_id"], "silence", threshold_db=0, hold_s=0.2, timeout_s=3)  # 0 dB: ambient audio on a shared Mac cannot reach it
    assert w["met"] is True and w["at_unix"] is not None
    w = core.wait_for(o["stream_id"], "sound", threshold_db=0, timeout_s=0.4)
    assert w["met"] is False and w["waited_s"] >= 0.4
    st = core.streams()["streams"][0]
    assert st["stream_id"] == o["stream_id"] and st["leases"] == [daemon.client_id()] and not st["stalled"]
    assert core.close_stream(o["stream_id"])["closed"] is True
    assert core.streams()["streams"] == []
    assert "no stream" in err(core.levels, o["stream_id"])


def test_two_leases_share_one_stream(sock, quiet):
    a = core.open_stream(quiet, ring_s=5, mute=True)
    b = daemon.call("open", source=quiet, ring_s=5, mute=True, client="other:1")
    assert b["shared"] is True and b["stream_id"] == a["stream_id"] and b["leases"] == 2
    c = core.open_stream(quiet, ring_s=5, mute=False)  # different mute flag: a different stream
    assert c["stream_id"] != a["stream_id"]
    assert core.close_stream(a["stream_id"])["closed"] is False  # other:1 still holds it
    assert daemon.call("close", stream_id=a["stream_id"], client="other:1")["closed"] is True
    assert "holds no lease" in err(daemon.call, "close", stream_id=c["stream_id"], client="stranger:9")
    core.close_stream(c["stream_id"])


def test_capture_many_same_window_and_cleanup(sock, quiet):
    r = core.capture_many([quiet, quiet], seconds=1.0, mute=True)
    assert len(r["clips"]) == 2 and r["window"]["to_unix"] - r["window"]["from_unix"] == pytest.approx(1.0)
    for c in r["clips"]:
        assert abs(c["duration_s"] - 1.0) < 0.05 and core.resolve(c["clip_id"]).exists()
        assert c["start_unix"] == pytest.approx(r["window"]["from_unix"], abs=0.01)
    assert core.streams()["streams"] == []  # it closed what it opened
    # a failing source does not cost the others: per-source entries, input order, everything closed
    r = core.capture_many([quiet, "pid:999999", "bogus"], seconds=1.0, mute=True)
    ok, bad, bogus = r["clips"]
    assert [c["source"] for c in r["clips"]] == [quiet, "pid:999999", "bogus"] and r["failed"] == 2
    assert abs(ok["duration_s"] - 1.0) < 0.05 and "error" not in ok and "gaps_in_window" in ok
    assert "no audio process" in bad["error"] and "clip_id" not in bad and "unknown source" in bogus["error"]
    assert core.streams()["streams"] == []
    r = core.capture_many(["pid:999999"], seconds=0.5)  # all failing is still a result, not an exception
    assert r["failed"] == 1 and core.streams()["streams"] == []
    assert "must not be empty" in err(core.capture_many, [])
    assert "seconds must be" in err(core.capture_many, [quiet], seconds=0)
    kept = core.capture_many([quiet], seconds=0.5, mute=True, keep=True)
    assert len(core.streams()["streams"]) == 1
    core.close_stream(kept["clips"][0]["stream_id"])


def test_capture_many_closes_streams_when_a_snapshot_fails(sock, quiet, monkeypatch):
    real = core.snapshot

    def boom(sid, **kw):
        raise core.EarshotError("snapshot exploded")
    monkeypatch.setattr(core, "snapshot", boom)
    r = core.capture_many([quiet], seconds=0.5, mute=True)
    assert r["clips"][0]["error"] == "snapshot exploded" and r["clips"][0]["stream_id"]
    monkeypatch.setattr(core, "snapshot", real)
    assert core.streams()["streams"] == []


def test_analyze_clip_reports_stream_gap_and_short_warning(tmp_path, monkeypatch):
    """Stream clips carry gaps_in_window (not capture_timeline_gaps) and maybe warning_short: analyze_clip must say so."""
    monkeypatch.setattr(core, "CLIP_DIR", tmp_path)
    t = np.arange(SR) / SR
    sf.write(tmp_path / "clp_aaaa1111.wav", (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), SR)
    (tmp_path / "clp_aaaa1111.json").write_text(json.dumps(
        {"source": "pid:1", "gaps_in_window": 2, "requested_s": 5.0, "warning_short": "returned 1.000 s of the 5.0 s requested"}))
    r = core.analyze_clip("clp_aaaa1111")
    assert r["capture"]["gaps_in_window"] == 2 and "capture has holes" in r["capture"]["note"]
    assert r["capture"]["warning_short"].startswith("returned 1.000") and any("capture is short" in n for n in r["notes"])
    assert any("DAC" in n for n in r["notes"])  # the standing note survives


# ---- unit: shared protocol decisions (no daemon, no audio hardware) ----------------------------------

def test_silence_is_null_in_every_db_field():
    r = core.silence_null({"peak_db": -999, "rms_db": -999.0, "level": {"peak_db": -999, "rms_db": -30.5},
                           "peak_dbfs": -999, "frames": -999, "streams": [{"level": {"peak_db": -999}}]})
    assert r["peak_db"] is None and r["rms_db"] is None and r["peak_dbfs"] is None
    assert r["level"] == {"peak_db": None, "rms_db": -30.5}
    assert r["frames"] == -999 and r["streams"][0]["level"]["peak_db"] is None  # only *_db keys, nested too
    assert core.silence_null({"peak_db": -90.0})["peak_db"] == -90.0  # a real quiet level stays a number


def test_capture_meta_present_and_hole_events_converted():
    r = core.with_capture_meta({"capture_gap_events": [{"at_s": 1.5, "missing_s": 0.02}]})
    assert r["capture_holes"] == [{"at_s": 1.5, "dur_ms": 20.0, "kind": "gap"}]
    assert r["sample_exact"] is False and "time_reference" in r and "capture_meta_warning" in r
    done = core.with_capture_meta({"capture_holes": [], "time_reference": "presentation", "latency_ms": 12.0,
                                   "channels": 2, "downmixed_from": None, "channels_dropped": 0})
    assert done["capture_holes"] == [] and "capture_meta_warning" not in done and done["latency_ms"] == 12.0
    assert core.with_capture_meta({})["capture_holes"] is None  # unknown, not "no holes"


def test_analyze_clip_surfaces_capture_meta_and_passes_holes(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "CLIP_DIR", tmp_path)
    t = np.arange(2 * SR) / SR
    sf.write(tmp_path / "clp_bbbb2222.wav", (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), SR)
    (tmp_path / "clp_bbbb2222.json").write_text(json.dumps({
        "source": "app:x", "capture_holes": [{"at_s": 1.0, "dur_ms": 4.0, "kind": "gap"}], "time_reference": "presentation",
        "latency_ms": 31.0, "channels": 6, "downmixed_from": 6, "channels_dropped": 4}))
    seen = {}
    real = core.analyze
    monkeypatch.setattr(core, "analyze", lambda x, sr, **kw: seen.update(kw) or real(x, sr))
    r = core.analyze_clip("clp_bbbb2222", start_s=0.5, end_s=1.8)
    assert seen["capture_holes"] == [{"at_s": 0.5, "dur_ms": 4.0, "kind": "gap"}]  # selection-relative
    assert r["capture"]["time_reference"] == "presentation" and r["capture"]["downmixed_from"] == 6
    assert any("mixdown of 6" in n for n in r["notes"]) and any("not sample-exact" in n for n in r["notes"])
    assert any("latency 31.0 ms" in n for n in r["notes"])
    assert r["loudness"]["absolute_level_valid"] is False  # unknown mixdown gain: no absolute level claim
    seen.clear()
    core.analyze_clip("clp_bbbb2222", start_s=1.5)  # the hole is before the selection: nothing to pass
    assert "capture_holes" not in seen


def test_source_scoped_hole_is_reported_not_masked(tmp_path, monkeypatch):
    """Protocol: a 'source' hole (one tab sub-source late, the mix continuous) is sources_missing + a warning. Every
    hole reaches analysis with its scope, source and cause kept (analysis alone decides what masks: only 'stream'),
    so a real click beside a source hole still counts."""
    monkeypatch.setattr(core, "CLIP_DIR", tmp_path)
    x = (0.3 * np.sin(2 * np.pi * 440 * np.arange(2 * SR) / SR)).astype(np.float32)
    x[SR] += 0.5
    sf.write(tmp_path / "clp_cccc3333.wav", x, SR, subtype="FLOAT")
    (tmp_path / "clp_cccc3333.json").write_text(json.dumps({"source": "tab:b:1", "capture_holes": [
        {"at_s": 1.0, "dur_ms": 40.0, "kind": "gap", "scope": "source", "source": "frame:2", "cause": "late"}]}))
    seen = {}
    real = core.analyze
    monkeypatch.setattr(core, "analyze", lambda x, sr, **kw: seen.update(kw) or real(x, sr, **kw))
    r = core.analyze_clip("clp_cccc3333")
    assert seen["capture_holes"] == [{"at_s": 1.0, "dur_ms": 40.0, "kind": "gap", "scope": "source",
                                      "source": "frame:2", "cause": "late"}]
    assert r["clicks"]["count"] >= 1 and not r["capture_artefacts"] and "reopen" in r["sources_warning"]
    assert r["sources_missing"] == [{"source": "frame:2", "at_s": 1.0, "dur_ms": 40.0, "cause": "late"}]
    assert any("sub-source" in n and "Remedy" in n for n in r["notes"])
    assert "note" not in r["capture"]  # the "events were masked" note is for stream holes only


def test_levels_and_wait_carry_downmix_labels(monkeypatch):
    monkeypatch.setattr(core, "_d", lambda cmd, **kw: {"peak_db": -3.0, "level": {"rms_db": -20.0}, "downmixed_from": 16,
                                                         "channels_dropped": 14} if cmd == "wait" else {"peak_db": -3.0})
    w = core.wait_for(1)
    assert w["downmixed_from"] == 16 and w["channels_dropped"] == 14 and w["absolute_level_valid"] is False
    assert w["level"]["absolute_level_valid"] is False
    lv = core.levels(1)  # an old daemon says nothing: unknown (null), not a clean bill
    assert lv["downmixed_from"] is None and lv["channels_dropped"] is None and "absolute_level_valid" not in lv


def test_fidelity_note_states_cause_as_likely():
    assert "likely" in core.FIDELITY_NOTE and "not verified" in core.FIDELITY_NOTE
    assert "resampled to the clock device" not in core.FIDELITY_NOTE  # an unverified cause was stated as fact


def test_analyze_file_reads_meta_sidecar_and_layout(tmp_path):
    # a plain file with a <file>.meta.json (tabtap writes one) gets its holes masked; a plain file gets no capture note
    t = np.arange(2 * SR) / SR
    x = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    x[SR] += 0.5  # a click inside the capture hole
    f = tmp_path / "tab.wav"
    sf.write(f, x, SR, subtype="FLOAT")
    plain = core.analyze_clip(str(f))
    assert plain["clicks"]["count"] >= 1 and "capture" not in plain
    assert not any("captured float signal" in n for n in plain["notes"])
    (tmp_path / "tab.wav.meta.json").write_text(json.dumps({"capture_holes": [{"at_s": 1.0, "dur_ms": 2.0, "kind": "loss"}],
                                                            "time_reference": "presentation"}))
    r = core.analyze_clip(str(f))
    assert r["clicks"]["count"] == 0 and r["capture_artefacts"], r["capture_artefacts"]
    six = tmp_path / "six.wav"
    sf.write(six, np.zeros((SR, 6), np.float32) + 0.1 * x[:SR, None], SR, subtype="FLOAT")
    assert "5.1" in core.analyze_clip(str(six), layout="5.1")["loudness"]["channel_weights"]
    with pytest.raises(core.EarshotError):
        core.analyze_clip(str(six), layout="7.1")


def test_capture_many_reports_offsets_and_labels_mixed_rates(monkeypatch):
    t = time.time()
    snaps = {1: {"clip_id": "clp_1", "start_unix": None, "sample_rate": 48000, "time_reference": "presentation", "latency_ms": 40.0},
             2: {"clip_id": "clp_2", "start_unix": None, "sample_rate": 44100, "time_reference": "presentation", "latency_ms": 12.5}}
    monkeypatch.setattr(core, "open_stream", lambda src, **kw: {"stream_id": 1 if src == "a" else 2, "shared": False})
    monkeypatch.setattr(core, "streams", lambda: {"streams": [{"stream_id": 1, "last_write_unix": t + 1e6},
                                                               {"stream_id": 2, "last_write_unix": t + 1e6}]})
    monkeypatch.setattr(core, "close_stream", lambda i: {})
    monkeypatch.setattr(core, "snapshot", lambda i, from_unix, to_unix: {**snaps[i], "start_unix": from_unix + 0.002 * i})
    r = core.capture_many(["a", "b"], seconds=0.1)
    assert [c["start_offset_ms"] for c in r["clips"]] == [2.0, 4.0]
    assert r["mixed_rates"] is True and r["sample_rates"] == {"a": 48000, "b": 44100} and "nothing was resampled" in r["note"]
    assert r["time_references"] == ["presentation"] and r["alignment_uncertainty_ms"] is None and r["latency_spread_ms"] == 27.5


def test_compare_clips_refuses_mixed_rates_unless_resample_is_asked(tmp_path):
    def tone(sr, name):
        t = np.arange(3 * sr) / sr
        x = (0.25 * np.sin(2 * np.pi * 997 * t)).astype(np.float32)
        sf.write(tmp_path / name, np.stack([x, x], 1), sr, subtype="FLOAT")
        return str(tmp_path / name)
    a, b = tone(44100, "a.wav"), tone(48000, "b.wav")
    assert "resample_to" in err(core.compare_clips, a, b)
    r = core.compare_clips(a, b, resample_to=48000)
    assert [(x["side"], x["from"], x["to"]) for x in r["resampled"]] == [("a", 44100, 48000)]  # only the side that differs
    assert "resample_poly" in r["resampled"][0]["method"]
    assert abs(r["delta"]["loudness_lu"]) < 0.1  # same tone, different rate: ~0 LU after a band-limited resample
    assert not core.compare_clips(b, b).get("resampled")  # same rate: nothing resampled
    assert "between 8000" in err(core.compare_clips, a, b, resample_to=10)


def test_binary_id_check_and_stale_daemon_restart(monkeypatch, tmp_path):
    fake = tmp_path / "earshot-capture"
    fake.write_bytes(b"x" * 123)
    os.utime(fake, ns=(1700000123000000000, 1700000123000000000))  # the size's digits inside the mtime: no substring match
    monkeypatch.setattr(core, "HELPER", fake)
    st = fake.stat()
    good = f"{fake.resolve()}|{st.st_mtime_ns}|{st.st_size}"  # string form, for daemons that send one
    dct = {"path": str(fake.resolve()), "mtime_ns": st.st_mtime_ns, "size": st.st_size}
    assert daemon.binary_matches(good) and daemon.binary_matches(dct)
    assert not daemon.binary_matches({**dct, "mtime_ns": st.st_mtime_ns + 1}) and not daemon.binary_matches({**dct, "size": 1})
    assert not daemon.binary_matches(good.replace("|123", "|124")) and not daemon.binary_matches(None)
    assert not daemon.binary_matches(f"/elsewhere/earshot-capture|{st.st_mtime_ns}|{st.st_size}")

    events, state = [], {"up": True, "streams": 0, "bid": "old"}  # "old": a binary_id that is not this helper's
    monkeypatch.setattr(daemon, "_replaced", {})
    monkeypatch.setattr(daemon, "sock_path", lambda: "/nonexistent.sock")
    monkeypatch.setattr(daemon, "_spawn", lambda: events.append("spawn") or state.update(up=True, bid=good))
    def ping(path, wait_s=0.0):
        return {"pid": 7 + len(events), "streams": state["streams"], "binary_id": state["bid"], "version": "x"} if state["up"] else None
    def rt(path, req, timeout):
        events.append(req["cmd"])
        state["up"] = False
        return {"ok": True}
    monkeypatch.setattr(daemon, "_ping", ping)
    monkeypatch.setattr(daemon, "_roundtrip", rt)
    assert daemon.ensure_daemon() == [] and events == ["shutdown", "spawn"]  # stale + no streams: replaced
    events.clear()
    assert daemon.ensure_daemon() == [] and events == []  # matching binary: left alone
    state.update(bid="old", streams=2)
    monkeypatch.setattr(daemon, "_replaced", {})
    w = daemon.ensure_daemon()
    assert events == [] and "2 open stream" in w[0]  # stale but holding streams: warn, never kill
    state.update(bid=None, streams=0)
    w = daemon.ensure_daemon()
    assert events == [] and "does not report binary_id" in w[0]  # unknown is not different: no kill on a guess


def test_long_lived_client_notices_a_rebuilt_binary(monkeypatch, tmp_path):
    """A resident MCP server calls ensure_daemon for hours: a `swift build` in between must be noticed on the next
    connect (the old per-pid cache judged each daemon once and never looked again)."""
    fake = tmp_path / "earshot-capture"
    fake.write_bytes(b"v1" * 50)
    monkeypatch.setattr(core, "HELPER", fake)
    def bid():
        st = fake.stat()
        return {"path": str(fake.resolve()), "mtime_ns": st.st_mtime_ns, "size": st.st_size}
    events, state = [], {"bid": bid(), "up": True}
    monkeypatch.setattr(daemon, "_replaced", {})
    monkeypatch.setattr(daemon, "sock_path", lambda: "/nonexistent.sock")
    monkeypatch.setattr(daemon, "_spawn", lambda: events.append("spawn") or state.update(up=True, bid=bid()))
    monkeypatch.setattr(daemon, "_ping", lambda path, wait_s=0.0: (
        {"pid": 7, "streams": 0, "binary_id": state["bid"], "version": "x"} if state["up"] else None))
    monkeypatch.setattr(daemon, "_roundtrip", lambda path, req, timeout: events.append(req["cmd"]) or state.update(up=False) or {"ok": True})
    assert daemon.ensure_daemon() == [] and events == []  # current binary: left alone
    fake.write_bytes(b"v2" * 60)  # rebuilt while the same daemon pid keeps running
    assert daemon.ensure_daemon() == [] and events == ["shutdown", "spawn"]
    events.clear()
    assert daemon.ensure_daemon() == [] and events == []


def test_server_wording_states_measured_and_not_measured():
    from earshot import server
    ins = server.mcp.instructions if hasattr(server.mcp, "instructions") else ""
    assert "Not measured" in ins and "listener would" not in ins and "time_reference" in ins and "whole bundle" in ins
    from earshot.analysis import NOT_MEASURED
    assert all(item in ins for item in NOT_MEASURED)  # the list comes from the analysis, so it cannot drift from it
    assert "not measured: distortion, aliasing, noise, comb filtering, polarity" not in ins.lower()  # old wording
    assert all(w in ins for w in ("noise floor", "polarity", "comb-filter", "sources_missing", "absolute_level_valid"))
    assert "listening facts" not in (server.__doc__ or "")
    docs = {t.name: t.description for t in asyncio.run(server.mcp.list_tools())}
    assert all(w in docs["analyze_clip"] for w in ("noise floor", "LRA", "true_peak_overs", "not_measured", "sources_missing"))
    assert "0.1 LU" in docs["compare_clips"] and "cross-correlation" in docs["compare_clips"] and "third-octave" in docs["compare_clips"]
    assert "downmixed_from" in docs["stream_levels"] and "downmixed_from" in docs["wait_for_sound"]
    bad = server._run(lambda: (_ for _ in ()).throw(ValueError("Audio must have five channels or less")))
    assert json.loads(bad) == {"ok": False, "error": "ValueError: Audio must have five channels or less"}


def test_play_refuses_default_output_and_bad_input(sock, tmp_path):
    assert "no such clip or file" in err(core.play_to_device, "BlackHole 16ch", "clp_00000000")
    f = tmp_path / "tone.wav"  # real file, so a broken guard would fail loudly by playing; never reached
    sf.write(f, np.zeros((SR // 10, 2), np.float32), SR)
    out = core.list_sources("devices")["devices"]
    default = next((d for d in out if d.get("default_output")), None)
    if default is None:
        pytest.skip("daemon lists no default output device")
    assert "default" in err(core.play_to_device, default["name"], str(f)).lower()


def _wait_gone(timeout):
    t0 = time.time()
    while core.streams()["streams"] and time.time() - t0 < timeout:
        time.sleep(0.25)
    return time.time() - t0


def test_lease_dropped_when_client_pid_dies(sock):
    """Lease held by a "<prog>:<pid>" client: dropped at the next 1 s sweep once that pid is gone, long before the TTL."""
    code = ("import sys,time; from earshot import core; core.open_stream('system', ring_s=5); "
            "print('up', flush=True); time.sleep(600)")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, env=dict(os.environ))
    try:
        assert p.stdout.readline().strip() == b"up"
        assert daemon.call("ping", autostart=False)["lease_ttl_s"] == 900
        assert len(core.streams()["streams"]) == 1
        os.kill(p.pid, signal.SIGKILL)  # no close, no goodbye
        p.wait()  # reaped: a zombie still answers kill(pid, 0), so only a reaped pid tests the dead-pid path
        el = _wait_gone(8)
        assert core.streams()["streams"] == [], "leaked stream after the client died"
        assert el < 4, f"dropped after {el:.1f} s: the dead-pid sweep, not the 900 s TTL, must drop it"
    finally:
        p.kill()
        p.wait()


def test_lease_ttl_expiry_for_pidless_client(sock, monkeypatch):
    """A client name with no pid (the CLI's) is never pid-checked: only the TTL, refreshed on use, ends it."""
    monkeypatch.setenv("EARSHOT_LEASE_TTL_S", "2")
    sid = daemon.call("open", source="system", ring_s=5, client="agent-x")["stream_id"]
    assert daemon.call("ping", autostart=False)["lease_ttl_s"] == 2
    for _ in range(2):  # use keeps it alive past the TTL
        time.sleep(1)
        daemon.call("levels", stream_id=sid, client="agent-x")
    time.sleep(1)
    refreshed = time.time()  # the levels read can be slow; count the TTL from the refresh, not from the reply
    daemon.call("levels", stream_id=sid, client="agent-x")
    assert [s["leases"] for s in core.streams()["streams"]] == [["agent-x"]]
    _wait_gone(8)
    assert core.streams()["streams"] == [], "pid-less lease never expired"
    age = time.time() - refreshed
    assert 1.5 < age < 8, age


def _silence(path, secs=60):
    sf.write(path, np.zeros((SR * secs, 2), dtype=np.float32), SR, subtype="FLOAT")


def test_tapped_pid_exit_reports_source_alive_false(sock, tmp_path):
    """pid: source whose process exits: the stream keeps its timeline (silence) but says source_alive false + warning."""
    f = tmp_path / "q.wav"
    _silence(f)
    p = subprocess.Popen(["afplay", str(f)])
    try:
        time.sleep(0.5)
        o = core.open_stream(f"pid:{p.pid}", ring_s=5, mute=True)
        assert o["source_alive"] is True and "warning" not in o
        t0 = time.time()  # the ring must hold audio before the kill, else the later snapshot is rightly "no audio yet"
        while not core.levels(o["stream_id"])["frames"] and time.time() - t0 < 10:
            time.sleep(0.1)
        p.kill()
        p.wait()
        deadline = time.time() + 5
        while (st := core.streams()["streams"][0])["source_alive"] and time.time() < deadline:
            time.sleep(0.2)
        assert st["source_alive"] is False and f"tapped process {p.pid} exited" in st["warning"], st
        s = core.snapshot(o["stream_id"], last_s=0.5)
        assert s["source_alive"] is False and "exited" in s["warning"]
        d = core.diagnose(o["stream_id"])
        assert d["silent"] is True and d["cause"] == "source_alive" and "open the new pid" in d["remedy"], d
        ev = _wait_event(epoch_of(), 0, lambda e: e["type"] == "source_alive_changed" and e["stream_id"] == o["stream_id"])
        assert ev and ev["source_alive"] is False, ev  # the 1 s sweeper reports it
        core.close_stream(o["stream_id"])
    finally:
        p.kill()
        p.wait()


def epoch_of():
    return core.events(limit=1)["epoch"]


def _events_all(epoch, after=0, **kw):
    """Every event after `after` in this epoch (pages through `more`)."""
    out = []
    while True:
        r = core.events(after_seq=after, epoch=epoch, **kw)
        assert r["resync_required"] is False, r
        out += r["events"]
        after = r["next_after_seq"]
        if not r["more"]:
            return out


def _wait_event(epoch, after, pred, timeout=8.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        hit = [e for e in _events_all(epoch, after) if pred(e)]
        if hit:
            return hit[0]
        time.sleep(0.1)
    return None


def test_events_cursor_resync_snapshot_and_stream_events(sock, quiet):
    first = core.events()
    assert first["resync_required"] is True and "first call" in first["resync_reason"]
    snap = first["snapshot"]
    assert {"apps", "devices", "tabs", "browsers", "streams"} <= set(snap) and first["snapshot_seq"] == first["last_seq"]
    ep, cur = first["epoch"], first["next_after_seq"]
    again = core.events(after_seq=cur, epoch=ep)
    assert again["resync_required"] is False and "snapshot" not in again and again["epoch"] == ep
    o = core.open_stream(quiet, ring_s=5, mute=True)
    core.close_stream(o["stream_id"])
    got = _events_all(ep, cur, categories=["stream"])
    kinds = [(e["type"], e["stream_id"]) for e in got]
    assert ("stream_opened", o["stream_id"]) in kinds and ("stream_closed", o["stream_id"]) in kinds, got
    seqs = [e["seq"] for e in got]
    assert seqs == sorted(seqs) and all(e["category"] == "stream" and e["unix"] > 0 for e in got)
    assert all(e["category"] == "device" for e in core.events(after_seq=cur, epoch=ep, categories=["device"])["events"])
    assert "categories must be" in err(core.events, categories=["bogus"])
    assert "limit must be" in err(core.events, limit=0)
    stale = core.events(after_seq=cur, epoch="not-this-daemon")
    assert stale["resync_required"] is True and "epoch changed" in stale["resync_reason"] and "snapshot" in stale
    ahead = core.events(after_seq=stale["last_seq"] + 100, epoch=ep)
    assert ahead["resync_required"] is True and "ahead" in ahead["resync_reason"]
    # a restarted daemon is a new epoch: the old cursor resyncs
    daemon.call("shutdown", autostart=False)
    t0 = time.time()
    while daemon._ping(sock) is not None and time.time() - t0 < 5:
        time.sleep(0.05)
    assert core.events(after_seq=cur, epoch=ep)["resync_required"] is True


def test_events_process_appears_starts_output_and_goes(sock, tmp_path):
    """HAL listeners, no polling: a spawned afplay (digital silence, never audible) appears as a Core Audio process,
    starts output, and is gone after it is killed."""
    ep = epoch_of()
    cur = core.events(after_seq=0, epoch=ep)["last_seq"]
    f = tmp_path / "q.wav"
    _silence(f, 30)
    p = subprocess.Popen(["afplay", str(f)])
    try:
        is_p = lambda t: lambda e: e["type"] == t and e.get("pid") == p.pid  # noqa: E731
        assert _wait_event(ep, cur, is_p("process_appeared")), "no process_appeared for the spawned afplay"
        assert _wait_event(ep, cur, lambda e: is_p("output_started")(e) or (is_p("process_appeared")(e) and e["playing"])), \
            "afplay never reported running output"
        p.kill()
        p.wait()
        assert _wait_event(ep, cur, is_p("process_gone")), "no process_gone after kill"
    finally:
        p.kill()
        p.wait()


def test_diagnose_digital_silence_from_the_source(sock, quiet):
    """A playing process that outputs exact zeros: every check before `signal` passes, cause = signal."""
    o = core.open_stream(quiet, ring_s=5, mute=True)
    t0 = time.time()
    while core.levels(o["stream_id"], window_s=1.0)["frames"] < SR * 0.9 and time.time() - t0 < 10:
        time.sleep(0.1)
    d = core.diagnose(o["stream_id"])
    assert d["silent"] is True and d["cause"] == "signal" and "exactly zero" in d["detail"], d
    names = [c["check"] for c in d["checks"]]
    assert names == ["permission", "source_alive", "source_playing", "stream_running", "signal"], names
    assert all(c["ok"] is True for c in d["checks"][:4]), d["checks"]
    assert d["level"]["peak_db"] is None and "window_s must be" in err(core.diagnose, o["stream_id"], window_s=0)
    core.close_stream(o["stream_id"])


@LIVE
def test_app_source_rebuilds_when_the_app_restarts(sock, tmp_path):
    """app:<name> whose only process exits reports source_alive false, then re-resolves and rebuilds onto the
    restarted process. The "app" is a uniquely named copy of the capture helper waiting to `play` silence into
    BlackHole 16ch (it registers with Core Audio at once and never plays during the test); a copy of afplay
    is killed by macOS, and a symlink keeps the name afplay (other sessions' afplay would match). Unmuted."""
    if "BlackHole 16ch" not in [d["name"] for d in core.list_sources("devices")["devices"]]:
        pytest.skip("BlackHole 16ch is not installed")
    name = "esaf" + os.urandom(3).hex()  # proc_name is capped at 16 chars
    exe = tmp_path / name
    exe.write_bytes(core.HELPER.read_bytes())
    exe.chmod(0o755)
    f = tmp_path / "q.wav"
    _silence(f, 1)
    run = [str(exe), "play", "--device", "BlackHole 16ch", "--file", str(f), "--delay-s", "120"]
    a = subprocess.Popen(run, stdout=subprocess.DEVNULL)
    b = None
    try:
        deadline = time.time() + 5
        while True:
            try:
                o = core.open_stream(f"app:{name}", ring_s=5)  # unmuted: read-only
                break
            except core.EarshotError:
                if time.time() > deadline:
                    raise
                time.sleep(0.1)
        assert o["source_alive"] is True and [x["pid"] for x in o["detail"]["processes"]] == [a.pid], o
        a.kill()
        a.wait()
        deadline = time.time() + 5
        while (st := core.streams()["streams"][0])["source_alive"] and time.time() < deadline:
            time.sleep(0.2)
        assert st["source_alive"] is False and "app's processes" in st["warning"], st
        b = subprocess.Popen(run, stdout=subprocess.DEVNULL)
        deadline = time.time() + 40  # rebuild backoff 1, 2, 4, 8 ... s since a's exit
        while time.time() < deadline:
            st = core.streams()["streams"][0]
            if st["source_alive"] and [x["pid"] for x in st["detail"]["processes"]] == [b.pid]:
                break
            time.sleep(0.25)
        assert st["source_alive"] is True and [x["pid"] for x in st["detail"]["processes"]] == [b.pid], st
        assert st["rebuilds"] >= 1 and "warning" not in st and not st["stalled"], st
        core.close_stream(o["stream_id"])
    finally:
        for p in (a, b):
            if p:
                p.kill()
                p.wait()


def _helper_app(tmp_path):
    """A uniquely named copy of the capture helper waiting to `play` silence into BlackHole 16ch: registers with
    Core Audio at once and never plays during the test (see the restart test above)."""
    if "BlackHole 16ch" not in [d["name"] for d in core.list_sources("devices")["devices"]]:
        pytest.skip("BlackHole 16ch is not installed")
    name = "esrc" + os.urandom(3).hex()
    exe = tmp_path / name
    exe.write_bytes(core.HELPER.read_bytes())
    exe.chmod(0o755)
    f = tmp_path / "q.wav"
    _silence(f, 1)
    return name, [str(exe), "play", "--device", "BlackHole 16ch", "--file", str(f), "--delay-s", "120"]


def _open_when_registered(source):
    deadline = time.time() + 5
    while True:
        try:
            return core.open_stream(source, ring_s=5)  # unmuted: read-only
        except core.EarshotError:
            if time.time() > deadline:
                raise
            time.sleep(0.1)


def _pids(st):
    return sorted(x["pid"] for x in st["detail"]["processes"])


@LIVE
def test_reconcile_alone_catches_quit_then_relaunch(sock, tmp_path, monkeypatch):
    """Row 35: with the sweeper's exit rebuild switched off (debug env), only the periodic process-list reconcile can
    move an app: stream onto the relaunched process. It does so within about one interval, and says so (via)."""
    monkeypatch.setenv("EARSHOT_RECONCILE_S", "1")
    monkeypatch.setenv("EARSHOT_DEBUG_NO_EXIT_REBUILD", "1")
    name, run = _helper_app(tmp_path)
    a = subprocess.Popen(run, stdout=subprocess.DEVNULL)
    b = None
    try:
        o = _open_when_registered(f"app:{name}")
        ep = epoch_of()
        cur = core.events(after_seq=0, epoch=ep)["last_seq"]
        a.kill()
        a.wait()
        time.sleep(2.5)  # two reconcile ticks with the app gone: nothing to rebuild onto, and no exit rebuild
        st = core.streams()["streams"][0]
        assert st["source_alive"] is False and st["rebuilds"] == 0, st
        t0 = time.time()
        b = subprocess.Popen(run, stdout=subprocess.DEVNULL)
        while time.time() - t0 < 10 and _pids(st := core.streams()["streams"][0]) != [b.pid]:
            time.sleep(0.1)
        lat = time.time() - t0
        assert _pids(st) == [b.pid] and st["source_alive"] and st["rebuilds"] == 1, st
        assert lat < 4, f"rebuild took {lat:.2f} s with a 1 s reconcile"
        print(f"reconcile rebuild latency {lat:.2f} s")
        ev = _wait_event(ep, cur, lambda e: e["type"] == "stream_rebuilt" and e["stream_id"] == o["stream_id"])
        assert ev and ev.get("via") == "reconcile", ev
        core.close_stream(o["stream_id"])
    finally:
        for p in (a, b):
            if p:
                p.kill()
                p.wait()


@LIVE
def test_reconcile_adds_a_new_process_while_the_old_one_lives(sock, tmp_path, monkeypatch):
    """The case the exit check can never see: a second process of the app appears while the first lives
    (a new helper). The reconcile (default path, no debug switch) rebuilds the tap to take both."""
    monkeypatch.setenv("EARSHOT_RECONCILE_S", "1")
    name, run = _helper_app(tmp_path)
    a = subprocess.Popen(run, stdout=subprocess.DEVNULL)
    b = None
    try:
        o = _open_when_registered(f"app:{name}")
        assert _pids(o) == [a.pid], o
        b = subprocess.Popen(run, stdout=subprocess.DEVNULL)
        t0 = time.time()
        while time.time() - t0 < 10 and _pids(st := core.streams()["streams"][0]) != sorted([a.pid, b.pid]):
            time.sleep(0.1)
        assert _pids(st) == sorted([a.pid, b.pid]) and st["rebuilds"] == 1, st
        print(f"new-process reconcile latency {time.time() - t0:.2f} s")
        core.close_stream(o["stream_id"])
    finally:
        for p in (a, b):
            if p:
                p.kill()
                p.wait()


def test_reconcile_does_not_tick_without_streams(sock, quiet, monkeypatch):
    """No timer work while no stream is open: the reconcile tick counter stays still, runs while a tap is open,
    and stops again after close."""
    monkeypatch.setenv("EARSHOT_RECONCILE_S", "1")
    ticks = lambda: daemon.call("ping")["reconcile"]["ticks"]  # noqa: E731
    assert daemon.call("ping")["reconcile"]["interval_s"] == 1
    time.sleep(2.5)
    assert ticks() == 0
    o = core.open_stream(quiet, ring_s=5, mute=True)
    time.sleep(2.5)
    n = ticks()
    assert n >= 2, n
    core.close_stream(o["stream_id"])
    time.sleep(0.2)
    n = ticks()
    time.sleep(2.5)
    assert ticks() == n


def test_system_mute_needs_explicit_allow(sock, quiet):
    assert "allow_system_mute" in err(core.open_stream, "system", mute=True)
    assert "allow_system_mute" in err(daemon.call, "open", source="system", mute=True)  # the daemon refuses too
    assert "allow_system_mute" in err(core.capture, "system", seconds=1, mute=True)
    # system-except: silences everything but a few processes: the same guard (the daemon checks it first)
    assert "allow_system_mute" in err(core.open_stream, f"system-except:{quiet[4:]}", mute=True)
    assert "allow_system_mute" in err(daemon.call, "open", source="system-except:999999", mute=True)
    assert core.streams()["streams"] == []
    r = core.capture_many(["system", quiet, f"system-except:{quiet[4:]}"], seconds=0.5, mute=True)
    sysc, q, exc = r["clips"]
    assert r["failed"] == 0 and sysc["muted_source"] is False and "not applied to system" in sysc["note"], sysc
    assert exc["muted_source"] is False and "not applied to system" in exc["note"], exc
    assert q["muted_source"] is True and "note" not in q
    assert core.streams()["streams"] == []


def test_cli_lease_outlives_the_invoking_process(sock, quiet, monkeypatch):
    """The README flow: `uv run earshot open ...`, then `snap` and `close` as separate commands. Each runs as
    sh -> uv -> earshot, all of which exit; the lease must survive them (only the TTL or close ends it)."""
    monkeypatch.delenv("EARSHOT_CLIENT", raising=False)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def cli(*a):
        cmd = " ".join(["uv", "run", "--project", root, "earshot", *a])
        p = subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, text=True, env=dict(os.environ), cwd=root)
        return json.loads(p.stdout)

    o = cli("open", quiet, "--ring-s", "10", "--mute")
    assert o["ok"], o
    time.sleep(3)  # the old pid-bound CLI lease was swept about 1 s after its parent exited
    st = core.streams()["streams"]
    assert [s["leases"] for s in st] == [["earshot-cli"]], st
    s = cli("snap", str(o["stream_id"]), "--last", "1")
    assert s["ok"] and abs(s["duration_s"] - 1.0) < 0.05, s
    c = cli("close", str(o["stream_id"]))
    assert c["ok"] and c["closed"] is True, c
    assert core.streams()["streams"] == []


def test_permissions_preflight_records_nothing(sock):
    """G4: daemon `permissions` (TCC preflight + a tap created and destroyed, no IO) through core, CLI and MCP."""
    p = core.permissions()
    assert p["tcc_preflight"] in {"granted", "denied", "not_determined", "unavailable"}, p
    assert p["tap_create"] == "ok" or p["tap_create"].startswith("failed"), p
    want = {"granted": True, "denied": False}.get(p["tcc_preflight"], False if p["tap_create"] != "ok" else None)
    assert p["granted"] is want and "basis" in p and p["tap_probe_ms"] is not None, p
    assert core.streams()["streams"] == []  # opened nothing
    cli = subprocess.run([sys.executable, "-m", "earshot.cli", "permissions"], capture_output=True, text=True,
                         env=dict(os.environ))
    assert json.loads(cli.stdout)["tcc_preflight"] == p["tcc_preflight"], cli.stdout

    async def steps(s):
        return _j(await s.call_tool("check_permissions", {}))
    m = asyncio.run(_mcp(steps))
    assert m["ok"] and m["granted"] is p["granted"], m


def test_events_and_diagnose_over_mcp_and_cli(sock, quiet):
    sid = core.open_stream(quiet, ring_s=5, mute=True)["stream_id"]

    async def steps(s):
        first = _j(await s.call_tool("watch_events", {}))
        nxt = _j(await s.call_tool("watch_events", {"after_seq": first["next_after_seq"], "epoch": first["epoch"],
                                                     "categories": ["stream"]}))
        d = _j(await s.call_tool("diagnose_stream", {"stream_id": sid}))
        bad = _j(await s.call_tool("diagnose_stream", {"stream_id": 9999}))
        return first, nxt, d, bad
    first, nxt, d, bad = asyncio.run(_mcp(steps))
    assert first["ok"] and first["resync_required"] is True and any(x["stream_id"] == sid for x in first["snapshot"]["streams"])
    assert nxt["ok"] and nxt["resync_required"] is False and nxt["epoch"] == first["epoch"], nxt
    assert d["ok"] and d["stream_id"] == sid and [c["check"] for c in d["checks"]][0] == "permission", d
    assert bad["ok"] is False and "no stream 9999" in bad["error"]

    def cli(*a):
        r = subprocess.run([sys.executable, "-m", "earshot.cli", *a], capture_output=True, text=True, env=dict(os.environ))
        return json.loads(r.stdout)
    ev = cli("events", "--categories", "stream")
    assert ev["ok"] and ev["resync_required"] is True and all(e["category"] == "stream" for e in ev["events"]), ev
    assert cli("diagnose", str(sid))["stream_id"] == sid
    core.close_stream(sid)


def test_cli_roundtrip(sock, quiet):
    def cli(*a):
        p = subprocess.run([sys.executable, "-m", "earshot.cli", *a], capture_output=True, text=True, env=dict(os.environ))
        return json.loads(p.stdout)

    assert cli("daemon", "status")["running"] is False
    assert cli("daemon", "start")["running"] is True
    sid = cli("open", quiet, "--ring-s", "5", "--mute")["stream_id"]
    st = cli("streams")["streams"][0]
    assert st["stream_id"] == sid and st["leases"] == ["earshot-cli"]  # a name, not a pid: outlives each command
    assert cli("levels", str(sid))["ok"]
    assert cli("close", str(sid))["closed"] is True
    assert cli("many", quiet, "--seconds", "0.5", "--mute")["clips"]
    assert cli("play", "NoSuchDevice-xyz", "clp_00000000")["ok"] is False
    assert cli("daemon", "stop")["ok"]


# ---- live: real audio through a real MCP stdio client ------------------------------------------------

def _tone_file(path, freq, secs=12.0):
    t = np.arange(int(secs * SR)) / SR
    x = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    sf.write(path, np.stack([x, x], axis=1), SR, subtype="FLOAT")


def _level_db(x, sr, freq):
    """Tone level in dBFS: loudest channel, Hann window with coherent-gain correction (2*|X|/sum(w)), so a full-scale
    sine reads 0 dB regardless of clip length, and a hard-panned tone is not halved by averaging L and R."""
    x = x if x.ndim == 2 else x[:, None]
    w = np.hanning(len(x))
    k = int(round(freq * len(x) / sr))
    return max(20 * np.log10(2 * np.abs(np.fft.rfft(x[:, c] * w))[k - 3:k + 4].max() / w.sum() + 1e-12) for c in range(x.shape[1]))


def test_level_db_helper_is_dbfs():
    t = np.arange(2 * SR) / SR
    x = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    assert _level_db(np.stack([x, x], 1), SR, 1000) == pytest.approx(20 * np.log10(0.3), abs=0.05)
    assert _level_db(np.stack([x, 0 * x], 1), SR, 1000) == pytest.approx(20 * np.log10(0.3), abs=0.05)  # hard-panned


async def _mcp(steps):
    params = StdioServerParameters(command=sys.executable, args=["-m", "earshot.server"], env=dict(os.environ))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = {t.name for t in (await s.list_tools()).tools}
            assert {"list_sources", "open_stream", "close_stream", "list_streams", "snapshot_stream", "record_stream",
                    "capture_many", "wait_for_sound", "stream_levels", "route_tab", "play_to_device", "watch_events",
                    "diagnose_stream"} <= tools
            return await steps(s)


def _j(result):
    return json.loads(result.content[0].text)


@pytest.fixture
def players():
    procs = []

    def play(path):
        p = subprocess.Popen(["afplay", str(path)])
        procs.append(p)
        return p

    yield play
    for p in procs:
        p.kill()
        p.wait()


@LIVE
def test_live_capture_many_separates_two_apps(sock, tmp_path, players):
    fa, fb = tmp_path / "a.wav", tmp_path / "b.wav"
    _tone_file(fa, 440)
    _tone_file(fb, 1000)
    pa, pb = players(fa), players(fb)

    async def steps(s):
        await asyncio.sleep(0.6)  # processes show up once their audio IO starts
        r = _j(await s.call_tool("capture_many", {"sources": [f"pid:{pa.pid}", f"pid:{pb.pid}"], "seconds": 3, "mute": True}))
        assert r["ok"], r
        return r

    r = asyncio.run(_mcp(steps))
    a, b = r["clips"]
    assert a["start_unix"] == b["start_unix"] or abs(a["start_unix"] - b["start_unix"]) < 0.001
    xa, sra = sf.read(core.resolve(a["clip_id"]), always_2d=True)
    xb, srb = sf.read(core.resolve(b["clip_id"]), always_2d=True)
    assert len(xa) == len(xb)
    assert _level_db(xa, sra, 440) - _level_db(xa, sra, 1000) >= 30, "clip A leaks tone B"
    assert _level_db(xb, srb, 1000) - _level_db(xb, srb, 440) >= 30, "clip B leaks tone A"
    assert core.streams()["streams"] == []


def _lead_tone_file(path, freq, lead_s, secs=12.0):
    """A tone after `lead_s` of digital silence: the player is a Core Audio client (so it can be tapped and muted)
    before anything audible is played."""
    t = np.arange(int(secs * SR)) / SR
    x = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    x[: int(lead_s * SR)] = 0
    sf.write(path, np.stack([x, x], axis=1), SR, subtype="FLOAT")


def _lead_noise_file(path, lead_s, seed, secs=14.0):
    """White noise (0.1 rms, stereo-identical) after `lead_s` of digital silence: a broadband signal known sample by
    sample, so a leak of it can be measured by correlation far below other audio on a shared output."""
    x = (np.random.default_rng(seed).standard_normal(int(secs * SR)) * 0.1).astype(np.float32)
    x[: int(lead_s * SR)] = 0
    sf.write(path, np.stack([x, x], axis=1), SR, subtype="FLOAT")


def _lag(x, ref, max_lag=4800):
    """Lag (samples) of `ref` inside `x`: argmax of |cross-correlation| within +-max_lag."""
    c = np.fft.irfft(np.fft.rfft(x, 2 * len(x)) * np.conj(np.fft.rfft(ref, 2 * len(x))))
    c = np.concatenate([c[-max_lag:], c[: max_lag + 1]])
    return int(np.argmax(np.abs(c))) - max_lag


def _fit_gains_db(x, regs):
    """Gain of each regressor (an aligned reference capture) in mono clip x, in dB, plus the estimate's 1-sigma floor
    in dB, by weighted least squares in the frequency domain. Weights are 1 / the residual's smoothed power spectrum
    (a matched filter for coloured noise): other audio on a shared output (music, other sessions' tones) is loud in
    few bands, so whitening keeps the broadband references measurable ~90 dB down where a plain fit or one FFT bin
    floors near -55 dB (measured, c0-live-system-except). The weights change the variance, not the expectation."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    M = np.stack(regs, 1)
    F, X = np.fft.rfft(M, axis=0), np.fft.rfft(x)
    g = np.linalg.lstsq(M, x, rcond=None)[0]
    for _ in range(3):  # re-weight from the better fit: a plain fit's error left in the residual biased the gain 3 dB
        # max filter first: a residual tone (another app's test tone) keeps its weight down across its own bins
        w = 1.0 / (uniform_filter1d(maximum_filter1d(np.abs(X - F @ g) ** 2, 65), 65) + 1e-30)
        G = np.real(F.conj().T @ (w[:, None] * F))
        g = np.linalg.solve(G, np.real(F.conj().T @ (w * X)))
    # sandwich covariance from the fit's own residual (the weights' scale cancels); /2: only the real part counts
    Gi, e2 = np.linalg.inv(G), np.abs(X - F @ g) ** 2
    sigma = np.sqrt(np.diag(Gi @ np.real(F.conj().T @ ((w ** 2 * e2)[:, None] * F)) @ Gi) / 2)
    db = lambda v: 20 * np.log10(np.abs(v) + 1e-15)
    return db(g), db(sigma)


def test_fit_gains_db_measures_a_leak_under_loud_other_audio():
    """The leak estimator on known data: B at unity, a -70 dB copy of A, and 'other audio' louder than A below 600 Hz,
    a 1733 Hz tone (another session's old test tone) and a -60 dBFS hiss. A tone-bin level or a plain least-squares
    fit reads the other audio; the whitened fit recovers the leak and states a floor that matches its scatter."""
    n = 3 * SR
    rng = np.random.default_rng(11)
    a, b = rng.standard_normal(n) * 0.1, rng.standard_normal(n) * 0.1
    lp = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * (np.fft.rfftfreq(n, 1 / SR) < 600), n)
    other = lp / lp.std() * 0.2 + 0.05 * np.sin(2 * np.pi * 1733 * np.arange(n) / SR) + rng.standard_normal(n) * 1e-3
    (ga, gb), (sa, _) = _fit_gains_db(b + other + 10 ** (-70 / 20) * a, [a, b])
    assert abs(gb) < 0.05 and abs(ga + 70) < 1.0 and sa < -85, (ga, gb, sa)
    # no leak: references never played read at the stated floor (|g| < 4 sigma in all 20), not above it
    for k in range(20):
        f = np.random.default_rng(100 + k).standard_normal(n) * 0.1
        (gf, _), (sf_, _) = _fit_gains_db(b + other, [f, b])
        assert gf < sf_ + 12 and sf_ < -85, (k, gf, sf_)
    # the same no-leak mix through a plain least-squares fit floors ~25 dB higher: the reason for the whitening
    g = np.linalg.lstsq(np.stack([a, b], 1), b + other, rcond=None)[0][0]
    assert 20 * np.log10(abs(g)) > -75


@LIVE
def test_live_system_except_excludes_one_process(sock, tmp_path, players):
    """G2: system-except:<pid> (one exclusive global tap) through the MCP open_stream tool. Two spawned afplay
    players of independent white noise, each muted by its own pid tap before its noise starts (nothing is heard).
    The plain system tap holds both at unity (so absence below is the exclusion, not the mute); system-except:A holds
    B at unity, and A >= 60 dB below A's own pid-tap capture.
    The shared default output also carries other apps' audio (and other sessions' muted test tones, which a system
    tap hears): measured -26 dBFS rms, louder than A in 0-1 kHz, so one tone bin floored at ~55 dB below A and a
    60 dB bound failed there with no leak (c0-live-system-except). Hence a broadband signal and a whitened fit of
    the pid-tap captures, whose floor is checked to sit below the bound."""
    LEAD = 5.0  # covers player start-up plus two sequential muted tap opens (1.3-2.2 s seen at load 63-115)
    fa, fb = tmp_path / "a.wav", tmp_path / "b.wav"
    seed = random.SystemRandom().randrange(1 << 30)  # per run: nothing else on the Mac plays this noise
    _lead_noise_file(fa, LEAD, seed)
    _lead_noise_file(fb, LEAD, seed + 1)
    daemon.ensure_daemon()  # before the players: the timed lead must not pay the daemon cold start (2.6-5 s under load)
    pa, pb = players(fa), players(fb)
    t_play = time.time()

    def muted_tap(pid):  # open as soon as the player is a Core Audio client, not after a fixed guess
        while True:
            try:
                return core.open_stream(f"pid:{pid}", ring_s=20, mute=True)
            except core.EarshotError:
                assert time.time() - t_play < LEAD - 0.5, "player did not show up during its silent lead"
                time.sleep(0.05)

    ma, mb = muted_tap(pa.pid), muted_tap(pb.pid)
    assert time.time() - t_play < LEAD - 0.1, "the muting taps opened after the noise began"
    assert ma["detail"]["mute_behavior"] == mb["detail"]["mute_behavior"] == "muted_when_tapped"

    def heard(m):  # the player's own start-up is whatever the load makes it: anchor on the signal, not on Popen
        try:
            x, _ = sf.read(core.resolve(core.snapshot(m["stream_id"], last_s=0.3)["clip_id"]), always_2d=True)
        except core.EarshotError as e:
            assert "no audio yet" in str(e), e
            return False
        return float(np.abs(x).max()) > 0.05  # the noise peaks near 0.4, the lead is digital silence

    async def snap(s, sid, t1):
        # Clip times are presentation times (Bluetooth output: hundreds of ms after capture), so the newest frames
        # can trail the wall clock: wait until the ring holds the whole window rather than guess the lag.
        deadline = time.time() + 5
        while True:
            c = _j(await s.call_tool("snapshot_stream", {"stream_id": sid, "from_unix": t1 - 3, "to_unix": t1}))
            if not c.get("warning_short") or time.time() > deadline:
                return c
            await asyncio.sleep(0.1)

    async def steps(s):
        e = _j(await s.call_tool("open_stream", {"source": f"system-except:{pa.pid}", "ring_s": 20}))
        a = _j(await s.call_tool("open_stream", {"source": "system", "ring_s": 20}))
        assert e["ok"] and a["ok"], (e, a)
        assert e["kind"] == "system" and [x["pid"] for x in e["detail"]["excluded_processes"]] == [pa.pid], e
        assert e["muted_source"] is False and e["detail"]["mute_behavior"] == "unmuted", e
        while not (heard(ma) and heard(mb)):
            assert time.time() < t_play + LEAD + 12, "the muted taps never heard both players"
            await asyncio.sleep(0.1)
        t_heard = time.time()
        await asyncio.sleep(3.5)
        t1 = t_heard + 3.3  # 3 s of both players in every ring
        clips = [await snap(s, x["stream_id"], t1) for x in (e, a)]
        for x in (e, a):
            assert _j(await s.call_tool("close_stream", {"stream_id": x["stream_id"]}))["ok"]
        return clips, t1

    (ce, cs), t1 = asyncio.run(_mcp(steps))
    own = [core.snapshot(m["stream_id"], from_unix=t1 - 3, to_unix=t1) for m in (ma, mb)]
    for c in (ce, cs, *own):
        assert c.get("ok", True) and abs(c["duration_s"] - 3.0) < 0.05, c
    xe, xs, xa, xb = (sf.read(core.resolve(c["clip_id"]), always_2d=True)[0][:, 0] for c in (ce, cs, *own))
    assert 20 * np.log10(xa.std()) > -25 and 20 * np.log10(xb.std()) > -25, "a player was not captured by its own tap"
    # Align the references: their lags in the system clip, and B's lag in the except clip (A's follows from them).
    la, lb, le = _lag(xs, xa), _lag(xs, xb), _lag(xe, xb)
    (gsa, gsb), _ = _fit_gains_db(xs, [np.roll(xa, la), np.roll(xb, lb)])
    assert abs(gsa) < 1 and abs(gsb) < 1, ("system tap must hold both muted players at unity", gsa, gsb)
    (gea, geb), (sea, _) = _fit_gains_db(xe, [np.roll(xa, le + la - lb), np.roll(xb, le)])
    assert abs(geb) < 1, ("system-except:A lost the other process", geb)
    assert sea < -70, ("measurement floor too high to test a 60 dB bound", sea)
    assert gea <= -60, ("excluded process leaks (dB re its own level)", gea, "floor", sea)
    for m in (ma, mb):
        core.close_stream(m["stream_id"])
    assert core.streams()["streams"] == []


def _stream_health(*ids):
    """Per-stream counters that say whether a stream was disturbed (a tap rebuilt, a clock re-anchored, a gap)."""
    keys = ("rebuilds", "rebuild_attempts", "reanchors", "gaps", "splices", "stalled")
    by_id = {x["stream_id"]: x for x in core.streams()["streams"]}
    return [{k: by_id[i].get(k) for k in keys} for i in ids]


@LIVE
@pytest.mark.parametrize("start_delay_s", [0.0, 2.0])
def test_live_mute_is_muted_when_tapped(sock, tmp_path, start_delay_s):
    """G5: mute=True is CATapMuteBehavior mutedWhenTapped, measured (not only read back): a spawned player plays a
    tone into BlackHole 16ch (never heard); while its muted pid tap is open, BlackHole's own input is silent
    (>= 60 dB below the tap's level), and once the tap is closed the tone comes back on BlackHole."""
    assert "BlackHole 16ch" in [d["name"] for d in core.list_sources("devices")["devices"]], "needs BlackHole 16ch"
    # BlackHole 16ch is one shared device: another session's test playing into it at a fixed tone (this file's other
    # tests use 1733 Hz) would read here as a leak or as a tone that "came back". A per-run frequency makes the
    # measurement blind to every other player; it is printed in the failure messages.
    F = round(random.SystemRandom().uniform(1200.0, 3800.0), 1)
    f = tmp_path / "t.wav"
    _lead_tone_file(f, F, 2.5, secs=14)
    bh = core.open_stream("device:BlackHole 16ch", ring_s=15)
    # start_delay_s injects a late start (a Core Audio client with no IO yet), as heavy load does: the measuring window
    # below follows the tone the tap hears, so it must hold for any start-up time.
    p = subprocess.Popen([str(core.HELPER), "play", "--device", "BlackHole 16ch", "--file", str(f),
                          "--delay-s", str(start_delay_s)], stdout=subprocess.DEVNULL)
    t_play = time.time()
    try:
        deadline = time.time() + 5.0 + start_delay_s  # helper start-up is 0.5 s idle and ~2 s under load; the silent lead is 2.5 s after it
        while True:
            try:
                o = core.open_stream(f"pid:{p.pid}", ring_s=10, mute=True)
                break
            except core.EarshotError:
                assert time.time() < deadline, "player did not show up"
                time.sleep(0.05)
        assert o["detail"]["mute_behavior"] == "muted_when_tapped" and o["muted_source"] is True, o
        # Wait until the tap HEARS the tone, then measure from there: the start-up time of the player is whatever the
        # machine's load makes it, so no wall-clock offset from Popen can place the window. The first look must be
        # silent: a tap that opens after the tone began would already hear it (and the tone would reach BlackHole).
        first = True
        while True:
            try:
                xp, _ = sf.read(core.resolve(core.snapshot(o["stream_id"], last_s=0.3)["clip_id"]), always_2d=True)
            except core.EarshotError as e:
                assert "no audio yet" in str(e), e  # the ring fills a moment after open
                time.sleep(0.05)
                continue
            heard = float(np.abs(xp).max()) > 0.1  # the tone is 0.3 peak, the lead digital silence
            assert not (first and heard), "the muting tap opened after the tone began"
            first = False
            if heard:
                break
            assert time.time() < t_play + 12 + start_delay_s, "the tap never heard the tone"
            time.sleep(0.1)
        t_heard = time.time()
        st0 = _stream_health(o["stream_id"], bh["stream_id"])
        time.sleep(3.5)
        t1 = time.time() - 0.2  # window t_heard+0.3 .. t_heard+3.3, all inside the tone
        tap = core.snapshot(o["stream_id"], from_unix=t1 - 3, to_unix=t1)
        dev = core.snapshot(bh["stream_id"], from_unix=t1 - 3, to_unix=t1)
        xt, sr = sf.read(core.resolve(tap["clip_id"]), always_2d=True)
        xd, _ = sf.read(core.resolve(dev["clip_id"]), always_2d=True)
        lt = _level_db(xt, sr, F)
        assert lt > -15, lt
        env = [round(float(np.abs(xd[i:i + sr // 10]).max()), 4) for i in range(0, len(xd) - sr // 10 + 1, sr // 10)]
        # A tap that is rebuilt (stall, a device change by another session) is briefly not read, so the source is not
        # muted then. Name that cause in the failure instead of leaving a bare level: stream health before/after.
        assert _level_db(xd, sr, F) <= lt - 60, ("muted tone reached the device", F, _level_db(xd, sr, F), lt,
                                                 "device peak per 0.1 s", env, "holes", dev.get("capture_holes"),
                                                 "stream health (tap, device) at t_heard", st0,
                                                 "after the window", _stream_health(o["stream_id"], bh["stream_id"]))
        assert core.close_stream(o["stream_id"])["closed"] is True
        # The tone returns once the tap is gone; how soon is the machine's load, not the property. Measure a 1 s window
        # that starts after the device first carries the tone again (or fail if it never does within 8 s).
        t_close = time.time()
        while True:
            xb, _ = sf.read(core.resolve(core.snapshot(bh["stream_id"], last_s=0.3)["clip_id"]), always_2d=True)
            if float(np.abs(xb).max()) > 0.1:
                break
            assert time.time() < t_close + 8, ("tone never came back after the tap closed", F)
            time.sleep(0.1)
        time.sleep(1.2)
        after = core.snapshot(bh["stream_id"], last_s=1.0)
        xa, _ = sf.read(core.resolve(after["clip_id"]), always_2d=True)
        assert _level_db(xa, sr, F) > lt - 3, ("tone did not come back after the tap closed", F, _level_db(xa, sr, F), lt)
    finally:
        p.kill()
        p.wait()
        core.close_stream(bh["stream_id"])
    assert core.streams()["streams"] == []


@LIVE
def test_live_diagnose_not_playing_and_muted_elsewhere(sock, tmp_path):
    """Two causes produced safely with spawned players into BlackHole 16ch (never heard):
    a pid tap of a player that has not started output yet -> source_playing; a device:BlackHole stream silenced by a
    muted tap of the player feeding it -> not_muted_elsewhere, and not silent once that tap is closed."""
    assert "BlackHole 16ch" in [d["name"] for d in core.list_sources("devices")["devices"]], "needs BlackHole 16ch"
    F = 1733.0
    f = tmp_path / "t.wav"
    _lead_tone_file(f, F, 2.5, secs=14)
    idle = subprocess.Popen([str(core.HELPER), "play", "--device", "BlackHole 16ch", "--file", str(f), "--delay-s", "120"],
                            stdout=subprocess.DEVNULL)
    bh = core.open_stream("device:BlackHole 16ch", ring_s=15)
    p = None
    try:
        deadline = time.time() + 10
        while True:
            try:
                o = core.open_stream(f"pid:{idle.pid}", ring_s=5, mute=True)
                break
            except core.EarshotError:
                assert time.time() < deadline, "the delayed player never registered with Core Audio"
                time.sleep(0.1)
        time.sleep(1.2)
        d = core.diagnose(o["stream_id"])
        assert d["silent"] is True and d["cause"] == "source_playing" and "start playback" in d["remedy"], d
        core.close_stream(o["stream_id"])

        p = subprocess.Popen([str(core.HELPER), "play", "--device", "BlackHole 16ch", "--file", str(f)], stdout=subprocess.DEVNULL)
        t_play = time.time()
        deadline = t_play + 2.0
        while True:
            try:
                m = core.open_stream(f"pid:{p.pid}", ring_s=10, mute=True)
                break
            except core.EarshotError:
                assert time.time() < deadline, "player did not show up during its silent lead"
                time.sleep(0.05)
        assert time.time() - t_play < 2.3, "the muting tap opened after the tone began"
        time.sleep(max(0.0, t_play + 2.5 + 1.5 - time.time()))
        d = core.diagnose(bh["stream_id"])
        assert d["silent"] is True and d["cause"] == "not_muted_elsewhere", d
        assert f"stream(s) {m['stream_id']}" in d["detail"] and "mute=false" in d["remedy"], d
        core.close_stream(m["stream_id"])
        time.sleep(1.5)
        d = core.diagnose(bh["stream_id"])
        assert d["silent"] is False and d["cause"] is None and d["level"]["rms_db"] > -30, d
    finally:
        for q in (idle, p):
            if q is not None:
                q.kill()
                q.wait()
        core.close_stream(bh["stream_id"])
    assert core.streams()["streams"] == []


def _tone_onset_s(x, sr, freq, thr_db, block_s=0.05):
    """Start time (s into x) of the first block_s block whose tone level is above thr_db, or None."""
    n = int(block_s * sr)
    for i in range(0, len(x) - n + 1, n):
        if _level_db(x[i:i + n], sr, freq) > thr_db:
            return i / sr
    return None


@LIVE
def test_live_kill9_daemon_unmutes_its_muted_tap(sock, tmp_path):
    """Crash safety (FineTune CrashGuard finding: a kill -9 can leave mutedWhenTapped taps muting apps). Daemon A (its
    own socket) holds a muted pid tap of a spawned player routed to BlackHole 16ch; daemon B (the fixture's) captures
    BlackHole's input. The tone is muted on BlackHole while A runs; after `kill -9 A` it must be back within 1 s,
    because A's private tap and aggregate die with A's process. Nothing is heard: BlackHole is not an output we hear."""
    assert "BlackHole 16ch" in [d["name"] for d in core.list_sources("devices")["devices"]], "needs BlackHole 16ch"
    F = 2311.0
    f = tmp_path / "t.wav"
    _lead_tone_file(f, F, 2.5, secs=14)
    a_dir = tempfile.mkdtemp(prefix="esK-", dir="/tmp")
    a_sock = f"{a_dir}/a.sock"
    env = {**os.environ, "EARSHOT_SOCK": a_sock, "EARSHOT_TAB_PORT": str(49000 + os.getpid() % 1000)}
    a = subprocess.Popen([str(core.HELPER), "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    p = None
    bh = core.open_stream("device:BlackHole 16ch", ring_s=20)
    try:
        assert daemon._ping(a_sock, 5) is not None, "daemon A did not start"

        def a_call(cmd, **kw):
            r = daemon._roundtrip(a_sock, {"cmd": cmd, "client": "kill9-test", **kw}, 30)
            assert r.get("ok"), r
            return r

        p = subprocess.Popen([str(core.HELPER), "play", "--device", "BlackHole 16ch", "--file", str(f)],
                             stdout=subprocess.DEVNULL)
        t_play = time.time()
        deadline = t_play + 2.0
        while True:
            r = daemon._roundtrip(a_sock, {"cmd": "open", "source": f"pid:{p.pid}", "ring_s": 10, "mute": True,
                                           "client": "kill9-test"}, 30)
            if r.get("ok"):
                break
            assert time.time() < deadline, ("player did not show up during its silent lead", r)
            time.sleep(0.05)
        assert time.time() - t_play < 2.3, "the muting tap opened after the tone began"
        assert r["detail"]["mute_behavior"] == "muted_when_tapped", r
        # the tone's start depends on the player's start-up (load): wait until the tap hears it, then measure inside it
        heard = a_call("wait", stream_id=r["stream_id"], until="sound", threshold_db=-30, hold_s=0.3, timeout_s=10)
        assert heard["met"], heard
        time.sleep(1.5)
        t1 = time.time() - 0.2
        tap = a_call("snapshot", stream_id=r["stream_id"], from_unix=t1 - 1, to_unix=t1, out=str(tmp_path / "tap.wav"))
        xt, sr = sf.read(tap["path"], always_2d=True)
        lt = _level_db(xt, sr, F)
        assert lt > -15, lt
        dev = core.snapshot(bh["stream_id"], from_unix=t1 - 1, to_unix=t1)
        xd, _ = sf.read(core.resolve(dev["clip_id"]), always_2d=True)
        assert _level_db(xd, sr, F) <= lt - 60, ("muted tone reached BlackHole before the kill", _level_db(xd, sr, F), lt)
        t_kill = time.time()
        os.kill(a.pid, signal.SIGKILL)
        a.wait()
        time.sleep(2.0)
        after = core.snapshot(bh["stream_id"], from_unix=t_kill, to_unix=t_kill + 1.8)
        xa, _ = sf.read(core.resolve(after["clip_id"]), always_2d=True)
        onset = _tone_onset_s(xa, sr, F, lt - 6)
        assert onset is not None, ("tone never came back after kill -9", _level_db(xa, sr, F), lt)
        start_off = after["start_unix"] - t_kill
        assert start_off + onset <= 1.0, ("tone came back later than 1 s after kill -9", start_off + onset)
    finally:
        if a.poll() is None:
            os.kill(a.pid, signal.SIGKILL)
            a.wait()
        if p is not None:
            p.kill()
            p.wait()
        core.close_stream(bh["stream_id"])
    assert core.streams()["streams"] == []


@LIVE
def test_live_capture_many_quiet_and_playing_both_come_back(sock, tmp_path, players, quiet):
    f = tmp_path / "t.wav"
    _tone_file(f, 440)
    p = players(f)
    time.sleep(0.6)
    r = core.capture_many([quiet, f"pid:{p.pid}", "pid:999999"], seconds=2, mute=True)
    q, t, bad = r["clips"]
    assert "error" in bad and r["failed"] == 1
    for c in (q, t):
        assert "error" not in c and abs(c["duration_s"] - 2.0) < 0.05, c
    xq, _ = sf.read(core.resolve(q["clip_id"]), always_2d=True)
    xt, sr = sf.read(core.resolve(t["clip_id"]), always_2d=True)
    assert np.abs(xq).max() < 1e-4 and _level_db(xt, sr, 440) > -40
    assert core.streams()["streams"] == []


def _blackhole_capture(tmp_path, secs=3.0):
    """play a 440 Hz WAV into BlackHole 16ch while capturing device:BlackHole 16ch; returns the captured clip."""
    names = [d["name"] for d in core.list_sources("devices")["devices"]]
    if "BlackHole 16ch" not in names:
        pytest.skip("BlackHole 16ch is not installed")
    f = tmp_path / "bh440.wav"
    _tone_file(f, 440, secs)
    import threading
    out = {}
    t = threading.Thread(target=lambda: out.update(core.play_to_device("BlackHole 16ch", str(f))))
    o = core.open_stream("device:BlackHole 16ch", ring_s=15)
    try:
        t.start()
        t.join(timeout=secs + 30)
        time.sleep(0.4)
        clip = core.snapshot(o["stream_id"], last_s=secs + 0.4)
    finally:
        core.close_stream(o["stream_id"])
    return out, clip


@LIVE
def test_live_play_to_device_blackhole_roundtrip(sock, tmp_path):
    out, clip = _blackhole_capture(tmp_path)
    assert out.get("ok", True)
    x, sr = sf.read(core.resolve(clip["clip_id"]), always_2d=True)
    if np.abs(x).max() == 0:
        pytest.skip("device input is all zeros: Microphone permission is probably not granted to the capture helper")
    assert _level_db(x, sr, 440) - _level_db(x, sr, 1370) >= 30, "440 Hz tone not found in the device capture"


def _click_file(path):
    x = np.zeros((int(6 * SR), 2), np.float32)  # clicks late: afplay/open latency under load must not eat them
    x[int(3.0 * SR)] = 0.9
    x[int(4.0 * SR)] = 0.5
    sf.write(path, x, SR, subtype="FLOAT")


def _clicks(x):
    idx = np.flatnonzero(np.abs(x).max(axis=1) > 0.2)
    return idx[np.insert(np.diff(idx) > 100, 0, True)]  # first sample of each burst


@LIVE
def test_live_snapshot_stream_retroactive_click_timing(sock, tmp_path, players):
    f = tmp_path / "clicks.wav"
    _click_file(f)
    holder = {}

    async def steps(s):
        holder["p"] = players(f)
        await asyncio.sleep(0.5)
        o = _j(await s.call_tool("open_stream", {"source": f"pid:{holder['p'].pid}", "ring_s": 20, "mute": True}))
        assert o["ok"], o
        await asyncio.sleep(4.6)  # clicks are now in the past
        sid = o["stream_id"]
        past = _j(await s.call_tool("snapshot_stream", {"stream_id": sid, "last_s": 10}))
        assert past["ok"], past
        x, sr = sf.read(core.resolve(past["clip_id"]), always_2d=True)
        c = _clicks(x)
        assert len(c) == 2, c
        unix = [past["start_unix"] + i / sr for i in c]
        assert abs((unix[1] - unix[0]) - 1.0) < 0.020, unix  # known spacing in the file
        # absolute time: ask for 1 s centred on click 1 by unix time; it must land 0.5 s into the clip
        win = _j(await s.call_tool("snapshot_stream", {"stream_id": sid, "from_unix": unix[0] - 0.5, "to_unix": unix[0] + 0.5}))
        assert win["ok"], win
        y, sr2 = sf.read(core.resolve(win["clip_id"]), always_2d=True)
        c2 = _clicks(y)
        assert len(c2) == 1 and abs(c2[0] / sr2 - 0.5) < 0.020, c2
        await s.call_tool("close_stream", {"stream_id": sid})
        return unix

    unix = asyncio.run(_mcp(steps))
    assert unix[0] > 0


@LIVE
def test_live_wait_for_sound(sock, tmp_path, players):
    x = np.zeros((int(8 * SR), 2), np.float32)
    t = np.arange(int(6 * SR)) / SR
    x[int(2 * SR):] = (0.3 * np.sin(2 * np.pi * 660 * t))[:, None]  # silence, then tone from 2 s
    f = tmp_path / "late.wav"
    sf.write(f, x, SR, subtype="FLOAT")

    async def steps(s):
        p = players(f)
        await asyncio.sleep(0.5)
        o = _j(await s.call_tool("open_stream", {"source": f"pid:{p.pid}", "ring_s": 10, "mute": True}))
        assert o["ok"], o
        sid = o["stream_id"]
        quiet = _j(await s.call_tool("wait_for_sound", {"stream_id": sid, "until": "silence", "timeout_s": 3, "hold_s": 0.2}))
        w = _j(await s.call_tool("wait_for_sound", {"stream_id": sid, "until": "sound", "timeout_s": 10}))
        lv = _j(await s.call_tool("stream_levels", {"stream_id": sid, "window_s": 0.2}))
        gone = _j(await s.call_tool("wait_for_sound", {"stream_id": sid, "until": "silence", "timeout_s": 0.8}))
        await s.call_tool("close_stream", {"stream_id": sid})
        return quiet, w, lv, gone

    quiet, w, lv, gone = asyncio.run(_mcp(steps))
    assert quiet["ok"] and quiet["met"], quiet  # still in the lead-in silence
    assert w["ok"] and w["met"] and w["at_unix"] <= time.time(), w
    assert lv["rms_db"] > -18  # a 0.3 sine reads -13.5: wait returns only once the tone is sustained
    assert gone["ok"] and gone["met"] is False  # tone is still playing


@LIVE
def test_live_two_mcp_clients_share_one_stream(sock, tmp_path, players):
    f = tmp_path / "t.wav"
    _tone_file(f, 440, 15)
    p = players(f)
    time.sleep(0.5)

    args = {"source": f"pid:{p.pid}", "ring_s": 10, "mute": True}

    # Both servers must be alive together: the daemon drops a lease as soon as its client pid is dead.
    async def outer(s1):
        a = _j(await s1.call_tool("open_stream", args))

        async def inner(s2):
            b = _j(await s2.call_tool("open_stream", args))
            st = [x for x in core.streams()["streams"] if x["stream_id"] == a["stream_id"]]
            await s2.call_tool("close_stream", {"stream_id": b["stream_id"]})  # releases only its own lease
            still = [x for x in core.streams()["streams"] if x["stream_id"] == a["stream_id"]]
            return b, st, still
        r = await _mcp(inner)
        await s1.call_tool("close_stream", {"stream_id": a["stream_id"]})
        return a, *r

    a, b, st, still = asyncio.run(_mcp(outer))
    assert a["ok"] and b["ok"], (a, b)
    assert b["shared"] is True and b["stream_id"] == a["stream_id"]
    assert len(st) == 1 and len(set(st[0]["leases"])) == 2
    assert len(still) == 1 and len(still[0]["leases"]) == 1  # one holder released, the stream lives on
    assert core.streams()["streams"] == []


def _tone_app(root, bundle_id, name):
    """A private copy of afplay inside a minimal .app so the process has its own bundle id and name (afplay has
    neither): `system-except:<bundle id>` / `<name>` then match only the player this test starts."""
    app = root / "Tone.app"
    (app / "Contents/MacOS").mkdir(parents=True)
    exe = app / "Contents/MacOS" / name
    exe.write_bytes(open("/usr/bin/afplay", "rb").read())
    exe.chmod(0o755)
    (app / "Contents/Info.plist").write_bytes(
        b'<?xml version="1.0"?><plist version="1.0"><dict><key>CFBundleIdentifier</key><string>' + bundle_id.encode()
        + b'</string><key>CFBundleExecutable</key><string>' + name.encode() + b'</string></dict></plist>')
    subprocess.run(["codesign", "-f", "-s", "-", str(app)], check=True, capture_output=True)  # a copied binary loses its seal
    return exe


def _band_db(x, f0, half_hz=40.0):
    """Energy (dB) in f0 +- half_hz of a mono clip: a band, not one FFT bin, so a shared mix cannot hide in a bin."""
    w = np.hanning(len(x))
    p = np.abs(np.fft.rfft(x * w)) ** 2
    fr = np.fft.rfftfreq(len(x), 1 / SR)
    return 10 * np.log10(p[(fr > f0 - half_hz) & (fr < f0 + half_hz)].sum() + 1e-30)


@LIVE
@pytest.mark.parametrize("by", ["bundle_id", "app_name"])
def test_live_system_except_by_bundle_id_and_by_app_name(sock, tmp_path, by):
    """Row 8: system-except:<bundle id> and system-except:<app name> exclude the matched process. A player of our own
    (a private afplay copy with its own bundle id and name) plays a random-frequency tone, muted by its own pid tap
    (nothing is heard). Band energy at that frequency: the plain system stream holds it near the pid stream's
    level (so the absence below is the exclusion, not silence), system-except stays >= 50 dB below it."""
    rnd = random.SystemRandom()
    F = round(rnd.uniform(1200.0, 3800.0), 1)  # BlackHole and the system mix are shared: no other session plays this
    tag = f"{rnd.randrange(1 << 30):x}"
    bundle, name = f"test.earshot.tone.{tag}", f"tone{tag}"
    LEAD = 5.0
    f = tmp_path / "t.wav"
    _lead_tone_file(f, F, LEAD, secs=16)
    daemon.ensure_daemon()  # before the players: the timed lead must not pay the daemon cold start (2.6-5 s under load)
    p = subprocess.Popen([str(_tone_app(tmp_path, bundle, name)), str(f)])
    t_play = time.time()
    opened = []
    try:
        while True:  # a muted pid tap as soon as the player is a Core Audio client, before its tone starts
            try:
                pid_tap = core.open_stream(f"pid:{p.pid}", ring_s=20, mute=True)
                break
            except core.EarshotError:
                assert time.time() - t_play < LEAD - 0.5, "player did not show up during its silent lead"
                time.sleep(0.05)
        opened.append(pid_tap)
        query = bundle if by == "bundle_id" else name
        ex = core.open_stream(f"system-except:{query}", ring_s=20)
        opened.append(ex)
        sy = core.open_stream("system", ring_s=20)
        opened.append(sy)
        assert [x["pid"] for x in ex["detail"]["excluded_processes"]] == [p.pid], ex["detail"]
        deadline = time.time() + LEAD + 12
        while True:  # anchor on the tone the pid tap hears, not on Popen
            try:
                x, _ = sf.read(core.resolve(core.snapshot(pid_tap["stream_id"], last_s=0.3)["clip_id"]), always_2d=True)
                if float(np.abs(x).max()) > 0.05:
                    break
            except core.EarshotError:
                pass
            assert time.time() < deadline, "the muted pid tap never heard the tone"
            time.sleep(0.1)
        time.sleep(3.5)
        band = {}
        for k, s in (("pid", pid_tap), ("system", sy), ("except", ex)):
            c = core.snapshot(s["stream_id"], last_s=2.0)
            band[k] = _band_db(sf.read(core.resolve(c["clip_id"]), always_2d=True)[0][:, 0], F)
        print(f"band dB at {F} Hz ({by}): {band}")
        assert band["system"] > band["pid"] - 6, ("system lost the tone", F, band)
        assert band["except"] < band["pid"] - 50, ("excluded process leaks into system-except", F, band)
    finally:
        for s in opened:
            core.close_stream(s["stream_id"])
        p.kill()
        p.wait()


def _make_aggregate(name, uid):
    """A public, empty aggregate device owned by this process (CoreAudio via ctypes). Touches no default device."""
    import ctypes as C
    import ctypes.util as U
    ca, cf = C.CDLL(U.find_library("CoreAudio")), C.CDLL(U.find_library("CoreFoundation"))
    cf.CFStringCreateWithCString.restype = C.c_void_p
    cf.CFStringCreateWithCString.argtypes = [C.c_void_p, C.c_char_p, C.c_uint32]
    cf.CFDictionaryCreateMutable.restype = C.c_void_p
    cf.CFDictionaryCreateMutable.argtypes = [C.c_void_p, C.c_long, C.c_void_p, C.c_void_p]
    cf.CFDictionarySetValue.argtypes = [C.c_void_p] * 3
    ca.AudioHardwareCreateAggregateDevice.argtypes = [C.c_void_p, C.POINTER(C.c_uint32)]
    ca.AudioHardwareDestroyAggregateDevice.argtypes = [C.c_uint32]
    s = lambda t: cf.CFStringCreateWithCString(None, t.encode(), 0x08000100)
    d = cf.CFDictionaryCreateMutable(None, 0, C.byref(C.c_void_p.in_dll(cf, "kCFTypeDictionaryKeyCallBacks")),
                                     C.byref(C.c_void_p.in_dll(cf, "kCFTypeDictionaryValueCallBacks")))
    cf.CFDictionarySetValue(d, s("name"), s(name))
    cf.CFDictionarySetValue(d, s("uid"), s(uid))
    dev = C.c_uint32()
    st = ca.AudioHardwareCreateAggregateDevice(d, C.byref(dev))
    assert st == 0, f"AudioHardwareCreateAggregateDevice failed: {st}"
    return lambda: ca.AudioHardwareDestroyAggregateDevice(dev.value)


@LIVE
def test_live_events_report_device_added_and_removed(sock):
    """Row 21 (device list part): creating then destroying a public aggregate device that this test owns makes
    watch_events report device_added then device_removed for it. No default input or output is touched (checked)."""
    def defaults():
        return {d["uid"]: (d["default_input"], d["default_output"]) for d in core.list_sources("devices")["devices"]}

    tag = f"{random.SystemRandom().randrange(1 << 30):x}"
    name = f"esT-evt-{tag}"  # not "earshot-": the daemon hides its own aggregates
    first = core.events()  # the daemon starts now: this call resyncs and gives the cursor
    epoch, cur, before = first["epoch"], first["next_after_seq"], defaults()

    def wait_for(kind, cursor):
        end = time.time() + 10
        while time.time() < end:
            r = core.events(after_seq=cursor, epoch=epoch, categories=["device"])
            cursor = r["next_after_seq"]
            hit = [e for e in r["events"] if e["type"] == kind and name in json.dumps(e)]
            if hit:
                return hit[0], cursor
            time.sleep(0.2)
        raise AssertionError(f"no {kind} for {name} within 10 s")

    destroy = _make_aggregate(name, f"esT-evt-uid-{tag}")
    try:
        added, cur = wait_for("device_added", cur)
        assert added["name"] == name
    finally:
        assert destroy() == 0
    removed, _ = wait_for("device_removed", cur)
    assert removed["name"] == name
    assert defaults() == before, "a default device changed"


def test_selftest_multistream_tap_channel_offsets_pass():
    """Row 40 (logic part): `earshot-capture selftest` includes 6c: tapChannelOffsets([2, 6, 2]) == [0, 2, 8], the
    tap-buffer search and writeTaps landing each stream's channels at its offset. Needs no audio device."""
    r = subprocess.run([str(core.HELPER), "selftest"], capture_output=True, text=True, timeout=120)
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["ok"] and out["failures"] == 0, r.stdout
    assert out["checks"] >= 104  # 6c is among them: the count dropping would mean a check was removed


def test_rewrite_system_for_tabs_offline():
    """Row 34 rewrite logic (pure, no daemon): system + tab: -> system-except:<browser bundle ids>, labelled."""
    browsers = [{"id": "b1", "name": "Google Chrome"}, {"id": "b2", "name": "Brave"}]
    apps = [{"pid": 1, "bundle_id": "com.google.Chrome", "name": "Google Chrome"},
            {"pid": 2, "bundle_id": "com.google.Chrome.helper", "name": "Google Chrome Helper"},
            {"pid": 3, "bundle_id": "com.apple.afplay", "name": "afplay"}]
    out, n = core.rewrite_system_for_tabs(["system", "tab:b1:7", "pid:3"], browsers, apps)
    assert out == ["system-except:com.google.Chrome", "tab:b1:7", "pid:3"]  # helper covered by its app's bundle prefix
    assert n[0]["auto_excluded"] == ["com.google.Chrome"] and "not the full mix" in n[0]["auto_exclude_reason"] and set(n) == {0}
    out, n = core.rewrite_system_for_tabs(["system-except:123,com.google.chrome", "tab:b1:7"], browsers, apps)
    assert out[0] == "system-except:123,com.google.chrome" and n[0]["auto_excluded"] == []  # no duplicate
    out, n = core.rewrite_system_for_tabs(["system-except:123", "tab:b1:7"], browsers, apps)
    assert out[0] == "system-except:123,com.google.Chrome" and n[0]["auto_excluded"] == ["com.google.Chrome"]
    out, n = core.rewrite_system_for_tabs(["system", "tab:b2:1"], browsers, apps)  # browser with no audio process: said so
    assert out[0] == "system" and n[0]["auto_excluded"] == [] and "Brave" in n[0]["auto_exclude_reason"]
    for srcs in (["system", "pid:3"], ["tab:b1:7", "app:com.apple.afplay"]):  # no tab, or no system: untouched
        assert core.rewrite_system_for_tabs(srcs, browsers, apps) == (srcs, {})
