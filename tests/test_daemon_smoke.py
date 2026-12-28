"""The protocol checks of tests/daemon_smoke.py, run by pytest against one private daemon per module.

Non-live: ping version + binary_id, the tab bridge (Origin check, start/started, bit-exact frames, timed-out /
late / unknown-stream starts told to stop, browser_id re-attach), verbatim tab holes (splice, gap, 'loss').
Live (EARSHOT_LIVE=1, muted taps or BlackHole 16ch only): two muted afplay apps, the quiet fill on a process with
no audio IO yet, dead-pid lease drop, device capture, a native 16 ch tap reading -20 dBFS.
Opt-in (EARSHOT_LIVE_RECLOCK=1 as well): BlackHole 16ch's rate is changed for ~1 s and restored; any other
session using BlackHole 16ch at that moment is disturbed, so it never runs by default.
`python3 tests/daemon_smoke.py` still runs them all as a script.
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import daemon_smoke as smoke  # noqa: E402

LIVE = pytest.mark.skipif(os.environ.get("EARSHOT_LIVE") != "1", reason="live capture: set EARSHOT_LIVE=1")


@pytest.fixture(scope="module")
def rig():
    tmp = Path(tempfile.mkdtemp(prefix="esd", dir="/tmp"))  # short: unix socket paths max 103 bytes
    sock, port = str(tmp / "d.sock"), smoke.free_port()
    env = dict(os.environ, EARSHOT_SOCK=sock, EARSHOT_TAB_PORT=str(port), EARSHOT_EXTENSION_IDS="testid",
               EARSHOT_IDLE_EXIT_S="120")
    log = open(tmp / "earshotd.log", "wb")
    d = subprocess.Popen([str(smoke.BIN), "serve"], env=env, stdout=log, stderr=log, start_new_session=True)
    try:
        for _ in range(100):
            if os.path.exists(sock):
                break
            time.sleep(0.05)
        yield {"c": smoke.Client(sock), "sock": sock, "port": port, "tmp": tmp}
    finally:
        if d.poll() is None:
            d.terminate()
            try:
                d.wait(5)
            except subprocess.TimeoutExpired:
                d.kill()
        log.close()


RECLOCK = pytest.mark.skipif(os.environ.get("EARSHOT_LIVE_RECLOCK") != "1",
                             reason="changes BlackHole 16ch's sample rate: set EARSHOT_LIVE_RECLOCK=1")


@pytest.fixture
def fails():
    smoke.FAILS.clear()
    yield
    assert not smoke.FAILS, f"smoke checks failed: {smoke.FAILS}"


def test_smoke_tab_bridge(rig, fails):
    smoke.tab_part(rig["c"], rig["port"], rig["tmp"])


def test_smoke_tab_start_timeout_late_unknown_and_reattach(rig, fails):
    if not smoke.has_device(rig["c"], smoke.BH):
        pytest.skip(f"the per-key open lock check opens device:{smoke.BH}")
    smoke.tab_v03_part(rig["c"], rig["sock"], rig["port"], rig["tmp"])


@LIVE
def test_smoke_two_muted_apps(rig, fails):
    smoke.apps_part(rig["c"], rig["tmp"])


@LIVE
def test_smoke_quiet_fill_on_process_with_no_audio_io(rig, fails):
    smoke.quiet_part(rig["c"], rig["tmp"])


@LIVE
def test_smoke_dead_pid_lease_dropped(rig, fails):
    smoke.lease_part(rig["c"])


@LIVE
def test_smoke_device_capture_blackhole(rig, fails):
    smoke.device_part(rig["c"], rig["tmp"])


def test_smoke_ping_version_and_binary_id(rig, fails):
    p = rig["c"].call("ping")
    smoke.check(p["ok"] and p["version"] == smoke.VERSION, f"ping version {p.get('version')}")
    smoke.check(p.get("binary_id") == smoke.binary_id(), f"binary_id {p.get('binary_id')} == {smoke.binary_id()}")


def test_smoke_tab_holes_verbatim(rig, fails):
    smoke.tab_holes_part(rig["c"], rig["port"], rig["tmp"])


@LIVE
def test_smoke_native_tap_reads_minus_20_dbfs(rig, fails):
    smoke.tap_level_part(rig["c"], rig["tmp"])


@LIVE
@RECLOCK
def test_smoke_rate_change_stalls_with_format_hole(rig, fails):
    smoke.reclock_part(rig["c"], rig["tmp"])


def test_tab_events_and_diagnose_with_a_fake_browser(rig):
    """Tab events (browser_connected, tab_appeared, tab_source_joined, tab_gone, browser_disconnected) and the tab
    checks of `diagnose` in order: not audible -> no source joined -> every source at another rate -> disconnected."""
    c = rig["c"]
    ep = c.call("events")["epoch"]
    cur = c.call("events", epoch=ep)["last_seq"]
    bid = "c0ffee" * 5 + "01"
    ws = smoke.WS(rig["port"], "chrome-extension://testid")
    assert ws.accepted, ws.status
    ws.send_json({"t": "hello", "browser": "Chrome", "version": "158.0", "ext": "0.4.0", "modes": ["hook"], "browser_id": bid})
    tab = {"id": 77, "title": "T", "url": "http://127.0.0.1/", "audible": False, "hooked": True}
    ws.send_json({"t": "tabs", "tabs": [tab]})
    time.sleep(0.3)
    n = c.send("open", source=f"tab:{bid}:77", ring_s=5)
    start = ws.recv_json()
    sid = start["stream"]
    ws.send_json({"t": "started", "stream": sid, "rate": smoke.SR, "channels": 2})
    assert c.recv(n)["ok"]

    def cause():
        d = c.call("diagnose", stream_id=sid)
        assert d["ok"] and d["silent"] is True, d
        return d["cause"]

    assert cause() == "tab_audible"
    ws.send_json({"t": "tabs", "tabs": [{**tab, "audible": True}]})
    time.sleep(0.3)
    assert cause() == "tab_source_joined"
    ws.send_json({"t": "source", "stream": sid, "src": "f1:ctx0", "rate": 44100, "channels": 2, "omitted": "rate",
                  "warning": "runs at 44100 Hz", "time_reference": "presentation", "resampled": None})
    time.sleep(0.3)
    assert cause() == "tab_source_rate"
    ws.send_json({"t": "tabs", "tabs": []})
    time.sleep(0.3)
    assert cause() == "tab_exists"
    ws.s.close()
    time.sleep(0.5)
    assert cause() == "browser_connected"
    ev = c.call("events", epoch=ep, after_seq=cur, categories=["tab"])
    types = [e["type"] for e in ev["events"]]
    assert types[:2] == ["browser_connected", "tab_appeared"] and "tab_source_joined" in types, types
    assert types[-2:] == ["tab_gone", "browser_disconnected"], types
    joined = next(e for e in ev["events"] if e["type"] == "tab_source_joined")
    assert joined["omitted"] == "rate" and joined["stream_id"] == sid and joined["source"] == f"tab:{bid}:77", joined
    assert c.call("close", stream_id=sid)["closed"]
