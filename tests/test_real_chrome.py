"""Rows 32 and 33 in real Google Chrome, Brave and Microsoft Edge (the other live tests use the Playwright Chromium build).

Gated by EARSHOT_LIVE=1; skips a browser whose app is absent from /Applications. Branded Chrome 137+ ignores
--load-extension, so the extension goes in over --remote-debugging-pipe + --enable-unsafe-extension-debugging and
CDP Extensions.loadUnpacked (helpers shared with test_tabs.py). Own temp profile and own daemon socket; the owner's
Chrome profile is never touched. The page starts at gain 0 and is raised only after its AudioContext is seen on
BlackHole 16ch (a virtual device: inaudible).
"""
import os
import random
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

from test_tabs import (BH, EXT, EXT_ID, GOOGLE_CHROME, HELPER, LIVE, Daemon, free_port, js, launch_browser,
                       open_tabs, page_session, point_extension_at, serve, snap_window, stop_procs, tone_db,
                       wait_hooked)

BROWSERS = {"chrome": GOOGLE_CHROME,
            "brave": Path("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"),
            "edge": Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge")}
# Not Arc (1.176.1, Chrome 158): it appends its own --user-data-dir (the user's "User Data") after ours, so a test
# launch opens the user's real profiles (probe 8 Dec 2026). Never add it here.
SCRATCH = Path(__file__).resolve().parent.parent / ".omc" / "tmp"
SINK_LABEL = ("navigator.mediaDevices.enumerateDevices().then(ds => "
              "(ds.find(x => x.kind === 'audiooutput' && x.deviceId === ctx.sinkId) || {}).label || '')")


@pytest.mark.parametrize("name", BROWSERS)
def test_live_real_chrome_hooks_routes_captures_and_gain(monkeypatch, name):
    browser = BROWSERS[name]
    if not LIVE:
        pytest.skip("live capture: set EARSHOT_LIVE=1")
    if not browser.exists():
        pytest.skip(f"{browser} not installed")
    from earshot import core
    SCRATCH.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f"earshot-real-{name}-", dir=SCRATCH))
    procs, sids, srv, keep, src, d = [], {}, serve(), False, None, None
    try:
        sock, port = str(tmp / "d.sock"), free_port()
        env = {**os.environ, "EARSHOT_SOCK": sock, "EARSHOT_TAB_PORT": str(port), "EARSHOT_IDLE_EXIT_S": "3600"}
        procs.append(subprocess.Popen([str(HELPER), "serve"], env=env, stdout=open(tmp / "daemon.log", "wb"),
                                      stderr=subprocess.STDOUT))
        for _ in range(100):
            if os.path.exists(sock):
                break
            time.sleep(0.05)
        monkeypatch.setenv("EARSHOT_SOCK", sock)
        d = Daemon(sock)
        assert d("ping")["ok"]

        origin = f"http://127.0.0.1:{srv.server_address[1]}"
        F = float(random.randint(1100, 1900))  # BlackHole 16ch is shared: a random tone names ours
        url = f"{origin}/tone.html?f={F:g}&g=0&page=1"
        url2 = f"{origin}/tone.html?f=777&g=0&page=2"
        # real audio output (no --disable-audio-output): safe only because the page is silent until routed to BH
        proc, cdp = launch_browser(browser, tmp / "profile", ["--enable-unsafe-extension-debugging"],
                                   open(tmp / "chrome.log", "wb"), pipe=True)
        procs.append(proc)
        print(f"{name}:", cdp.call("Browser.getVersion")["product"])
        ext = cdp.call("Extensions.loadUnpacked", path=str(EXT))["id"]
        assert ext == EXT_ID, ext
        point_extension_at(cdp, port)
        cdp.call("Browser.grantPermissions", origin=origin, permissions=["audioCapture"])  # device labels only
        tid = open_tabs(cdp, {"t": url})["t"]

        # (a) hooked and listed in sources
        src = wait_hooked(d, {"t": url})["t"]
        assert any(t["source"] == src and t["hooked"] for t in d("sources", kind="tabs")["tabs"])

        # (b) route to BlackHole 16ch, proven by the page's own sink
        r = core.route_tab(src, BH)
        assert r["routed"] >= 1, r
        ps, label = page_session(cdp, tid), ""
        for _ in range(50):
            label = js(cdp, ps, SINK_LABEL)
            if label.startswith(BH):
                break
            time.sleep(0.2)
        assert label.startswith(BH), f"tab not on {BH} (label {label!r}): gain stays 0"

        # (c) the tab capture and the device both carry the tone
        sids["bh"] = d("open", source=f"device:{BH}", ring_s=30)["stream_id"]
        sids["tab"] = d("open", source=src, mode="hook", mute=False, ring_s=30)["stream_id"]  # mute=True would silence BH too
        js(cdp, ps, "g.gain.value = 0.05, true")
        time.sleep(2.5)
        lv = {}

        def measure(tag):
            for k, (x, rate) in snap_window(d, sids, tmp, tag, secs=1.0).items():
                lv[tag, k] = (tone_db(x, rate, F), tone_db(x, rate, F + 137))

        measure("g100")
        for k in sids:
            tone, off = lv["g100", k]
            assert tone > -60 and tone - off > 30, (k, lv)

        # (d) gain_pct 200 is +6.02 dB on both the capture and what the device hears
        r = core.route_tab(src, gain_pct=200)
        assert r["gain_pct"] == 200, r
        time.sleep(0.6)
        measure("g200")
        gain = {k: lv["g200", k][0] - lv["g100", k][0] for k in sids}
        print(f"real Chrome tone {F:g} Hz dB {lv}; gain_pct 200 delta dB {gain}")
        assert all(abs(g - 6.02) <= 0.1 for g in gain.values()), gain
        core.route_tab(src, gain_pct=100)
        js(cdp, ps, "g.gain.value = 0, true")

        # row 33: remember the device for the origin, a second page of it routes itself
        r = core.route_tab(src, BH, remember=True)
        assert r["remembered"] == BH and r["origin"] == origin, r
        ps2 = page_session(cdp, open_tabs(cdp, {"t2": url2})["t2"])
        label = ""
        for _ in range(50):
            label = js(cdp, ps2, SINK_LABEL)
            if label.startswith(BH):
                break
            time.sleep(0.2)
        assert label.startswith(BH), f"page 2 not on the saved device (label {label!r})"
    except BaseException:
        keep = True
        raise
    finally:
        if src:
            core.route_tab(src, forget=True)
        for sid in sids.values():
            d("close", stream_id=sid)
        stop_procs(procs)
        srv.shutdown()
        if keep:
            print(f"logs kept in {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
