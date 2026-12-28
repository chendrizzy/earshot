"""End to end through MCP: one browser tab and one app captured together by `capture_many` in ONE call.

Tab: the 440 Hz Web Audio tab of the Playwright Chromium rig from test_tabs (headless, --disable-audio-output,
temp profile). App: a muted afplay of a 1000 Hz tone. Each clip goes through analyze_clip and must hold its own
tone >= 30 dB above the other one. Skipped unless EARSHOT_LIVE=1. Nothing is heard: the tab has no audio
output and the afplay tap is muted.
"""
import asyncio
import json
import os
import random
import re
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import soundfile as sf
from mcp import ClientSession, StdioServerParameters, stdio_client

from test_tabs import (BH, CHROMIUM, EXT, HELPER, js, launch_browser, open_tabs, page_session, point_extension_at, read_wav,  # noqa: F401  (rig is a fixture: one Chromium per module)
                       rig, stop_procs, tone_db, wait_hooked)

pytestmark = pytest.mark.skipif(os.environ.get("EARSHOT_LIVE") != "1", reason="live capture: set EARSHOT_LIVE=1")
SR = 48000


def _j(result):
    return json.loads(result.content[0].text)


def test_live_capture_many_tab_and_app_in_one_call(rig, tmp_path):
    t = np.arange(int(20 * SR)) / SR
    x = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    tone = tmp_path / "t1000.wav"
    sf.write(tone, np.stack([x, x], axis=1), SR, subtype="FLOAT")
    clips = tmp_path / "clips"
    env = {**os.environ, "EARSHOT_SOCK": str(rig["tmp"] / "d.sock"), "EARSHOT_CLIPS": str(clips)}
    player = subprocess.Popen(["afplay", str(tone)])
    try:
        async def steps():
            params = StdioServerParameters(command=sys.executable, args=["-m", "earshot.server"], env=env)
            async with stdio_client(params) as (r, w):
                async with ClientSession(r, w) as s:
                    await s.initialize()
                    await asyncio.sleep(0.6)  # afplay shows up once its audio IO starts
                    many = _j(await s.call_tool("capture_many", {
                        "sources": [rig["tabs"]["a"], f"pid:{player.pid}"], "seconds": 2, "mute": True}))
                    assert many["ok"], many
                    facts = [_j(await s.call_tool("analyze_clip", {"clip": c["clip_id"]})) for c in many["clips"]]
                    streams = _j(await s.call_tool("list_streams", {}))
                    return many, facts, streams

        many, facts, streams = asyncio.run(steps())
    finally:
        player.kill()
        player.wait()

    tab, app = many["clips"]
    assert tab["source"] == rig["tabs"]["a"] and app["source"] == f"pid:{player.pid}"
    assert tab["start_unix"] == pytest.approx(app["start_unix"], abs=0.001)  # same wall window
    assert streams["streams"] == []  # capture_many closed both streams
    for c in (tab, app):  # shared protocol fields are always present (null = the binary did not report it)
        assert {"capture_holes", "time_reference", "latency_ms", "downmixed_from", "channels_dropped", "start_offset_ms"} <= c.keys(), c
    assert "mixed_rates" in many and "sample_rates" in many and "alignment_uncertainty_ms" in many
    levels = {}
    for c, f, own, other in ((tab, facts[0], 440.0, 1000.0), (app, facts[1], 1000.0, 440.0)):
        assert f["ok"], f
        assert abs(f["duration_s"] - 2.0) < 0.05 and f["loudness"]["integrated_lufs"] > -40, f
        xs, rate = read_wav(clips / f"{c['clip_id']}.wav")
        a, b = tone_db(xs, rate, own), tone_db(xs, rate, other)
        levels[c["source"]] = (round(a, 1), round(b, 1))
        assert a > -40 and a - b >= 30, f"{c['source']}: own {own} Hz {a:.1f} dB vs {other} Hz {b:.1f} dB"
    print("own vs other tone dB:", levels)


def _band_db(path, freq, half=30.0):
    """Power (dB, relative; same units for every tone and clip) in freq +- half Hz of a clip file, all channels summed."""
    x, rate = sf.read(path, always_2d=True)
    w = np.hanning(len(x))
    p = (np.abs(np.fft.rfft(x * w[:, None], axis=0)) ** 2).sum(axis=1) / (w.sum() ** 2)
    f = np.fft.rfftfreq(len(x), 1 / rate)
    return 10 * np.log10(max(p[(f >= freq - half) & (f <= freq + half)].sum(), 1e-30))


def _pick_freqs(n, lo=400, hi=6000, gap=300):
    while True:  # BlackHole 16ch is shared with other sessions: a fresh random set per run
        fs = sorted(random.SystemRandom().uniform(lo, hi) for _ in range(n))
        if all(b - a >= gap for a, b in zip(fs, fs[1:])):
            return random.SystemRandom().sample([round(f, 1) for f in fs], n)


def _ps(pid):
    """(cpu seconds so far, rss MB) of one process from ps."""
    t, rss = subprocess.run(["ps", "-o", "time=,rss=", "-p", str(pid)], capture_output=True, text=True).stdout.split()
    m, sec = t.split(":")
    return int(m) * 60 + float(sec), int(rss) / 1024


def _daemon_pid():
    """The earshot-capture daemon the rig started (our child, serving the rig's socket)."""
    rows = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True).stdout.splitlines()
    pids = [int(r.split(None, 2)[0]) for r in rows if int(r.split(None, 2)[1]) == os.getpid() and "earshot-capture serve" in r]
    assert len(pids) == 1, pids
    return pids[0]


def test_live_one_roof_many_sources_one_call(rig, tmp_path):
    ft1, ft2, fa1, fa2, fa3 = _pick_freqs(5)
    cdp, (p1, _) = rig["cdp"], rig["pages"]
    urls = {k: f"http://127.0.0.1:{p1}/tone.html?f={f}" for k, f in (("t1", ft1), ("t2", ft2))}
    ids = open_tabs(cdp, urls)  # two more tabs of the rig's ONE browser, each with its own random tone
    tabs = wait_hooked(rig["d"], urls)
    wavs, apps = {}, {}
    t = np.arange(20 * SR) / SR
    clips = tmp_path / "clips"
    env = {**os.environ, "EARSHOT_SOCK": str(rig["tmp"] / "d.sock"), "EARSHOT_CLIPS": str(clips)}
    try:
        # a1, a2: the two captured apps. a3: a bystander on the same device that nobody taps or mutes: a pid tap with
        # mute=True (mutedWhenTapped) also removes that process from BlackHole, so a1/a2 are gone from the device clip
        # and the device source needs its own unmuted player to have anything to hold.
        for k, f in (("a1", fa1), ("a2", fa2), ("a3", fa3)):  # separate app processes, each into BlackHole 16ch (never the speakers)
            x = (0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32)
            wavs[k] = tmp_path / f"{k}.wav"
            sf.write(wavs[k], np.stack([x, x], axis=1), SR, subtype="FLOAT")
            apps[k] = subprocess.Popen([str(HELPER), "play", "--device", BH, "--file", str(wavs[k])],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 15
        while time.time() < deadline:
            playing = {a["pid"] for a in rig["d"]("sources", kind="apps")["apps"] if a.get("playing")}
            if all(p.pid in playing for p in apps.values()):
                break
            time.sleep(0.3)
        else:
            pytest.fail(f"the two helper players never showed as playing: {playing}")
        src = {"t1": tabs["t1"], "t2": tabs["t2"], "a1": f"pid:{apps['a1'].pid}", "a2": f"pid:{apps['a2'].pid}",
               "sys": f"system-except:{apps['a1'].pid}", "dev": f"device:{BH}"}
        dpid, cpu0, wall0, rss_max, stop = _daemon_pid(), None, None, 0.0, threading.Event()

        def sample():  # peak RSS while the capture runs
            nonlocal rss_max
            while not stop.is_set():
                rss_max = max(rss_max, _ps(dpid)[1])
                time.sleep(0.1)

        async def steps():
            nonlocal cpu0, wall0
            params = StdioServerParameters(command=sys.executable, args=["-m", "earshot.server"], env=env)
            async with stdio_client(params) as (r, w):
                async with ClientSession(r, w) as s:
                    await s.initialize()
                    th = threading.Thread(target=sample)
                    th.start()
                    cpu0, wall0 = _ps(dpid)[0], time.time()
                    many = _j(await s.call_tool("capture_many", {"sources": list(src.values()), "seconds": 2, "mute": True}))
                    cpu1, wall1 = _ps(dpid)[0], time.time()
                    stop.set()
                    th.join()
                    assert many["ok"], many
                    spec = [_j(await s.call_tool("analyze_spectrum", {"clip": c["clip_id"], "mode": "peaks"}))
                            for c in many["clips"]]  # one call per clip, as separate agents would
                    streams = _j(await s.call_tool("list_streams", {}))
                    return many, spec, streams, 100 * (cpu1 - cpu0) / (wall1 - wall0)

        many, spec, streams, cpu = asyncio.run(steps())
    finally:
        for p in apps.values():
            p.kill()
            p.wait()
        for i in ids.values():
            cdp.call("Target.closeTarget", targetId=i)

    cl = dict(zip(src, many["clips"]))
    assert all("error" not in c for c in many["clips"]), many["clips"]
    starts = [c["start_unix"] for c in many["clips"]]
    assert max(starts) - min(starts) <= 0.001, starts  # one wall window for every source
    tones = {"t1": ft1, "t2": ft2, "a1": fa1, "a2": fa2, "a3": fa3}
    band = {k: {n: _band_db(clips / f"{cl[k]['clip_id']}.wav", f) for n, f in tones.items()} for k in src}
    report = {k: {n: round(float(v), 1) for n, v in b.items()} for k, b in band.items()}
    for k in ("t1", "t2", "a1", "a2"):  # own tone, and none of the other four, >= 40 dB down (band +-30 Hz)
        others = max(v for n, v in band[k].items() if n != k)
        assert band[k][k] - others >= 40, f"{k} {tones[k]} Hz: {report}"
        top = max(spec[list(src).index(k)]["result"]["peaks"], key=lambda q: q["amplitude_dbfs"])
        assert abs(top["freq_hz"] - tones[k]) <= 30, (k, top, report)  # analyze_spectrum agrees with the band check
    # system-except:<app 1>: no app-1 tone. Reference = app 1's own band in its own clip (labelled mixdown levels are not absolute).
    assert band["sys"]["a1"] <= band["a1"]["a1"] - 50, report
    sysclip = cl["sys"]
    if sysclip.get("downmixed_from"):
        assert spec[list(src).index("sys")].get("absolute_level_valid") is False, spec[list(src).index("sys")]
    # device:BlackHole 16ch: the bystander's tone and none of the tab tones (the tabs have no audio output)
    dev = band["dev"]
    assert dev["a3"] - max(dev["t1"], dev["t2"]) >= 40, report
    assert streams["streams"] == []
    # Daemon cost while serving 6 sources (2 tabs, 2 apps, system-except, device) at once. Ceiling basis: measured
    # 5.5 % of one core (1 run, 2 s window), so 25 % is ~4.5x margin for load noise, and still far below a 100 % core.
    print("freqs", tones, "downmixed_from", {k: c.get("downmixed_from") for k, c in cl.items()})
    seps = {k: round(float(band[k][k] - max(v for n, v in band[k].items() if n != k)), 1) for k in ("t1", "t2", "a1", "a2")}
    print("separation dB (own tone vs loudest other):", seps, "| system-except a1 depth below a1's own clip:",
          round(float(band["a1"]["a1"] - band["sys"]["a1"]), 1), "| device a3 vs loudest tab tone:",
          round(float(dev["a3"] - max(dev["t1"], dev["t2"])), 1))
    print("band dB per clip (rows = clip, cols = tone):", report)
    print(f"daemon pid {dpid}: CPU {cpu:.1f}% of one core over the capture, peak RSS {rss_max:.0f} MB")
    assert cpu < 25, f"daemon CPU {cpu:.1f}% of one core"


def test_live_system_plus_tab_auto_excludes_the_browser(rig, tmp_path):
    """Row 34. A Chromium WITH real audio output plays a random-frequency tab tone, moved to BlackHole 16ch by
    tab_route before its gain is raised (nothing reaches the speakers); a helper app plays another tone into
    BlackHole too. capture_many [system, tab] (default): the tab tone is in the tab clip and >= 40 dB down in
    the system clip, the other app's tone is still in system, and system says it was auto-excluded.
    exclude_tab_browsers=false: the tab tone is in system."""
    d, tmp = rig["d"], rig["tmp"]
    ft, fa = _pick_freqs(2)
    url = f"http://127.0.0.1:{rig['pages'][0]}/tone.html?f={ft:g}&g=0"
    clips = tmp_path / "clips"
    env = {**os.environ, "EARSHOT_SOCK": str(rig["sock"]), "EARSHOT_CLIPS": str(clips)}
    t = np.arange(20 * SR) / SR
    x = (0.3 * np.sin(2 * np.pi * fa * t)).astype(np.float32)
    wav = tmp_path / "app.wav"
    sf.write(wav, np.stack([x, x], axis=1), SR, subtype="FLOAT")
    procs, app = [], None
    t0 = time.time()

    def step(what):  # flushed: stdout to a file is block-buffered, so a hang would otherwise show nothing
        print(f"[row34 {time.time() - t0:6.1f}s] {what}", flush=True)
    step("rig ready")
    try:
        proc, cdp = launch_browser(CHROMIUM, tmp / "profile-sys", [
            f"--load-extension={EXT}", f"--disable-extensions-except={EXT}", "--use-fake-ui-for-media-stream"],
            open(tmp / "chromium-sys.log", "wb"))
        procs.append(proc)
        step("browser up")
        point_extension_at(cdp, rig["port"])
        tid = open_tabs(cdp, {"t": url})["t"]
        src = wait_hooked(d, {"t": url})["t"]
        step("tab hooked")
        cdp.call("Browser.grantPermissions", origin=f"http://127.0.0.1:{rig['pages'][0]}", permissions=["audioCapture"])
        # The permission grant can land after the page's first enumerateDevices (labels still empty): re-send the
        # route (idempotent) for up to 10 s and keep the last reply, so a real failure shows its error text.
        deadline = time.time() + 10
        while True:
            r = d("tab_route", tab=src, device_label=BH)
            if r.get("routed", 0) >= 1 or time.time() > deadline:
                break
            time.sleep(0.5)
        assert r.get("routed", 0) >= 1, r
        ps = page_session(cdp, tid)
        label = js(cdp, ps, "navigator.mediaDevices.enumerateDevices().then(ds => "
                            "(ds.find(x => x.kind === 'audiooutput' && x.deviceId === ctx.sinkId) || {}).label || '')")
        assert label.startswith(BH), f"tab not on {BH} (sinkId {label!r}): gain stays 0"
        js(cdp, ps, "g.gain.value = 0.3, true")
        app = subprocess.Popen([str(HELPER), "play", "--device", BH, "--file", str(wav)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 20
        while time.time() < deadline:
            apps = d("sources", kind="apps")["apps"]
            if any(a.get("pid") == app.pid and a.get("playing") for a in apps) and any(
                    "chromium" in f"{a.get('bundle_id')} {a.get('name')}".lower() and a.get("playing") for a in apps):
                break
            time.sleep(0.3)
        else:
            pytest.fail(f"helper player and Chromium never both showed as playing: {apps}")

        step(f"both playing; browsers {d('sources', kind='tabs')['browsers']}")

        async def steps():
            params = StdioServerParameters(command=sys.executable, args=["-m", "earshot.server"], env=env)
            async with stdio_client(params) as (r, w):
                async with ClientSession(r, w) as s:
                    await s.initialize()
                    auto = _j(await s.call_tool("capture_many", {"sources": ["system", src], "seconds": 3}))
                    off = _j(await s.call_tool("capture_many", {"sources": ["system", src], "seconds": 3,
                                                                "exclude_tab_browsers": False}))
                    return auto, off

        auto, off = asyncio.run(asyncio.wait_for(steps(), 180))  # MCP server start + 2 x 3 s captures
        step("captured")
    finally:
        if app:
            app.kill()
            app.wait()
        stop_procs(procs)
    assert auto["ok"] and off["ok"], (auto, off)
    (a_sys, a_tab), (o_sys, o_tab) = auto["clips"], off["clips"]
    assert all("error" not in c for c in (a_sys, a_tab, o_sys, o_tab)), [{k: v for k, v in c.items() if k in ("source", "error", "auto_excluded")} for c in auto["clips"] + off["clips"]]
    assert a_sys["source"].startswith("system-except:") and a_sys["requested_source"] == "system", a_sys
    assert a_sys["auto_excluded"] and "not the full mix" in a_sys["auto_exclude_reason"], a_sys
    assert "auto_excluded" not in o_sys and o_sys["source"] == "system", o_sys

    def band(c, f):
        return _band_db(clips / f"{c['clip_id']}.wav", f)
    tab_in_tab, tab_in_sys, app_in_sys = band(a_tab, ft), band(a_sys, ft), band(a_sys, fa)
    tab_in_sys_off = band(o_sys, ft)
    report = {"tab tone in tab clip": round(tab_in_tab, 1), "tab tone in auto system": round(tab_in_sys, 1),
              "other app tone in auto system": round(app_in_sys, 1), "tab tone in system (opt-out)": round(tab_in_sys_off, 1),
              "excluded": a_sys["auto_excluded"]}
    print(report)
    assert tab_in_tab > band(a_tab, fa) + 40, report  # the tab clip holds its tone, not the app's
    assert tab_in_tab - tab_in_sys >= 40, report  # not counted twice
    assert app_in_sys > tab_in_sys + 40, report  # the other app is still in system
    assert tab_in_sys_off > tab_in_sys + 40, report  # opt-out: the tab tone is in system
