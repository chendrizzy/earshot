"""End-to-end through a real MCP stdio client.

test_analyze_file_over_mcp always runs (no audio device needed).
test_live_capture_known_click plays a muted clip with afplay and captures it via the
Core Audio tap; run it with EARSHOT_LIVE=1 (needs System Audio Recording permission).
"""
import asyncio
import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest
import soundfile as sf
from mcp import ClientSession, StdioServerParameters, stdio_client

sys.path.insert(0, os.path.dirname(__file__))
from test_analysis import SR, music  # noqa: E402

LEAD = 2  # s of silence before the music: capture must start inside it
CLICK_AT = 4.1234


def _known_click_file(path):
    x = np.concatenate([np.zeros((LEAD * SR, 2)), music(5.0)])  # silence, then music
    x[int(CLICK_AT * SR), :] += 0.1
    sf.write(path, x.astype(np.float32), SR, subtype="FLOAT")


def _expected_click_s(path):
    """Where the known click lands in a clip that started `music_starts` into the file's lead-in silence. Time is
    index / the CLIP'S OWN rate: a capture is native-rate (24 kHz in Bluetooth call mode), never assumed 48 kHz."""
    x, rate = sf.read(path, always_2d=True)
    music_starts = int(np.argmax(np.any(x != 0, axis=1))) / rate
    return rate, music_starts, music_starts + (CLICK_AT - LEAD)


async def _call(steps):
    params = StdioServerParameters(command=sys.executable, args=["-m", "earshot.server"], env=dict(os.environ))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = {t.name for t in (await s.list_tools()).tools}
            assert {"list_audio_apps", "capture_app_audio", "analyze_clip", "compare_clips"} <= tools
            return await steps(s)


def _text(result):
    return json.loads(result.content[0].text)


def test_analyze_file_over_mcp(tmp_path):
    f = tmp_path / "known_click.wav"
    _known_click_file(f)

    async def steps(s):
        return _text(await s.call_tool("analyze_clip", {"clip": str(f)}))

    r = asyncio.run(_call(steps))
    assert r["ok"]
    assert r["clicks"]["count"] == 1 and abs(r["clicks"]["events"][0]["at_s"] - CLICK_AT) < 0.001
    assert r["dropouts"]["count"] == 0 and r["clipping"]["clipped_runs"] == 0


@pytest.mark.parametrize("rate", [48000, 24000])
def test_click_time_uses_the_clips_own_rate(tmp_path, rate):
    """A capture at 24 kHz (AirPods call mode) whose music starts 1.89 s in: the expected click time must be read
    with the file's rate. Dividing by a hard-coded 48 kHz put it 0.945 s early and the click was never found there."""
    lead = 1.89
    m = music(5.0, rate)
    x = np.concatenate([np.zeros((int(lead * rate), 2)), m])
    x[int((lead + CLICK_AT - LEAD) * rate), :] += 0.1
    f = tmp_path / "c.wav"
    sf.write(f, x.astype(np.float32), rate, subtype="FLOAT")
    got_rate, starts, expected = _expected_click_s(f)
    assert got_rate == rate and abs(starts - lead) < 1 / rate and abs(expected - (lead + CLICK_AT - LEAD)) < 2 / rate

    async def steps(s):
        return _text(await s.call_tool("analyze_clip", {"clip": str(f)}))

    r = asyncio.run(_call(steps))
    assert r["clicks"]["count"] == 1 and abs(r["clicks"]["events"][0]["at_s"] - expected) < 0.005, (r["clicks"], expected)


def test_missing_clip_is_a_clean_error():
    async def steps(s):
        return _text(await s.call_tool("analyze_clip", {"clip": "clp_00000000"}))

    r = asyncio.run(_call(steps))
    assert r == {"ok": False, "error": "no such clip or file: clp_00000000"}


@pytest.mark.skipif(os.environ.get("EARSHOT_LIVE") != "1", reason="live capture: set EARSHOT_LIVE=1")
def test_live_capture_known_click(tmp_path):
    f = tmp_path / "known_click.wav"
    _known_click_file(f)
    holder = {}

    async def steps(s):
        # Start playback only once the server is up, so the tap starts inside the lead-in silence.
        holder["p"] = subprocess.Popen(["afplay", str(f)])
        await asyncio.sleep(0.3)  # the process object exists once afplay starts its audio IO
        cap = _text(await s.call_tool("capture_app_audio", {"pid": holder["p"].pid, "seconds": 6, "mute": True}))
        assert cap["ok"], cap
        return cap, _text(await s.call_tool("analyze_clip", {"clip": cap["clip_id"]}))

    try:
        cap, r = asyncio.run(_call(steps))
    finally:
        if "p" in holder:
            holder["p"].wait(timeout=15)
    assert cap["digital_silence_ratio"] < 0.5, "tap returned silence: permission missing?"
    assert cap["time_reference"] == "presentation" and isinstance(cap["capture_holes"], list), cap
    assert cap["helper_started_unix"] < cap["first_frame_unix"] < cap["helper_started_unix"] + 3
    # The clip starts inside the file's lead-in silence; music starts at the first non-zero frame.
    rate, music_starts, expected = _expected_click_s(cap["path"])
    assert rate == cap["sample_rate"], (rate, cap["sample_rate"])
    assert music_starts > 0, "capture began after the music started; cannot place the click"
    # The click detector judges the click from its LPC block (CLICK_BLOCK_S, 10.7 ms) and masks events within
    # 5 ms of a hole: no capture hole may touch that span, or the click itself would be the capture's.
    lo, hi = expected - 0.0107 - 0.005, expected + 0.0107 + 0.005
    holes = [(h["at_s"], h["at_s"] + h["dur_ms"] / 1000) for h in cap["capture_holes"]]
    assert not any(a < hi and b > lo for a, b in holes), (cap["capture_holes"], expected)
    # Holes elsewhere are the capture's: their edges go to capture_artefacts, never into the counts.
    assert r["clicks"]["count"] == 1 and abs(r["clicks"]["events"][0]["at_s"] - expected) < 0.005, (r["clicks"], expected, holes)
    assert r["dropouts"]["count"] == 0 and r["clipping"]["clipped_runs"] == 0, (r["dropouts"], holes)


def test_measure_tools_over_mcp(tmp_path):
    """measure_response / measure_distortion are listed; the distortion description carries every mode's
    real-material status and the converter THD+N label (spec 3.2: the third of the three places); a clip-pair call
    works and a bad mode is an {ok: false} error."""
    from earshot import measure as M
    x, meta = M.tone_stimulus("thd", 48000, -6.0)
    clip = M._write_clip(x + 0.01 * x ** 3, 48000, meta)["clip_id"]

    async def steps(s):
        tools = {t.name: t for t in (await s.list_tools()).tools}
        r = _text(await s.call_tool("measure_distortion", {"mode": "thd", "output": clip}))
        bad = _text(await s.call_tool("measure_response", {"mode": "chirp", "input": clip, "output": clip}))
        return tools, r, bad

    tools, r, bad = asyncio.run(_call(steps))
    assert {"measure_response", "measure_distortion"} <= set(tools)
    desc = tools["measure_distortion"].description
    assert M.CONVERTER_LABEL in desc
    for mode in M.DISTORTION_MODES:
        assert f"{mode}: {M.real_material(mode)}" in desc
    assert "real_material: none" in desc  # sweep_harmonics has not passed the earshot-tanh gate
    A = 10 ** (-6 / 20)
    assert r["ok"] and abs(r["result"]["points"][0]["harmonics"][1]["amplitude"] / (0.01 * A ** 3 / 4) - 1) < 0.01
    assert bad["ok"] is False and "mode must be one of" in bad["error"]
