"""Spec v0.5 phase 0 spikes, live (not a pytest file). Prints JSON with the numbers for spec section 7.

  EARSHOT_SB_APP=<Debug SoundBoard.app> uv run python tests/mix_spikes.py

0a: does an earshot pid: tap of SoundBoard's own pid see SoundBoard's rendered output (vs device:BlackHole 16ch)?
0b: does an earshot MUTED tap on the test player (a process this script started) change SoundBoard's rendered copy?
Same safety rig as test_mix_live (state snapshot/restore, route first, silent start, BlackHole only).
"""
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_mix_live import DEV_A, KEY, _sb_pids, sb_rig  # noqa: E402

from earshot import core, mixer  # noqa: E402


def fit(cap, i, chans=(0, 1)):
    pre, sr = mixer._mono(cap["clips"][0]["clip_id"])
    post, _ = mixer._mono(cap["clips"][i]["clip_id"], chans)
    return {k: round(v, 3) if isinstance(v, float) else v
            for k, v in mixer.fit_gain(pre, post, sr).items()} | {"source": cap["clips"][i]["source"],
                                                                  "channels": cap["clips"][i].get("channels"),
                                                                  "holes": cap["clips"][i].get("capture_holes")}


def main():
    out = {}
    with tempfile.TemporaryDirectory() as work, sb_rig(Path(work)) as player:
        sb = _sb_pids()[0]
        pre = f"pid:{player.pid}"
        out["tone_hz"], out["level_dbfs_peak"], out["soundboard_pid"] = round(player.freq, 2), -20, sb
        # 0a
        cap = core.capture_many([pre, f"pid:{sb}", f"device:{DEV_A}"], seconds=1.6)
        out["0a"] = {"soundboard_pid_tap": fit(cap, 1), "blackhole_device": fit(cap, 2)}
        # 0b: baseline, then the same window shape while a muted earshot tap holds the player
        base = core.capture_many([pre, f"device:{DEV_A}"], seconds=1.6)
        o = core.open_stream(pre, ring_s=10, mute=True)
        try:
            time.sleep(0.5)
            muted = core.capture_many([pre, f"device:{DEV_A}"], seconds=1.6)
        finally:
            core.close_stream(o["stream_id"])
        time.sleep(0.5)
        after = core.capture_many([pre, f"device:{DEV_A}"], seconds=1.6)
        out["0b"] = {"before": fit(base, 1), "during_muted_tap": fit(muted, 1), "after": fit(after, 1),
                     "muted_stream": {k: o.get(k) for k in ("stream_id", "shared", "muted_when_tapped")}}
        out["slot_meters"] = next(s for s in mixer.query()["slots"] if s["key"] == KEY)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
