#!/usr/bin/env python3
"""tabtap: record the audio of ONE cmux browser tab to a 32-bit float WAV. Stdlib only.

  python3 -I tabtap.py record --surface <id|ref> --seconds 8 --out clip.wav [--mute] [--arm] [--rate HZ]

Prints one JSON result (levels from the file's own samples, capture_holes, time_reference, channels...)
and writes the same JSON next to the clip as <out>.meta.json. --mute is always undone, also on error or Ctrl-C.
"""
import argparse, base64, json, signal, subprocess, sys, time
from pathlib import Path

JS = Path(__file__).with_name("tabtap.js")
CHUNK = 196608  # WAV bytes per eval round trip


class TabtapError(RuntimeError):
    pass


def ev(surface, script):
    r = subprocess.run(["cmux", "browser", "--surface", surface, "eval", "--script", script],
                       capture_output=True, text=True, timeout=120)
    if r.returncode:
        raise TabtapError(f"cmux eval failed: {(r.stderr or r.stdout).strip()}")
    return r.stdout.strip()


def jev(surface, script):
    return json.loads(ev(surface, f"(async()=>JSON.stringify(await ({script})))()"))


def pieces():
    """cmux eval crashes the page on args over ~4 KB, so ship the snippet in 3 KB pieces."""
    src = JS.read_text()
    parts = [f"window.__ttsrc=({'window.__ttsrc||' if i else ''}'')+{json.dumps(src[i:i + 3000])};1" for i in range(0, len(src), 3000)]  # first piece resets a stale buffer
    return parts, "(0,eval)(window.__ttsrc);delete window.__ttsrc;1"


def inject(surface):
    parts, run = pieces()
    for x in [*parts, run]:
        ev(surface, x)


def arm(surface):
    """Install tabtap as an init script and reload, so it runs before the page's own scripts."""
    parts, run = pieces()
    for sub in (*[["addinitscript", "--script", x] for x in [*parts, run]], ["reload"]):
        r = subprocess.run(["cmux", "browser", "--surface", surface, *sub], capture_output=True, text=True)
        if r.returncode:
            raise TabtapError(f"cmux {sub[0]} failed: {(r.stderr or r.stdout).strip()}")
    time.sleep(1.5)


def unmute(surface):
    """Undo --mute and check the gain really came back. Never raises: it runs in a finally block."""
    try:
        ev(surface, "window.__tabtap.mute(false)")
        time.sleep(0.15)  # the gain ramp is 5 ms; allow for eval latency
        st = json.loads(ev(surface, "JSON.stringify(window.__tabtap.muteState())"))
        return not st["muted"] and all(g > 0.99 for g in st["gains"]) and st["elements_muted"] == 0
    except BaseException as e:  # incl. a second Ctrl-C or SystemExit: report, do not hide
        print(f"warning: could not confirm unmute ({e}); the tab may stay muted until reload "
              f"(the page's own lease timer also unmutes it)", file=sys.stderr)
        return False


def record(a):
    muted = started = False
    try:
        if a.arm:
            arm(a.surface)
        inject(a.surface)
        if a.mute:
            muted = True
            ev(a.surface, f"window.__tabtap.mute(true, {a.seconds + 60})")  # lease: self-unmutes if this process dies
        if a.eval:  # e.g. start playback: --eval 'startTone()'
            ev(a.surface, a.eval)
            time.sleep(0.5)
        if a.play:  # WebKit only starts audio after a real key press; a scripted click() does not count
            for sub in (["focus", a.play], ["press", "Enter"]):
                r = subprocess.run(["cmux", "browser", "--surface", a.surface, *sub], capture_output=True, text=True)
                if r.returncode:
                    raise TabtapError(f"cmux {sub[0]} failed: {(r.stderr or r.stdout).strip()}")
            time.sleep(0.5)
        began = jev(a.surface, "window.__tabtap.start()")
        started = True
        time.sleep(a.seconds)
        opts = json.dumps({"rate": a.rate} if a.rate else {})
        stats = jev(a.surface, f"window.__tabtap.stop({opts})")
        started = False
        out = bytearray()
        i = 0
        while True:
            part = base64.b64decode(json.loads(ev(a.surface, f"JSON.stringify(window.__tabtap.wavBase64({i},{CHUNK}))")))
            if not part:
                break
            out += part
            i += 1
        Path(a.out).write_bytes(out)
    finally:
        if started:  # aborted mid-recording: release the recorders (result discarded)
            try:
                ev(a.surface, "window.__tabtap.stop()")
            except BaseException:
                pass
        restored = unmute(a.surface) if muted else None
    stats["started"] = began
    stats["out"] = str(Path(a.out).resolve())
    stats["mute_restored"] = restored
    Path(a.out + ".meta.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))
    if restored is False:
        print("warning: mute could not be confirmed undone", file=sys.stderr)
    if stats["contexts"] == 0 or max(stats["peak"]) == 0:
        print("warning: no audio captured. Page may have created its AudioContext before injection "
              "(retry with --arm) or is not playing.", file=sys.stderr)
    for k in ("capture_holes", "excluded_contexts"):
        if stats.get(k):
            print(f"warning: {len(stats[k])} {k.replace('_', ' ')}; see {a.out}.meta.json", file=sys.stderr)
    if any(h.get("cause") == "suspended" for h in stats.get("capture_holes") or []):
        print("warning: an AudioContext never ran (autoplay policy): its audio is missing from the clip. "
              "Start playback with a real key press (--play) and record again.", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(prog="tabtap")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="record one tab's audio to a float32 WAV")
    r.add_argument("--surface", required=True, help="cmux browser surface id/ref")
    r.add_argument("--seconds", type=float, default=8)
    r.add_argument("--out", required=True)
    r.add_argument("--mute", action="store_true", help="silence this tab's output while recording (always restored)")
    r.add_argument("--eval", help="JS to run after injection, before recording (e.g. start playback)")
    r.add_argument("--play", help="CSS selector of a play button: focus it and press Enter after injection (real key = user gesture)")
    r.add_argument("--arm", action="store_true", help="install as init script + reload first (catches contexts the page makes at load)")
    r.add_argument("--rate", type=int, help="sample rate to write when contexts differ (default: the rate with most audio); others are flagged, never resampled")
    r.set_defaults(fn=record)
    a = p.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))  # finally blocks run on kill
    try:
        a.fn(a)
    except TabtapError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
