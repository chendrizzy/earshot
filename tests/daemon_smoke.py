"""Protocol smoke test for `earshot-capture serve` (stdlib only, no earshot import).

    python3 tests/daemon_smoke.py [--cpu]

Starts the daemon on a temp socket and a free tab port, then checks: ping, sources, two muted afplay
pids opened at once (440 Hz / 1000 Hz, each clip's own tone >= 30 dB above the other), shared open,
close/leases, levels, wait until=sound, record, the WebSocket tab bridge (Origin check, hello/tabs,
start command, binary frames exact in a snapshot, bad_frames), and shutdown.
v0.3 fixes: a late or timed-out tab start is told to stop, PCM for an unknown stream is told to stop,
a stable browser_id survives a reconnect (its streams are re-attached), a hanging tab open does not block
other opens, a quiet tap returns digital silence without stalling or rebuilding, a dead client pid's lease
is dropped, and `play` into BlackHole 16ch is captured back from the device:BlackHole 16ch input.
--cpu also opens 4 muted taps on silent afplay processes and reports the daemon's idle CPU and RSS.
Audio never plays aloud: every tap mutes its source, and each tone file starts with 4 s of silence
so the muted tap is up before any sound.
"""
import base64
import json
import math
import os
import random
import socket
import struct
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("EARSHOT_CAPTURE_BIN", ROOT / "capture/.build/release/earshot-capture"))
SR = 48000
LEAD = 4.0
FAILS = []
VERSION = "0.4.0"
PROTOCOL_KEYS = ("capture_holes", "time_reference", "latency_ms", "channels", "downmixed_from", "channels_dropped")


def binary_id(path=BIN):
    """What ping must report for a daemon started from `path`: real path, mtime in ns, size."""
    real = os.path.realpath(path)
    st = os.stat(real)
    return {"path": real, "mtime_ns": st.st_mtime_ns, "size": st.st_size}


def has_protocol(r):
    return all(k in r for k in PROTOCOL_KEYS) and r["time_reference"] == "presentation" and isinstance(r["capture_holes"], list)


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)
    return ok


class Client:
    def __init__(self, path):
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.s.connect(path)
        self.f = self.s.makefile("rb")
        self.n = 0

    def send(self, cmd, **args):
        self.n += 1
        self.s.sendall((json.dumps({"id": self.n, "cmd": cmd, "client": "smoke:%d" % os.getpid(), **args}) + "\n").encode())
        return self.n

    def recv(self, n):
        r = json.loads(self.f.readline())
        assert r.get("id") == n, r
        return r

    def call(self, cmd, **args):
        return self.recv(self.send(cmd, **args))


def tone_wav(path, freq, tone_s, amp=0.3):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        lead = b"\x00\x00" * int(LEAD * SR)
        body = b"".join(struct.pack("<h", int(32767 * amp * math.sin(2 * math.pi * freq * i / SR)))
                        for i in range(int(tone_s * SR)))
        w.writeframes(lead + body)


def read_float_wav(path):
    """Minimal RIFF reader for float32 WAV (format 3 or extensible). Returns (rate, [channels...])."""
    b = Path(path).read_bytes()
    assert b[:4] == b"RIFF" and b[8:12] == b"WAVE", "not a WAV"
    i, fmt, data = 12, None, None
    while i + 8 <= len(b):
        cid, size = b[i:i + 4], struct.unpack("<I", b[i + 4:i + 8])[0]
        body = b[i + 8:i + 8 + size]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            data = body
        i += 8 + size + (size & 1)
    tag, ch, rate, _, _, bits = fmt
    assert tag in (3, 0xFFFE) and bits == 32, fmt
    vals = struct.unpack("<%df" % (len(data) // 4), data)
    return rate, [list(vals[c::ch]) for c in range(ch)]


def tone_db(x, rate, freq):
    """Relative tone level: Hann-windowed single-bin DFT magnitude / n, in dB. For a sine this is dBFS - 12.0
    (Hann coherent gain 0.5 times the one-sided 0.5); used for separations, where the offset cancels."""
    n = len(x)
    re = im = 0.0
    w = 2 * math.pi * freq / rate
    for i, v in enumerate(x):
        h = 0.5 - 0.5 * math.cos(2 * math.pi * i / (n - 1))
        re += v * h * math.cos(w * i)
        im -= v * h * math.sin(w * i)
    m = math.hypot(re, im) / n
    return 20 * math.log10(m) if m > 0 else -999.0


# --- minimal WebSocket client (RFC 6455, masked client frames) ---

class WS:
    def __init__(self, port, origin):
        self.s = socket.create_connection(("127.0.0.1", port), timeout=5)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall((f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\nOrigin: {origin}\r\n\r\n").encode())
        self.buf = b""
        try:
            while b"\r\n\r\n" not in self.buf:
                c = self.s.recv(4096)
                if not c:
                    break
                self.buf += c
        except (socket.timeout, ConnectionError):
            pass
        head, _, self.buf = self.buf.partition(b"\r\n\r\n")
        self.status = head.split(b"\r\n")[0].decode(errors="replace")
        self.accepted = self.status.startswith("HTTP/1.1 101")

    def send(self, payload, opcode):
        mask = os.urandom(4)
        n = len(payload)
        hdr = bytes([0x80 | opcode])
        if n < 126:
            hdr += bytes([0x80 | n])
        elif n < 65536:
            hdr += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            hdr += bytes([0x80 | 127]) + struct.pack(">Q", n)
        self.s.sendall(hdr + mask + bytes(c ^ mask[i % 4] for i, c in enumerate(payload)))

    def send_json(self, obj):
        self.send(json.dumps(obj).encode(), 1)

    def _need(self, n):
        while len(self.buf) < n:
            c = self.s.recv(65536)
            if not c:
                raise ConnectionError("websocket closed")
            self.buf += c
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def recv(self):
        b0, b1 = self._need(2)
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack(">H", self._need(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", self._need(8))[0]
        mask = self._need(4) if b1 & 0x80 else None
        p = self._need(n)
        if mask:
            p = bytes(c ^ mask[i % 4] for i, c in enumerate(p))
        return b0 & 0x0F, p

    def recv_json(self):
        while True:
            op, p = self.recv()
            if op == 1:
                return json.loads(p)
            if op == 8:
                raise ConnectionError("websocket closed by server")


def audio_frame(stream, rate, first_ms, planar):
    frames = len(planar[0])
    body = b"".join(struct.pack("<%df" % frames, *ch) for ch in planar)
    return struct.pack("<IIIHHId", 0x45415231, stream, rate, len(planar), 0, frames, first_ms) + body


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def open_pid(c, pid, **kw):
    """A process appears in Core Audio once it starts audio IO: retry until it does. The deadline is generous
    because afplay's start-up is real external latency (1-2.5 s at load 60-90)."""
    deadline = time.time() + 15
    while True:
        r = c.call("open", source=f"pid:{pid}", **kw)
        if r["ok"] or time.time() > deadline:
            return r
        time.sleep(0.1)


def apps_part(c, tmp):
    tone_s = 6.0
    fa, fb = tmp / "a440.wav", tmp / "b1000.wav"
    tone_wav(fa, 440, tone_s)
    tone_wav(fb, 1000, tone_s)
    pa = subprocess.Popen(["afplay", str(fa)])
    pb = subprocess.Popen(["afplay", str(fb)])
    spawned = time.time()
    try:
        time.sleep(0.3)
        ra = open_pid(c, pa.pid, mute=True, ring_s=20)
        rb = open_pid(c, pb.pid, mute=True, ring_s=20)
        opened = time.time()
        check(ra["ok"] and rb["ok"], f"open two muted pids at once ({ra.get('error') or ra['stream_id']}, {rb.get('error') or rb.get('stream_id')})")
        if not (ra["ok"] and rb["ok"]):
            return
        check(not ra["shared"] and not rb["shared"] and ra["stream_id"] != rb["stream_id"], "two separate streams")
        sa, sb = ra["stream_id"], rb["stream_id"]
        # Each tone starts LEAD s after afplay starts its file, which is after spawn but not observable from here:
        # under load a pid is listed ~0.5 s after spawn, its IO starts up to ~1.8 s after, and the file later still
        # (measured 2026-11-29). So only the lower bound holds here; quiet_part times onset against `play`'s own start.
        w = c.call("wait", stream_id=sa, until="sound", threshold_db=-50, hold_s=0.2, timeout_s=10)
        wb = c.call("wait", stream_id=sb, until="sound", threshold_db=-50, hold_s=0.2, timeout_s=10)
        check(w["ok"] and w["met"] and wb["ok"] and wb["met"], f"wait until=sound met after {w.get('waited_s', 0):.2f} s, B {wb.get('waited_s', 0):.2f} s")
        if not check(bool(w.get("at_unix")) and bool(wb.get("at_unix")), f"met waits stamp at_unix ({w.get('at_unix')}, {wb.get('at_unix')})"):
            return
        for name, ww in (("A", w), ("B", wb)):  # at_unix is at most 0.25 s after the onset: taps were muted before it
            check(opened < ww["at_unix"] - 0.25, f"tap {name} up {ww['at_unix'] - opened:.2f} s before its tone (taps up {opened - spawned:.2f} s after spawn)")
        check(spawned + LEAD < w["at_unix"], f"sound starts {w['at_unix'] - spawned:.2f} s after spawn (lead {LEAD})")
        rec = c.call("record", stream_id=sa, seconds=1.0, out=str(tmp / "rec.wav"))
        check(rec["ok"] and rec["frames"] == int(rec["sample_rate"]) and rec["peak_dbfs"] > -20,
              f"record 1 s of future audio ({rec.get('frames')} frames, peak {rec.get('peak_dbfs')})")
        t_sound = w["at_unix"]
        while time.time() < t_sound + 2.6:
            time.sleep(0.05)
        frm, to = t_sound + 0.6, t_sound + 2.1
        snaps = {}
        for name, sid in (("A", sa), ("B", sb)):
            r = c.call("snapshot", stream_id=sid, from_unix=frm, to_unix=to, out=str(tmp / f"snap{name}.wav"))
            check(r["ok"] and abs(r["duration_s"] - 1.5) < 0.01 and abs(r["start_unix"] - frm) < 0.001 and has_protocol(r),
                  f"snapshot {name}: {r.get('duration_s')} s from {r.get('start_unix', 0) - frm:+.4f} s, gaps {r.get('gaps_in_window')}")
            snaps[name] = r
        for name, own, other in (("A", 440, 1000), ("B", 1000, 440)):
            if not snaps[name]["ok"]:
                continue
            rate, chans = read_float_wav(snaps[name]["path"])
            x = chans[0]
            d_own, d_other = tone_db(x, rate, own), tone_db(x, rate, other)
            check(d_own - d_other >= 30, f"clip {name}: {own} Hz {d_own:.1f} dB vs {other} Hz {d_other:.1f} dB (sep {d_own - d_other:.1f} dB)")
        # Same source again: shared stream, one tap.
        r2 = c.call("open", source=f"pid:{pa.pid}", mute=True)
        check(r2["ok"] and r2["shared"] and r2["stream_id"] == sa and r2["leases"] == 2, f"second open shares the stream ({r2.get('shared')}, leases {r2.get('leases')})")
        cl = c.call("close", stream_id=sa)
        check(cl["ok"] and cl["closed"] is False and cl["leases"] == 1, f"close one lease keeps the stream ({cl})")
        lv = c.call("levels", stream_id=sb, window_s=0.4)
        check(lv["ok"] and lv["rms_db"] is not None and lv["rms_db"] > -30 and lv["frames"] > 0, f"levels B: peak {lv.get('peak_db')} rms {lv.get('rms_db')} dB")
        st = c.call("streams")
        ids = {s["stream_id"]: s for s in st["streams"]}
        check(st["ok"] and sa in ids and sb in ids and ids[sa]["leases"] and not ids[sa]["stalled"],
              f"streams lists both (gaps A {ids.get(sa, {}).get('gaps')}, B {ids.get(sb, {}).get('gaps')})")
    finally:
        # Stop the players BEFORE the muted taps go away, so nothing becomes audible.
        for p in (pa, pb):
            p.kill()
            p.wait()
    if ra.get("ok"):
        cl = c.call("close", stream_id=ra["stream_id"])
        check(cl["ok"] and cl["closed"] is True and cl["leases"] == 0, "last close stops stream A")
    if rb.get("ok"):
        check(c.call("close", stream_id=rb["stream_id"])["closed"] is True, "close stops stream B")
    check(c.call("ping")["streams"] == 0, "no streams left")


def tab_part(c, port, tmp):
    bad = WS(port, "https://evil.example")
    check(not bad.accepted, f"wrong Origin rejected ({bad.status or 'connection closed'})")
    bad.s.close()
    bad2 = WS(port, "chrome-extension://otherid")
    check(not bad2.accepted, f"unlisted extension id rejected ({bad2.status or 'connection closed'})")
    bad2.s.close()
    ws = WS(port, "chrome-extension://testid")
    if not check(ws.accepted, f"allowed Origin accepted ({ws.status})"):
        return
    ws.send_json({"t": "hello", "browser": "Chrome", "version": "158.0", "ext": "0.3.0", "modes": ["hook", "tabcapture"]})
    ws.send_json({"t": "tabs", "tabs": [{"id": 812, "title": "Tone", "url": "http://127.0.0.1/", "audible": True, "hooked": True}]})
    time.sleep(0.3)
    src = c.call("sources", kind="tabs")
    check(src["ok"] and [b["id"] for b in src["browsers"]] == ["b1"], f"browsers: {src.get('browsers')}")
    check(any(t["source"] == "tab:b1:812" and t["title"] == "Tone" for t in src.get("tabs", [])), f"tabs: {src.get('tabs')}")
    n = c.send("open", source="tab:b1:812", ring_s=10)
    start = ws.recv_json()
    check(start.get("t") == "start" and start.get("tab") == 812 and start.get("mode") == "hook", f"start command: {start}")
    sid = start["stream"]
    ws.send_json({"t": "started", "stream": sid, "rate": SR, "channels": 2})
    r = c.recv(n)
    check(r["ok"] and r["stream_id"] == sid and r["rate"] == SR and r["channels"] == 2 and r["kind"] == "tab", f"open tab: {r}")
    if not r["ok"]:
        return
    ws.send_json({"t": "source", "stream": sid, "src": "f1:ctx0", "rate": SR, "path": "worklet", "latency_ms": 12.5,
                  "time_reference": "presentation", "resampled": None})
    chunk, nchunks = 2048, 10
    t0 = time.time() - 1.0
    sent = [[], []]
    for k in range(nchunks):
        idx = range(k * chunk, (k + 1) * chunk)
        planar = [[0.5 * math.sin(2 * math.pi * 440 * i / SR) for i in idx], [0.25 * math.sin(2 * math.pi * 1000 * i / SR) for i in idx]]
        planar = [list(struct.unpack("<%df" % chunk, struct.pack("<%df" % chunk, *ch))) for ch in planar]  # float32-exact
        sent[0] += planar[0]
        sent[1] += planar[1]
        ws.send(audio_frame(sid, SR, (t0 + k * chunk / SR) * 1000, planar), 2)
    ws.send(audio_frame(sid, SR, (t0 + nchunks * chunk / SR) * 1000, [[0.0] * 16, [0.0] * 16])[:-4], 2)  # malformed
    time.sleep(0.5)
    s = next(x for x in c.call("streams")["streams"] if x["stream_id"] == sid)
    check(s["total_frames"] == chunk * nchunks and s["bad_frames"] == 1 and s["gaps"] == 0,
          f"ring got {s['total_frames']} frames, bad_frames {s['bad_frames']}, gaps {s['gaps']}")
    snap = c.call("snapshot", stream_id=sid, from_unix=t0, to_unix=t0 + chunk * nchunks / SR, out=str(tmp / "tab.wav"))
    check(snap["ok"] and snap["frames"] == chunk * nchunks and has_protocol(snap) and snap["capture_holes"] == []
          and snap["latency_ms"] == 12.5 and snap["downmixed_from"] is None
          and [x.get("path") for x in snap.get("tab_sources", [])] == ["worklet"],
          f"tab snapshot frames {snap.get('frames')}, protocol fields {[snap.get(k) for k in PROTOCOL_KEYS]}")
    if snap["ok"]:
        _, got = read_float_wav(snap["path"])
        check(got[0] == sent[0] and got[1] == sent[1], "tab snapshot is bit-exact, planar order kept")
    cl = c.call("close", stream_id=sid)
    stop = ws.recv_json()
    check(cl["closed"] and stop == {"t": "stop", "stream": sid}, f"close sends stop: {stop}")
    ws.s.close()


BH = "BlackHole 16ch"  # a virtual device: playing into it is inaudible


def has_device(c, name):
    return any(d["name"] == name for d in c.call("sources", kind="devices")["devices"])


def tab_v03_part(c, sock, port, tmp):
    """Stable browser id, re-attach on reconnect, stop for late/unknown streams, per-key open lock."""
    bid = "smokeBrowser_01"
    ws = WS(port, "chrome-extension://testid")
    if not check(ws.accepted, f"v0.3 ws accepted ({ws.status})"):
        return
    ws.send_json({"t": "hello", "browser": "Chrome", "version": "158.0", "ext": "0.3.1", "modes": ["hook"], "browser_id": bid})
    ws.send_json({"t": "tabs", "tabs": [{"id": 812, "title": "Tone"}, {"id": 900, "title": "Slow"}]})
    time.sleep(0.3)
    src = c.call("sources", kind="tabs")
    check(bid in [b["id"] for b in src["browsers"]] and any(t["source"] == f"tab:{bid}:812" for t in src["tabs"]),
          f"stable browser_id is the source id: {[b['id'] for b in src['browsers']]}")

    # A tab open nobody answers: times out, and the extension is told to stop that stream number.
    # Meanwhile a device open on another connection must not wait for it (per-key open lock).
    c2 = Client(sock)
    n = c2.send("open", source=f"tab:{bid}:900", ring_s=5)
    start = ws.recv_json()
    check(start.get("t") == "start" and start.get("tab") == 900, f"slow tab start: {start}")
    if has_device(c, BH):
        t = time.time()
        r = c.call("open", source=f"device:{BH}", ring_s=2)
        el = time.time() - t
        check(r["ok"] and el < 4.0, f"device open during a hanging tab open took {el:.2f} s (tab reply due at 5 s)")
        if r["ok"]:
            c.call("close", stream_id=r["stream_id"])
    else:
        check(False, f"per-key open lock: needs the {BH} device")
    r = c2.recv(n)
    check(not r["ok"] and "did not answer" in r.get("error", ""), f"tab open times out: {r.get('error')}")
    stop = ws.recv_json()
    check(stop == {"t": "stop", "stream": start["stream"]}, f"timed-out start is told to stop: {stop}")
    ws.send_json({"t": "started", "stream": start["stream"], "rate": SR, "channels": 2})
    stop = ws.recv_json()
    check(stop == {"t": "stop", "stream": start["stream"]}, f"late 'started' is told to stop: {stop}")
    ws.send(audio_frame(4242, SR, time.time() * 1000, [[0.0] * 64, [0.0] * 64]), 2)
    stop = ws.recv_json()
    check(stop == {"t": "stop", "stream": 4242}, f"PCM for an unknown stream is told to stop: {stop}")
    c2.s.close()

    # Open a stream, drop the socket, reconnect with the same browser_id: the stream is re-attached.
    n = c.send("open", source=f"tab:{bid}:812", ring_s=1)  # 1 s ring: capacity 3 s = 144000 frames
    start = ws.recv_json()
    sid = start["stream"]
    ws.send_json({"t": "started", "stream": sid, "rate": SR, "channels": 2})
    r = c.recv(n)
    if not check(r["ok"] and r["source"] == f"tab:{bid}:812", f"open stable-id tab: {r.get('error') or r['stream_id']}"):
        return
    chunk = 2048
    t0 = time.time() - 0.5
    ws.send(audio_frame(sid, SR, t0 * 1000, [[0.1] * chunk, [0.1] * chunk]), 2)
    ws.send(audio_frame(sid, SR, (t0 + chunk / SR) * 1000, [[0.0] * 150000] * 2), 2)  # > ring capacity
    time.sleep(0.3)
    ws.s.close()
    time.sleep(0.5)
    s = next(x for x in c.call("streams")["streams"] if x["stream_id"] == sid)
    check(s["browser_connected"] is False and s["total_frames"] == chunk, f"after disconnect: browser_connected {s['browser_connected']}, frames {s['total_frames']}")
    check(s["bad_frames"] == 1, f"a chunk longer than the ring counts as bad ({s['bad_frames']})")
    ws2 = WS(port, "chrome-extension://testid")
    ws2.send_json({"t": "hello", "browser": "Chrome", "version": "158.0", "ext": "0.3.1", "modes": ["hook"], "browser_id": bid})
    again = ws2.recv_json()
    check(again.get("t") == "start" and again.get("stream") == sid and again.get("tab") == 812 and again.get("mode") == "hook",
          f"reconnect re-attaches the stream: {again}")
    ws2.send_json({"t": "started", "stream": sid, "rate": SR, "channels": 2})
    t1 = time.time()
    ws2.send(audio_frame(sid, SR, t1 * 1000, [[0.2] * chunk, [0.2] * chunk]), 2)
    time.sleep(0.3)
    s = next(x for x in c.call("streams")["streams"] if x["stream_id"] == sid)
    # Verbatim storage: the disconnect stretch is not written, it is one gap in the timeline.
    check(s["browser_connected"] is True and s["total_frames"] == 2 * chunk and s["gaps"] == 1 and "extension_error" not in s["detail"],
          f"after reconnect: connected {s['browser_connected']}, frames {s['total_frames']}, gaps {s['gaps']}")
    snap = c.call("snapshot", stream_id=sid, from_unix=t1, to_unix=t1 + chunk / SR, out=str(tmp / "reattach.wav"))
    if check(snap["ok"], f"snapshot after re-attach: {snap.get('error')}"):
        _, got = read_float_wav(snap["path"])
        check(abs(got[0][0] - 0.2) < 1e-6 and abs(got[0][-1] - 0.2) < 1e-6, "re-attached audio lands at its own time")
    cl = c.call("close", stream_id=sid)
    stop = ws2.recv_json()
    check(cl["closed"] and stop == {"t": "stop", "stream": sid}, f"close after re-attach sends stop: {stop}")
    ws2.s.close()


def tab_holes_part(c, port, tmp):
    """Verbatim tab audio: a chunk 5 ms late is a splice (joined, not filled), a dropped chunk is a gap (silence
    only in the exported clip), and a 'loss' message from the extension is a hole at its own time."""
    bid = "holesBrowser_1"
    ws = WS(port, "chrome-extension://testid")
    if not check(ws.accepted, f"holes ws accepted ({ws.status})"):
        return
    ws.send_json({"t": "hello", "browser": "Chrome", "version": "158.0", "ext": "0.4.0", "modes": ["hook"], "browser_id": bid})
    ws.send_json({"t": "tabs", "tabs": [{"id": 77, "title": "Holes"}]})
    time.sleep(0.3)
    n = c.send("open", source=f"tab:{bid}:77", ring_s=10)
    start = ws.recv_json()
    sid = start["stream"]
    ws.send_json({"t": "started", "stream": sid, "rate": SR, "channels": 1})
    r = c.recv(n)
    if not check(r["ok"], f"open holes tab: {r.get('error')}"):
        return
    chunk, cs = 2048, 2048 / SR
    t0 = time.time() - 2.0

    def tone(k):
        x = [0.5 * math.sin(2 * math.pi * 440 * i / SR) for i in range(k * chunk, (k + 1) * chunk)]
        return list(struct.unpack("<%df" % chunk, struct.pack("<%df" % chunk, *x)))

    sent = {k: tone(k) for k in (0, 1, 3)}
    stamps = {0: t0, 1: t0 + cs + 0.005, 3: t0 + 3 * cs + 0.005}  # chunk 2 never sent
    for k in (0, 1, 3):
        ws.send(audio_frame(sid, SR, stamps[k] * 1000, [sent[k]]), 2)
    loss_at = stamps[3] + 0.5 * cs
    ws.send_json({"t": "loss", "stream": sid, "from_ms": loss_at * 1000, "to_ms": loss_at * 1000 + 2, "kind": "late"})
    ws.send_json({"t": "loss", "stream": sid, "from_ms": 5, "to_ms": 1, "kind": "late"})  # malformed: ignored
    # One page source left out (another rate) while the mix stayed continuous: scope 'source', naming it.
    rate_at = t0 + 0.25 * cs
    ws.send_json({"t": "loss", "stream": sid, "from_ms": rate_at * 1000, "to_ms": rate_at * 1000 + 3, "kind": "rate",
                  "scope": "source", "source": "f1:3", "cause": "rate"})
    # A 5.1 source folded into the tab's bus: the clip says what it was mixed down from.
    ws.send_json({"t": "source", "stream": sid, "src": "f1:4", "rate": SR, "path": "element", "channels": 6, "downmixed_from": 6})
    time.sleep(0.4)
    st = next(x for x in c.call("streams")["streams"] if x["stream_id"] == sid)
    check(st["total_frames"] == 3 * chunk and st["splices"] == 1 and st["gaps"] == 1,
          f"tab stored verbatim: {st['total_frames']} frames, splices {st['splices']}, gaps {st['gaps']}")
    snap = c.call("snapshot", stream_id=sid, from_unix=t0, to_unix=stamps[3] + cs, out=str(tmp / "holes.wav"))
    if not check(snap["ok"] and snap["frames"] == 4 * chunk, f"holes snapshot frames {snap.get('frames')} (want {4 * chunk})"):
        return
    h = snap["capture_holes"]
    want = [("loss", 0.25 * cs, 3.0, "rate", "source"), ("splice", cs, 5.0, None, "stream"), ("gap", 2 * cs, cs * 1000, None, "stream"),
            ("loss", 3.5 * cs, 2.0, "late", "stream")]
    check(len(h) == 4 and all(x["kind"] == k and abs(x["at_s"] - a) < 1e-4 and abs(x["dur_ms"] - d) < 1e-3 and x.get("cause") == cz
                              and x.get("scope") == sc for x, (k, a, d, cz, sc) in zip(h, want))
          and h[0].get("source") == "f1:3" and all("source" not in x for x in h[1:]),
          f"holes (scoped) source-rate/splice/gap/loss at their clip times: {h}")
    check(snap["downmixed_from"] == 6 and snap["channels_dropped"] == 0, f"tab clip labels the 6 ch source it folded: {snap.get('downmixed_from')}")
    check(snap.get("browser_name") == "Chrome" and snap.get("browser_version") == "158.0",
          f"tab clip names the browser from hello: {snap.get('browser_name')} {snap.get('browser_version')}")
    lv = c.call("levels", stream_id=sid)
    check(lv["ok"] and lv["downmixed_from"] == 6 and lv["absolute_level_valid"] is False and lv["channels_dropped"] == 0,
          f"levels reply carries the mix labels: {lv}")
    _, got = read_float_wav(snap["path"])
    x = got[0]
    check(x[:chunk] == sent[0] and x[chunk:2 * chunk] == sent[1] and all(v == 0 for v in x[2 * chunk:3 * chunk])
          and x[3 * chunk:] == sent[3], "audio verbatim; silence only where the chunk was dropped")
    cl = c.call("close", stream_id=sid)
    ws.recv_json()
    check(cl["closed"], "close holes tab")
    ws.s.close()


def stereo_tone_wav(path, freq, tone_s, amp, lead=LEAD):
    """Stereo int16: `lead` s of silence, then a sine of peak `amp` on both channels."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(b"\x00\x00\x00\x00" * int(lead * SR))
        w.writeframes(b"".join(struct.pack("<hh", v, v) for v in
                               (int(round(32767 * amp * math.sin(2 * math.pi * freq * i / SR))) for i in range(int(tone_s * SR)))))


def peak_db(x):
    m = max((abs(v) for v in x), default=0.0)
    return 20 * math.log10(m) if m > 0 else None


def tap_level_part(c, tmp):
    """A -20 dBFS tone on ch 1-2 of BlackHole 16ch, played by a spawned process, read through a pid tap and the
    device input at the same time. The tap is opened on purpose BEFORE the process does output IO (the race that
    used to leave it a stereo mixdown reading ~18 dB low for its whole life): it opens as a provisional mixdown,
    is rebuilt natively (16 ch, no fold-down) when the process starts IO, and both read -20 dBFS within 0.1 dB."""
    if not check(has_device(c, BH), f"level part uses the {BH} device present"):
        return
    f = tmp / "m20.wav"
    # int16 peak 3277/32767 = -19.9997 dBFS. `play --delay-s` keeps the process a Core Audio client with no IO
    # while the tap opens; the tone starts `lead` s after its IO starts.
    delay, lead = 3.0, 2.0
    stereo_tone_wav(f, 1000, 3.0, 0.1, lead)
    dev = c.call("open", source=f"device:{BH}", ring_s=10)
    if not check(dev["ok"], f"open {BH} input: {dev.get('error')}"):
        return
    p = subprocess.Popen([str(BIN), "play", "--device", BH, "--file", str(f), "--delay-s", str(delay)], stdout=subprocess.PIPE)
    sid = None
    try:
        r = open_pid(c, p.pid, ring_s=10)
        if not check(r["ok"], f"pid tap on a process not yet doing IO: {r.get('error')}"):
            return
        sid = r["stream_id"]
        check(r["detail"].get("tap_mode") == "stereo_mixdown" and r["detail"].get("tap_awaiting_io") is True,
              f"tap opened before IO is a provisional mixdown: {r['detail'].get('tap_mode')}, awaiting {r['detail'].get('tap_awaiting_io')}")
        w = c.call("wait", stream_id=sid, until="sound", threshold_db=-50, hold_s=0.2, timeout_s=delay + lead + 6)
        if not check(w["ok"] and w["met"], f"tap hears the tone (waited {w.get('waited_s', 0):.1f} s)"):
            return
        s = next(x for x in c.call("streams")["streams"] if x["stream_id"] == sid)
        check(s["channels"] == 16 and s["downmixed_from"] is None and s["channels_dropped"] == 0 and s["detail"]["tap_device"] == BH
              and s["detail"]["tap_mode"] == "native" and s["rebuilds"] == 1 and s["time_reference"] == "presentation" and s["latency_ms"] >= 0,
              f"tap was rebuilt native when IO started: {s['channels']} ch {s['detail'].get('tap_mode')} on {s['detail'].get('tap_device')}, "
              f"rebuilds {s['rebuilds']} (daemon attempts {s.get('rebuild_attempts')}), latency {s['latency_ms']:.2f} ms")
        check(w.get("absolute_level_valid") is True and w.get("downmixed_from") is None, f"wait reply carries the mix labels: {w}")
        check(dev["time_reference"] == "presentation" and dev["latency_ms"] >= 0 and dev["channels_dropped"] == 0,
              f"device stream protocol: latency {dev.get('latency_ms')} ms")
        while time.time() < w["at_unix"] + 1.6:
            time.sleep(0.05)
        a, b = w["at_unix"] + 0.3, w["at_unix"] + 1.3
        st = c.call("snapshot", stream_id=sid, from_unix=a, to_unix=b, out=str(tmp / "tap_m20.wav"))
        sd = c.call("snapshot", stream_id=dev["stream_id"], from_unix=a, to_unix=b, out=str(tmp / "dev_m20.wav"))
        if not check(st["ok"] and sd["ok"], f"level snapshots: {st.get('error')} {sd.get('error')}"):
            return
        _, tch = read_float_wav(st["path"])
        _, dch = read_float_wav(sd["path"])
        tp, dp = [peak_db(x) for x in tch], [peak_db(x) for x in dch]
        print(f"     tap peaks ch1-2 {tp[0]}, {tp[1]}; device {dp[0]}, {dp[1]}; tap holes {st['capture_holes']}", flush=True)
        check(len(tch) == 16 and all(x is not None and abs(x + 20) < 0.1 for x in tp[:2]) and all(x is None or x < -100 for x in tp[2:]),
              f"tap reads -20 dBFS on ch 1-2, silence elsewhere: {[None if x is None else round(x, 2) for x in tp[:4]]}")
        check(all(x is not None and y is not None and abs(x - y) < 0.1 for x, y in zip(tp[:2], dp[:2])),
              f"tap and device levels match within 0.1 dB: tap {tp[:2]}, device {dp[:2]}")
        # The rebuild is on the record: a window across it carries one labelled reanchor (silence before: the
        # process rendered nothing until its IO started) and the native audio after it.
        full = c.call("snapshot", stream_id=sid, last_s=8, out=str(tmp / "tap_rebuild.wav"))
        rh = [h for h in full.get("capture_holes", []) if h["kind"] == "reanchor" and "natively" in (h.get("cause") or "")]
        # Its length is the aggregate rebuild after IO start (measured 370-640 ms at load 10-14, 2026-11-29); the
        # tone starts `lead` s after IO, so it must end before the tone.
        print(f"     native rebuild hole: {[h['dur_ms'] for h in rh]} ms", flush=True)
        check(full["ok"] and full["channels"] == 16 and len(rh) == 1 and rh[0]["scope"] == "stream" and rh[0]["dur_ms"] < lead * 1000,
              f"the native rebuild is one labelled reanchor hole: {full.get('capture_holes') or full.get('error')}")
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()
        if sid:
            c.call("close", stream_id=sid)
        c.call("close", stream_id=dev["stream_id"])


# --- Core Audio nominal-rate setter for the opt-in reclock check (ctypes; BlackHole only) ---

def _fourcc(s):
    return struct.unpack(">I", s.encode())[0]


def _ca():
    import ctypes
    import ctypes.util
    ca = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))
    cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))

    class Addr(ctypes.Structure):
        _fields_ = [("sel", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("elem", ctypes.c_uint32)]

    cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
    for fn in (ca.AudioObjectGetPropertyData, ca.AudioObjectSetPropertyData):
        fn.restype = ctypes.c_int32
    return ctypes, ca, cf, Addr


def blackhole_rate(name, new_rate=None):
    """Read (and optionally set) the nominal rate of the device named `name`. Returns the rate before."""
    ctypes, ca, cf, Addr = _ca()
    glob = _fourcc("glob")
    size = ctypes.c_uint32(4096)
    ids = (ctypes.c_uint32 * 1024)()
    a = Addr(_fourcc("dev#"), glob, 0)
    assert ca.AudioObjectGetPropertyData(1, ctypes.byref(a), 0, None, ctypes.byref(size), ids) == 0
    for dev in ids[:size.value // 4]:
        ref = ctypes.c_void_p()
        sz = ctypes.c_uint32(8)
        a = Addr(_fourcc("lnam"), glob, 0)
        if ca.AudioObjectGetPropertyData(dev, ctypes.byref(a), 0, None, ctypes.byref(sz), ctypes.byref(ref)) != 0 or not ref:
            continue
        buf = ctypes.create_string_buffer(256)
        cf.CFStringGetCString(ref, buf, 256, 0x08000100)
        if buf.value.decode() != name:
            continue
        rate = ctypes.c_double()
        sz = ctypes.c_uint32(8)
        a = Addr(_fourcc("nsrt"), glob, 0)
        assert ca.AudioObjectGetPropertyData(dev, ctypes.byref(a), 0, None, ctypes.byref(sz), ctypes.byref(rate)) == 0
        if new_rate is not None:
            v = ctypes.c_double(new_rate)
            assert ca.AudioObjectSetPropertyData(dev, ctypes.byref(a), 0, None, 8, ctypes.byref(v)) == 0
        return rate.value
    raise LookupError(name)


def reclock_part(c, tmp):
    """Changing BlackHole 16ch's nominal rate under a device: stream stalls it with a reason and a 'format' hole
    (frames at the new rate never land in a ring labelled with the old one). The rate is restored at once."""
    if not check(has_device(c, BH), f"reclock part uses the {BH} device present"):
        return
    r = c.call("open", source=f"device:{BH}", ring_s=5)
    if not check(r["ok"], f"open {BH}: {r.get('error')}"):
        return
    old = None
    try:
        time.sleep(0.5)
        old = blackhole_rate(BH)
        t_set = time.time()
        blackhole_rate(BH, 44100.0 if old != 44100.0 else 48000.0)
        time.sleep(0.6)
        s = next(x for x in c.call("streams")["streams"] if x["stream_id"] == r["stream_id"])
        check(s["stalled"] and "format changed" in s.get("stalled_reason", ""), f"rate change stalls the stream: {s.get('stalled_reason')}")
        print(f"     published {s['last_write_unix'] - t_set:+.3f} s past the rate change request", flush=True)
        snap = c.call("snapshot", stream_id=r["stream_id"], last_s=1, out=str(tmp / "reclock.wav"))
        check(snap["ok"] and any(h["kind"] == "format" for h in snap["capture_holes"]),
              f"snapshot carries a 'format' hole: {snap.get('capture_holes') or snap.get('error')}")
    finally:
        if old is not None:
            blackhole_rate(BH, old)
        c.call("close", stream_id=r["stream_id"])


def quiet_part(c, tmp):
    """A tap on a process that does no audio IO yet: silence, no stall, no rebuild; then its tone."""
    if not check(has_device(c, BH), f"quiet tap uses the {BH} device present"):
        return
    f = tmp / "q1k.wav"
    tone_wav(f, 1000, 1.0)
    p = subprocess.Popen([str(BIN), "play", "--device", BH, "--file", str(f), "--delay-s", "8"], stdout=subprocess.PIPE)
    sid = None
    try:
        r = open_pid(c, p.pid, mute=True, ring_s=10)
        if not check(r["ok"], f"open tap on an idle process: {r.get('error')}"):
            return
        sid = r["stream_id"]
        time.sleep(2.5)
        for _ in range(5):
            c.call("levels", stream_id=sid)
        snap = c.call("snapshot", stream_id=sid, last_s=2, out=str(tmp / "quiet.wav"))
        # 2 s at the clock's rate: the provisional mixdown runs on the default output (44.1 kHz speakers, say), not 48 kHz
        check(snap["ok"] and snap["frames"] == 2 * snap["sample_rate"] and snap["digital_silence_ratio"] == 1 and "warning_short" not in snap,
              f"quiet tap snapshot: {snap.get('error') or (snap['frames'], snap['digital_silence_ratio'])}")
        long = c.call("snapshot", stream_id=sid, last_s=20, out=str(tmp / "long.wav"))
        check(long["ok"] and long["requested_s"] == 20 and "ring holds only 10" in long.get("warning_short", ""),
              f"snapshot longer than the ring says so: {long.get('warning_short') or long.get('error')}")
        rec = c.call("record", stream_id=sid, seconds=0.5, out=str(tmp / "quietrec.wav"))
        check(rec["ok"] and rec["digital_silence_ratio"] == 1, f"quiet tap record: {rec.get('error') or rec['frames']}")
        s = next(x for x in c.call("streams")["streams"] if x["stream_id"] == sid)
        # Quiet never makes the daemon rebuild (attempts 0). The one rebuild allowed is the provisional mixdown
        # becoming native once Core Audio reports the process's output device, which can happen before its IO.
        upgraded = s["rebuilds"] == 1 and s["detail"].get("tap_mode") == "native"
        check(not s["stalled"] and (s["rebuilds"] == 0 or upgraded) and s["rebuild_attempts"] == 0 and s["quiet_frames"] > SR,
              f"quiet tap is not stalled: stalled {s['stalled']}, rebuilds {s['rebuilds']} ({s['detail'].get('tap_mode')}), "
              f"attempts {s['rebuild_attempts']}, quiet {s['quiet_frames']}")
        w = c.call("wait", stream_id=sid, until="sound", threshold_db=-50, hold_s=0.2, timeout_s=15)
        check(w["ok"] and w["met"], f"quiet tap hears the process once it plays (waited {w.get('waited_s', 0):.1f} s)")
        out = json.loads(p.communicate(timeout=20)[0] or b"{}")
        check(out.get("ok") is True, f"play exits ok: {out}")
        # `play` stamps started_unix just before the player starts, and the file has LEAD s of silence first, so the
        # onset is LEAD s after it plus one render cycle; 0.02 / 0.25 s cover wait's 10 ms blocks and 50 ms poll.
        if check(bool(w.get("at_unix")) and bool(out.get("started_unix")),
                 f"onset stamps present (wait at_unix {w.get('at_unix')}, play started_unix {out.get('started_unix')})"):
            d = w["at_unix"] - out["started_unix"] - LEAD
            check(-0.02 < d < 0.25, f"quiet tap onset {d:+.3f} s from play's start + lead (timeline matches wall time)")
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        if sid:
            c.call("close", stream_id=sid)


def lease_part(c):
    """A lease whose client pid has exited is dropped at the next sweep; a live one stays."""
    if not check(has_device(c, BH), f"lease part uses the {BH} device present"):
        return
    p = subprocess.Popen(["true"])
    p.wait()
    ghost = f"ghost:{p.pid}"
    # The live lease first: the sweep (every 1 s) stops a stream held only by the ghost, so a ghost-first open races it.
    r = c.call("open", source=f"device:{BH}", ring_s=2)
    r2 = c.call("open", source=f"device:{BH}", ring_s=5, client=ghost)
    if not check(r["ok"] and r2["ok"] and r2["shared"],
                 f"open shared with a dead client pid: {r.get('error')}, {r2.get('error') or ('shared', r2.get('shared'))}"):
        return
    if not check(r2["ring_s"] == 2 and r2["requested_ring_s"] == 5 and "keeps its ring_s 2" in r2.get("warning_ring_s", ""),
                 f"shared open with a larger ring_s warns: {r2.get('warning_ring_s')}"):
        return
    sid = r["stream_id"]
    deadline = time.time() + 5
    leases = None
    while time.time() < deadline:
        leases = next(x["leases"] for x in c.call("streams")["streams"] if x["stream_id"] == sid)
        if ghost not in leases:
            break
        time.sleep(0.2)
    check(leases == ["smoke:%d" % os.getpid()], f"dead pid's lease dropped, live one kept: {leases}")
    c.call("close", stream_id=sid)
    r = c.call("open", source=f"device:{BH}", ring_s=2, client=ghost)
    deadline = time.time() + 5
    gone = False
    while time.time() < deadline and not gone:
        gone = all(x["stream_id"] != r["stream_id"] for x in c.call("streams")["streams"])
        time.sleep(0.2)
    check(gone, "a stream held only by a dead pid stops")


def device_part(c, tmp):
    """play into BlackHole 16ch, capture device:BlackHole 16ch: the tone must stand >= 30 dB over the noise."""
    devs = c.call("sources", kind="devices")["devices"]
    default = next((d["name"] for d in devs if d["default_output"]), None)
    if default:
        # A file that does not exist: if the guard ever broke, play fails on the file instead of sounding aloud.
        r = c.call("play", device=default, file=str(tmp / "never-created.wav"))
        check(not r["ok"] and "default output" in r.get("error", ""), f"play refuses the default output: {r.get('error')}")
    if not check(any(d["name"] == BH for d in devs), f"device part uses the {BH} device present"):
        return
    f = tmp / "d1k.wav"
    with wave.open(str(f), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(b"".join(struct.pack("<h", int(32767 * 0.3 * math.sin(2 * math.pi * 1000 * i / SR))) for i in range(2 * SR)))
    r = c.call("open", source=f"device:{BH}", ring_s=10)
    if not check(r["ok"], f"open {BH} input: {r.get('error')}"):
        return
    sid = r["stream_id"]
    try:
        time.sleep(0.3)
        pl = c.call("play", device=BH, file=str(f))
        if not check(pl["ok"], f"play into {BH}: {pl.get('error')}"):
            return
        snap = c.call("snapshot", stream_id=sid, from_unix=pl["started_unix"] + 0.8, to_unix=pl["started_unix"] + 1.8,
                      out=str(tmp / "dev.wav"))
        if not check(snap["ok"], f"device snapshot: {snap.get('error')}"):
            return
        if snap["digital_silence_ratio"] == 1:
            check(False, f"{BH} input is all zeros: if `play` reported ok, the input is likely blocked by the Microphone "
                         "permission (TCC) for the app running this test (System Settings > Privacy & Security > Microphone)")
            return
        rate, chans = read_float_wav(snap["path"])
        best = max(chans, key=lambda x: sum(v * v for v in x))
        tone, noise = tone_db(best, rate, 1000), tone_db(best, rate, 1370)
        check(tone - noise >= 30, f"device capture: 1000 Hz {tone:.1f} dB vs 1370 Hz {noise:.1f} dB (sep {tone - noise:.1f} dB)")
        # `play` counts frames on its own IOProc: it always finishes, and its first-to-last presentation span is
        # the file's length to the frame. (The AVAudioEngine version failed ~1 play in 13 here: a device-switch
        # configuration change raced engine.start() and stopped the engine, so completion never came.)
        g = tmp / "short.wav"
        with wave.open(str(g), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(b"\x00\x00\x00\x00" * (SR // 2))
        spans = []
        for _ in range(6):
            q = c.call("play", device=BH, file=str(g))
            spans.append(round(q["ended_unix"] - q["started_unix"], 4) if q["ok"] else q.get("error"))
        check(all(isinstance(x, float) and abs(x - 0.5) < 0.001 for x in spans), f"6 plays finish, each spanning 0.5 s to the frame: {spans}")
    finally:
        c.call("close", stream_id=sid)


def cpu_part(c, tmp, daemon_pid):
    f = tmp / "silence.wav"
    with wave.open(str(f), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(b"\x00\x00" * SR * 40)
    ps = [subprocess.Popen(["afplay", str(f)]) for _ in range(4)]
    sids = []
    try:
        time.sleep(0.5)
        for p in ps:
            r = open_pid(c, p.pid, mute=True, ring_s=30)
            if check(r["ok"], f"cpu: open pid {p.pid}"):
                sids.append(r["stream_id"])
        time.sleep(3)

        def cputime():
            out = subprocess.run(["ps", "-o", "time=", "-p", str(daemon_pid)], capture_output=True, text=True).stdout.strip()
            m, s = out.split(":")
            return int(m) * 60 + float(s)

        a, ta = cputime(), time.time()
        time.sleep(20)
        b, tb = cputime(), time.time()
        pct, rss = subprocess.run(["ps", "-o", "%cpu=,rss=", "-p", str(daemon_pid)], capture_output=True, text=True).stdout.split()
        print(f"CPU with {len(sids)} idle streams: {100 * (b - a) / (tb - ta):.2f}% of one core over {tb - ta:.0f} s "
              f"(cputime delta); ps %cpu {pct}; RSS {int(rss) / 1024:.1f} MB", flush=True)
        check(100 * (b - a) / (tb - ta) < 3, "daemon CPU < 3% with 4 idle streams")
    finally:
        for p in ps:
            p.kill()
            p.wait()
        for s in sids:
            c.call("close", stream_id=s)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="esd", dir="/tmp"))  # short: unix socket paths max 103 bytes
    sock = str(tmp / "d.sock")
    port = free_port()
    env = dict(os.environ, EARSHOT_SOCK=sock, EARSHOT_TAB_PORT=str(port), EARSHOT_EXTENSION_IDS="testid", EARSHOT_IDLE_EXIT_S="120")
    log = open(tmp / "earshotd.log", "wb")
    d = subprocess.Popen([str(BIN), "serve"], env=env, stdout=log, stderr=log, start_new_session=True)
    try:
        for _ in range(100):
            if os.path.exists(sock):
                break
            time.sleep(0.05)
        c = Client(sock)
        p = c.call("ping")
        check(p["ok"] and p["pid"] == d.pid and p["version"] == VERSION and p["tab_bridge_error"] is None, f"ping: {p}")
        check(p.get("binary_id") == binary_id(), f"ping binary_id {p.get('binary_id')} == the file on disk {binary_id()}")
        s = c.call("sources")
        check(s["ok"] and isinstance(s["apps"], list) and isinstance(s["devices"], list) and s["tabs"] == [],
              f"sources: {len(s.get('apps', []))} apps, {len(s.get('devices', []))} devices")
        check(c.call("open", source="nope:1")["ok"] is False, "unknown source is an error")
        check(c.call("snapshot", stream_id=999, last_s=1, out="/tmp/x.wav")["ok"] is False, "unknown stream is an error")
        # A second daemon on the same socket must exit 0 without stealing it.
        r2 = subprocess.run([str(BIN), "serve"], env=env, capture_output=True, text=True, timeout=10)
        check(r2.returncode == 0 and "already running" in r2.stdout and c.call("ping")["ok"], "second daemon exits 0, first keeps the socket")
        apps_part(c, tmp)
        tab_part(c, port, tmp)
        tab_v03_part(c, sock, port, tmp)
        tab_holes_part(c, port, tmp)
        quiet_part(c, tmp)
        tap_level_part(c, tmp)
        lease_part(c)
        device_part(c, tmp)
        if "--cpu" in sys.argv:
            cpu_part(c, tmp, d.pid)
        r = c.call("shutdown")
        check(r["ok"], "shutdown acknowledged")
        try:
            d.wait(timeout=5)
            check(d.returncode == 0 and not os.path.exists(sock), "daemon exited 0 and removed its socket")
        except subprocess.TimeoutExpired:
            check(False, "daemon exits after shutdown")
    finally:
        if d.poll() is None:
            d.kill()
        log.close()
    print(f"\n{'PASS' if not FAILS else 'FAIL'}: {len(FAILS)} failure(s). Log: {tmp / 'earshotd.log'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    random.seed(0)
    sys.exit(main())
