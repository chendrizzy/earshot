"""Live tab-capture test: the earshot extension in Playwright Chromium, talking to a real daemon.

Live tests skip unless EARSHOT_LIVE=1; the offline node tests at the end (Mix drift, hook stamps) always run. Stdlib + pytest only. Never plays audio aloud: Chromium runs headless with
--disable-audio-output (a fake output device: no Chromium process opens CoreAudio at all, checked below via
the daemon's process list), and every stream is opened with mute=true. --mute-audio is NOT used: it mutes
the tabs, and tabCapture of a muted tab records digital silence (measured). Never touches the owner's
Chrome: temp --user-data-dir.

Two tests start their own browser: the mute test runs Chromium WITH real audio output, but its page starts at
gain 0 and is raised only after the tab is verified routed to BlackHole 16ch (a virtual device: inaudible). The
real-Chrome test loads the extension over CDP (Chrome 137+ ignores --load-extension).
"""
import re
import select
import base64
import functools
import hashlib
import http.server
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "extension"
PAGES = Path(__file__).resolve().parent / "tab_pages"
HELPER = ROOT / "capture/.build/release/earshot-capture"
CHROMIUM = Path(os.environ["EARSHOT_CHROMIUM"]).expanduser() if os.environ.get("EARSHOT_CHROMIUM") else None
GOOGLE_CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
BH = "BlackHole 16ch"
EXT_ID = (EXT / "ID").read_text().strip()
TONES = {"a": 440.0, "b": 1000.0, "c": 660.0, "d": 1500.0}
TIMING_LO_MS, TIMING_HI_MS = -3.0, 3.0  # hook media clip minus device:BlackHole 16ch: see the recording-start test

LIVE = os.environ.get("EARSHOT_LIVE") == "1"  # live tests skip in their fixtures; the node tests at the end always run


def chromium_path() -> Path:
    if CHROMIUM is None or not CHROMIUM.is_file():
        pytest.skip("set EARSHOT_CHROMIUM to a Chromium executable for live tests")
    return CHROMIUM


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --- daemon client (JSON lines over the unix socket)
class Daemon:
    def __init__(self, path):
        self.s = socket.socket(socket.AF_UNIX)
        self.s.connect(path)
        self.s.settimeout(120)  # a stuck daemon fails the test with a timeout instead of hanging it
        self.f = self.s.makefile("rwb")
        self.n = 0

    def __call__(self, cmd, **args):
        self.n += 1
        self.f.write((json.dumps({"id": self.n, "cmd": cmd, "client": "test_tabs", **args}) + "\n").encode())
        self.f.flush()
        r = json.loads(self.f.readline())
        assert r.get("id") == self.n
        return r


# --- minimal WebSocket client for the Chrome DevTools Protocol
class CDP:
    def __init__(self, url):
        host, _, path = url.removeprefix("ws://").partition("/")
        h, p = host.split(":")
        self.s = socket.create_connection((h, int(p)), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall(
            f"GET /{path} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode()
        )
        resp = b""
        while b"\r\n\r\n" not in resp:
            resp += self.s.recv(1)
        assert b" 101 " in resp.split(b"\r\n")[0], resp
        self.n = 0
        self.events = []

    def _recv_exact(self, n):
        b = b""
        while len(b) < n:
            c = self.s.recv(n - len(b))
            if not c:
                raise ConnectionError("CDP closed")
            b += c
        return b

    def _recv(self):
        while True:
            b0, b1 = self._recv_exact(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._recv_exact(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._recv_exact(8))[0]
            data = self._recv_exact(n)
            if b0 & 0x0F == 1:
                m = json.loads(data)
                if "method" in m:
                    self.events.append(m)
                    continue
                return m

    def call(self, method, session=None, **params):
        self.n += 1
        msg = {"id": self.n, "method": method, "params": params}
        if session:
            msg["sessionId"] = session
        self._send(json.dumps(msg).encode())
        while True:
            r = self._recv()
            if r.get("id") == self.n:
                assert "error" not in r, r
                return r["result"]

    def _send(self, data):
        hdr = bytes([0x81])
        hdr += bytes([0x80 | len(data)]) if len(data) < 126 else bytes([0x80 | 126]) + struct.pack(">H", len(data))
        mask = os.urandom(4)
        self.s.sendall(hdr + mask + bytes(c ^ mask[i % 4] for i, c in enumerate(data)))


class PipeCDP(CDP):
    """CDP over --remote-debugging-pipe (fd 3 in, fd 4 out, NUL-terminated JSON): needed for Extensions.loadUnpacked."""

    def __init__(self, rfd, wfd):
        self.r, self.w, self.buf, self.n, self.events = rfd, wfd, b"", 0, []

    def _send(self, data):
        os.write(self.w, data + b"\0")

    def _recv(self):
        while True:
            while b"\0" not in self.buf:
                if not select.select([self.r], [], [], 120)[0]:
                    raise TimeoutError("CDP pipe: no answer in 120 s")
                c = os.read(self.r, 1 << 16)
                if not c:
                    raise ConnectionError("CDP pipe closed")
                self.buf += c
            raw, _, self.buf = self.buf.partition(b"\0")
            m = json.loads(raw)
            if "method" in m:
                continue  # no domain events are enabled; nothing reads them
            return m


# --- pages: two origins (two ports), a generated 660 Hz WAV
def wav_bytes(freq, secs=4.0, rate=48000, click_s=None):
    """A 16-bit mono sine (-8.7 dBFS); click_s: plus a one-sample spike of 30000 every click_s seconds (timing marks)."""
    n = int(secs * rate)
    ck = int(click_s * rate) if click_s else 0
    pcm = b"".join(struct.pack("<h", 30000 if ck and k % ck == ck // 2 else int(12000 * math.sin(2 * math.pi * freq * k / rate)))
                   for k in range(n))
    return b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", len(pcm)) + pcm


class Handler(http.server.SimpleHTTPRequestHandler):
    wav = wav_bytes(660.0)

    def do_GET(self):
        if self.path.startswith(("/tone660.wav", "/tone.wav?f=")):  # tone.wav?f=<Hz>[&s=<secs, default 4>]: integer Hz loops whole
            q = dict(kv.split("=") for kv in self.path.partition("?")[2].split("&") if "=" in kv)
            wav = self.wav if self.path.startswith("/tone660") else wav_bytes(
                float(q["f"]), float(q.get("s", 4)), click_s=float(q["k"]) if "k" in q else None)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav)))
            self.end_headers()
            self.wfile.write(wav)
        else:
            super().do_GET()

    def log_message(self, *a):
        pass


def serve():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(PAGES)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# --- analysis: float32 / int16 WAV reader + Hann-windowed Goertzel, stdlib only
def read_wav(path, c=0):
    d = Path(path).read_bytes()
    i, fmt, data = 12, None, None
    while i + 8 <= len(d):
        cid, size = d[i:i + 4], struct.unpack("<I", d[i + 4:i + 8])[0]
        body = d[i + 8:i + 8 + size]
        if cid == b"fmt ":
            tag, ch, rate, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 0xFFFE:
                tag = struct.unpack("<H", body[24:26])[0]
            fmt = (tag, ch, rate, bits)
        elif cid == b"data":
            data = body
        i += 8 + size + (size & 1)
    tag, ch, rate, bits = fmt
    vals = struct.unpack(f"<{len(data) // 4}f", data) if tag == 3 else [v / 32768 for v in struct.unpack(f"<{len(data) // 2}h", data)]
    return list(vals[c::ch]), rate


def tone_db(x, rate, freq):
    """Relative tone level (Goertzel, Hann, / n): dBFS - 12.0 for a sine. The -40 / -60 'own tone' floors are
    therefore -28 / -48 dBFS; separations are offset-free."""
    n = len(x)
    w = 2 * math.cos(2 * math.pi * freq / rate)
    s1 = s2 = 0.0
    for k, v in enumerate(x):
        s0 = v * (0.5 - 0.5 * math.cos(2 * math.pi * k / (n - 1))) + w * s1 - s2
        s2, s1 = s1, s0
    p = s1 * s1 + s2 * s2 - w * s1 * s2
    return 10 * math.log10(max(p, 1e-30) / (n * n))


def chromium_audio_io(d):
    """Chromium processes doing CoreAudio IO (must be none: --disable-audio-output)."""
    return [p for p in d("sources", kind="apps")["apps"]
            if "chromium" in f"{p.get('bundle_id')} {p.get('name')}".lower() and p.get("playing")]


def launch_browser(binary, prof, args, log, pipe=False):
    """Start a browser on a temp profile; returns (proc, cdp). pipe=True: CDP over fds 3/4 (Extensions domain)."""
    # EARSHOT_HEADED=1 shows the window (still a temp profile, audio still gated to BlackHole): proves the headed path.
    base = [f"--user-data-dir={prof}", *([] if os.environ.get("EARSHOT_HEADED") == "1" else ["--headless=new"]),
            "--autoplay-policy=no-user-gesture-required",
            "--no-first-run", "--no-default-browser-check", "--disable-background-timer-throttling",
            "--use-mock-keychain", "--password-store=basic"]
    if not pipe:
        proc = subprocess.Popen([str(binary), *base, *args, "--remote-debugging-port=0", "about:blank"],
                                stdout=log, stderr=subprocess.STDOUT)
        for _ in range(1800):  # Chromium needs ~60 s to start at load avg ~100
            if (prof / "DevToolsActivePort").exists() and (prof / "DevToolsActivePort").read_text().count("\n"):
                break
            time.sleep(0.1)
        dport = (prof / "DevToolsActivePort").read_text().split("\n")[0]
        return proc, CDP(json.load(urllib.request.urlopen(f"http://127.0.0.1:{dport}/json/version"))["webSocketDebuggerUrl"])
    a_r, a_w = os.pipe()  # we write a_w -> browser reads fd 3
    b_r, b_w = os.pipe()  # browser writes fd 4 -> we read b_r
    proc = subprocess.Popen(["/bin/sh", "-c", f'exec "$0" "$@" 3<&{a_r} 4>&{b_w}', str(binary), *base, *args,
                             "--remote-debugging-pipe", "about:blank"],
                            pass_fds=(a_r, b_w), stdout=log, stderr=subprocess.STDOUT)
    os.close(a_r)
    os.close(b_w)
    return proc, PipeCDP(b_r, a_w)


def point_extension_at(cdp, port):
    """Find the extension's service worker and set chrome.storage.local.port to the test daemon's tab port."""
    sw = None
    for _ in range(600):
        sw = next((t for t in cdp.call("Target.getTargets")["targetInfos"]
                   if t["type"] == "service_worker" and t["url"].startswith(f"chrome-extension://{EXT_ID}/")), None)
        if sw:
            break
        time.sleep(0.1)
    assert sw, "extension service worker not found: is the extension id in the manifest key right?"
    sws = cdp.call("Target.attachToTarget", targetId=sw["targetId"], flatten=True)["sessionId"]
    # A fresh MV3 worker is targetable before chrome.storage exists; a set issued then throws, and the
    # extension silently stays on its default port. Wait for the API, then confirm the write by reading it back.
    # Earlier still, `chrome` itself is not defined (seen once in Google Chrome 158 under load): probe via globalThis.
    for _ in range(600):
        if js(cdp, sws, "typeof globalThis.chrome?.storage?.local") == "object":
            break
        time.sleep(0.1)
    stored = js(cdp, sws, f"chrome.storage.local.set({{port: {port}}}).then(() => chrome.storage.local.get('port'))")
    assert stored == {"port": port}, f"extension port not stored: {stored}"
    return sws


def open_tabs(cdp, urls):
    ids = {}
    for k, u in urls.items():
        ids[k] = cdp.call("Target.createTarget", url=u)["targetId"]
        # Chromium defers <audio>/<video> playback in a tab never brought to front: show each once
        cdp.call("Target.activateTarget", targetId=ids[k])
        time.sleep(1)
    return ids


def wait_hooked(d, urls, timeout=120):
    tabs, deadline = {}, time.time() + timeout
    while time.time() < deadline and len(tabs) < len(urls):
        for t in d("sources", kind="tabs").get("tabs", []):
            for k, u in urls.items():
                if t["url"] == u and t.get("hooked"):
                    tabs[k] = t["source"]
        time.sleep(0.3)
    assert len(tabs) == len(urls), f"tabs seen by the daemon: {d('sources', kind='tabs')}"
    return tabs


def page_session(cdp, target_id):
    return cdp.call("Target.attachToTarget", targetId=target_id, flatten=True)["sessionId"]


def js(cdp, session, expr):
    r = cdp.call("Runtime.evaluate", session=session, expression=expr, awaitPromise=True, returnByValue=True)
    assert "exceptionDetails" not in r, r
    return r["result"].get("value")


def snap_window(d, sids, tmp, tag, secs=2.0):
    """Cut the SAME wall window [to-secs, to] from every stream once all have written past `to`."""
    to = time.time() + 1.0
    deadline = time.time() + 60
    while time.time() < deadline:
        st = {s["stream_id"]: s for s in d("streams")["streams"]}
        if all((st[i].get("last_write_unix") or 0) >= to for i in sids.values()):
            break
        time.sleep(0.2)
    out = {}
    for k, sid in sids.items():
        r = d("snapshot", stream_id=sid, from_unix=to - secs, to_unix=to, out=str(tmp / f"{tag}-{k}.wav"))
        assert r["ok"], r
        out[k] = read_wav(r["path"])
    return out


def rms_db(x):
    return 10 * math.log10(max(sum(v * v for v in x) / max(len(x), 1), 1e-30))


def stop_procs(procs):
    for p in reversed(procs):
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()


def cpu_by_kind(root_pid):
    """CPU seconds so far of a browser's process tree (ps), by kind: page renderers, the extension process, rest."""
    rows = subprocess.run(["ps", "-axo", "pid=,ppid=,time=,command="], capture_output=True, text=True).stdout.splitlines()
    procs = {}
    for line in rows:
        pid, ppid, t, cmd = line.split(None, 3) + [""] * (4 - len(line.split(None, 3)))
        procs[int(pid)] = (int(ppid), t, cmd)
    tree, grew = {root_pid}, True
    while grew:
        grew = False
        for pid, (ppid, _, _) in procs.items():
            if ppid in tree and pid not in tree:
                tree.add(pid)
                grew = True

    def secs(t):
        days, _, t = t.rpartition("-")
        parts = [float(x) for x in t.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0.0)
        return (float(days) if days else 0) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]

    out = {"renderer": 0.0, "extension": 0.0, "other": 0.0}
    for pid in tree:
        if pid not in procs:
            continue
        _, t, cmd = procs[pid]
        kind = ("extension" if "--extension-process" in cmd else "renderer") if "--type=renderer" in cmd else "other"
        out[kind] += secs(t)
    return out


def cpu_over(root_pid, secs=20.0):
    a = cpu_by_kind(root_pid)
    time.sleep(secs)
    b = cpu_by_kind(root_pid)
    return {k: round(100 * (b[k] - a[k]) / secs, 1) for k in a}  # percent of one core


@pytest.fixture(scope="module")  # Chromium takes ~60 s to start under load: once per module
def rig():
    if not LIVE:
        pytest.skip("live capture: set EARSHOT_LIVE=1")
    tmp = Path(tempfile.mkdtemp(prefix="earshot-tabs-"))
    procs, servers, keep = [], [], False
    try:
        sock, port = str(tmp / "d.sock"), free_port()
        # The fixture stops this daemon itself; idle exit is only an orphan backstop. It counts from the last open
        # stream (connections do not count), so it must outlast the module: at 300 s it exited mid-test under load and
        # the MCP server then spawned a stranger daemon on this socket (default tab port, no browsers).
        env = {**os.environ, "EARSHOT_SOCK": sock, "EARSHOT_TAB_PORT": str(port), "EARSHOT_IDLE_EXIT_S": "3600"}
        dlog = open(tmp / "daemon.log", "wb")
        procs.append(subprocess.Popen([str(HELPER), "serve"], env=env, stdout=dlog, stderr=subprocess.STDOUT))
        for _ in range(100):
            if os.path.exists(sock):
                break
            time.sleep(0.05)
        d = Daemon(sock)
        assert d("ping")["ok"]

        s1, s2 = serve(), serve()
        servers += [s1, s2]
        p1, p2 = s1.server_address[1], s2.server_address[1]
        urls = {
            "a": f"http://127.0.0.1:{p1}/tone.html?f=440",
            "b": f"http://127.0.0.1:{p2}/tone.html?f=1000",
            "c": f"http://127.0.0.1:{p1}/audio.html",
            "d": f"http://127.0.0.1:{p1}/iframe.html?port={p2}&f=1500",
        }
        proc, cdp = launch_browser(chromium_path(), tmp / "profile", [
            "--disable-audio-output", f"--load-extension={EXT}", f"--disable-extensions-except={EXT}"],
            open(tmp / "chromium.log", "wb"))
        procs.append(proc)
        point_extension_at(cdp, port)
        open_tabs(cdp, urls)
        tabs = wait_hooked(d, urls)
        assert not chromium_audio_io(d), "Chromium opened a real audio output: tones could be audible"
        yield {"d": d, "tabs": tabs, "tmp": tmp, "cdp": cdp, "port": port, "sock": sock, "pages": (p1, p2)}
    except BaseException:
        keep = True
        raise
    finally:
        stop_procs(procs)
        for s in servers:
            s.shutdown()
        if keep:
            print(f"logs kept in {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


def test_live_tabs_hook_mode_separates_four_tabs(rig):
    d, tabs, tmp = rig["d"], rig["tabs"], rig["tmp"]
    # the extension sends a stable browser_id (chrome.storage.local), so sources are tab:<that id>:<tab>
    bids = {src.split(":")[1] for src in tabs.values()}
    assert len(bids) == 1 and re.fullmatch(r"[0-9a-f]{32}", next(iter(bids))), tabs
    sids = {}
    for k, src in tabs.items():
        r = d("open", source=src, mode="hook", mute=True, ring_s=15)
        assert r["ok"], r
        assert r["kind"] == "tab" and r["channels"] == 2
        sids[k] = r["stream_id"]
    # wait for 2.5 s of audio on every stream, then cut the SAME wall window from each
    to = time.time() + 3.0
    frm = to - 2.0
    deadline = time.time() + 60
    while time.time() < deadline:
        st = {s["stream_id"]: s for s in d("streams")["streams"]}
        if all((st[i].get("last_write_unix") or 0) >= to for i in sids.values()):
            break
        time.sleep(0.2)
    clips = {}
    for k, sid in sids.items():
        r = d("snapshot", stream_id=sid, from_unix=frm, to_unix=to, out=str(tmp / f"{k}.wav"))
        assert r["ok"], r
        assert abs(r["duration_s"] - 2.0) < 0.05, r
        clips[k] = read_wav(r["path"])
    report = {}
    for k, (x, rate) in clips.items():
        levels = {o: tone_db(x, rate, f) for o, f in TONES.items()}
        report[k] = {o: round(v, 1) for o, v in levels.items()}
        own = levels[k]
        assert own > -40, f"{k}: own tone too quiet ({own:.1f} dB): capture silent? {report}"
        for o, v in levels.items():
            if o != k:
                assert own - v >= 30, f"{k}: {TONES[k]} Hz only {own - v:.1f} dB above {TONES[o]} Hz: {report}"
    print("tone levels dB:", report)
    for sid in sids.values():
        assert d("close", stream_id=sid)["closed"]


def test_live_tabcapture_without_gesture_names_the_fix(rig):
    d, tabs = rig["d"], rig["tabs"]
    r = d("open", source=tabs["a"], mode="tabcapture", mute=True)
    assert not r["ok"]
    assert "click the earshot icon on that tab (or press the shortcut) once, then retry" in r["error"], r
    assert d("streams")["streams"] == []


def press_shortcut(cdp, url_part):
    """Alt+Shift+E (the extension's _execute_action command) as CDP key events on that tab: a real invocation."""
    t = next(t for t in cdp.call("Target.getTargets")["targetInfos"] if t["type"] == "page" and url_part in t["url"])
    cdp.call("Target.activateTarget", targetId=t["targetId"])
    ps = cdp.call("Target.attachToTarget", targetId=t["targetId"], flatten=True)["sessionId"]
    for typ in ("rawKeyDown", "keyUp"):
        cdp.call("Input.dispatchKeyEvent", session=ps, type=typ, modifiers=1 | 8, key="E", code="KeyE",
                 windowsVirtualKeyCode=69, nativeVirtualKeyCode=14)
    time.sleep(0.5)


def test_live_tabcapture_after_shortcut_two_tabs_at_once(rig):
    """Runs after the no-gesture test (file order): invoke on two tabs, capture both whole tabs together."""
    d, tabs, tmp, cdp = rig["d"], rig["tabs"], rig["tmp"], rig["cdp"]
    press_shortcut(cdp, "f=440")
    press_shortcut(cdp, "iframe.html")  # whole-tab capture includes the cross-origin iframe's 1500 Hz
    # Two streams on tab a at once (muted + unmuted are two daemon keys, so two concurrent 'start's reach the
    # extension): they must share one getUserMedia capture. Unmuted plays back into --disable-audio-output.
    opens = {}

    def op(k, src, mute):
        c = Daemon(rig["sock"])
        opens[k] = c("open", source=src, mode="tabcapture", mute=mute, ring_s=15)

    th = [threading.Thread(target=op, args=a) for a in (("a", tabs["a"], True), ("a2", tabs["a"], False))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    r = d("open", source=tabs["d"], mode="tabcapture", mute=True, ring_s=15)
    opens["d"] = r
    sids = {}
    for k, r in opens.items():
        assert r["ok"], opens
        assert r["detail"]["mode"] == "tabcapture"
        sids[k] = r["stream_id"]
    assert sids["a"] != sids["a2"], opens
    to = time.time() + 3.0
    frm = to - 2.0
    deadline = time.time() + 60
    while time.time() < deadline:
        st = {s["stream_id"]: s for s in d("streams")["streams"]}
        if all((st[i].get("last_write_unix") or 0) >= to for i in sids.values()):
            break
        time.sleep(0.2)
    report = {}
    for k, sid in sids.items():
        r = d("snapshot", stream_id=sid, from_unix=frm, to_unix=to, out=str(tmp / f"tc-{k}.wav"))
        assert r["ok"], r
        x, rate = read_wav(r["path"])
        levels = {o: tone_db(x, rate, f) for o, f in TONES.items()}
        report[k] = {o: round(v, 1) for o, v in levels.items()}
        own = k[0]
        assert levels[own] > -40, f"tabcapture {k}: own tone too quiet: {report} snap={r} streams={d('streams')}"
        for o, v in levels.items():
            if o != own:
                assert levels[own] - v >= 30, f"tabcapture {k}: {report}"
    print("tabcapture tone levels dB:", report)
    for sid in sids.values():
        assert d("close", stream_id=sid)["closed"]


def test_live_tab_route_reset_and_label_errors(rig):
    """route = setSinkId per tab. Reset (null) must reach the tab's AudioContext; a label that cannot be
    matched (no mic grant -> empty labels, or no such device) must come back as an error saying why."""
    d, tabs = rig["d"], rig["tabs"]
    r = d("tab_route", tab=tabs["a"], device_label=None)
    assert r["ok"] and r["routed"] >= 1, r
    r = d("tab_route", tab=tabs["a"], device_label="earshot-no-such-device")
    assert not r["ok"]
    assert "labels are empty" in r["error"] or "no output device labelled" in r["error"], r


def ws_upgrade_status(port, origin):
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        key = base64.b64encode(os.urandom(16)).decode()
        s.sendall(f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                  f"Origin: {origin}\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
        try:
            return s.recv(200).split(b"\r\n")[0].decode()
        except OSError:
            return "closed"


def test_live_bridge_accepts_only_the_built_in_extension_id(rig):
    """No EARSHOT_EXTENSION_IDS is set: the id from extension/ID must be built into the daemon, others refused."""
    assert " 101 " in ws_upgrade_status(rig["port"], f"chrome-extension://{EXT_ID}")
    for bad in ("chrome-extension://" + "a" * 32, "http://127.0.0.1", ""):
        assert " 101 " not in ws_upgrade_status(rig["port"], bad), bad


def test_live_reconnect_reattaches_tab_stream(rig):
    """Drop the extension's WebSocket: on reconnect the same browser_id comes back, the daemon sends 'start' again
    for the stream it still holds, the extension answers from the capture it kept, and audio flows again."""
    d, tabs, tmp, cdp = rig["d"], rig["tabs"], rig["tmp"], rig["cdp"]
    r = d("open", source=tabs["a"], mode="hook", mute=True, ring_s=30)
    assert r["ok"], r
    sid = r["stream_id"]
    snap_window(d, {"a": sid}, tmp, "pre")
    off = next(t for t in cdp.call("Target.getTargets")["targetInfos"] if t["url"].endswith("/offscreen.html"))
    os_ = page_session(cdp, off["targetId"])
    t_drop = time.time()
    js(cdp, os_, "ws.close(), true")
    deadline = time.time() + 30
    while time.time() < deadline:  # reconnect backoff starts at 1 s
        st = next(s for s in d("streams")["streams"] if s["stream_id"] == sid)
        if st.get("browser_connected") and (st.get("last_write_unix") or 0) > t_drop + 1.5:
            break
        time.sleep(0.2)
    st = next(s for s in d("streams")["streams"] if s["stream_id"] == sid)
    assert st["source"] == tabs["a"] and st["browser_connected"], st
    assert "extension_error" not in st.get("detail", {}) and "extension_error" not in st, st
    assert [b["id"] for b in d("sources", kind="tabs").get("browsers", [])].count(tabs["a"].split(":")[1]) <= 1
    x, rate = snap_window(d, {"a": sid}, tmp, "post")["a"]
    own, other = tone_db(x, rate, 440.0), tone_db(x, rate, 1000.0)
    print(f"after reconnect: 440 Hz {own:.1f} dB, 1000 Hz {other:.1f} dB, gaps {st.get('gaps')}")
    assert own > -40 and own - other >= 30, (own, other, st)
    assert d("close", stream_id=sid)["closed"]


def test_live_hook_recording_survives_tab_reload(rig):
    """Reload a tab while it is recorded in hook mode: the new page's frames join the running stream (relay.js asks
    the worker on load), so the same stream carries the tone again after the reload (a gap is allowed)."""
    d, tabs, tmp, cdp = rig["d"], rig["tabs"], rig["tmp"], rig["cdp"]
    r = d("open", source=tabs["a"], mode="hook", mute=True, ring_s=30)
    assert r["ok"], r
    sid = r["stream_id"]
    try:
        x, rate = snap_window(d, {"a": sid}, tmp, "pre-reload")["a"]
        assert tone_db(x, rate, 440.0) > -40
        page = next(t for t in cdp.call("Target.getTargets")["targetInfos"] if t["type"] == "page" and "f=440" in t["url"])
        ps = page_session(cdp, page["targetId"])
        js(cdp, ps, "window.__beforeReload = 1, true")
        cdp.call("Page.reload", session=ps)
        t_reload = time.time()
        ps = None
        deadline = time.time() + 30  # the old session dies with the page: wait for the new document
        while time.time() < deadline:
            try:
                ps = page_session(cdp, page["targetId"])
                if js(cdp, ps, "window.__beforeReload === undefined && document.readyState === 'complete'"):
                    break
            except AssertionError:
                pass
            time.sleep(0.3)
        else:
            pytest.fail("tab did not reload")
        st = None
        deadline = time.time() + 30
        while time.time() < deadline:
            st = next(s for s in d("streams")["streams"] if s["stream_id"] == sid)
            if (st.get("last_write_unix") or 0) > time.time() - 1 and time.time() - t_reload > 3:
                break
            time.sleep(0.2)
        x, rate = snap_window(d, {"a": sid}, tmp, "post-reload")["a"]
        own, other = tone_db(x, rate, 440.0), tone_db(x, rate, 1000.0)
        print(f"after reload: 440 Hz {own:.1f} dB, 1000 Hz {other:.1f} dB, gaps {st.get('gaps')}")
        assert own > -40 and own - other >= 30, (own, other, st)
        assert st["source"] == tabs["a"] and st.get("browser_connected"), st
    finally:
        assert d("close", stream_id=sid)["closed"]


def chromium_audio_service(root_pid):
    rows = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True).stdout.splitlines()
    return [int(l.split()[0]) for l in rows if int(l.split()[1]) == root_pid and "audio.mojom.AudioService" in l]


def test_live_hook_mute_silences_real_output_routed_to_blackhole(rig):
    """Chromium WITH real audio output. The page plays 1234 Hz at gain 0 (silent) until earshot's route has moved
    its AudioContext to BlackHole 16ch (checked via ctx.sinkId -> label); only then is the gain raised, so nothing
    reaches the speakers. Measured on Chromium's own audio-service process (unmuted, read-only tap) and on the
    device:BlackHole 16ch input: tone while not captured, near digital silence while hook mute=true, tone again."""
    d, tmp = rig["d"], rig["tmp"]
    F = 1234.0
    url = f"http://127.0.0.1:{rig['pages'][0]}/tone.html?f={F:g}&g=0"
    procs, sids = [], {}
    try:
        proc, cdp = launch_browser(chromium_path(), tmp / "profile-out", [
            f"--load-extension={EXT}", f"--disable-extensions-except={EXT}", "--use-fake-ui-for-media-stream"],
            open(tmp / "chromium-out.log", "wb"))
        procs.append(proc)
        point_extension_at(cdp, rig["port"])
        tid = open_tabs(cdp, {"t": url})["t"]
        src = wait_hooked(d, {"t": url})["t"]
        # device labels need the mic permission; grant it to this origin only (no getUserMedia, no mic opened)
        cdp.call("Browser.grantPermissions", origin=f"http://127.0.0.1:{rig['pages'][0]}", permissions=["audioCapture"])
        r = d("tab_route", tab=src, device_label=BH)
        assert r["ok"] and r["routed"] >= 1, r
        ps = page_session(cdp, tid)
        label = js(cdp, ps, "navigator.mediaDevices.enumerateDevices().then(ds => "
                            "(ds.find(x => x.kind === 'audiooutput' && x.deviceId === ctx.sinkId) || {}).label || '')")
        assert label.startswith(BH), f"tab not on {BH} (sinkId label {label!r}): gain stays 0"
        js(cdp, ps, "g.gain.value = 0.3, true")

        aps = chromium_audio_service(proc.pid)
        assert len(aps) == 1, aps
        r = d("open", source=f"pid:{aps[0]}", mute=False, ring_s=30)  # read-only: this is our own Chromium
        assert r["ok"], r
        sids["tap"] = r["stream_id"]
        r = d("open", source=f"device:{BH}", ring_s=30)
        assert r["ok"], r
        sids["bh"] = r["stream_id"]
        others = [p for p in d("sources", kind="apps")["apps"] if "chromium" in f"{p.get('bundle_id')} {p.get('name')}".lower()
                  and p.get("playing") and p.get("pid") != aps[0]]

        def levels(tag, keys):
            clips = snap_window(d, {k: sids[k] for k in keys}, tmp, tag)
            return {k: (round(tone_db(x, rate, F), 1), round(rms_db(x), 1)) for k, (x, rate) in clips.items()}

        before = levels("unmuted", ("tap", "bh"))
        r = d("open", source=src, mode="hook", mute=True, ring_s=30)
        assert r["ok"], r
        sids["tab"] = r["stream_id"]
        time.sleep(2.5)  # the cut window must lie wholly after the open (tab audio arrives ~0.3 s late)
        muted = levels("muted", ("tap", "bh", "tab"))
        assert d("close", stream_id=sids.pop("tab"))["closed"]
        time.sleep(1.0)
        after = levels("restored", ("tap", "bh"))
        print(f"(tone dB, rms dB) unmuted {before} | hook mute=true {muted} | after close {after} | other chromium {others}")
        for k in ("tap", "bh"):
            # the tap reads ~18 dB below the device input (measured: -40.6 vs -22.5): its stereo mixdown of
            # Chromium's 16-channel stream to BlackHole 16ch; what matters here is tone vs no tone
            assert before[k][0] > -60, before
            assert muted[k][0] < -100, f"{k}: tab still audible while muted: {muted}"
            assert after[k][0] > -60, after
        assert muted["tab"][0] > -40, f"capture itself silent while muted: {muted}"
        js(cdp, ps, "g.gain.value = 0, true")
    finally:
        for sid in sids.values():
            d("close", stream_id=sid)
        stop_procs(procs)


def test_live_real_google_chrome_two_tabs_and_cpu(rig):
    """Real Google Chrome (137+ ignores --load-extension): load the extension with CDP Extensions.loadUnpacked over
    --remote-debugging-pipe, then separate two tabs in hook mode. Also measures the browser's CPU (ps) on the
    same two Web Audio tabs: extension not installed, installed but dormant, and recording both tabs."""
    if not GOOGLE_CHROME.exists():
        pytest.fail(f"{GOOGLE_CHROME} not installed")
    d, tmp = rig["d"], rig["tmp"]
    p1, p2 = rig["pages"]
    urls = {"a": f"http://127.0.0.1:{p1}/tone.html?f=440&chrome=1", "b": f"http://127.0.0.1:{p2}/tone.html?f=1000&chrome=1"}
    procs, sids = [], {}
    try:
        proc, cdp = launch_browser(GOOGLE_CHROME, tmp / "profile-chrome", [
            "--disable-audio-output", "--enable-unsafe-extension-debugging"], open(tmp / "chrome.log", "wb"), pipe=True)
        procs.append(proc)
        print("chrome:", cdp.call("Browser.getVersion")["product"])
        ids = open_tabs(cdp, urls)
        time.sleep(5)
        cpu = {"not installed": cpu_over(proc.pid)}
        ext = cdp.call("Extensions.loadUnpacked", path=str(EXT))["id"]
        assert ext == EXT_ID, ext
        point_extension_at(cdp, rig["port"])
        for tid in ids.values():  # content scripts reach only pages loaded after the install
            cdp.call("Page.reload", session=page_session(cdp, tid))
        tabs = wait_hooked(d, urls)
        time.sleep(5)
        cpu["dormant"] = cpu_over(proc.pid)
        for k, src in tabs.items():
            r = d("open", source=src, mode="hook", mute=True, ring_s=30)
            assert r["ok"], r
            sids[k] = r["stream_id"]
        time.sleep(2)
        cpu["recording 2 tabs"] = cpu_over(proc.pid)
        print("chrome CPU, % of one core over 20 s:", cpu)
        report = {}
        for k, (x, rate) in snap_window(d, sids, tmp, "chrome").items():
            lv = {o: tone_db(x, rate, TONES[o]) for o in ("a", "b")}
            report[k] = {o: round(v, 1) for o, v in lv.items()}
            other = "b" if k == "a" else "a"
            assert lv[k] > -40 and lv[k] - lv[other] >= 30, report
        print("chrome tone levels dB:", report)
        assert not [p for p in d("sources", kind="apps")["apps"]
                    if "com.google.chrome" in str(p.get("bundle_id")).lower() and p.get("pid") in cpu_tree(proc.pid)
                    and p.get("playing")], "test Chrome opened a real audio output"
    finally:
        for sid in sids.values():
            d("close", stream_id=sid)
        stop_procs(procs)


def cpu_tree(root_pid):
    rows = [l.split() for l in subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout.splitlines()]
    tree, grew = {root_pid}, True
    while grew:
        grew = False
        for pid, ppid in ((int(a), int(b)) for a, b in rows):
            if ppid in tree and pid not in tree:
                tree.add(pid)
                grew = True
    return tree


# --- the extension alone, against a stand-in for the daemon's tab bridge. These tests check what the extension
# SENDS (frame headers, stamps, 'loss'/'source' messages), so they do not depend on the daemon build.
class FakeBridge:
    """A WebSocket server on 127.0.0.1 that the offscreen document connects to like the daemon's tab bridge.
    Records every text message (parsed, with arrival time) and every binary audio frame."""

    def __init__(self):
        self.srv = socket.create_server(("127.0.0.1", 0))
        self.port = self.srv.getsockname()[1]
        self.lock = threading.Lock()
        self.text, self.frames, self.conn = [], [], None
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                c, _ = self.srv.accept()
            except OSError:
                return
            req = b""
            while b"\r\n\r\n" not in req:
                req += c.recv(4096)
            key = re.search(rb"Sec-WebSocket-Key: *(\S+)", req, re.I).group(1)
            acc = base64.b64encode(hashlib.sha1(key + b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11").digest())
            c.sendall(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                      b"Sec-WebSocket-Accept: " + acc + b"\r\n\r\n")
            self.conn = c
            threading.Thread(target=self._read, args=(c,), daemon=True).start()

    def _read(self, c):
        import numpy as np
        f = c.makefile("rb")
        while True:
            h = f.read(2)
            if len(h) < 2:
                return
            op, n = h[0] & 0x0F, h[1] & 0x7F
            if n == 126:
                n = struct.unpack(">H", f.read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", f.read(8))[0]
            mask = f.read(4) if h[1] & 0x80 else None
            data = f.read(n)
            if mask:
                data = (np.frombuffer(data, np.uint8) ^ np.resize(np.frombuffer(mask, np.uint8), n)).tobytes()
            if op == 8:
                return
            if op == 1:
                with self.lock:
                    self.text.append((time.time(), json.loads(data)))
            elif op == 2:
                magic, stream, rate, ch, _, frames = struct.unpack_from("<IIIHHI", data)
                ms = struct.unpack_from("<d", data, 20)[0]
                pcm = np.frombuffer(data, np.float32, offset=28)
                with self.lock:
                    self.frames.append((stream, rate, ms, frames, pcm[:frames * ch].copy()))

    def send(self, obj):
        data = json.dumps(obj).encode()
        hdr = bytes([0x81]) + (bytes([len(data)]) if len(data) < 126 else bytes([126]) + struct.pack(">H", len(data)))
        self.conn.sendall(hdr + data)

    def msgs(self, t, stream=None):
        with self.lock:
            return [m for _, m in self.text if m.get("t") == t and (stream is None or m.get("stream") == stream)]

    def wait(self, pred, timeout=30, what="message"):
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.lock:
                hit = next((m for _, m in self.text if pred(m)), None)
            if hit:
                return hit
            time.sleep(0.05)
        raise AssertionError(f"no {what} in {timeout} s; got {[m.get('t') for _, m in self.text][-20:]}")

    def start(self, stream, tab):
        self.send({"t": "start", "stream": stream, "tab": tab, "mode": "hook", "mute": True})
        r = self.wait(lambda m: m.get("stream") == stream and m.get("t") in ("started", "error"), what=f"started {stream}")
        assert r["t"] == "started", r
        return r

    def timeline(self, stream, ch=0):
        """The stream's samples (left channel) and stamps. Returns (x, rate, ms0, stamp_breaks): stamp_breaks lists
        (at_ms, jump_ms) wherever a frame's stamp is not the previous frame's end (the daemon would see a break)."""
        import numpy as np
        with self.lock:
            fr = [f for f in self.frames if f[0] == stream]
        assert fr, f"no audio frames for stream {stream}"
        rates = {f[1] for f in fr}
        assert len(rates) == 1, f"frame rates changed mid-stream: {rates}"
        rate = rates.pop()
        breaks, end = [], None
        for _, _, ms, n, _ in fr:
            if end is not None and abs(ms - end) > 1000 / rate / 2:
                breaks.append((end, ms - end))
            end = ms + n * 1000 / rate
        return np.concatenate([f[4][ch * f[3]:(ch + 1) * f[3]] for f in fr]), rate, fr[0][2], breaks


def holes(bridge, stream, pad_ms=5.0):
    return [(x["from_ms"] - pad_ms, x["to_ms"] + pad_ms, x["kind"]) for x in bridge.msgs("loss", stream)]


def unflagged(at_ms_list, hs):
    return [a for a in at_ms_list if not any(f <= a <= t for f, t, _ in hs)]


def sine_breaks(x, rate, freq, ms0, thr):
    """Sample times (unix ms) where x stops following a pure sine of `freq`: the 3-term recurrence
    x[n] - 2cos(w) x[n-1] + x[n-2] is ~0 for a sine and large at a jump, hole edge or overlap.
    thr 0.01 for Chromium's 1 kHz OscillatorNode at gain 0.3: measured clean residual p99.9 6.7e-07 (these tests,
    Chromium 139), hole edges 0.28; a 0.6 degree phase step of that tone already gives ~0.003."""
    import numpy as np
    res = np.abs(x[2:] - 2 * np.cos(2 * np.pi * freq / rate) * x[1:-1] + x[:-2])
    idx = np.nonzero(res > thr)[0] + 2
    return res, [ms0 + i * 1000 / rate for i in idx]


def zero_runs(x, rate, ms0, min_ms=1.0):
    """Start times (unix ms) of runs of exact zeros at least min_ms long (a 1 kHz tone at 0.3 never has one)."""
    import numpy as np
    z = np.concatenate([[0], (x == 0).astype(np.int8), [0]])
    d = np.diff(z)
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [ms0 + s * 1000 / rate for s, e in zip(starts, ends) if (e - s) >= min_ms * rate / 1000]


@pytest.fixture(scope="module")
def ext_rig():
    if not LIVE:
        pytest.skip("live capture: set EARSHOT_LIVE=1")
    tmp = Path(tempfile.mkdtemp(prefix="earshot-ext-"))
    procs, keep = [], False
    srv = serve()
    bridge = FakeBridge()
    try:
        p = srv.server_address[1]
        urls = {
            "n44": f"http://127.0.0.1:{p}/tone.html?f=17000&sr=44100",            # one context at 44.1 kHz
            "mix": f"http://127.0.0.1:{p}/tone.html?f=17000&sr=44100&f2=1000",     # 44.1 kHz + device-rate contexts
            "dflt": f"http://127.0.0.1:{p}/tone.html?f=1000",
            "stall": f"http://127.0.0.1:{p}/tone.html?f=1000&stall=1",
            "route": f"http://127.0.0.1:{p}/tone.html?f=1000&route=1",
            "gainpan": f"http://127.0.0.1:{p}/tone.html?f=1000&g=0.063&mixer=1",       # -24 dBFS: 400 % stays below 0 dBFS
        }
        proc, cdp = launch_browser(chromium_path(), tmp / "profile", [
            "--disable-audio-output", f"--load-extension={EXT}", f"--disable-extensions-except={EXT}"],
            open(tmp / "chromium.log", "wb"))
        procs.append(proc)
        point_extension_at(cdp, bridge.port)
        targets = open_tabs(cdp, urls)
        tabs = {}
        deadline = time.time() + 120
        while time.time() < deadline and len(tabs) < len(urls):
            for m in bridge.msgs("tabs"):
                for t in m["tabs"]:
                    for k, u in urls.items():
                        if t["url"] == u and t.get("hooked"):
                            tabs[k] = t["id"]
            time.sleep(0.3)
        assert len(tabs) == len(urls), bridge.msgs("tabs")[-1:]
        yield {"b": bridge, "tabs": tabs, "cdp": cdp, "targets": targets, "tmp": tmp}
    except BaseException:
        keep = True
        raise
    finally:
        stop_procs(procs)
        srv.shutdown()
        bridge.srv.close()
        if keep:
            print(f"logs kept in {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


def spectrum_db(x, rate):
    """dBFS-normalised magnitude spectrum with a Kaiser(beta 20) window (sidelobes far below -120 dB)."""
    import numpy as np
    w = np.kaiser(len(x), 20)
    s = np.abs(np.fft.rfft(x * w)) * 2 / w.sum()
    return np.fft.rfftfreq(len(x), 1 / rate), 20 * np.log10(np.maximum(s, 1e-12))


def test_live_ext_page_rate_differs_from_offscreen_no_resample(ext_rig):
    """A page AudioContext at 44.1 kHz while the offscreen context runs at the device rate (48 kHz here). The stream
    must carry the page at its native rate (no resampling, so no image above -90 dBc). A tab whose contexts disagree
    runs at the device rate, and the 44.1 kHz source is reported ('rate' loss + 'source' message), never resampled."""
    import numpy as np
    b, tabs = ext_rig["b"], ext_rig["tabs"]
    dev = b.start(101, tabs["dflt"])["rate"]
    if dev == 44100:  # the default output device sets this rate; at 44.1 kHz there is nothing to test
        b.send({"t": "stop", "stream": 101})
        pytest.skip(f"offscreen runs at {dev} Hz (default output device rate): needs a rate other than 44.1 kHz")
    n44 = b.start(102, tabs["n44"])
    mix = b.start(103, tabs["mix"])
    assert n44["rate"] == 44100 and n44.get("time_reference") == "presentation", n44
    assert mix["rate"] == dev, mix
    time.sleep(4)
    for s in (101, 102, 103):
        b.send({"t": "stop", "stream": s})

    x, rate, _, _ = b.timeline(102)
    assert rate == 44100
    f, db = spectrum_db(x[-2 * rate:], rate)
    k = np.argmax(db)
    assert abs(f[k] - 17000) < 5, f[k]
    away = (np.abs(f - 17000) > 200) & (f > 20)
    worst = db[away].max() - db[k]
    print(f"44.1 kHz page, 17 kHz tone {db[k]:.1f} dBFS; worst other component {worst:.1f} dBc at {f[away][np.argmax(db[away])]:.0f} Hz")
    assert worst < -90, worst
    src = b.msgs("source", 102)
    assert src and src[0]["rate"] == 44100 and src[0]["resampled"] is None and src[0]["path"] == "worklet", src
    assert not [m for m in b.msgs("loss", 102) if m["kind"] == "rate"]

    x, rate, _, _ = b.timeline(103)
    f, db = spectrum_db(x[-2 * rate:], rate)
    at = lambda hz: db[np.argmin(np.abs(f - hz))]
    print(f"mixed-rate tab at {rate} Hz: 1 kHz {at(1000):.1f} dBFS, 17 kHz {at(17000):.1f} dBFS (must be absent)")
    assert at(1000) > -20 and at(17000) < at(1000) - 100
    rl = [m for m in b.msgs("loss", 103) if m["kind"] == "rate"]
    assert rl and sum(m["to_ms"] - m["from_ms"] for m in rl) > 3000, rl[:3]
    assert {m["rate"] for m in b.msgs("source", 103)} == {44100, dev}


def test_live_ext_main_thread_stall_is_a_flagged_loss_then_absorbed(ext_rig):
    """Block the page's main thread for 700 ms (the recorder worklet keeps rendering, its chunks queue). Audio whose
    slot was already sent must come back as a 'late' loss at that time, never as silent zeros; the jitter buffer then
    deepens, so the same stall again loses nothing. Every zero run and every break in the 1 kHz sine lies in a hole."""
    b, tabs, cdp = ext_rig["b"], ext_rig["tabs"], ext_rig["cdp"]
    ps = page_session(cdp, ext_rig["targets"]["stall"])
    b.start(201, tabs["stall"])
    time.sleep(2.5)
    stall = "(() => { const t0 = Date.now(); while (Date.now() - t0 < 700) {} return t0; })()"
    t1 = js(cdp, ps, stall)
    time.sleep(3)
    t2 = js(cdp, ps, stall)
    time.sleep(3)
    b.send({"t": "stop", "stream": 201})
    time.sleep(0.3)
    loss = b.msgs("loss", 201)
    late = [m for m in loss if m["kind"] == "late"]
    print(f"stall 1 at {t1:.0f}, stall 2 at {t2:.0f}; losses (ms after stall 1):",
          [(m["kind"], round(m["from_ms"] - t1), round(m["to_ms"] - m["from_ms"], 1)) for m in loss])
    assert late, f"a 700 ms stall lost no audio? losses: {loss}"
    assert t1 - 100 <= late[0]["from_ms"] <= t1 + 800, (late[0], t1)
    assert 0 < sum(m["to_ms"] - m["from_ms"] for m in late) <= 700
    assert not [m for m in late if m["from_ms"] >= t2 - 100], "the deepened buffer should absorb the same stall"
    x, rate, ms0, sbreaks = b.timeline(201)
    hs = holes(b, 201)
    res, brk = sine_breaks(x, rate, 1000.0, ms0, thr=0.01)
    print(f"clean recurrence residual p99.9 {float(sorted(res)[int(len(res) * 0.999)]):.2e}, max {float(res.max()):.2e}")
    assert not sbreaks, sbreaks
    assert not unflagged(zero_runs(x[rate // 2:], rate, ms0 + 500), hs), "zeros outside any reported hole"
    assert not unflagged([a for a in brk if a > ms0 + 500], hs), "sine breaks outside holes"


def test_live_ext_route_during_tone_has_no_unflagged_jump(ext_rig):
    """route_tab (setSinkId) while a 1 kHz tone records, plus a sink switch to {type:'none'} and back (a real change
    of the output clock and latency). The stream must stay sample-continuous: no stamp break, zero run or sine break
    that is not inside a reported hole."""
    b, tabs, cdp = ext_rig["b"], ext_rig["tabs"], ext_rig["cdp"]
    ps = page_session(cdp, ext_rig["targets"]["route"])
    b.start(301, tabs["route"])
    time.sleep(2)
    b.send({"t": "route", "tab": tabs["route"], "device_label": None})
    r = b.wait(lambda m: m.get("t") in ("routed", "error") and m.get("tab") == tabs["route"], what="routed")
    assert r["t"] == "routed", r
    time.sleep(1)
    lat = [js(cdp, ps, "ctx.outputLatency * 1000")]
    js(cdp, ps, "ctx.setSinkId({ type: 'none' }).then(() => true)")
    time.sleep(1.5)
    lat.append(js(cdp, ps, "ctx.outputLatency * 1000"))
    js(cdp, ps, "ctx.setSinkId('').then(() => true)")
    time.sleep(2)
    b.send({"t": "stop", "stream": 301})
    time.sleep(0.3)
    x, rate, ms0, sbreaks = b.timeline(301)
    hs = holes(b, 301)
    res, brk = sine_breaks(x, rate, 1000.0, ms0, thr=0.01)
    print(f"outputLatency ms {lat}; losses {[(h[2], round(h[1] - h[0] - 10, 1)) for h in hs]}; "
          f"residual p99.9 {float(sorted(res)[int(len(res) * 0.999)]):.2e}; sine breaks {len(brk)}")
    assert not unflagged([a for a, _ in sbreaks], hs), sbreaks
    assert not unflagged(zero_runs(x[rate // 2:], rate, ms0 + 500), hs), "zeros outside any reported hole"
    assert not unflagged([a for a in brk if a > ms0 + 500], hs), "sine breaks outside holes"


def ext_route(b, tab, **kw):
    """Send one 'route' to the extension and return its answer ('routed' or 'error' for that tab)."""
    seen = lambda: [m for m in b.msgs("routed") + b.msgs("error") if m.get("tab") == tab]
    n = len(seen())
    b.send({"t": "route", "tab": tab, "device_label": None, **kw})
    deadline = time.time() + 10
    while time.time() < deadline:
        got = seen()
        if len(got) > n:
            return got[-1]
        time.sleep(0.05)
    raise AssertionError(f"no answer to route {kw}")


def test_live_ext_tab_gain_pan_levels_neutral_and_no_click(ext_rig):
    """Row 32: route gain_pct / pan on a -24 dBFS 1 kHz tone, measured sample by sample on the tab stream the
    extension sends. Each gain moves the level by 20*log10(g) within 0.1 dB; the steps have no click (sine break),
    zero run or stamp break outside a reported hole; back at 100 % / pan 0 the level equals the untouched path's
    within 0.01 dB and L == R sample for sample (as untouched); pan -1 / +1 leave the far channel exactly 0 (the
    equal-power law sums centred audio into the near channel: +6.02 dB). Out-of-range values are clamped."""
    import numpy as np
    b, tab = ext_rig["b"], ext_rig["tabs"]["gainpan"]
    b.start(401, tab)
    time.sleep(2.5)
    steps = [("g50", 50, 0), ("g200", 200, 0), ("g400", 400, 0), ("neutral", 100, 0), ("panL", 100, -1),
             ("panR", 100, 1), ("end", 100, 0)]
    marks = [("untouched", time.time() * 1000 - 2000)]  # the last 2 s before any gain/pan call
    for name, g, p in steps:
        marks.append((name, time.time() * 1000))  # before the send: the change cannot be heard earlier
        r = ext_route(b, tab, keep_device=True, gain_pct=g, pan=p)
        assert r["t"] == "routed" and r["gain_pct"] == g and r["pan"] == p and r["mixed"] >= 1, r
        assert r["routed"] == 0 and r["media_unadjusted"] == 0, r
        time.sleep(1.2)
    marks.append(("stop", time.time() * 1000))
    r = ext_route(b, tab, keep_device=True, gain_pct=1000, pan=-5)
    assert r["t"] == "routed" and (r["gain_pct"], r["pan"]) == (400, -1), r
    ext_route(b, tab, keep_device=True, gain_pct=100, pan=0)
    time.sleep(0.5)
    b.send({"t": "stop", "stream": 401})
    time.sleep(0.3)
    L, rate, ms0, sbreaks = b.timeline(401, 0)
    R = b.timeline(401, 1)[0]
    assert not sbreaks, sbreaks
    idx = lambda ms: int((ms - ms0) * rate / 1000)
    seg = {}
    for (name, t0), (_, t1) in zip(marks, marks[1:]):
        a, z = idx(t0 + 400), idx(t1)        # 400 ms after the send: delivery, the 50 ms ramp and the latency are past
        assert z - a > rate // 2, (name, a, z)
        seg[name] = (L[a:z], R[a:z])
    db = lambda x: 20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    base = db(seg["untouched"][0])
    rep = {k: (round(db(l) - base, 3), round(db(r) - base, 3) if r.any() else None) for k, (l, r) in seg.items()}
    print(f"untouched {base:.2f} dBFS rms; (L, R) dB vs untouched: {rep}")
    for k, g in (("g50", 0.5), ("g200", 2), ("g400", 4)):
        assert abs(db(seg[k][0]) - base - 20 * math.log10(g)) < 0.1, (k, rep)
    for k in ("untouched", "neutral", "end"):
        assert np.array_equal(seg[k][0], seg[k][1]), f"{k}: L != R at 100 % / pan 0"
        assert abs(db(seg[k][0]) - base) < 0.01, (k, rep)
    assert not seg["panL"][1].any() and not seg["panR"][0].any(), "hard pan left the far channel non-zero"
    assert abs(db(seg["panL"][0]) - base - 6.02) < 0.1 and abs(db(seg["panR"][1]) - base - 6.02) < 0.1, rep
    # clicks: a level step of 0.002 or more breaks the sine recurrence; a 50 ms ramp at these levels stays < 3e-5
    a, z = idx(marks[1][1] - 200), idx(marks[5][1])  # all gain steps, up to the pan section
    hs = holes(b, 401)
    res, brk = sine_breaks(L[a:z], rate, 1000.0, ms0 + a * 1000 / rate, thr=0.002)
    print(f"gain steps: recurrence residual max {float(res.max()):.2e}; breaks {len(brk)}; holes {hs}")
    assert not unflagged(brk, hs), "click at a gain step"
    assert not unflagged(zero_runs(L[a:z], rate, ms0 + a * 1000 / rate), hs), "zeros at a gain step"


def test_live_media_elements_gain_pan_on_blackhole_and_tainted_never_silent(rig, monkeypatch):
    """Row 32 for <audio> played directly, Chromium WITH real audio output. A same-origin element (tone fa) and a
    cross-origin one without CORS (tone fx, served from the second port) start muted; they are unmuted only after
    route_tab put both on BlackHole 16ch (sinkId -> label). Measured on the device:BlackHole 16ch input per tone and
    channel: same-origin 50 % -6.02 dB, 200 % +6.02 dB, pan -1 leaves its right channel silent, back at 100 / 0
    within 0.001 dB of the untouched path. The tainted element is never silent: volume-only (50 % -6.02 dB, 200 %
    unchanged and counted unadjusted, pan ignored), back at neutral within 0.001 dB. Across the first off-neutral
    change (the adoption of the same-origin element) the device signal has no zero run >= 1 ms, no click and no
    dropout. Tones are 40 s long so Chromium's <audio loop> seam (a 65-77 ms hole per loop) stays out of that window."""
    import random
    from earshot import core
    monkeypatch.setenv("EARSHOT_SOCK", rig["sock"])
    d, tmp = rig["d"], rig["tmp"]
    p1, p2 = rig["pages"]
    fa = random.randrange(700, 1400)
    fx = fa + random.randrange(500, 900)
    url = f"http://127.0.0.1:{p1}/media.html?fa={fa}&fx={fx}&xo=http://127.0.0.1:{p2}"
    procs, sids, ps, cdp = [], {}, None, None
    try:
        proc, cdp = launch_browser(chromium_path(), tmp / "profile-media", [
            f"--load-extension={EXT}", f"--disable-extensions-except={EXT}", "--use-fake-ui-for-media-stream"],
            open(tmp / "chromium-media.log", "wb"))
        procs.append(proc)
        point_extension_at(cdp, rig["port"])
        tid = open_tabs(cdp, {"t": url})["t"]
        src = wait_hooked(d, {"t": url})["t"]
        ps = page_session(cdp, tid)
        cdp.call("Browser.grantPermissions", origin=f"http://127.0.0.1:{p1}", permissions=["audioCapture"])
        t0 = time.time()
        r = d("tab_route", tab=src, device_label=BH)
        # the frame warmed enumerateDevices when it first made sound (the first call of a document took 0.6-2.6 s,
        # which timed this reply out); safety does not rest on the reply: the elements stay muted until both sinkIds
        # read BlackHole
        print(f"route reply {r} after {time.time() - t0:.2f} s")
        assert r["ok"] and r["routed"] >= 2, r
        labels = []
        while time.time() < t0 + 30:
            labels = js(cdp, ps, "navigator.mediaDevices.enumerateDevices().then(ds => [a, x].map(e => "
                                 "(ds.find(d => d.kind === 'audiooutput' && d.deviceId === e.sinkId) || {}).label || ''))")
            if all(lb.startswith(BH) for lb in labels):
                break
            time.sleep(0.2)
        print(f"both elements on {BH} after {time.time() - t0:.1f} s")
        assert all(lb.startswith(BH) for lb in labels), f"elements not on {BH} ({labels}): they stay muted"
        js(cdp, ps, "x.play().then(() => true)")  # x waits (paused) for the route: see media.html
        for _ in range(300):
            if js(cdp, ps, "a.currentTime > 0.5 && x.currentTime > 0.5"):
                break
            time.sleep(0.1)
        r = d("open", source=f"device:{BH}", ring_s=30)
        assert r["ok"], r
        sids["bh"] = r["stream_id"]
        js(cdp, ps, "a.muted = false, x.muted = false, true")
        time.sleep(1.0)

        def levels(tag):
            time.sleep(2.5)  # the cut window [t-1, t+1] must lie after the 50 ms ramp / 20 ms dip
            L, rate = snap_window(d, sids, tmp, tag)["bh"]
            R, _ = read_wav(tmp / f"{tag}-bh.wav", 1)
            # median of 100 ms windows: Chromium's <audio loop> seam (every 4 s) moved a whole-window level by 0.02 dB
            w = rate // 10
            med = lambda x, f: sorted(tone_db(x[i:i + w], rate, f) for i in range(0, len(x) - w + 1, w))[len(x) // w // 2]
            return {(f, ch): med(x, f) for f in (fa, fx) for ch, x in (("L", L), ("R", R))}

        lv = {"untouched": levels("untouched")}
        assert lv["untouched"][(fa, "L")] > -40 and lv["untouched"][(fx, "L")] > -40, lv
        replies = {}
        for name, g, p in (("g50", 50, 0), ("g200", 200, 0), ("panL", 100, -1), ("neutral", 100, 0)):
            t_call = time.time()
            replies[name] = core.route_tab(src, gain_pct=g, pan=p)
            if name == "g50":
                t_sw = (t_call, time.time())
            lv[name] = levels(name)
        # The first off-neutral change adopts `a` (createMediaElementSource) while `x` keeps playing directly. Across
        # it the device signal must have no run of exact zeros and no click or dropout (earshot analyze_clip). Before
        # the fix: 43-48 ms of exact zeros on the whole device, clicks at both edges.
        import numpy as np
        r = d("snapshot", stream_id=sids["bh"], from_unix=t_sw[0] - 0.5, to_unix=t_sw[1] + 0.7, out=str(tmp / "switch-bh.wav"))
        assert r["ok"], r
        SL, rate = read_wav(r["path"], 0)
        zr = zero_runs(np.array(SL), rate, 0.0, min_ms=1.0)
        an = core.analyze_clip(r["path"], channels=[0, 1])
        # Per source. Adopted `a` (Web Audio from the switch on): its own envelope may move no faster than its 50 ms
        # linear ramp (2 % of its level per 2 ms) and its angle may not jump (a hole, splice or latency step would).
        e = tone_env(SL, rate, fa)
        n2, lv0 = rate // 500, float(np.abs(e[: rate // 10]).mean())
        a_step = float(np.max(np.abs(np.abs(e[n2:]) - np.abs(e[:-n2])))) / lv0
        a_turn = float(np.degrees(np.max(np.abs(np.angle(e[n2:] / e[:-n2])))))
        # Tainted `x` has only el.volume, which Chromium applies once per output buffer (21.3 ms here, measured): its
        # 6 dB ramp is a staircase of ~1 dB steps (bigger when a busy main thread delays a write). Steps from 1 ms fits.
        blk = rate // 1000
        tt = np.arange(blk) / rate
        xa = []
        for s0 in range(0, len(SL) - blk + 1, blk):
            ph = 2 * np.pi * np.array([fa, fx])[:, None] * (s0 / rate + tt)
            c = np.linalg.lstsq(np.vstack([np.cos(ph), np.sin(ph)]).T, np.asarray(SL[s0:s0 + blk]), rcond=None)[0]
            xa.append(math.hypot(c[1], c[3]))
        xd = 20 * np.log10(np.array(xa[1:]) / np.array(xa[:-1]))
        x_steps = [(k + 1) / 1000 for k in np.nonzero(np.abs(xd) > 0.2)[0]]
        clicks = [ev["at_s"] for ev in an["clicks"]["events"]]
        print(f"switch window {t_sw[1] - t_sw[0] + 1.2:.2f} s: zero runs >= 1 ms {zr}; dropouts {an['dropouts']['count']}; "
              f"adopted {fa} Hz: max change {100 * a_step:.2f} % / 2 ms, max turn {a_turn:.3f} deg / 2 ms; tainted {fx} Hz: "
              f"{len(x_steps)} el.volume steps, largest {float(np.max(np.abs(xd))):.2f} dB; earshot clicks "
              f"{[(round(ev['at_s'], 4), ev['strength']) for ev in an['clicks']['events']]}")
        assert not zr and an["dropouts"]["count"] == 0, (zr, an["dropouts"])
        assert a_step < 0.03 and a_turn < 1.0, f"adopted element not continuous: {a_step:.4f} / 2 ms, {a_turn:.3f} deg"
        assert float(np.max(np.abs(xd))) < 3.0, f"tainted el.volume step {float(np.max(np.abs(xd))):.2f} dB"
        assert all(any(abs(c - x) <= 0.003 for x in x_steps) for c in clicks), (clicks, x_steps)  # none unexplained
        rel = {k: {f"{f}{ch}": round(v[(f, ch)] - lv["untouched"][(f, ch)], 4) for f, ch in v} for k, v in lv.items()}
        print(f"fa {fa} Hz (same-origin), fx {fx} Hz (tainted); dB vs untouched {rel}; replies "
              f"{ {k: (v['media_adjusted'], v['media_volume_only'], v['media_unadjusted']) for k, v in replies.items()} }")
        cnt = lambda k: (replies[k]["media_adjusted"], replies[k]["media_volume_only"], replies[k]["media_unadjusted"])
        assert (cnt("g50"), cnt("g200"), cnt("panL"), cnt("neutral")) == ((1, 1, 0), (1, 1, 1), (1, 1, 1), (1, 0, 0)), replies
        A, X = lambda k, ch: rel[k][f"{fa}{ch}"], lambda k, ch: rel[k][f"{fx}{ch}"]
        assert abs(A("g50", "L") + 6.02) < 0.05 and abs(A("g200", "L") - 6.02) < 0.05, rel
        assert abs(A("panL", "L") - 6.02) < 0.05 and lv["panL"][(fa, "R")] < -130, rel  # equal-power: centre into L
        assert abs(X("g50", "L") + 6.02) < 0.05 and abs(X("g200", "L")) < 0.01 and abs(X("panL", "R")) < 0.01, rel
        for ch in ("L", "R"):
            assert abs(A("neutral", ch)) < 0.001 and abs(X("neutral", ch)) < 0.001, rel
        assert all(lv[k][(fx, "L")] > lv["untouched"][(fx, "L")] - 6.1 for k in lv), "tainted element went silent"
    finally:
        if ps:
            try:
                js(cdp, ps, "a.muted = true, x.muted = true, true")
            except Exception:
                pass
        for sid in sids.values():
            d("close", stream_id=sid)
        stop_procs(procs)

def tone_holes(x, rate, freqs):
    """Per tone: 1 ms blocks where its least-squares amplitude falls under half its median (a cut in that source)."""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    n, t = rate // 1000, np.arange(len(x)) / rate
    A = []
    for s in range(0, len(x) - n + 1, n):
        tt = t[s:s + n]
        M = np.stack([g(2 * np.pi * f * tt) for f in freqs for g in (np.cos, np.sin)], 1)
        c = np.linalg.lstsq(M, x[s:s + n], rcond=None)[0]
        A.append([math.hypot(c[2 * i], c[2 * i + 1]) for i in range(len(freqs))])
    A = np.array(A)
    return {f: [k for k in np.nonzero(A[:, i] < 0.5 * np.median(A[:, i]))[0].tolist()] for i, f in enumerate(freqs)}


def spikes_ms(x, rate):
    """Times (ms from the clip start) of one-sample spikes: absolute second difference > 0.5 (a -8.7 dBFS tone under
    3 kHz stays below 0.05), hits within 2 ms merged."""
    import numpy as np
    d2 = np.abs(np.diff(np.asarray(x, dtype=np.float64), 2))
    out = []
    for i in np.nonzero(d2 > 0.5)[0] + 1:
        if not out or i - out[-1] > rate // 500:
            out.append(int(i))
    return [i * 1000 / rate for i in out]


def tone_env(x, rate, f, ms=10.0):
    """Complex envelope of the tone f: demodulated, Blackman FIR lowpass `ms` long (tones >= 500 Hz away are rejected
    by > 60 dB). A step or hole in that one source shows as a jump of its magnitude or angle."""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    z = x * np.exp(-2j * np.pi * f * np.arange(len(x)) / rate)
    h = np.blackman(int(ms * rate / 1000))
    return np.convolve(z, h / h.sum(), "valid") * 2


# The pre-fix stamping of a captured element (the old hook path), for comparison only: a null-sink context records
# c.captureStream(); each spike's frame is stamped from the context's output timestamp plus (sink latency - its own).
WA_PROBE = """window.waRun = async (ms) => {
  const ctx = new AudioContext({ sinkId: { type: 'none' } });
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([`registerProcessor('sp', class extends
    AudioWorkletProcessor { process(i) { const c = i[0]; if (c && c.length) for (let k = 0; k < c[0].length; k++)
    if (Math.abs(c[0][k]) > 0.2) this.port.postMessage(currentFrame + k); return true; } })`], { type: 'text/javascript' })));
  const s = c.captureStream(), n = new AudioWorkletNode(ctx, 'sp', { numberOfOutputs: 0 }), out = [];
  ctx.createMediaStreamSource(s).connect(n);
  n.port.onmessage = (m) => { const t = ctx.getOutputTimestamp(); out.push(Date.now() - performance.now() + t.performanceTime
    + (m.data / ctx.sampleRate - t.contextTime) * 1000 + (latCtx.outputLatency - ctx.outputLatency) * 1000); };
  await new Promise((r) => setTimeout(r, ms));
  s.getTracks().forEach((t) => t.stop()); await ctx.close(); return out;
}, true"""


def test_live_hook_recording_start_does_not_cut_the_device(rig):
    """Starting a hook-mode recording of a tab whose <audio> plays (on BlackHole 16ch) must not disturb any output.
    The recorder's context only records: its sinkId is {type: 'none'} (no output stream), and no context of the page
    sits on the default device. Measured on device:BlackHole 16ch with the page's tone and a non-Chrome tone
    (earshot-capture play) on the same device: across the recording start no zero run >= 1 ms, no 1 ms block where
    either tone falls under half its level, earshot clicks 0 and dropouts 0; the tab stream carries the page's tone.
    Before (a default 'interactive' context per element on the default device): such a context cut every app on its
    device for 10.7 ms (measured on BlackHole 16ch)."""
    import random
    import numpy as np
    from earshot import core
    d, tmp = rig["d"], rig["tmp"]
    p1, p2 = rig["pages"]
    fa, fh = random.randrange(700, 1300), random.randrange(1700, 2600)
    url = f"http://127.0.0.1:{p1}/media.html?fa={fa}&fx={fa + 600}&xo=http://127.0.0.1:{p2}"
    (tmp / "other-app.wav").write_bytes(wav_bytes(float(fh), secs=40.0))
    procs, sids, ps, cdp = [], {}, None, None
    try:
        proc, cdp = launch_browser(chromium_path(), tmp / "profile-recstart", [
            f"--load-extension={EXT}", f"--disable-extensions-except={EXT}", "--use-fake-ui-for-media-stream"],
            open(tmp / "chromium-recstart.log", "wb"))
        procs.append(proc)
        point_extension_at(cdp, rig["port"])
        tid = open_tabs(cdp, {"t": url})["t"]
        src = wait_hooked(d, {"t": url})["t"]
        ps = page_session(cdp, tid)
        cdp.call("Browser.grantPermissions", origin=f"http://127.0.0.1:{p1}", permissions=["audioCapture"])
        r = d("tab_route", tab=src, device_label=BH)
        assert r["ok"], r
        label, t0 = "", time.time()
        while time.time() < t0 + 30:  # `a` stays muted until its sinkId reads BlackHole
            label = js(cdp, ps, "navigator.mediaDevices.enumerateDevices().then(ds => "
                                "(ds.find(d => d.kind === 'audiooutput' && d.deviceId === a.sinkId) || {}).label || '')")
            if label.startswith(BH):
                break
            time.sleep(0.2)
        assert label.startswith(BH), f"a not on {BH} ({label!r}): it stays muted"
        # the pre-fix reference below reads the sink's output latency from a context of its own on that sink, opened
        # now: a context opening on a sink cuts this browser's other streams there (row 32), so not in a checked window
        js(cdp, ps, "(window.latCtx = new AudioContext({ sinkId: a.sinkId, latencyHint: 'playback' })).resume().then(() => true)")
        r = d("open", source=f"device:{BH}", ring_s=30)
        assert r["ok"], r
        sids["bh"] = r["stream_id"]
        js(cdp, ps, "a.muted = false, true")
        procs.append(subprocess.Popen([str(HELPER), "play", "--device", BH, "--file", str(tmp / "other-app.wav")],
                                      stdout=open(tmp / "play.log", "wb"), stderr=subprocess.STDOUT))
        time.sleep(2.5)
        t_start = time.time()
        r = d("open", source=src, mode="hook", mute=False, ring_s=15)
        assert r["ok"], r
        sids["tab"] = r["stream_id"]
        x, rate = snap_window(d, {"tab": sids["tab"]}, tmp, "rec-tab", secs=1.0)["tab"]
        t_end = time.time()
        assert tone_db(x, rate, fa) > -40, "the recorder got no samples of the page's tone"
        # every AudioContext of the page (the hook's are in a closure): none on the default device, the recorder's silent
        proto = cdp.call("Runtime.evaluate", session=ps, expression="AudioContext.prototype")["result"]["objectId"]
        arr = cdp.call("Runtime.queryObjects", session=ps, prototypeObjectId=proto)["objects"]["objectId"]
        ctxs = cdp.call("Runtime.callFunctionOn", session=ps, objectId=arr, returnByValue=True, functionDeclaration=
                        "function () { return this.map(c => [typeof c.sinkId === 'object' ? 'type:' + c.sinkId.type : "
                        "c.sinkId, c.state]); }")["result"]["value"]
        print(f"page AudioContexts [sinkId, state]: {ctxs}")
        assert sum(s == "type:none" for s, _ in ctxs) == 1, ctxs
        assert all(s != "" for s, _ in ctxs), f"a context on the default device: {ctxs}"
        r = d("snapshot", stream_id=sids["bh"], from_unix=t_start - 0.5, to_unix=t_end + 0.5, out=str(tmp / "recstart-bh.wav"))
        assert r["ok"], r
        L, rate = read_wav(r["path"], 0)
        zr = zero_runs(np.array(L), rate, 0.0)
        th = tone_holes(L, rate, [fa, fh])
        an = core.analyze_clip(r["path"], channels=[0, 1])
        print(f"recording start, {t_end - t_start + 1:.2f} s on {BH}: zero runs {zr}; tone holes (1 ms blocks) {th}; "
              f"clicks {an['clicks']['count']} {an['clicks']['events'][:3]}; dropouts {an['dropouts']['count']}")
        assert not zr and not th[fa] and not th[fh], (zr, th)
        assert an["clicks"]["count"] == 0 and an["dropouts"]["count"] == 0, (an["clicks"], an["dropouts"])
        # timing: `c` (a spike every 0.25 s, on BlackHole 16ch too) is recorded through the hook's silent-sink context;
        # its spikes must sit at the same wall time in the tab clip as on the device (time_reference 'presentation')
        lab = js(cdp, ps, "navigator.mediaDevices.enumerateDevices().then(ds => "
                          "(ds.find(d => d.kind === 'audiooutput' && d.deviceId === c.sinkId) || {}).label || '')")
        assert lab.startswith(BH), f"c not on {BH} ({lab!r}): it stays muted"
        js(cdp, ps, "c.muted = false, c.play().then(() => true)")
        time.sleep(1.5)
        clips = snap_window(d, sids, tmp, "timing", secs=1.0)
        st, sd = spikes_ms(clips["tab"][0], clips["tab"][1]), spikes_ms(clips["bh"][0], clips["bh"][1])
        pairs = [min((t - b for t in st), key=abs) for b in sd]
        print(f"spikes: tab {[round(v, 1) for v in st]} ms, device {[round(v, 1) for v in sd]} ms; "
              f"tab - device {[round(p, 2) for p in pairs]} ms")
        assert len(sd) >= 3 and len(st) >= 3, (st, sd)
        # Pre-fix reference: the old path (Web Audio through a null-sink context, stamped from its clock plus the sink's
        # output latency), started 3 times beside the recording. Chromium sets the captureStream -> Web Audio delay at
        # each start, invisible to the page: its offsets fall in two modes about 17 ms apart. Printed to show which
        # modes this run drew; the hook now reads the track itself (MediaStreamTrackProcessor), which has no such delay.
        js(cdp, ps, WA_PROBE)
        pre = []
        for _ in range(3):
            stamps = js(cdp, ps, "waRun(700)")
            t1 = time.time() + 0.3
            while (next(q for q in d("streams")["streams"] if q["stream_id"] == sids["bh"]).get("last_write_unix") or 0) < t1:
                time.sleep(0.1)
            r = d("snapshot", stream_id=sids["bh"], from_unix=t1 - 2.0, to_unix=t1, out=str(tmp / "pre-bh.wav"))
            assert r["ok"], r
            dev = [r["start_unix"] * 1000 + v for v in spikes_ms(*read_wav(r["path"], 0))]
            off = [min((s - u for u in dev), key=abs) for s in stamps]
            pre.append(round(sorted(off)[len(off) // 2], 2) if off else None)
        print(f"pre-fix (Web Audio) offsets of 3 starts, median ms: {pre}")
        # Measured before (Web Audio path): +0.6..+4.0 ms, or +19.6..+20.4 ms in about 1 start of 4
        assert all(TIMING_LO_MS <= p <= TIMING_HI_MS for p in pairs), f"hook media clip stamped {pairs} ms off the heard time"
    finally:
        if ps:
            try:
                js(cdp, ps, "a.muted = true, c.muted = true, true")
            except Exception:
                pass
        for sid in sids.values():
            d("close", stream_id=sid)
        stop_procs(procs)


def test_route_tab_validates_and_keeps_device_for_mix_only_calls(monkeypatch):
    """core.route_tab (MCP route_tab / CLI route-tab): out-of-range or NaN gain_pct / pan is refused before anything
    is sent; a call with only gain / pan / forget / list keeps the device; a bare call still resets it."""
    from earshot import core
    sent = []
    monkeypatch.setattr(core, "_d", lambda cmd, **kw: sent.append(kw) or {"ok": True})
    for kw in ({"gain_pct": 401}, {"gain_pct": -1}, {"pan": 1.5}, {"pan": float("nan")}, {"remember": True}):
        with pytest.raises(ValueError):
            core.route_tab("tab:x:1", **kw)
    assert not sent
    core.route_tab("tab:x:1", gain_pct=250, pan=-0.5)
    core.route_tab("tab:x:1")
    core.route_tab("tab:x:1", "BlackHole 16ch", gain_pct=100, remember=True)
    core.route_tab("tab:x:1", forget=True)
    assert [(k["keep_device"], k["gain_pct"], k["pan"], k["remember"], k["forget"]) for k in sent] == [
        (True, 250, -0.5, False, False), (False, None, None, False, False), (False, 100, None, True, False),
        (True, None, None, False, True)], sent


def test_live_route_tab_gain_pan_reach_the_extension_through_the_daemon(rig, monkeypatch):
    """gain_pct / pan / list go Python core -> daemon tab_route -> tab bridge -> extension and come back (core raises
    on a daemon error, so a returned dict is a success)."""
    from earshot import core
    monkeypatch.setenv("EARSHOT_SOCK", rig["sock"])
    src = rig["tabs"]["a"]
    try:
        r = core.route_tab(src, gain_pct=200, pan=0.5)
        assert r["gain_pct"] == 200 and r["pan"] == 0.5 and r["mixed"] >= 1 and r["routed"] == 0, r
        r = core.route_tab(src, list_saved=True)
        assert isinstance(r["saved"], dict) and "frames" not in r, r
    finally:
        r = core.route_tab(src, gain_pct=100, pan=0)
    assert (r["gain_pct"], r["pan"]) == (100, 0), r


def test_live_saved_device_per_origin_routes_new_tabs_and_forget_clears(rig, monkeypatch):
    """Row 33 (AudioPick-style saved device per origin). Chromium with real audio output; every page starts at gain 0
    and is raised only after its AudioContext is seen on BlackHole 16ch, so nothing reaches the speakers. Page 1:
    route_tab BlackHole 16ch remember=true. Page 2 of the same origin, opened afterwards with no route_tab call:
    its AudioContext sits on BlackHole 16ch and its tone (random frequency: the device is shared) is captured on
    device:BlackHole 16ch. After forget=true, page 3 of that origin stays on the default device (and silent)."""
    import random
    from earshot import core
    monkeypatch.setenv("EARSHOT_SOCK", rig["sock"])
    d, tmp = rig["d"], rig["tmp"]
    origin = f"http://127.0.0.1:{rig['pages'][0]}"
    F = float(random.randint(1100, 1900))
    urls = {k: f"{origin}/tone.html?f={f:g}&g=0&page={k}" for k, f in (("p1", 700.0), ("p2", F), ("p3", 800.0))}
    sink = ("navigator.mediaDevices.enumerateDevices().then(ds => "
            "(ds.find(x => x.kind === 'audiooutput' && x.deviceId === ctx.sinkId) || {}).label || '')")
    procs, sid, src1 = [], None, None
    try:
        proc, cdp = launch_browser(chromium_path(), tmp / "profile-pref", [
            f"--load-extension={EXT}", f"--disable-extensions-except={EXT}", "--use-fake-ui-for-media-stream"],
            open(tmp / "chromium-pref.log", "wb"))
        procs.append(proc)
        point_extension_at(cdp, rig["port"])
        cdp.call("Browser.grantPermissions", origin=origin, permissions=["audioCapture"])  # labels; no mic opened
        open_tabs(cdp, {"p1": urls["p1"]})
        src1 = wait_hooked(d, {"p1": urls["p1"]})["p1"]
        r = core.route_tab(src1, BH, remember=True)
        assert r["remembered"] == BH and r["origin"] == origin and r["routed"] >= 1, r
        assert core.route_tab(src1, list_saved=True)["saved"].get(origin) == BH

        ps2 = page_session(cdp, open_tabs(cdp, {"p2": urls["p2"]})["p2"])
        deadline, label = time.time() + 10, ""
        while time.time() < deadline and not label.startswith(BH):
            label = js(cdp, ps2, sink)
            time.sleep(0.2)
        assert label.startswith(BH), f"page 2 not on the saved device (sinkId label {label!r}): gain stays 0"
        r = d("open", source=f"device:{BH}", ring_s=30)
        assert r["ok"], r
        sid = r["stream_id"]
        js(cdp, ps2, "g.gain.value = 0.05, true")
        time.sleep(1.0)
        x, rate = snap_window(d, {"bh": sid}, tmp, "pref")["bh"]
        js(cdp, ps2, "g.gain.value = 0, true")
        lvl, other = tone_db(x, rate, F), tone_db(x, rate, F + 137)
        print(f"page 2 tone {F:g} Hz on {BH}: {lvl:.1f} dB (off-frequency {other:.1f} dB)")
        assert lvl > -60 and lvl - other > 30, (lvl, other)

        r = core.route_tab(src1, forget=True)
        assert r["forgot"] and origin not in core.route_tab(src1, list_saved=True)["saved"], r
        ps3 = page_session(cdp, open_tabs(cdp, {"p3": urls["p3"]})["p3"])
        time.sleep(2.0)
        assert js(cdp, ps3, "ctx.sinkId") == "", "page 3 was routed after forget"
    finally:
        if sid is not None:
            d("close", stream_id=sid)
        if src1:
            core.route_tab(src1, forget=True)
        stop_procs(procs)


# ---- offline: the real Mix class of extension/offscreen.js under simulated clocks (node, no browser, no audio) ----
MIX_SIM = r"""
const vm = require('vm'), fs = require('fs');
const P = JSON.parse(fs.readFileSync(0, 'utf8'));
const src = fs.readFileSync(process.argv[2], 'utf8');
let now = 1000; const UNIX = 1.7e12;
const sb = { performance: { now: () => now }, Date: { now: () => Math.floor(UNIX + now) },
  AudioContext: class { constructor() { this.sampleRate = 48000; } } };
vm.createContext(sb);
vm.runInContext(src.slice(0, src.indexOf('\nfunction frame(')) + '\nglobalThis.Mix = Mix;', sb);
let seed = 12345; const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
const RATE = 48000, N = 2048, M = 2 ** 20;
const enc = (F) => 0.25 + (F % M) / 2 ** 22;   // every sample names its own source frame (exact in float32)
const mix = new sb.Mix(RATE);
const out = { losses: [], fresh: [], clock: [], disc: 0, maxJumpSamples: 0, errs: [], emitted: 0 };
if (P.direct) {   // explicit add() calls: [key, rate, ms_offset, f0, n]
  for (const [key, rate, dms, f0, n] of P.direct) {
    const l = new Float32Array(n).fill(0.1); mix.add(key, rate, UNIX + now + dms, f0, l, l, { path: 'worklet', latency_ms: 10 }, 0);
  }
  out.losses = mix.loss; console.log(JSON.stringify(out)); process.exit(0);
}
const S = P.sources.map((s, i) => ({ ...s, rs: s.rate * (1 + (s.ppm || 0) * 1e-6), k: 0, t0: now + 50 + 7 * i, lastArr: 0, latF: Infinity }));
const lat = (s, F) => (F >= s.latF ? s.lat_to : s.lat);
const heard = (s, F) => s.t0 + F / s.rs * 1000 + lat(s, F);  // host ms at which source frame F is heard
let nextTake = now + 40, prevF = null, prevEnd = null;
const end = 1000 + P.secs * 1000;
while (now < end) {
  let si = -1, ta = Infinity;
  for (let i = 0; i < S.length; i++) {
    const s = S[i], ready = s.t0 + (s.k + 1) * N / s.rs * 1000;
    const arr = Math.max(s.lastArr, ready + rnd() * (P.jitter_ms || 0));
    s.next = arr; if (arr < ta) { ta = arr; si = i; }
  }
  if (ta <= nextTake) {
    const s = S[si]; now = ta; s.lastArr = ta;
    const f0 = s.k * N;
    if (s.lat_at != null && s.latF === Infinity && now >= 1000 + s.lat_at * 1000) s.latF = f0;
    const ms = UNIX + heard(s, f0) + (rnd() - 0.5) * (P.stamp_jitter_ms || 0);
    const l = new Float32Array(N); if (si === 0) for (let j = 0; j < N; j++) l[j] = enc(f0 + j);
    mix.add(s.key, s.rate, ms, f0, l, l, { path: 'worklet', latency_ms: lat(s, f0), channels: s.channels || 2 }, 0);
    s.k++;
  } else {
    now = nextTake; nextTake += 40;
    const o = mix.take();
    out.losses.push(...mix.loss); out.fresh.push(...mix.fresh); out.clock.push(...(mix.clock || []));
    mix.loss = []; mix.fresh = []; if (mix.clock) mix.clock = [];
    if (!o) continue;
    if (prevEnd !== null) out.maxJumpSamples = Math.max(out.maxJumpSamples, Math.abs(o.ms - prevEnd) * RATE / 1000);
    prevEnd = o.ms + o.l.length * 1000 / RATE;
    for (let j = 0; j < o.l.length; j++) {
      const v = o.l[j]; if (v === 0) continue;
      const fm = Math.round((v - 0.25) * 2 ** 22);
      let F = fm;
      if (prevF !== null) { const d = (((fm - (prevF + 1)) % M) + M + M / 2) % M - M / 2; F = prevF + 1 + d; if (d !== 0) out.disc++; }
      prevF = F; out.emitted++;
      const t = (now - 1000) / 1000, err = o.ms + j * 1000 / RATE - (UNIX + heard(S[0], F));
      if (j === 0) out.errs.push([t, err]);
    }
  }
}
console.log(JSON.stringify(out));
"""


def mix_sim(**p):
    if not shutil.which("node"):
        pytest.fail("node is required for the offline extension tests")
    d = Path(tempfile.mkdtemp(prefix="earshot-mixsim-"))
    (d / "sim.js").write_text(MIX_SIM)
    r = subprocess.run(["node", str(d / "sim.js"), str(EXT / "offscreen.js")], input=json.dumps(p),
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.parametrize("ppm", [200, -200])
def test_mix_drift_200ppm_10min_is_tracked_in_stamps_not_samples(ppm):
    """Page audio clock off the host clock by +-200 ppm for 10 min (30 ms arrival jitter, 1 ms stamp jitter). The
    audio must stay verbatim (no sample dropped or repeated, no loss), the stream stamps continuous (< 1 frame jump,
    the daemon's continuity rule), and every stamp within 2 ms of when that sample was heard. Before the drift
    tracker the stamps ran 120 ms off by the end with nothing reported."""
    r = mix_sim(secs=600, jitter_ms=30, stamp_jitter_ms=1, sources=[{"key": "0:1", "rate": 48000, "ppm": ppm, "lat": 10}])
    late = [e for t, e in r["errs"] if t > 30]
    worst = max(abs(e) for e in late)
    print(f"{ppm:+d} ppm: worst stamp error after 30 s {worst:.2f} ms, end {late[-1]:+.2f} ms, "
          f"max stamp jump {r['maxJumpSamples']:.3f} samples, losses {len(r['losses'])}, clock {r['clock'][-1:]}")
    assert r["disc"] == 0 and r["losses"] == [] and r["emitted"] > 590 * 48000
    assert r["maxJumpSamples"] < 1.0
    assert worst < 2.0, worst
    assert r["clock"] and abs(r["clock"][-1]["drift_ppm"] - ppm) < 10, r["clock"][-1:]


def test_mix_latency_change_restamps_and_reannounces():
    """Output latency 10 -> 30 ms at 60 s (setSinkId / route_tab): the samples stay continuous, the stamps follow
    the new latency within a second (one metadata step, said as one zero-loss 'reanchor' the width of the step, as
    for a wall-clock step), and a 'source' update carries the re-measured latency."""
    r = mix_sim(secs=90, jitter_ms=30, stamp_jitter_ms=1,
                sources=[{"key": "0:1", "rate": 48000, "lat": 10, "lat_at": 60, "lat_to": 30}])
    after = [abs(e) for t, e in r["errs"] if t > 61.5]
    print(f"after the change: worst stamp error {max(after):.2f} ms; losses {r['losses']}; source msgs {r['fresh']}")
    assert r["disc"] == 0
    (ra,) = r["losses"]
    assert ra["kind"] == "reanchor" and ra["scope"] == "stream" and abs(ra["to_ms"] - ra["from_ms"] - 20) < 2, ra
    assert 1.7e12 + 60500 <= ra["from_ms"] <= 1.7e12 + 61500, ra  # change at host 61 s, emitted ~delay later
    assert max(after) < 2.0
    upd = [m for m in r["fresh"] if m.get("update") == "latency"]
    assert upd and upd[-1]["latency_ms"] == 30 and upd[-1]["previous_latency_ms"] == 10, r["fresh"]


def test_mix_other_rate_source_is_source_scoped_with_remedy():
    """A context at 44.1 kHz in a 48 kHz hook stream (created after the stream opened) is omitted, not resampled.
    Its loss is scope 'source' (the mix itself stays continuous), names the source, and its 'source' message
    carries a warning with the remedy (reopen the stream). The 48 kHz source loses nothing."""
    r = mix_sim(secs=5, jitter_ms=5, sources=[{"key": "0:1", "rate": 48000, "lat": 10},
                                              {"key": "0:2", "rate": 44100, "lat": 10, "channels": 6}])
    assert r["losses"] and all(x["scope"] == "source" and x["source"] == "0:2" and x["cause"] == "rate" for x in r["losses"]), r["losses"][:3]
    assert sum(x["to_ms"] - x["from_ms"] for x in r["losses"]) > 4000
    b = next(m for m in r["fresh"] if m["src"] == "0:2")
    assert b["omitted"] == "rate" and "reopen" in b["warning"].lower(), b
    assert b["channels"] == 6 and b["downmixed_from"] == 6, b
    a = next(m for m in r["fresh"] if m["src"] == "0:1")
    assert a["channels"] == 2 and a["downmixed_from"] is None and "omitted" not in a, a
    assert r["disc"] == 0


def test_mix_reanchor_backwards_marks_the_join_not_the_earlier_audio():
    """A source whose f0 jumps while its new stamp lies 20 ms inside audio it already placed: the new chunk is placed
    after its own audio (never over it). The span before the join holds the source's real earlier audio, so the
    reported reanchor is the join point (zero width), not that 20 ms."""
    n = 2048
    r = mix_sim(direct=[["0:1", 48000, 300, 0, n], ["0:1", 48000, 320, 10000, n]])
    ra = [x for x in r["losses"] if x["kind"] == "reanchor"]
    assert len(ra) == 1 and ra[0]["to_ms"] - ra[0]["from_ms"] < 1000 / 48000, ra


def test_mix_late_join_is_a_source_loss_of_the_unrecorded_frames():
    """Hook parity with tabtap late_join: a source whose frame 0 was heard after the stream opened but whose first
    chunk starts at frame 4800 (recorder ready 100 ms late) joins mid-waveform. Its 100 ms are a scope 'source' loss,
    cause 'late_join', ending at the join (analysis masks that edge). A source already running before the stream
    opened (frame 0 heard 10 s earlier) and one recorded from frame 0 lose nothing."""
    n = 2048
    r = mix_sim(direct=[["0:1", 48000, 300, 0, n], ["0:2", 48000, 400, 4800, n], ["0:3", 48000, 300, 480000, n]])
    lj = [x for x in r["losses"] if x.get("cause") == "late_join"]
    assert len(lj) == 1 and lj[0]["source"] == "0:2" and lj[0]["scope"] == "source" and lj[0]["kind"] == "late", r["losses"]
    assert abs(lj[0]["to_ms"] - lj[0]["from_ms"] - 100) < 1e-6 and abs(lj[0]["to_ms"] - (1.7e12 + 1400)) < 2, lj
    assert len(r["losses"]) == 1, r["losses"]


# ---- offline: extension/hook.js in node with a mocked Web Audio / DOM (no browser, no audio) ----
HOOK_SIM = r"""
const vm = require('vm'), fs = require('fs');
let now = 5000; const UNIX = 1.7e12, RATE = 48000;
const timers = [], nodes = [], pcm = [], vol = [], gains = [], routed = [], els = [], mes = [], ctxs = [], mesNodes = [];
let port2 = null;
class Port { constructor() { this.other = null; this.onmessage = null; }
  postMessage(m) { const o = this.other; queueMicrotask(() => o.onmessage && o.onmessage({ data: m })); } }
class MessageChannel { constructor() { this.port1 = new Port(); this.port2 = new Port(); this.port1.other = this.port2; this.port2.other = this.port1; } }
class AudioNode { connect(d) { this.conn = (this.conn || 0) + 1; return d; } disconnect() { this.disc = (this.disc || 0) + 1; } }
class AudioDestinationNode extends AudioNode { constructor(c) { super(); this.context = c; this.channelCount = 2; } }
class ChannelSplitterNode extends AudioNode {} class ChannelMergerNode extends AudioNode {}
class GainNode extends AudioNode { constructor(c, o = {}) { super(); gains.push(this); this.gain = { value: o.gain ?? 1, cancelScheduledValues() {}, setValueAtTime() {}, linearRampToValueAtTime(v) { this.value = v; } }; } }
class AudioWorkletNode extends AudioNode { constructor() { super(); this.port = { postMessage() {}, onmessage: null }; nodes.push(this); } }
// Render clock = host clock. Frame F renders at born + F/RATE and is heard lat later. After setSinkId,
// getOutputTimestamp().contextTime restarts near 0 while currentTime keeps counting (measured, Chromium 139).
class AudioContext {
  constructor(o = {}) { this.sampleRate = RATE; this.state = 'running'; this.destination = new AudioDestinationNode(this); this.sinkId = o.sinkId ?? ''; this.hint = o.latencyHint; ctxs.push(this);
    this.audioWorklet = { addModule: async () => {} }; this.born = now; this.lat = 0.01; this.ctOff = 0; }
  get currentTime() { return (now - this.born) / 1000; }
  get outputLatency() { return this.lat; } get baseLatency() { return 0; }
  getOutputTimestamp() { return { contextTime: this.currentTime - this.lat - this.ctOff, performanceTime: now }; }
  setSinkId(id) { this.ctOff = this.currentTime - 0.49; this.sinkId = id; return Promise.resolve(); }
  createMediaStreamSource() { return new AudioNode(); }
  createMediaElementSource(el) { mes.push(el); const n = new AudioNode(); mesNodes.push(n); return n; }
  addEventListener() {} resume() { return Promise.resolve(); } close() { this.state = 'closed'; return Promise.resolve(); }
}
class HTMLMediaElement { play() { return Promise.resolve(); } }
class Media extends HTMLMediaElement {
  constructor() { super(); this._v = 1; this.muted = false; this.paused = false; this.sinkId = ''; this.trace = []; }
  get volume() { return this._v; } set volume(v) { this._v = v; vol.push([v, this.muted]); this.trace.push(v); }
  addEventListener(t, f) { ((this.ls ||= {})[t] ||= []).push(f); }
  fire(t) { for (const f of (this.ls || {})[t] || []) f(); }
  // Chromium's captureStream throws for cross-origin data without CORS (and EME): the hook's taint probe
  captureStream() { if (this.tainted) throw new Error('SecurityError: cross-origin data');
    return { getAudioTracks: () => [{ getSettings: () => ({ channelCount: 6 }) }], getTracks: () => [], addEventListener() {} }; }
}
class MediaDevices { enumerateDevices() { return Promise.resolve([{ kind: 'audiooutput', label: 'Dev A', deviceId: 'a' }, { kind: 'audiooutput', label: 'Dev B', deviceId: 'b' }]); } }
const win = { AudioContext, MediaDevices, addEventListener() {}, removeEventListener() {},
  dispatchEvent(e) { if (e.type === 'earshot-port') { port2 = e.ports[0]; port2.onmessage = (m) => { if (m.data.t === 'pcm') pcm.push(m.data); else if (m.data.t === 'routed') routed.push(m.data); }; } } };
const sb = { window: win, AudioNode, AudioDestinationNode, GainNode, ChannelSplitterNode, ChannelMergerNode, AudioWorkletNode, AudioContext, MessageChannel,
  OfflineAudioContext: class {}, HTMLMediaElement, MessageEvent: class { constructor(t, o) { this.type = t; this.ports = o.ports; } },
  Event: class { constructor(t) { this.type = t; } }, performance: { now: () => now }, Date: { now: () => Math.floor(UNIX + now) },
  document: { addEventListener() {}, querySelectorAll: () => els, querySelector: () => els[0] || null }, MediaDevices,
  navigator: { mediaDevices: new MediaDevices() }, MutationObserver: class { observe() {} disconnect() {} },
  URL: { createObjectURL: () => 'blob:x' }, Blob: class {}, setTimeout: (f) => timers.push(f), queueMicrotask, Promise, console };
vm.createContext(sb);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), sb);
const flush = () => new Promise((r) => setImmediate(r));
// adoption context lifetime, element release and re-take (run after the gain steps, tab at 50 %)
async function life(cl, tn) {
  const pb = () => ctxs.filter((c) => c.hint === 'playback').map((c) => [c.sinkId, c.state]);
  const out = { start: pb() };
  const s = mesNodes[0], d0 = s.disc || 0, c0 = s.conn || 0;
  cl.fire('ended'); tn.fire('ended');
  out.ended = { disconnected: (s.disc || 0) - d0, taintedVolume: tn.volume };
  cl.fire('play'); out.replayed = { reconnected: (s.conn || 0) - c0 };
  const c2 = new Media(); els.push(c2); HTMLMediaElement.prototype.play.call(c2); c2.fire('playing'); await pump(400);
  out.second = { mes: mes.length, pb: pb() };            // a second element shares the context
  port2.postMessage({ t: 'route', label: 'Dev A' }); await pump(400); out.routeA = pb();
  port2.postMessage({ t: 'route', label: 'Dev B' }); await pump(400); out.routeB = pb();
  port2.postMessage({ t: 'route', keep: true, gain_pct: 100, pan: 0 }); await pump(400); out.neutral = pb();
  port2.postMessage({ t: 'stop' }); await pump(50); out.stop = pb();
  return out;
}
const pump = async (ms) => { for (let i = 0; i < ms; i++) { now += 1; for (const f of timers.splice(0)) f(); await flush(); } };
const feed = async (w, f0) => { w.port.onmessage({ data: { f0, l: new Float32Array(2048), r: new Float32Array(2048) } }); await flush(); };
(async () => {
  const ctx = new AudioContext();
  new AudioNode().connect(ctx.destination);           // the page's graph: creates the bus
  port2.postMessage({ t: 'start', mute: true }); await flush(); await flush();
  const w = nodes[0];
  now += 2040; await feed(w, Math.round(ctx.currentTime * RATE));
  ctx.destination.channelCount = 6;                    // a 5.1 graph
  now += 2048 / RATE * 1000; await feed(w, pcm[0].f0 + 2048);
  await ctx.setSinkId('dev'); await flush();
  now += 2048 / RATE * 1000; await feed(w, pcm[0].f0 + 4096);
  const el = new Media();
  HTMLMediaElement.prototype.play.call(el); await flush();
  const muteTrace = vol.splice(0); const mutedAfterCall = el.muted;
  await pump(30);
  muteTrace.push(...vol.splice(0));
  const wm = nodes[1]; await feed(wm, 0);
  port2.postMessage({ t: 'stop' }); await flush();
  const unmuteTrace = vol.splice(0); await pump(30); unmuteTrace.push(...vol.splice(0));
  // tab gain/pan matrix of the first bus: gains are node, out, then ll, rl, lr, rr
  const m = () => gains.slice(2, 6).map((x) => x.gain.value), mix = [m()];
  for (const [g, p] of [[1000, -5], [50, 1], [100, 0], ['x', null]]) {
    port2.postMessage({ t: 'route', keep: true, gain_pct: g, pan: p }); await flush(); await flush(); mix.push(m());
  }
  // row 32 for media elements played directly: one same-origin, one tainted (cross-origin without CORS)
  const routed0 = routed.splice(0), cl = new Media(), tn = new Media(); tn.tainted = true; els.push(cl, tn);
  const media = [];
  for (const [g, p] of [[50, 0], [200, -1], [100, 0], [50, 0]]) {
    port2.postMessage({ t: 'route', keep: true, gain_pct: g, pan: p }); await pump(400);
    const r = routed[routed.length - 1];
    media.push({ counts: [r.media_adjusted, r.media_volume_only, r.media_unadjusted], clean: cl.volume, tainted: tn.volume,
      mes: mes.map((x) => (x === cl ? 'clean' : 'tainted')) });
  }
  console.log(JSON.stringify({ pcm: pcm.map((m) => ({ ms: m.ms, f0: m.f0, ch: m.ch, src: m.src })), mutedAfterCall,
    muteTrace, unmuteTrace, final: { muted: el.muted, volume: el.volume }, mix, routed: routed0, media, cleanTrace: cl.trace, life: await life(cl, tn) }));
})();
"""


def hook_sim():
    if not shutil.which("node"):
        pytest.fail("node is required for the offline extension tests")
    d = Path(tempfile.mkdtemp(prefix="earshot-hooksim-"))
    (d / "sim.js").write_text(HOOK_SIM)
    r = subprocess.run(["node", str(d / "sim.js"), str(EXT / "hook.js")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# Hook <audio>/<video> track reading (MediaStreamTrackProcessor) under simulated clocks: host (mach) = performance +
# PH. Chunk j is rendered at perf r_j, stamped host - D (Chromium: Now() - delay) and heard at r_j + D. Run with and
# without the wall-minus-host pair k in 'start' (no k: the Web Audio fallback, no processor).
MSTP_SIM = HOOK_SIM.split("const flush =")[0] + r"""
const PH = 7e6, D = 40, K = UNIX - PH, procs = [], q = [], wait = [];
sb.performance.now = () => (now += 0.001); // uoEdge() spins until Date.now() steps
win.MediaStreamTrackProcessor = sb.MediaStreamTrackProcessor = class { constructor() { procs.push(this);
  this.readable = { getReader: () => ({ read: () => (q.length ? Promise.resolve(q.shift()) : new Promise((r) => wait.push(r))),
    cancel: async () => {} }) }; } };
class Media2 extends Media { captureStream() { return { getAudioTracks: () => [{ getSettings: () => ({ channelCount: 2 }) }],
  getTracks: () => [], addEventListener() {} }; } }
const give = (ts) => { const ad = { timestamp: ts, numberOfFrames: 1024, sampleRate: RATE, numberOfChannels: 2, copyTo() {}, close() {} };
  const x = { value: ad, done: false }; if (wait.length) wait.shift()(x); else q.push(x); };
const tick = () => new Promise((r) => setImmediate(r));
(async () => {
  port2.postMessage({ t: 'start', mute: false, k: process.argv[3] === 'k' ? K : null }); await tick(); await tick();
  const el = new Media2(); HTMLMediaElement.prototype.play.call(el); await tick();
  const heard = [], sc = process.argv[4] || '';
  for (let j = 0; j < (sc ? 14 : 8); j++) {
    const r = 6000 + j * 1024 / RATE * 1000; now = r + (j === 2 ? 30 : 0); // chunk 2 read late (a busy main thread)
    // glitch: chunk 5 alone stamped D late (lag 0; measured under load, both elements at once), its audio not moved;
    // dchange: from chunk 5 the output delay is 20 ms (another sink) and stays; glitch0: the FIRST chunk is the bad one
    const Dj = sc === 'dchange' && j >= 5 ? 20 : D, st = (sc === 'glitch' && j === 5) || (sc === 'glitch0' && j === 0) ? r + PH : r + PH - Dj;
    give(st * 1000); heard.push(r + Dj + UNIX); await tick(); await tick();
  }
  console.log(JSON.stringify({ procs: procs.length, worklets: nodes.length, pcm: pcm.map((m) => ({ ms: m.ms, f0: m.f0, path: m.path, lat: m.lat })), heard }));
})();
"""


def mstp_sim(k, scenario=""):
    d = Path(tempfile.mkdtemp(prefix="earshot-hooksim-"))
    (d / "sim.js").write_text(MSTP_SIM)
    r = subprocess.run(["node", str(d / "sim.js"), str(EXT / "hook.js"), "k" if k else "-", scenario], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_hook_media_track_stamps_are_heard_time_and_need_the_clock_pair():
    """With k (daemon's wall minus host clock, sent fresh at start or frame-hello): the element's track is read
    directly and each chunk is stamped heard = stamp + 2 D, D the smallest read lag (one chunk read 30 ms late does
    not move it), f0 contiguous; within Date.now's 1 ms floor. Without k: no processor, the Web Audio path."""
    o = mstp_sim(True)
    errs = [m["ms"] - h for m, h in zip(o["pcm"], o["heard"])]
    print("stamp - heard ms", [round(e, 3) for e in errs], "lat", {m["lat"] for m in o["pcm"]})
    assert o["procs"] == 1 and len(o["pcm"]) == 8 and all(m["path"] == "mstp" for m in o["pcm"]), o
    assert all(-1.01 <= e <= 0.01 for e in errs), errs
    assert [m["f0"] for m in o["pcm"]] == [1024 * j for j in range(8)], o["pcm"]
    n = mstp_sim(False)
    assert n["procs"] == 0 and n["worklets"] == 1 and not n["pcm"], n


def test_hook_media_track_one_bad_stamp_moves_neither_time_nor_samples():
    """Measured live under load (load average 200-300): one AudioData stamped about D late (read lag ~0 ms instead of
    ~41.5 ms) on every element of the sink at once, then back to cadence. Before: a plain minimum of the lags took it as
    D for 64 chunks (every stamp 2 D = 85 ms early; the live timing test read -86.4 ms) and its stamp jump moved f0
    forward and back (two mixer re-anchors). Now: every chunk within 1 ms of its heard time, f0 contiguous. A real
    change of D (20 ms from chunk 5 on, as after setSinkId) is followed: stamps right again from chunk 7 (its 3rd chunk)."""
    o = mstp_sim(True, "glitch")
    errs = [m["ms"] - h for m, h in zip(o["pcm"], o["heard"])]
    print("glitch: stamp - heard ms", [round(e, 3) for e in errs], "lat", sorted({m["lat"] for m in o["pcm"]}))
    assert len(o["pcm"]) == 14 and all(-1.01 <= e <= 0.01 for e in errs), errs
    assert [m["f0"] for m in o["pcm"]] == [1024 * j for j in range(14)], o["pcm"]
    c = mstp_sim(True, "dchange")
    errs = [m["ms"] - h for m, h in zip(c["pcm"], c["heard"])]
    print("dchange: stamp - heard ms", [round(e, 3) for e in errs])
    assert len(c["pcm"]) == 14 and all(-1.01 <= e <= 0.01 for e in errs[7:]), errs
    # the bad stamp on the very first chunk: before, the start check read D ~0 and sent the element to the Web Audio
    # path for the whole recording (its +17..20 ms mode; the live test read +21.07 ms)
    g = mstp_sim(True, "glitch0")
    errs = [m["ms"] - h for m, h in zip(g["pcm"], g["heard"])]
    print("glitch0: stamp - heard ms", [round(e, 3) for e in errs], {m["path"] for m in g["pcm"]})
    assert len(g["pcm"]) == 14 and all(m["path"] == "mstp" for m in g["pcm"]), g
    assert all(-1.01 <= e <= 0.01 for e in errs), errs
    assert [m["f0"] for m in g["pcm"]] == [1024 * j for j in range(14)], g["pcm"]


SW_SIM = r"""
const vm = require('vm'), fs = require('fs');
let K = 1.23e12; const listeners = [], asked = [];
const stub = () => new Proxy(function () {}, { get: (t, k) => (k === 'then' ? undefined : stub()), apply: () => Promise.resolve() });
const store = { active: { 7: { tab: 3, mode: 'hook', mute: true } } };
const chrome = stub();
const sb = { chrome: new Proxy({}, { get: (t, k) => ({
  runtime: new Proxy({}, { get: (t2, k2) => (k2 === 'onMessage' ? { addListener: (f) => listeners.push(f) }
    : k2 === 'sendMessage' ? async (m) => { asked.push(m.t); return m.t === 'k?' ? K : undefined; } : chrome.runtime[k2]) }),
  storage: new Proxy({}, { get: (t2, k2) => (k2 === 'session' ? { get: async (x) => ({ [x]: store[x] }), set: async () => {}, setAccessLevel: async () => {} } : chrome.storage[k2]) }),
}[k] ?? chrome[k]) }), console, Promise, setTimeout, clearTimeout, crypto: {}, URL };
vm.createContext(sb);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), sb);
const hello = () => new Promise((r) => listeners.forEach((f) => f({ to: 'sw', t: 'frame-hello' }, { tab: { id: 3 } }, r)));
(async () => {
  const a = await hello(); K += 3.6e6; const b = await hello(); // an hour of sleep later: the offscreen's pair moved
  console.log(JSON.stringify({ a, b, asked }));
})();
"""


def test_sw_frame_hello_gives_a_late_frame_the_clock_pair_as_of_now():
    """A frame that joins a running hook recording (reload, late iframe) gets 'start' from frame-hello. Its k must be
    the wall-minus-host pair at the join (asked from the offscreen document each time), not the one stored at the
    start: CLOCK_UPTIME_RAW stops in sleep, so after a sleep a stored pair would stamp it off by the sleep length."""
    d = Path(tempfile.mkdtemp(prefix="earshot-swsim-"))
    (d / "sim.js").write_text(SW_SIM)
    r = subprocess.run(["node", str(d / "sim.js"), str(EXT / "sw.js")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o["a"] == {"start": {"mute": True, "k": 1.23e12}}, o
    assert o["b"]["start"]["k"] == 1.23e12 + 3.6e6 and o["asked"].count("k?") == 2, o


def test_hook_stamps_stay_continuous_after_setsinkid():
    """Guards the sinkMoved branch of hook.js wallMs(): after setSinkId Chromium restarts getOutputTimestamp's
    contextTime near 0 (measured 0.49 s vs currentTime 2.04 s), so stamps taken from it jump by the context's age.
    Consecutive chunks must stay one chunk apart in presentation time across the switch."""
    p = hook_sim()["pcm"]
    graph = [m for m in p if m["src"] == p[0]["src"]]
    step = 2048 / 48000 * 1000
    d = [b["ms"] - a["ms"] for a, b in zip(graph, graph[1:])]
    print("chunk spacing ms", d)
    assert len(graph) == 3 and all(abs(x - step) < 1.0 for x in d), d


def test_hook_reports_source_channel_count():
    """The 2-ch recorder bus folds a 5.1 graph or a 6-ch media track: pcm chunks carry the source's own channel
    count so the offscreen 'source' message (and the daemon's downmixed_from) can say so."""
    p = hook_sim()["pcm"]
    assert [m["ch"] for m in p] == [2, 6, 6, 6], p


def test_hook_tab_gain_pan_matrix_is_exact_at_neutral_and_clamped():
    """Row 32 matrix (ll, rl, lr, rr) of hook.js: neutral is exactly 1/0/0/1 (bit-exact path), out-of-range input is
    clamped at the extension (1000 % -> 400 %, pan -5 -> -1), hard pan leaves the far channel exactly 0, and a
    non-number keeps the current value."""
    r = hook_sim()
    mix, routed = r["mix"], r["routed"]
    print("matrix per step", mix, "routed", routed)
    assert mix[0] == [1, 0, 0, 1]                      # untouched bus
    assert mix[1] == [4, 4, 0, 0]                      # 400 %, pan -1: L = 4 (L + R), R exactly 0
    assert mix[2] == [0, 0, 0.5, 0.5]                  # 50 %, pan +1: L exactly 0
    assert mix[3] == [1, 0, 0, 1]                      # back to neutral: exact
    assert mix[4] == [1, 0, 0, 1]                      # 'x' / null keep the current values
    assert [(x["gain_pct"], x["pan"]) for x in routed] == [(400, -1), (50, 1), (100, 0), (100, 0)], routed
    assert all(x["mixed"] == 1 and x["n"] == 0 for x in routed), routed


def test_hook_media_mute_is_a_fade_not_a_step():
    """A directly played <audio>/<video> has no gain node of ours. Muting it must fade el.volume (in dB, never to
    exactly 0, measured to dip captureStream once) and only then set muted; stop fades it back to its own volume."""
    r = hook_sim()
    mt = r["muteTrace"]
    print("mute trace", mt[:6], "...", mt[-2:], "unmute trace", r["unmuteTrace"][:3])
    assert r["mutedAfterCall"] is False, "el.muted was set at once: a hard step"
    steps = [v for v, m in mt if not m]
    assert len(steps) >= 5 and all(0 < v <= 1 for v in steps) and steps == sorted(steps, reverse=True), mt
    assert min(steps) <= 0.01
    um = [v for v, m in r["unmuteTrace"] if not m]
    assert len(um) >= 5 and um == sorted(um), r["unmuteTrace"]
    assert r["final"] == {"muted": False, "volume": 1}


def test_hook_media_elements_get_gain_pan_and_tainted_ones_never_go_silent():
    """Row 32 for <audio>/<video> played directly. Off neutral, a same-origin element is adopted once
    (createMediaElementSource into a bus with the tab matrix) without touching el.volume (Chromium applies it per
    output buffer: any dip is a staircase of clicks); a tainted one (captureStream refuses it, as for cross-origin data without CORS) is never put
    through createMediaElementSource (that plays silence) and gets el.volume for gain <= 100 % only, its boost and pan
    reported unadjusted; back at neutral its own volume returns exactly."""
    r = hook_sim()
    m, tr = r["media"], r["cleanTrace"]
    print("media steps", m, "clean el.volume writes", tr)
    assert [x["counts"] for x in m] == [[1, 1, 0], [1, 1, 1], [1, 0, 0], [1, 1, 0]], m
    assert all(x["mes"] == ["clean"] for x in m), "tainted element sent through createMediaElementSource, or adopted twice"
    assert [x["tainted"] for x in m] == [0.5, 1, 1, 0.5], m
    assert all(x["clean"] == 1 for x in m)
    assert all(v == 1 for v in tr), f"el.volume of an adopted element was moved (Chromium steps it per buffer): {tr}"


def test_hook_adoption_contexts_are_shared_moved_and_released():
    """One adoption context per sink, shared by elements; route() moves the used one and closes an unused one left on
    another sink, never opening a duplicate; a used context is never closed (closing it silences its elements for
    good, measured); an element that ends lets go of its graph source and volume, and is taken back on 'play'."""
    lf = hook_sim()["life"]
    print("adoption contexts", lf)
    assert lf["start"] == [["", "running"]], lf
    assert lf["ended"] == {"disconnected": 1, "taintedVolume": 1} and lf["replayed"] == {"reconnected": 1}, lf
    assert lf["second"]["mes"] == 2 and lf["second"]["pb"] == [["", "running"]], lf
    assert lf["routeA"] == [["a", "running"]], lf                       # the used context moved, no new one
    assert lf["routeB"] == [["b", "running"]], lf
    assert lf["neutral"] == [["b", "running"]] and lf["stop"] == [["b", "running"]], lf  # used: kept


def test_live_panel_routes_locks_and_refuses_agent(rig):
    """The toolbar panel (popup.html, opened in a tab with ?tab=<id> since CDP cannot click the toolbar) drives a
    tone tab: output -> BlackHole 16ch through the device list, volume 200 % = +6.02 dB measured on device:BlackHole
    16ch, lock; then an agent's tab_route is refused with the lock error. Same audio gating as the mute test: the
    tone is silent (g=0) until the tab's sinkId reads BlackHole. Saves a screenshot to .omc/tmp/panel.png."""
    d, tmp = rig["d"], rig["tmp"]
    F = 1234.0
    url = f"http://127.0.0.1:{rig['pages'][0]}/tone.html?f={F:g}&g=0"
    procs, sids = [], {}
    try:
        proc, cdp = launch_browser(chromium_path(), tmp / "profile-panel", [
            f"--load-extension={EXT}", f"--disable-extensions-except={EXT}", "--use-fake-ui-for-media-stream"],
            open(tmp / "chromium-panel.log", "wb"))
        procs.append(proc)
        point_extension_at(cdp, rig["port"])
        tid = open_tabs(cdp, {"t": url})["t"]
        src = wait_hooked(d, {"t": url})["t"]
        tab = int(src.split(":")[2])
        cdp.call("Browser.grantPermissions", origin=f"http://127.0.0.1:{rig['pages'][0]}", permissions=["audioCapture"])
        ps = page_session(cdp, tid)
        pp = page_session(cdp, open_tabs(cdp, {"p": f"chrome-extension://{EXT_ID}/popup.html?tab={tab}"})["p"])

        def ui(expr, timeout=20):  # wait for the panel element, then act on it
            deadline = time.time() + timeout
            while time.time() < deadline:
                v = js(cdp, pp, expr)
                if v:
                    return v
                time.sleep(0.25)
            raise AssertionError(f"panel never satisfied {expr}; panel: " + str(js(cdp, pp,
            "Promise.all([chrome.runtime.sendMessage({to: 'sw', t: 'devices?', tab: %d}), chrome.runtime.sendMessage({to: 'sw', t: 'panel?'})])"
            ".then(([a, b]) => document.body.innerText + ' | devices: ' + JSON.stringify(a) + ' | panel: ' + JSON.stringify(b).slice(0, 600))"
            ".catch(e => 'ERR ' + e)" % tab)))

        ui(f"(() => {{ const s = document.getElementById('t{tab}-dev'), o = s && [...s.options].find(o => o.value.startsWith({BH!r}));"
           " if (!o) return false; s.value = o.value; s.dispatchEvent(new Event('change')); return true; })()")
        deadline = time.time() + 20
        while time.time() < deadline:
            label = js(cdp, ps, "navigator.mediaDevices.enumerateDevices().then(ds => "
                                "(ds.find(x => x.kind === 'audiooutput' && x.deviceId === ctx.sinkId) || {}).label || '')")
            if label.startswith(BH):
                break
            time.sleep(0.25)
        assert label.startswith(BH), f"tab not on {BH} (sinkId label {label!r}): gain stays 0"
        js(cdp, ps, "g.gain.value = 0.3, true")
        r = d("open", source=f"device:{BH}", ring_s=30)
        assert r["ok"], r
        sids["bh"] = r["stream_id"]
        time.sleep(1.0)
        x, rate = snap_window(d, sids, tmp, "p100")["bh"]
        at100 = tone_db(x, rate, F)
        ui(f"(() => {{ const g = document.getElementById('t{tab}-gain'); if (!g) return false; g.value = 200;"
           " g.dispatchEvent(new Event('change')); return true; })()")
        time.sleep(1.5)
        x, rate = snap_window(d, sids, tmp, "p200")["bh"]
        at200 = tone_db(x, rate, F)
        ui(f"(() => {{ const c = document.getElementById('t{tab}-lock'); if (!c) return false; c.click(); return true; }})()")
        ui(f"document.getElementById('t{tab}-lock')?.checked && document.querySelector('.who')?.textContent.includes('you')")
        try:
            refused = d("tab_route", tab=src, gain_pct=50)
        except Exception as e:  # noqa: BLE001 - the error text is what matters
            refused = {"error": str(e)}
        time.sleep(1.0)
        x, rate = snap_window(d, sids, tmp, "plock")["bh"]
        after = tone_db(x, rate, F)
        js(cdp, pp, "document.body.style.margin = '0', true")
        box = js(cdp, pp, "(() => { const b = document.body.getBoundingClientRect(); return [b.width, b.height]; })()")
        shot = cdp.call("Page.captureScreenshot", session=pp, format="png",
                        clip={"x": 0, "y": 0, "width": box[0], "height": box[1], "scale": 2})
        out = ROOT / ".omc/tmp/panel.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(base64.b64decode(shot["data"]))
        cdp.call("Emulation.setEmulatedMedia", session=pp, features=[{"name": "prefers-color-scheme", "value": "light"}])
        shot = cdp.call("Page.captureScreenshot", session=pp, format="png",
                        clip={"x": 0, "y": 0, "width": box[0], "height": box[1], "scale": 2})
        (ROOT / ".omc/tmp/panel-light.png").write_bytes(base64.b64decode(shot["data"]))
        # keyboard: every control is reachable by Tab and has a name a screen reader can read
        unnamed = js(cdp, pp, "[...document.querySelectorAll('input,select,button,summary')].filter(e => e.tabIndex < 0 ||"
                     " !((e.labels && e.labels.length) || e.getAttribute('aria-label') || e.textContent.trim())).map(e => e.outerHTML)")
        assert unnamed == [], unnamed
        print(f"tone dB 100 % {at100:.2f}, 200 % {at200:.2f} (+{at200 - at100:.2f}), after refused agent {after:.2f}; "
              f"agent reply {refused}; screenshot {out}")
        assert at100 > -60, at100
        assert abs((at200 - at100) - 6.02) < 0.3, (at100, at200)
        assert "locked by user in the earshot panel" in str(refused), refused
        assert abs(after - at200) < 0.3, (at200, after)  # the refused call changed nothing
        js(cdp, ps, "g.gain.value = 0, true")
        cdp.call("Page.reload", session=ps)  # a new document starts at 100 %: the panel must follow, lock kept
        reset = ui(f"(() => {{ const g = document.getElementById('t{tab}-gain'), c = document.getElementById('t{tab}-lock');"
                   " return g && c && g.value === '100' && c.checked && document.querySelector('.who')?.textContent; })()")
        assert reset, "panel still shows the old values after the tab reloaded"
    finally:
        for sid in sids.values():
            d("close", stream_id=sid)
        stop_procs(procs)
