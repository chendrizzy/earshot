"""Offline tests for tabtap.js timeline assembly (node, no browser, no audio).
Run: uv run --offline pytest tabtap/test_tabtap.py -q   (live cmux test: EARSHOT_LIVE=1, see test_live)."""
import json, os, shutil, struct, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pytest, soundfile as sf

HERE = Path(__file__).parent
HARNESS = """
globalThis.window = {}; globalThis.AudioNode = class { connect(){} disconnect(){} };
globalThis.AudioDestinationNode = class {}; globalThis.OfflineAudioContext = class {};
globalThis.document = {querySelectorAll: () => []}; globalThis.setInterval = () => 0;
require(process.argv[2]);
const T = window.__tabtap, input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const f32 = (a) => Float32Array.from(a);
const bs = input.buses.map((b) => ({ ctx: {state: b.state || 'running'}, rate: b.rate, kind: 'worklet', timing: 'exact', destCh: b.destCh || 2,
  segs: b.segs, createdWhileRec: !!b.createdWhileRec, createdPerf: b.createdPerf, blocks: b.blocks.map((k) => ({ f: k.f, l: f32(k.l), r: f32(k.r || k.l) })) }));
const { wav, meta } = T._assemble(bs, input.opts || {});
require('fs').writeFileSync(process.argv[3], Buffer.from(wav));
console.log(JSON.stringify(meta));
"""


def run(buses, opts=None):
    if not shutil.which("node"):
        pytest.skip("node not installed")
    d = Path(tempfile.mkdtemp(prefix="tabtap-test-"))
    (d / "h.js").write_text(HARNESS)
    r = subprocess.run(["node", str(d / "h.js"), str(HERE / "tabtap.js"), str(d / "o.wav")],
                       input=json.dumps({"buses": buses, "opts": opts or {}}), capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout), d / "o.wav"


def seg(c=0.0, p=1000.0, start=0):
    return {"startFrame": start, "anchor": {"c": c, "p": p, "exact": True}}


def ramp(n, v0=0.0):
    return [v0 + i * 1e-4 for i in range(n)]


def test_float32_wav_no_clamp_no_truncation():
    x = [2.5, -3.0, 0.5 + 2 ** -20] + [0.0] * 253  # overs and a sub-int16 value
    meta, wav = run([{"rate": 48000, "segs": [seg()], "blocks": [{"f": 0, "l": x}]}])
    info = sf.info(wav)
    assert info.subtype == "FLOAT" and info.channels == 2 and info.samplerate == 48000
    y, _ = sf.read(wav, dtype="float32")
    assert y[0, 0] == 2.5 and y[1, 0] == -3.0 and y[2, 0] == np.float32(0.5 + 2 ** -20)
    assert meta["peak"][0] == 3.0 and meta["clamped"] == 0 and meta["peak_dbfs"][0] == pytest.approx(9.54, abs=0.01)
    assert meta["capture_holes"] == [] and meta["time_reference"] == "presentation"
    assert meta["channels"] == 2 and meta["downmixed_from"] is None and meta["channels_dropped"] == 0


def test_silence_is_null_not_minus_999():
    meta, _ = run([{"rate": 48000, "segs": [seg()], "blocks": [{"f": 0, "l": [0.0] * 512}]}])
    assert meta["peak_dbfs"] == [None, None] and meta["rms_dbfs"] == [None, None]


def test_stats_describe_the_file():
    x = ramp(1000)
    meta, wav = run([{"rate": 48000, "segs": [seg()], "blocks": [{"f": 0, "l": x}]}])
    y, _ = sf.read(wav, dtype="float32")
    assert meta["peak"][0] == pytest.approx(float(np.abs(y[:, 0]).max()))
    assert meta["rms"][0] == pytest.approx(float(np.sqrt((y[:, 0].astype(np.float64) ** 2).mean())), rel=1e-6)


def test_offset_exact():
    a = [1.0] * 4800
    b = [0.5] * 960
    # B: frame 96000 (2.0 s of ctx time) is heard at perf 1010 ms, i.e. 10 ms after A's first sample.
    meta, wav = run([
        {"rate": 48000, "segs": [seg(0.0, 1000.0)], "blocks": [{"f": 0, "l": a}]},
        {"rate": 48000, "segs": [seg(2.0, 1010.0)], "blocks": [{"f": 96000, "l": b}]},
    ])
    y, _ = sf.read(wav, dtype="float32")
    assert np.all(y[:480, 0] == 1.0) and np.all(y[480:1440, 0] == 1.5) and np.all(y[1440:4800, 0] == 1.0)
    assert meta["capture_holes"] == [] and meta["frames"] == 4800


def test_suspended_stretch_zero_filled_and_flagged():
    # 100 ms of audio, suspended 200 ms of wall time, 100 ms more. Frames stay contiguous (ctx time froze).
    x = ramp(9600, 0.1)
    segs = [seg(0.0, 1000.0), {"startFrame": 4800, "anchor": {"c": 0.1, "p": 1300.0, "exact": True}}]
    meta, wav = run([{"rate": 48000, "segs": segs, "blocks": [{"f": 0, "l": x[:4096]}, {"f": 4096, "l": x[4096:]}]}])
    y, _ = sf.read(wav, dtype="float32")
    assert meta["frames"] == int(round(0.4 * 48000))
    assert np.array_equal(y[:4800, 0], np.float32(x[:4800]))               # verbatim before
    assert np.all(y[4800:14400, 0] == 0)                                   # zero-filled stretch
    assert np.array_equal(y[14400:, 0], np.float32(x[4800:]))              # verbatim after
    h = [k for k in meta["capture_holes"] if k["kind"] == "gap"]
    assert len(h) == 1 and h[0]["at_s"] == pytest.approx(0.1, abs=1e-6) and h[0]["dur_ms"] == pytest.approx(200, abs=0.1)


def test_missing_block_flagged_as_loss():
    x = ramp(4096 * 3)
    meta, _ = run([{"rate": 48000, "segs": [seg()], "blocks": [{"f": 0, "l": x[:4096]}, {"f": 8192, "l": x[8192:]}]}])
    h = meta["capture_holes"]
    assert len(h) == 1 and h[0]["kind"] == "loss" and h[0]["dur_ms"] == pytest.approx(4096 / 48, abs=0.01)
    assert h[0]["scope"] == "stream"  # a missing block is a discontinuity in the clip itself


def test_mixed_rates_flagged_not_resampled():
    a = ramp(4800)
    b = ramp(4410)
    meta, wav = run([
        {"rate": 48000, "segs": [seg(0.0, 1000.0)], "blocks": [{"f": 0, "l": a}]},
        {"rate": 44100, "segs": [seg(0.0, 1000.0)], "blocks": [{"f": 0, "l": b}]},
    ])
    y, sr = sf.read(wav, dtype="float32")
    assert sr == 48000 and np.array_equal(y[:, 0], np.float32(a))        # only the 48k context, verbatim
    assert meta["excluded_contexts"][0]["sampleRate"] == 44100
    assert any(h["kind"] == "format" for h in meta["capture_holes"])
    meta2, wav2 = run([
        {"rate": 48000, "segs": [seg(0.0, 1000.0)], "blocks": [{"f": 0, "l": a}]},
        {"rate": 44100, "segs": [seg(0.0, 1000.0)], "blocks": [{"f": 0, "l": b}]},
    ], {"rate": 44100})
    assert sf.info(wav2).samplerate == 44100 and meta2["excluded_contexts"][0]["sampleRate"] == 48000


def test_never_run_context_is_a_source_hole_not_a_stream_hole():
    # An autoplay-suspended context that never ran: the mix is continuous, one source is missing. It must not be a
    # stream hole (analysis would mask every event of the clip); it is reported per source with its cause.
    meta, _ = run([
        {"rate": 48000, "segs": [seg()], "blocks": [{"f": 0, "l": [0.2] * 4800}]},
        {"rate": 48000, "segs": [seg()], "blocks": [], "state": "suspended"},
    ])
    h = meta["capture_holes"]
    assert [(x["kind"], x["scope"], x["source"], x["cause"]) for x in h] == [("gap", "source", "context:1", "suspended")]
    assert h[0]["dur_ms"] == pytest.approx(100)


def test_other_rate_context_is_a_source_hole():
    meta, _ = run([
        {"rate": 48000, "segs": [seg()], "blocks": [{"f": 0, "l": ramp(4800)}]},
        {"rate": 44100, "segs": [seg()], "blocks": [{"f": 0, "l": ramp(4410)}]},
    ])
    assert [(x["kind"], x["scope"], x["cause"]) for x in meta["capture_holes"]] == [("format", "source", "rate")]


def test_late_join_hole_is_the_unrecorded_frames_only():
    # Context created while recording; its recorder became ready 100 ms (4800 frames) after the context started
    # rendering. Lost: frames 0..4800, heard from 1000 ms (frame 0) to 1100 ms. Its creation (980 ms here, one
    # output latency before frame 0 is heard) is not when its audio started.
    base = {"rate": 48000, "segs": [seg(0.0, 1000.0)], "blocks": [{"f": 0, "l": [0.1] * 9600}]}
    late = {"rate": 48000, "segs": [seg(0.0, 1000.0)], "createdWhileRec": True, "createdPerf": 980.0,
            "blocks": [{"f": 4800, "l": [0.2] * 4800}]}
    meta, _ = run([base, late])
    h = meta["capture_holes"]
    assert len(h) == 1 and h[0]["scope"] == "source" and h[0]["cause"] == "late_join", h
    assert h[0]["at_s"] == pytest.approx(0.0, abs=1e-6) and h[0]["dur_ms"] == pytest.approx(100, abs=0.01)
    # the recorder caught frame 0: nothing was lost, so no hole (the old creation-time rule gave a 20 ms one)
    caught = {**late, "blocks": [{"f": 0, "l": [0.2] * 4800}]}
    meta, _ = run([base, caught])
    assert meta["capture_holes"] == [], meta["capture_holes"]


def test_multichannel_destination_labelled():
    # a 6-ch destination is folded into the 2-ch bus (Web Audio speaker downmix): labelled, nothing dropped
    meta, _ = run([{"rate": 48000, "destCh": 6, "segs": [seg()], "blocks": [{"f": 0, "l": [0.1] * 128}]}])
    assert meta["downmixed_from"] == 6 and meta["channels_dropped"] == 0


# ---- runtime pieces with a mocked Web Audio / DOM (node, no browser) ----
RUNTIME = r"""
const vm = require('vm'), fs = require('fs');
let now = 1000; const timers = [], vol = [];
class AudioNode { connect(d) { return d; } disconnect() {} }
class AudioDestinationNode extends AudioNode { constructor(c) { super(); this.context = c; this.channelCount = 2; } }
class GainNode extends AudioNode { constructor(c, o = {}) { super(); this.gain = { value: o.gain ?? 1, setTargetAtTime(v) { this.value = v; } }; } }
class AudioContext {
  constructor() { this.sampleRate = 48000; this.state = 'running'; this.currentTime = 1; this.destination = new AudioDestinationNode(this);
    this.audioWorklet = { addModule: () => Promise.reject(new Error('CSP')) }; }   // forces the ScriptProcessor path
  getOutputTimestamp() { return { contextTime: 0.99, performanceTime: now }; }
  addEventListener() {} createMediaStreamSource() { return new AudioNode(); }
  createScriptProcessor(n) { return (this.sp = Object.assign(new AudioNode(), { n })); }
}
class Media { constructor() { this._v = 1; this.muted = false; } get volume() { return this._v; }
  set volume(v) { this._v = v; vol.push([v, this.muted]); }
  captureStream() { return { getAudioTracks: () => [{}] }; } }
const el = new Media();
const sb = { window: {}, AudioNode, AudioDestinationNode, GainNode, AudioContext, OfflineAudioContext: class {},
  AudioWorkletNode: class {}, URL: { createObjectURL: () => 'blob:' }, Blob: class {}, performance: { now: () => now },
  document: { querySelectorAll: () => [el] }, setInterval: () => 0, setTimeout: (f) => timers.push(f), clearTimeout() {}, Promise, console };
vm.createContext(sb);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), sb);
const T = sb.window.__tabtap;
(async () => {
  const ctx = new AudioContext();
  new AudioNode().connect(ctx.destination);
  await T.start();
  const ch = () => new Float32Array(4096);
  ctx.sp.onaudioprocess({ playbackTime: 2.0, inputBuffer: { getChannelData: ch } });
  const b = T.buses.get(ctx);
  T.mute(true);
  const mutedAtOnce = el.muted;
  for (let i = 0; i < 30; i++) { now += 1; for (const f of timers.splice(0)) f(); }
  const down = vol.splice(0);
  T.mute(false);
  for (let i = 0; i < 30; i++) { now += 1; for (const f of timers.splice(0)) f(); }
  console.log(JSON.stringify({ f: b.blocks[0].f, timing: b.timing, mutedAtOnce, down, up: vol, final: [el.muted, el.volume] }));
})();
"""


def runtime():
    if not shutil.which("node"):
        pytest.skip("node not installed")
    d = Path(tempfile.mkdtemp(prefix="tabtap-rt-"))
    (d / "rt.js").write_text(RUNTIME)
    r = subprocess.run(["node", str(d / "rt.js"), str(HERE / "tabtap.js")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_scriptprocessor_block_stamp_uses_measured_onset():
    # onset frame = playbackTime * rate - 2 * bufferSize (measured, Chromium 139; extension/hook.js)
    r = runtime()
    assert r["timing"] == "approximate" and r["f"] == 2.0 * 48000 - 2 * 4096, r


def test_media_mute_fades_then_mutes():
    r = runtime()
    assert r["mutedAtOnce"] is False, "el.muted set at once: a hard step"
    down = [v for v, m in r["down"] if not m]
    assert len(down) >= 5 and down == sorted(down, reverse=True) and 0 < min(down) <= 0.01, r["down"]
    up = [v for v, m in r["up"] if not m]
    assert len(up) >= 5 and up == sorted(up), r["up"]
    assert r["final"] == [False, 1]


# ---- mute is always restored (fake cmux on PATH, no browser) ----
FAKE = """#!/usr/bin/env python3
import sys, os, json
script = sys.argv[-1]\nif not script.startswith("window.__ttsrc") and not script.startswith("(0,eval)"):\n    log = open(os.environ["FAKE_LOG"], "a"); log.write(script[:120] + "\\n"); log.close()\nelse: print(1); sys.exit(0)
fail = os.environ.get("FAKE_FAIL")
if fail and fail in script: sys.stderr.write("boom"); sys.exit(1)
if "muteState" in script: print(json.dumps({"muted": False, "gains": [1.0], "elements_muted": 0}))
elif "start()" in script: print('{"contexts":1,"kinds":["worklet"]}')
elif "stop(" in script: print(json.dumps({"peak":[0.1,0.1],"contexts":1,"capture_holes":[]}))
elif "wavBase64" in script: print(json.dumps(""))
else: print("1")
"""


def _record(tmp_path, fail=None, sigint=False):
    import signal, time
    bin_ = tmp_path / "bin"; bin_.mkdir(exist_ok=True)
    (bin_ / "cmux").write_text(FAKE); (bin_ / "cmux").chmod(0o755)
    log = tmp_path / "log.txt"; log.write_text("")
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "FAKE_LOG": str(log), **({"FAKE_FAIL": fail} if fail else {})}
    p = subprocess.Popen([sys.executable, "-I", str(HERE / "tabtap.py"), "record", "--surface", "s", "--seconds", "3" if sigint else "0.1",
                          "--mute", "--out", str(tmp_path / "c.wav")], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if sigint:
        time.sleep(2.0); p.send_signal(signal.SIGINT)
    out, err = p.communicate(timeout=60)
    return p.returncode, out, err, log.read_text()


def test_mute_restored_after_normal_run(tmp_path):
    rc, out, err, log = _record(tmp_path)
    assert rc == 0 and json.loads(out)["mute_restored"] is True and "mute(false)" in log


def test_mute_restored_when_recording_fails(tmp_path):
    rc, out, err, log = _record(tmp_path, fail="__tabtap.start()")
    assert rc != 0 and "mute(true" in log and "mute(false)" in log


def test_mute_restored_on_ctrl_c(tmp_path):
    rc, out, err, log = _record(tmp_path, sigint=True)
    assert rc != 0 and "mute(false)" in log.split("__tabtap.start()")[-1]
