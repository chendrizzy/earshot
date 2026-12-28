// earshot offscreen document: owns the ONE WebSocket to the daemon, mixes every frame of a tab into one
// stream (hook mode), records whole tabs from tabCapture stream ids (tabcapture mode), sends binary frames.
const DEFAULT_PORT = 47821;
const MAGIC = 0x45415231, HDR = 28, CHUNK = 2048;
const DELAY_MS = 250;          // initial jitter buffer: emit this far behind real time so late chunks still mix in
// Ceiling for the adaptive jitter buffer. Each raise pauses the output by the raise, and the daemon calls a stream
// stalled after 2 s without writes (Streams.swift stallSeconds), so one raise must stay well under 2 s.
const MAX_DELAY_MS = 1000;
const ctx = new AudioContext();   // tabcapture graphs; also the stream rate when a tab's sources disagree
const R = ctx.sampleRate;
// Monotonic ms for pacing; unix ms = mono + offset. The offset is re-read every tick (never a stale timeOrigin), so
// a wall-clock step or a sleep shows up in the stamps instead of shifting the pacing.
const mono = () => performance.now();
// unix ms minus performance ms, read inside a tight performance.now() bracket: a thread preempted between the two
// clock reads (machine load) would otherwise skew the offset by the preemption time
function uo() {
  let best = null, width = Infinity;
  for (let k = 0; k < 5 && width > 0.5; k++) {
    const p1 = performance.now(), d = Date.now(), p2 = performance.now();
    if (p2 - p1 < width) { width = p2 - p1; best = d - (p1 + p2) / 2; }
  }
  return best;
}
// unix ms minus performance ms to ~0.1 ms, read at a Date.now() edge (1 ms steps); spins up to 1 ms
function uoEdge() {
  const d0 = Date.now();
  let p, d;
  do { p = performance.now(); d = Date.now(); } while (d === d0);
  return d - p;
}
// Mach host clock minus this document's performance clock (ms). Both stop in sleep, so it never changes; it is set
// from the daemon's wall_minus_host_ms at each start. hostK() is the wall-minus-host pair NOW (a sleep or a wall-clock
// step since that start moves it): hook.js frames derive their own constant from it (sw.js frame-hello asks here).
let hostP = null;
const hostK = () => (hostP == null ? null : uoEdge() - hostP);
// Date.now() has 1 ms resolution, so uo() wobbles by up to 1 ms between reads; the daemon treats any stamp jump of
// one frame as a break. The stream keeps one offset and moves it only by more than that resolution (a real step).
const OFFSET_STEP_MS = 2;

const GRACE_MS = 30000;        // a socket gone this long drops every capture (the daemon is gone, not restarting)
const STALE_MS = 5000;         // after a reconnect, streams the daemon did not start again by then are dropped
let ws = null, port = DEFAULT_PORT, extVersion = '', browserId = '', backoff = 1000, reconnectTimer = null, lastTabs = [];
let graceTimer = null, staleTimer = null;
// `${tab}:${mode}` -> { tab, mode, mix, streams:Set<number> (confirmed on this socket), stale:Set<number> (held over
// from the last socket, sent nothing until the daemon starts them again), starting, tc?, tcReady? }
const entries = new Map();
let workletReady = null;

// --- mixer: a jitter buffer at one rate. Each source is placed sample-continuously from its own frame counter
// (f0) after one wall-clock anchor; it is re-anchored only when f0 or its context epoch jumps (or its clock drifted
// out of the buffer). Nothing is dropped silently: late, early, re-anchored and other-rate audio become loss ranges
// sent to the daemon as capture holes. Audio is never resampled (a source at another rate is reported, not mixed).
// Clock drift: the page's audio clock runs a few to a few hundred ppm off the host clock, so a source placed
// sample-continuously drifts from its own stamps. The samples are never moved for it: the measured residual (stamp
// vs placement) is folded into the buffer->time mapping D (samples), which sets both the output stamps and the
// emission pacing, so the stamps follow the source clock and the buffer depth stays constant.
const DRIFT_K = 0.01;          // loop gain per tick (40 ms): ~4 s time constant, averages the ~1 ms stamp jitter away
// Largest stamp correction per emitted frame: the daemon joins a stamp jump under one frame edge to edge
// (Ring.swift commit), and half a frame per 2048 also stays under the live tests' half-sample break rule. 244 ppm.
const SLEW = 0.5 / CHUNK;
// A residual this large for this many ticks is a step (an output latency change after setSinkId / route_tab, or a
// stamp mapping change), not drift: the stamps step once (metadata; the daemon records the jump), the audio does not.
// 5 ms is 5x the stamp jitter (Date.now resolution); 3 ticks (120 ms) rides out one bad stamp.
const STEP_MS = 5, STEP_TICKS = 3;
const LAT_STEP_MS = 2;         // a source's latency moving more than the stamp resolution is re-announced
const JOIN_MIN_MS = 3;          // as tabtap HOLE_MS: under ~2 render quanta is anchor jitter, not lost audio
const CLOCK_EVERY_S = 10;      // measured drift (ppm) is reported this often
class Mix {
  constructor(rate) {
    this.rate = rate; this.delay = DELAY_MS; this.cap = Math.ceil(rate * (MAX_DELAY_MS + 4000) / 1000);
    this.l = new Float32Array(this.cap); this.r = new Float32Array(this.cap);
    this.base = mono() - this.delay; this.off = uo(); this.sent = 0; this.srcs = new Map(); this.loss = []; this.fresh = [];
    this.D = 0; this.eSum = 0; this.eN = 0; this.stepTicks = 0; this.clock = []; this.ref = null;
    this.born = this.base + this.delay + this.off; // unix ms the stream opened: a source starting later joined it live
  }
  x(unixMs) { return (unixMs - this.off - this.base) * this.rate / 1000 - this.D; } // buffer index (fractional)
  idx(unixMs) { return Math.round(this.x(unixMs)); }
  ms(i) { return this.base + (i + this.D) * 1000 / this.rate + this.off; }
  // src: set for a loss of ONE source while the mix stayed continuous (scope 'source'); else the stream itself broke
  lose(kind, from, to, src = null, cause = kind) {
    const last = this.loss.findLast((x) => x.kind === kind && (x.source ?? null) === src && (src === null || x.cause === cause));
    if (last && from <= last.to_ms + 0.01 && to >= last.from_ms) { last.to_ms = Math.max(last.to_ms, to); return; }
    this.loss.push(src === null ? { kind, from_ms: from, to_ms: to, scope: 'stream' }
      : { kind, from_ms: from, to_ms: to, scope: 'source', source: src, cause });
  }
  // f0: the source's own frame index of l[0]; epoch: bumps when the source's context restarts its clock mapping
  add(key, rate, ms, f0, l, r, info = {}, epoch = 0) {
    let s = this.srcs.get(key);
    const ch = info.channels ?? 2, desc = { src: key, rate, ...info, channels: ch, downmixed_from: ch > 2 ? ch : null };
    if (!s) {
      this.srcs.set(key, s = { pos: null, f0: null, epoch, lat: info.latency_ms ?? null });
      this.fresh.push(rate === this.rate ? desc : { ...desc, omitted: 'rate',
        warning: `source ${key} runs at ${rate} Hz but this stream is ${this.rate} Hz (fixed when it opened): it is left out ` +
          `of the mix, not resampled. Reopen the stream once the page's audio is playing to capture it.` });
    } else if (info.latency_ms != null && s.lat != null && Math.abs(info.latency_ms - s.lat) > LAT_STEP_MS) {
      this.fresh.push({ ...desc, update: 'latency', previous_latency_ms: s.lat }); // e.g. after setSinkId / route_tab
      s.lat = info.latency_ms;
    }
    const n = l.length;
    if (rate !== this.rate) { this.lose('rate', ms, ms + n * 1000 / rate, key); return; }
    const g = this.idx(ms), fits = (i) => i >= this.sent && i + n <= this.sent + this.cap;
    let pos = s.pos;
    if (pos === null) {
      pos = g;
      // late join (same rule as tabtap): a source whose frame 0 was heard after the stream opened, recorded only
      // from frame f0 > 0 (its recorder was not ready yet). Those frames were heard but are not in the mix, and it
      // joins mid-waveform at ms: a source-scoped loss, whose end edge analysis masks as capture-made.
      const t0 = ms - f0 * 1000 / rate;
      if (t0 > this.born && ms - t0 > JOIN_MIN_MS) this.lose('late', t0, ms, key, 'late_join');
    }
    // Re-anchor when the source's own samples are discontinuous (f0 jumped), when its clock drifted out of the
    // buffer, or when its context restarted (suspend/resume) AND the wall position moved forward by a chunk or more.
    // A smaller move cannot be told from stamp error (one stamp per chunk; same rule as Ring.swift), and a
    // setSinkId fires suspended->running with no time skipped: re-anchoring there would insert silence.
    else if (f0 !== s.f0 || (!fits(pos) && fits(g)) || (epoch !== s.epoch && g - pos >= n)) {
      // forward: [pos, g) holds no audio of this source; backward: the chunk is placed after its own audio (never
      // over it), so nothing is missing before the join and only the join point is marked
      this.lose('reanchor', this.ms(pos), this.ms(Math.max(g, pos)));
      pos = Math.max(g, pos);
    } else { this.eSum += this.x(ms) - pos; this.eN++; } // drift residual, only between re-anchors
    s.pos = pos + n; s.f0 = f0 + n; s.epoch = epoch;
    let j0 = 0, j1 = n;
    if (pos < this.sent) { // its slot was already emitted: report it and deepen the buffer so a repeat is absorbed
      j0 = Math.min(n, this.sent - pos);
      this.lose('late', this.ms(pos), this.ms(pos + j0));
      // on time needs pos >= (now - delay - base) * rate - D; one chunk of margin for the arrival granularity
      const need = mono() - this.base - (pos + this.D) * 1000 / this.rate + n * 1000 / this.rate;
      this.delay = Math.min(MAX_DELAY_MS, Math.max(this.delay, need));
    }
    if (pos + n > this.sent + this.cap) { j1 = Math.max(j0, this.sent + this.cap - pos); this.lose('early', this.ms(pos + j1), this.ms(pos + n)); }
    for (let j = j0; j < j1; j++) { const i = (pos + j) % this.cap; this.l[i] += l[j]; this.r[i] += r[j]; }
  }
  // fold this tick's mean residual into D: slew-limited tracking for drift, one step for a sustained jump
  track(n) {
    if (!this.eN) return;
    const m = this.eSum / this.eN; this.eSum = 0; this.eN = 0;
    if (Math.abs(m) > STEP_MS * this.rate / 1000) {
      if (++this.stepTicks >= STEP_TICKS) { // the stamps step once (said, as for a wall-clock step); the audio does not
        const at = this.ms(this.sent); this.D += m; const to = this.ms(this.sent);
        this.lose('reanchor', Math.min(at, to), Math.max(at, to));
        this.stepTicks = 0; this.ref = null;
      }
      return;
    }
    this.stepTicks = 0;
    const lim = SLEW * Math.max(n, 1);
    this.D += Math.max(-lim, Math.min(lim, DRIFT_K * m));
    if (!this.ref) this.ref = { sent: this.sent, D: this.D };
    else if (this.sent - this.ref.sent >= CLOCK_EVERY_S * this.rate) {
      // D falls as a fast page clock delivers more samples per host second: positive ppm = page clock fast
      this.clock.push({ drift_ppm: -(this.D - this.ref.D) / (this.sent - this.ref.sent) * 1e6, correction_ms: this.D * 1000 / this.rate });
      this.ref = { sent: this.sent, D: this.D };
    }
  }
  take() {
    const u = uo();
    if (Math.abs(u - this.off) > OFFSET_STEP_MS) { // the wall clock stepped (NTP, sleep): stamps jump, say so
      const at = this.ms(this.sent); this.off = u; const to = this.ms(this.sent);
      this.lose('reanchor', Math.min(at, to), Math.max(at, to));
    }
    const due = () => Math.floor((mono() - this.delay - this.base) * this.rate / 1000 - this.D);
    this.track(due() - this.sent);
    const n = Math.min(due() - this.sent, this.cap);
    if (n <= 0) return null;
    const l = new Float32Array(n), r = new Float32Array(n);
    for (let j = 0; j < n; j++) {
      const i = (this.sent + j) % this.cap;
      l[j] = this.l[i]; r[j] = this.r[i]; this.l[i] = 0; this.r[i] = 0;
    }
    const ms = this.ms(this.sent);
    this.sent += n;
    return { ms, l, r };
  }
}

function frame(stream, rate, ms, l, r, off, n) {
  const buf = new ArrayBuffer(HDR + 8 * n), dv = new DataView(buf);
  dv.setUint32(0, MAGIC, true); dv.setUint32(4, stream, true); dv.setUint32(8, rate, true);
  dv.setUint16(12, 2, true); dv.setUint16(14, 0, true); dv.setUint32(16, n, true); dv.setFloat64(20, ms, true);
  const f = new Float32Array(buf, HDR, 2 * n);
  f.set(l.subarray(off, off + n), 0); f.set(r.subarray(off, off + n), n);
  return buf;
}

setInterval(() => {
  const open = ws?.readyState === WebSocket.OPEN;
  for (const e of entries.values()) {
    if (!e.mix) continue;
    const out = e.mix.take(); // drained while disconnected too: audio from a gap is dropped, never sent late
    const loss = e.mix.loss, fresh = e.mix.fresh, clock = e.mix.clock; e.mix.loss = []; e.mix.fresh = []; e.mix.clock = [];
    if (!open) continue;
    for (const s of e.streams) {
      for (const x of fresh) ws.send(JSON.stringify({ t: 'source', stream: s, time_reference: 'presentation', resampled: null, ...x }));
      for (const x of loss) ws.send(JSON.stringify({ t: 'loss', stream: s, ...x }));
      for (const x of clock) ws.send(JSON.stringify({ t: 'clock', stream: s, ...x })); // measured page-clock drift
    }
    if (!out) continue;
    const rate = e.mix.rate;
    for (let off = 0; off < out.l.length; off += CHUNK) {
      const n = Math.min(CHUNK, out.l.length - off), ms = out.ms + off * 1000 / rate;
      for (const s of e.streams) ws.send(frame(s, rate, ms, out.l, out.r, off, n));
    }
  }
}, 40);

// --- PCM from hook.js frames (via relay.js ports)
function fromB64(s, n) {
  const bin = atob(s), u = new Uint8Array(bin.length);
  for (let k = 0; k < bin.length; k++) u[k] = bin.charCodeAt(k);
  const f = new Float32Array(u.buffer);
  return [f.subarray(0, n), f.subarray(n, 2 * n)];
}
chrome.runtime.onConnect.addListener((p) => {
  if (p.name !== 'pcm' || !p.sender?.tab) return;
  const tab = p.sender.tab.id, fid = p.sender.frameId ?? 0;
  p.onMessage.addListener((m) => {
    const e = entries.get(`${tab}:hook`);
    if (!e?.mix || !m.n) return;
    const [l, r] = fromB64(m.b64, m.n);
    e.mix.add(`${fid}:${m.src}`, m.rate, m.ms, m.f0, l, r, { path: m.path, latency_ms: m.lat, channels: m.ch }, m.epoch);
  });
});

// --- tabcapture: one MediaStream + nodes per tab
// presentation time (unix ms) of context frame f0; same mapping as hook.js
const latMs = () => ((ctx.outputLatency || 0) + (ctx.baseLatency || 0)) * 1000;
function wallMs(f0) {
  const ts = ctx.getOutputTimestamp();
  if (ts && ts.performanceTime > 0) return uo() + ts.performanceTime + (f0 / R - ts.contextTime) * 1000;
  return uo() + mono() + (f0 / R - ctx.currentTime) * 1000 + latMs();
}
async function startTabcapture(e, streamId, mute) {
  workletReady ??= ctx.audioWorklet.addModule('rec-worklet.js');
  await workletReady;
  const media = await navigator.mediaDevices.getUserMedia({ audio: { mandatory: { chromeMediaSource: 'tab', chromeMediaSourceId: streamId } } });
  if (ctx.state !== 'running') await ctx.resume();
  const src = ctx.createMediaStreamSource(media);
  const w = new AudioWorkletNode(ctx, 'earshot-rec', { channelCount: 2, channelCountMode: 'explicit' });
  const sink = new GainNode(ctx, { gain: 0 });
  const ch = media.getAudioTracks()[0]?.getSettings?.().channelCount ?? 2; // the tab's own channel count (folded to 2 here)
  w.port.onmessage = (ev) => e.mix.add('tc', R, wallMs(ev.data.f0), ev.data.f0, ev.data.l, ev.data.r, { path: 'tabcapture', latency_ms: latMs(), channels: ch });
  src.connect(w); w.connect(sink); sink.connect(ctx.destination);
  if (!mute) src.connect(ctx.destination); // capture silences the tab: play it back so it stays audible
  e.tc = { media, src, w, sink };
}
function stopTabcapture(e) {
  if (!e.tc) return;
  e.tc.w.port.postMessage('off');
  for (const n of [e.tc.src, e.tc.w, e.tc.sink]) { try { n.disconnect(); } catch (x) {} }
  e.tc.media.getTracks().forEach((t) => t.stop());
  e.tc = null;
}

// --- daemon commands
const toSW = (m) => chrome.runtime.sendMessage({ to: 'sw', ...m });
const reply = (o) => { if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify(o)); };

const idle = (e) => !e.streams.size && !e.stale.size && !e.starting;
function teardown(key, e) { stopTabcapture(e); if (entries.get(key) === e) entries.delete(key); }

async function onStart(m) {
  const mode = m.mode === 'tabcapture' ? 'tabcapture' : 'hook', key = `${m.tab}:${mode}`;
  const started = () => reply({ t: 'started', stream: m.stream, rate: e.mix.rate, channels: 2, time_reference: 'presentation' });
  let e = entries.get(key);
  if (e?.mix && (e.streams.has(m.stream) || e.stale.delete(m.stream))) { // the daemon re-attaching after a reconnect
    e.streams.add(m.stream);
    return started();
  }
  removeStream(m.stream); // a number a restarted daemon reuses for another tab
  e = entries.get(key);
  if (!e) { e = { tab: m.tab, mode, mix: mode === 'tabcapture' ? new Mix(R) : null, streams: new Set(), stale: new Set(), starting: 0 }; entries.set(key, e); }
  e.starting++;
  try {
    const sw = async () => {
      if (Number.isFinite(m.wall_minus_host_ms)) hostP = uoEdge() - m.wall_minus_host_ms;
      const res = await toSW({ t: 'start', stream: m.stream, tab: m.tab, mode, mute: !!m.mute, k: hostK() });
      if (res?.error) throw new Error(res.error);
      return res;
    };
    if (mode === 'tabcapture') {
      // one capture per tab, shared by its streams: a concurrent start waits for the first getUserMedia
      e.tcReady ??= sw().then((res) => startTabcapture(e, res.streamId, !!m.mute)).catch((x) => { e.tcReady = null; throw x; });
      await e.tcReady;
    } else {
      // The stream runs at the tab's own rate when its contexts agree (no resampling); else at R, and a source at
      // another rate is reported as 'rate' loss. Fixed for the stream's life: the daemon's ring has one rate.
      const rates = [...new Set((await sw()).rates || [])];
      e.mix ??= new Mix(rates.length === 1 ? rates[0] : R);
    }
    if (entries.get(key) !== e) throw new Error(`tab ${m.tab} closed`);
    e.streams.add(m.stream);
    started();
  } catch (x) {
    reply({ t: 'error', stream: m.stream, error: String(x?.message || x) });
  } finally {
    e.starting--;
    if (idle(e)) teardown(key, e);
  }
}
function removeStream(n) {
  for (const [key, e] of entries) {
    if (!e.streams.delete(n) && !e.stale.delete(n)) continue;
    if (e.mode === 'hook') toSW({ t: 'stop', stream: n }).catch(() => {});
    if (idle(e)) teardown(key, e);
  }
}
const onStop = (m) => removeStream(m.stream);
async function onRoute(m) {
  try {
    const res = await toSW({ t: 'route', tab: m.tab, label: m.device_label ?? null, keep: !!m.keep_device,
      gain_pct: m.gain_pct ?? null, pan: m.pan ?? null, remember: !!m.remember, forget: !!m.forget, list: !!m.list,
      by: m.client || 'agent' }); // who set it, shown in the panel; the lock is decided by sender, not this
    if (res?.error) throw new Error(res.error);
    reply({ t: 'routed', tab: m.tab, device_label: m.device_label ?? null, ...res });
  } catch (x) { reply({ t: 'error', tab: m.tab, error: String(x?.message || x) }); }
}

// --- WebSocket with reconnect backoff 1 s .. 30 s
function brand() {
  const b = navigator.userAgentData?.brands?.find((x) => !/not.?a.?brand/i.test(x.brand) && x.brand !== 'Chromium')
    || navigator.userAgentData?.brands?.find((x) => x.brand === 'Chromium');
  return { browser: b?.brand || 'Chrome', version: (navigator.userAgent.match(/Chrome\/([\d.]+)/) || [])[1] || '' };
}
function dropAll() {
  clearTimeout(graceTimer); clearTimeout(staleTimer);
  for (const e of entries.values()) stopTabcapture(e);
  entries.clear();
  toSW({ t: 'stop-all' }).catch(() => {});
}
function connect() {
  clearTimeout(reconnectTimer);
  const old = ws; ws = null; // one socket only: a port change and the startup config can both land here
  if (old) { old.close(); dropAll(); }
  let s;
  try { s = new WebSocket(`ws://127.0.0.1:${port}/`); } catch (x) { return schedule(); }
  s.binaryType = 'arraybuffer';
  ws = s;
  s.onopen = () => {
    backoff = 1000;
    // Keep captures across a reconnect: the daemon sends 'start' again for each stream it still holds
    // (TabBridge hello), right after this hello. Until then they send nothing; the rest are dropped.
    clearTimeout(graceTimer); clearTimeout(staleTimer);
    for (const e of entries.values()) { for (const n of e.streams) e.stale.add(n); e.streams.clear(); }
    staleTimer = setTimeout(() => { for (const e of [...entries.values()]) for (const n of [...e.stale]) removeStream(n); }, STALE_MS);
    s.send(JSON.stringify({ t: 'hello', ...brand(), ext: extVersion, browser_id: browserId, modes: ['hook', 'tabcapture'] }));
    s.send(JSON.stringify({ t: 'tabs', tabs: lastTabs }));
    toSW({ t: 'tabs?' }).catch(() => {});
  };
  s.onmessage = (ev) => {
    if (typeof ev.data !== 'string') return;
    let m; try { m = JSON.parse(ev.data); } catch (x) { return; }
    if (m.t === 'start') onStart(m); else if (m.t === 'stop') onStop(m); else if (m.t === 'route') onRoute(m);
  };
  s.onclose = () => {
    if (ws !== s) return;
    ws = null;
    clearTimeout(graceTimer); graceTimer = setTimeout(dropAll, GRACE_MS);
    schedule();
  };
}
function schedule() { reconnectTimer = setTimeout(connect, backoff); backoff = Math.min(backoff * 2, 30000); }

// --- messages from the service worker
chrome.runtime.onMessage.addListener((m, sender, reply) => {
  if (m?.to !== 'off') return false;
  if (m.t === 'k?') reply(hostK());
  else if (m.t === 'link?') reply({ linked: ws?.readyState === WebSocket.OPEN, port, captures: [...entries.values()].map((e) => e.tab) });
  else if (m.t === 'tabs') { lastTabs = m.tabs; if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ t: 'tabs', tabs: m.tabs })); }
  else if (m.t === 'config') setPort(m.port);
  else if (m.t === 'tab-closed') {
    for (const [key, e] of entries) if (e.tab === m.tab) teardown(key, e);
  }
  return false;
});

// offscreen documents have no chrome.runtime.getManifest: the worker supplies the version with the port
// No socket before the config has arrived: a hello without browser_id gets a per-connection id from the daemon,
// and streams cannot re-attach. The worker can miss the first ask while it starts up, so ask until it answers.
let configured = false, pushedPort = null;
function setPort(p) {
  if (!configured) { pushedPort = p; return; }
  if (ws && p === port) return;
  port = p; backoff = 1000; connect();
}
function loadConfig() {
  toSW({ t: 'config?' }).then((r) => {
    if (!r?.browser_id) throw new Error('no browser_id');
    extVersion = r.ext || ''; browserId = r.browser_id; configured = true;
    setPort(pushedPort ?? r.port ?? DEFAULT_PORT);
  }).catch(() => setTimeout(loadConfig, 500));
}
loadConfig();
