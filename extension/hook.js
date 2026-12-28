// earshot hook.js: MAIN world, document_start, every frame. Dormant until relay.js sends "start".
// Dormant cost: every connect() to an AudioDestinationNode goes through one per-context bus GainNode
// (bus -> out -> destination). On start, a recorder (AudioWorklet, ScriptProcessor fallback) is hung off
// each bus, and playing <audio>/<video> elements are captured with captureStream(). Chunks of 2048 planar
// stereo frames go to relay.js over a MessageChannel port handed over synchronously at load (see below).
(() => {
  if (window.__earshotHook) return;
  Object.defineProperty(window, '__earshotHook', { value: true });
  const CHUNK = 2048;
  const origConnect = AudioNode.prototype.connect, origDisc = AudioNode.prototype.disconnect;
  const OrigAC = window.AudioContext;
  const buses = new Map();      // AudioContext -> bus
  const media = new Map();      // media element -> own capture bus
  const viaGraph = new WeakSet(); // elements the page routes through createMediaElementSource (the graph bus has them)
  const modules = new WeakMap();  // ctx -> addModule promise
  let rec = null, nextSrc = 1, hooked = false, routeId = '';
  let mixG = 1, mixPan = 0; // this frame's tab gain (linear, 0..4) and pan (-1..1): route_tab gain_pct / pan

  // --- private channel to relay.js. Both content scripts run at document_start, before any page script, and
  // every dispatch below is synchronous, so no page listener exists yet to see port2. Whichever script runs
  // second completes the handover; relay.js keeps only the first port and confirms with 'earshot-port-taken'.
  const chan = new MessageChannel(), port = chan.port1;
  let handed = false;
  const hand = () => { if (!handed) window.dispatchEvent(new MessageEvent('earshot-port', { ports: [chan.port2] })); };
  window.addEventListener('earshot-port-taken', () => { handed = true; window.removeEventListener('earshot-relay-ready', hand); }, { once: true });
  window.addEventListener('earshot-relay-ready', hand);
  hand();
  port.onmessage = (e) => onCmd(e.data);
  const post = (msg, transfer = []) => port.postMessage(msg, transfer); // queued until relay.js listens
  // The first enumerateDevices of a document is slow (measured 0.6-2.6 s, Chromium 139, macOS; later ones under 1 ms):
  // route_tab looks its device label up within a 4 s reply limit, so a frame that makes sound warms the list once.
  // The original is kept: page code may wrap enumerateDevices later.
  const enumDevs = window.MediaDevices && MediaDevices.prototype.enumerateDevices;
  const devices = () => enumDevs.call(navigator.mediaDevices);
  const noteHooked = () => { if (!hooked) { hooked = true; post({ t: 'hooked' }); if (enumDevs && navigator.mediaDevices) devices().catch(() => {}); } };

  // --- presentation time (unix ms, when the frame is heard) of a context frame. getOutputTimestamp pairs context
  // time with performance time; unix = performance + (Date.now() - performance.now()) read now, not a stale timeOrigin.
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
  const latMs = (ctx) => ((ctx.outputLatency || 0) + (ctx.baseLatency || 0)) * 1000;
  // After setSinkId, Chromium restarts getOutputTimestamp().contextTime near 0 while currentTime keeps counting
  // (measured, Chromium 139: contextTime 0.49 s vs currentTime 2.04 s right after a switch), so its stamps are off
  // by the context's age. Such contexts are mapped from currentTime + output latency instead.
  // The switch also fires suspended -> running with no time skipped: that is not a context restart (see bus()).
  const sinkMoved = new WeakSet(), switching = new WeakSet();
  const origSink = OrigAC && OrigAC.prototype.setSinkId;
  if (origSink) OrigAC.prototype.setSinkId = function (...a) {
    const ctx = this; sinkMoved.add(ctx); switching.add(ctx);
    const p = origSink.apply(ctx, a);
    // cleared one task after it settles, so statechange events queued by the switch are still seen as part of it
    p.then(() => {}, () => {}).then(() => setTimeout(() => switching.delete(ctx), 0));
    return p;
  };
  function wallMs(ctx, frame) {
    const off = uo();
    const ts = !sinkMoved.has(ctx) && ctx.getOutputTimestamp && ctx.getOutputTimestamp();
    if (ts && ts.performanceTime > 0) return off + ts.performanceTime + (frame / ctx.sampleRate - ts.contextTime) * 1000;
    return off + performance.now() + (frame / ctx.sampleRate - ctx.currentTime) * 1000 + latMs(ctx); // no usable timestamp
  }
  function chunk(b, f0, l, r, path) {
    if (!rec) return;
    // channels the source had before the 2-ch recorder bus folded it: the page's destination (graph) or the track
    const ch = b.el ? b.ch ?? 2 : b.ctx.destination.channelCount, sh = b.el ? heardShift(b) : 0;
    post({ t: 'pcm', src: b.src, rate: b.ctx.sampleRate, ms: wallMs(b.ctx, f0) + sh, f0, epoch: b.epoch, path, lat: latMs(b.ctx) + sh, ch, l, r }, [l.buffer, r.buffer]);
  }
  // A captureStream()d element is recorded through the null-sink context, whose outputLatency is a placeholder, but
  // heard through its own sink: use that sink's outputLatency, read from an adoption context running on it (measured,
  // BlackHole 16ch: clip 30.4 ms early before, null sink 11 ms vs sink 43 ms). No context on that sink (a tab never
  // routed): no reading, no shift. Fixed once per sink, so the stamps do not wander with each latency reading.
  function heardShift(b) {
    const sink = b.el.sinkId || '';
    if (b.shSink !== sink) {
      for (const c of actxs) if (c.state === 'running' && (c.sinkId || '') === sink && c.outputLatency > 0) {
        b.shSink = sink; b.sh = (c.outputLatency - b.ctx.outputLatency) * 1000; break;
      }
    }
    return b.shSink === sink ? b.sh : 0;
  }

  const WORKLET = `registerProcessor('earshot-rec', class extends AudioWorkletProcessor {
    constructor() { super(); this.on = true; this.n = 0; this.f0 = 0; this.l = new Float32Array(${CHUNK}); this.r = new Float32Array(${CHUNK});
      this.port.onmessage = () => { this.on = false; }; }
    process(ins) {
      if (!this.on) return false;
      const c = ins[0], m = c && c.length ? c[0].length : 128;
      for (let k = 0; k < m; k++) {
        if (this.n === 0) this.f0 = currentFrame + k;
        this.l[this.n] = c && c.length ? c[0][k] : 0; this.r[this.n] = c && c.length ? (c[1] || c[0])[k] : 0;
        if (++this.n === ${CHUNK}) { this.port.postMessage({ f0: this.f0, l: this.l, r: this.r }, [this.l.buffer, this.r.buffer]);
          this.l = new Float32Array(${CHUNK}); this.r = new Float32Array(${CHUNK}); this.n = 0; }
      }
      return true;
    } });`;

  async function attach(b) {
    if (b.rec) return;
    const ctx = b.ctx, sink = new GainNode(ctx, { gain: 0 });
    b.rec = { sink };
    origConnect.call(sink, ctx.destination); // recorder must reach the destination to be pulled
    try {
      if (!modules.has(ctx)) modules.set(ctx, ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: 'text/javascript' }))));
      await modules.get(ctx);
      if (b.rec?.sink !== sink) return; // stopped meanwhile
      const w = new AudioWorkletNode(ctx, 'earshot-rec', { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 2, channelCountMode: 'explicit' });
      w.port.onmessage = (e) => chunk(b, e.data.f0, e.data.l, e.data.r, 'worklet');
      origConnect.call(b.tap || b.node, w); origConnect.call(w, sink); b.rec.node = w;
    } catch (e) { // strict CSP (blob: worklet blocked) or no AudioWorklet
      if (b.rec?.sink !== sink) return;
      const sp = ctx.createScriptProcessor(CHUNK, 2, 2);
      sp.onaudioprocess = (e) => {
        const ib = e.inputBuffer;
        // playbackTime is when this callback's OUTPUT plays; its input began 2 buffers earlier (measured on
        // Chromium 139 at buffer sizes 256..4096: onset frame = playbackTime * rate - 2 * bufferSize, exactly)
        chunk(b, Math.round(e.playbackTime * ctx.sampleRate) - 2 * CHUNK, ib.getChannelData(0).slice(),
          ib.getChannelData(ib.numberOfChannels > 1 ? 1 : 0).slice(), 'scriptprocessor');
      };
      origConnect.call(b.tap || b.node, sp); origConnect.call(sp, sink); b.rec.node = sp;
    }
    if (b.own && ctx.state === 'suspended') ctx.resume().catch(() => {});
  }
  function detach(b) {
    const r = b.rec; b.rec = null;
    if (!r) return;
    if (r.node) { r.node.port?.postMessage('off'); try { origDisc.call(b.tap || b.node, r.node); origDisc.call(r.node); } catch (e) {} }
    try { origDisc.call(r.sink); } catch (e) {}
  }

  function bus(ctx) {
    let b = buses.get(ctx);
    if (b) return b;
    const node = new GainNode(ctx, { channelCount: 2, channelCountMode: 'explicit' });
    const out = new GainNode(ctx, { gain: rec && rec.mute ? 0 : 1 });
    // Tab gain and pan as a 2x2 matrix (node -> split -> ll/rl/lr/rr -> merge): StereoPannerNode's equal-power
    // law with the gain folded in. At 100 % / pan 0 the direct terms are exactly 1 and the cross terms exactly 0, so
    // the path is bit-exact (a StereoPannerNode at pan 0 still adds R * cos(pi/2) to L). The recorder taps `merge`:
    // the tab stream is what the listener hears, gain and pan included (mute acts on `out` only).
    const split = new ChannelSplitterNode(ctx, { numberOfOutputs: 2 }), merge = new ChannelMergerNode(ctx, { numberOfInputs: 2 });
    const v = matrix(), mix = {};
    origConnect.call(node, split);
    for (const [k, from, to] of [['ll', 0, 0], ['rl', 1, 0], ['lr', 0, 1], ['rr', 1, 1]]) {
      mix[k] = new GainNode(ctx, { gain: v[k] });
      origConnect.call(split, mix[k], from); origConnect.call(mix[k], merge, 0, to);
    }
    origConnect.call(merge, out); origConnect.call(out, ctx.destination);
    b = { ctx, node, tap: merge, mix, out, src: nextSrc++, rec: null, epoch: 0 };
    buses.set(ctx, b);
    post({ t: 'ctx', rate: ctx.sampleRate });
    // a closed context never plays again: drop it so the map does not keep it (and its graph) alive.
    // A suspend/resume keeps currentFrame contiguous while the heard time jumps: a new epoch makes the mixer re-anchor.
    ctx.addEventListener('statechange', () => {
      if (ctx.state === 'closed') { detach(b); buses.delete(ctx); } else if (ctx.state === 'running' && !switching.has(ctx)) b.epoch++;
    });
    if (routeId && ctx.setSinkId) ctx.setSinkId(routeId).catch(() => {});
    noteHooked();
    if (rec) attach(b);
    return b;
  }

  const isDest = (d) => d instanceof AudioDestinationNode && !(d.context instanceof OfflineAudioContext) && d.context.state !== 'closed';
  AudioNode.prototype.connect = function (d, ...a) {
    if (!isDest(d)) return origConnect.call(this, d, ...a);
    origConnect.call(this, bus(d.context).node, ...a);
    return d;
  };
  AudioNode.prototype.disconnect = function (d, ...a) {
    return origDisc.call(this, d && isDest(d) ? (buses.get(d.context)?.node ?? d) : d, ...a);
  };
  const origMES = OrigAC && OrigAC.prototype.createMediaElementSource;
  if (origMES) OrigAC.prototype.createMediaElementSource = function (el) { viaGraph.add(el); return origMES.call(this, el); };

  // --- <audio>/<video> played directly: captureStream() (never createMediaElementSource: one-shot, breaks sites)
  // One context per frame records them all. It only records, so it opens no output device: sinkId {type: 'none'}
  // (Chromium 110+). A context on a real device starts an output stream there, measured to cut that device for every
  // app (an 'interactive' context: 10.7 ms of zeros) or this browser's other streams (18-23 ms). Without 'none'
  // support: a 'playback' context on the default device, which never cut other apps.
  let recCtx = null;
  function recContext() {
    if (recCtx && recCtx.state !== 'closed') return recCtx;
    try { recCtx = new OrigAC({ sinkId: { type: 'none' } }); } catch (e) { recCtx = new OrigAC({ latencyHint: 'playback' }); }
    return recCtx;
  }
  function dropMedia(b) { // stop recording one element; the shared context stays
    b.rd?.cancel().catch(() => {}); b.rd = null;
    detach(b);
    try { if (b.input) origDisc.call(b.input); } catch (e) {}
    b.stream.getTracks().forEach((t) => t.stop());
  }
  function hookMedia(el) {
    if (!rec || media.has(el) || viaGraph.has(el) || !el.captureStream) return;
    let stream;
    try { stream = el.captureStream(); } catch (e) { return; } // e.g. cross-origin media without CORS
    const ctx = recContext();
    const b = { ctx, node: new GainNode(ctx, { channelCount: 2, channelCountMode: 'explicit' }), src: nextSrc++, own: true, el, stream, rec: null, epoch: 0 };
    const link = () => {
      const tr = stream.getAudioTracks()[0];
      if (b.linked || !tr) return;
      b.linked = true; b.ch = tr.getSettings?.().channelCount;
      if (!readTrack(b, tr)) viaCtx(b);
    };
    stream.addEventListener('addtrack', link); link();
    media.set(el, b); watch(el);
    if (rec.mute) { b.mutedByUs = !el.muted; if (b.mutedByUs) fadeMute(el, true); }
    noteHooked();
  }
  // Through the null-sink context (Web Audio). Its stamps miss a delay Chromium sets at each start (captureStream ->
  // MediaStreamAudioSourceNode, invisible to the page): measured 0..4 ms or about 17-20 ms late. Used when the
  // track cannot be read directly (readTrack).
  function viaCtx(b) {
    b.input = b.ctx.createMediaStreamSource(b.stream); origConnect.call(b.input, b.node);
    attach(b);
  }
  // unix ms minus performance ms to ~0.1 ms, read at a Date.now() edge (1 ms steps); spins up to 1 ms
  function uoEdge() {
    const d0 = Date.now();
    let p, d;
    do { p = performance.now(); d = Date.now(); } while (d === d0);
    return d - p;
  }
  // The captured track read directly (MediaStreamTrackProcessor): the samples as Chromium delivers them, each AudioData
  // stamped on the mach host clock (TimeTicks, us) at Now() - D, D = the element's output delay, when its renderer
  // made it; it is heard at Now() + D (Chromium html_audio_element_capturer_source.cc). Measured on BlackHole 16ch over
  // 8 restarts: heard - stamp = 85.1 +- 0.2 ms, and AudioData read without a backlog arrive D = 42.55 ms after their
  // stamp: heard = stamp + 2 D. D is the floor of the last LAGS read lags (backlog only adds): the smallest lag that 2
  // other lags confirm within 1 ms. Under load (measured, load average 200-300) the renderer emits a single chunk stamped about D
  // late on every element of the sink (lag ~0 ms, then back to cadence): a plain minimum took it as D for LAGS chunks
  // (stamps 85 ms early) and its stamp jump as dropped audio. A lag below the floor by over half a chunk cannot be real
  // (read before it was heard-delayed): that stamp is wrong, not the audio, so the chunk keeps the cadence stamp. A real
  // change of D (another sink) holds, so the floor follows it after 3 chunks. The host clock
  // maps to unix through P = host - performance (rec.P, fixed at start) and the wall clock read now (uo()).
  // Needs rec.P, <= 2 channels and the null-sink context's rate (no resampling here); otherwise viaCtx.
  const LAGS = 64, HOLD = 4; // ~1.4 s of lags; the first HOLD chunks wait until D has a few lags
  // the smallest lag two others confirm within 1 ms (clean reads cluster to a fraction of a ms; a lone low lag is a bad
  // stamp). The first chunks wait for a confirmed lag. shortcut: after LAGS chunks with none (every read backlogged
  // differently), the plain minimum.
  const floorLag = (a) => { // null: no lag confirmed yet
    const s = [...a].sort((x, y) => x - y);
    for (let i = 0; i + 2 < s.length; i++) if (s[i + 2] - s[i] <= 1) return s[i];
    return null;
  };
  function readTrack(b, tr) {
    if (rec.P == null || !window.MediaStreamTrackProcessor || b.ch > 2) return false;
    let rd;
    try { rd = new MediaStreamTrackProcessor({ track: tr, maxBufferSize: 48 }).readable.getReader(); } catch (e) { return false; }
    b.rd = rd;
    const P = rec.P, lags = [], held = [];
    let f0 = 0, next = null;
    (async () => {
      for (;;) {
        let ad;
        try { const x = await rd.read(); if (x.done) return; ad = x.value; } catch (e) { return; }
        let ts = ad.timestamp / 1000;
        const n = ad.numberOfFrames, rate = ad.sampleRate, half = n * 500 / rate, lag = performance.now() - ts;
        lags.push(lag); if (lags.length > LAGS) lags.shift();
        const fl = floorLag(lags), D = (fl ?? Math.min(...lags)) + P;
        const fallBack = () => { ad?.close(); rd.cancel().catch(() => {}); b.rd = null; if (rec && media.get(b.el) === b) viaCtx(b); };
        if (next === null && !(rate === b.ctx.sampleRate && ad.numberOfChannels <= 2)) return fallBack(); // another rate
        if (next !== null) {
          if (lag + P < D - half) ts = next; // a stamp too late to be real: the cadence stamp
          // AudioData the processor dropped (its queue was full): the stamps jump, so does f0 (the mixer re-anchors)
          else if (Math.abs(ts - next) > half) f0 += Math.round((ts - next) * rate / 1000);
          next = ts + n * 1000 / rate;
        }
        const l = new Float32Array(n), r = new Float32Array(n);
        ad.copyTo(l, { planeIndex: 0, format: 'f32-planar' });
        if (ad.numberOfChannels > 1) ad.copyTo(r, { planeIndex: 1, format: 'f32-planar' }); else r.set(l);
        ad.close(); ad = null;
        held.push({ ts, lag, n, f0, l, r }); f0 += n;
        if (lags.length < HOLD || !rec || b.rd !== rd) continue;
        if (next === null && fl === null && held.length < LAGS) continue;
        if (next === null) { // first flush: D has HOLD lags now. The held chunks take their stamps from one good one by
          // cadence (any of them, the first too, can carry the bad stamp), and the clock check uses this D
          if (!(D > 0 && D < 1000)) { held.length = 0; return fallBack(); } // another clock
          let a = held.length - 1;
          while (a > 0 && held[a].lag + P < D - held[a].n * 500 / rate) a--;
          for (let k = a - 1; k >= 0; k--) held[k].ts = held[k + 1].ts - held[k].n * 1000 / rate;
          for (let k = a + 1; k < held.length; k++) held[k].ts = held[k - 1].ts + held[k - 1].n * 1000 / rate;
          const z = held[held.length - 1]; next = z.ts + z.n * 1000 / rate;
        }
        for (const c of held.splice(0)) {
          post({ t: 'pcm', src: b.src, rate, ms: c.ts + 2 * D - P + uo(), f0: c.f0, epoch: b.epoch, path: 'mstp', lat: D,
            ch: b.ch ?? 2, l: c.l, r: c.r }, [c.l.buffer, c.r.buffer]);
        }
      }
    })();
    return true;
  }
  const origPlay = HTMLMediaElement.prototype.play;
  HTMLMediaElement.prototype.play = function (...a) {
    if (rec) hookMedia(this);
    if (routeId && this.setSinkId) this.setSinkId(routeId).catch(() => {});
    // detached elements (new Audio()) never reach the document listener below
    if (!neutral()) this.addEventListener('playing', () => mixMedia(this), { once: true });
    return origPlay.apply(this, a);
  };
  document.addEventListener('playing', (e) => {
    if (!(e.target instanceof HTMLMediaElement)) return;
    noteHooked();
    if (!neutral()) mixMedia(e.target); // before hookMedia: an adopted element is recorded through its bus instead
    if (rec) hookMedia(e.target);
  }, true);
  let observer = null;
  const scan = () => document.querySelectorAll('audio,video').forEach((el) => { if (!el.paused) hookMedia(el); });

  // mute/unmute as a 10 ms linear ramp instead of a 0/1 step (which clicks); linear reaches exactly 0, so the
  // muted output is digital silence (an exponential approach never gets there)
  const setOut = (b, g) => {
    const p = b.out.gain, t = b.ctx.currentTime;
    p.cancelScheduledValues(t); p.setValueAtTime(p.value, t); p.linearRampToValueAtTime(g, t + 0.01);
  };

  // Media elements played directly have no gain node of ours, and el.muted is a 0/1 step (a click). Fade el.volume
  // in dB over FADE_MS, then mute. Measured (Chromium 139): captureStream() keeps full level whatever el.volume (> 0)
  // or el.muted, so the recording is untouched; volume exactly 0 once dipped the captured level, so the fade stops
  // at -60 dB and mutes there. Time-based: a throttled timer shortens the fade, never stretches it.
  const FADE_MS = 10, FLOOR = 1e-3, fades = new WeakMap(); // el -> { v0, n }: a new fade supersedes a running one
  function fadeMute(el, on) {
    const f = fades.get(el) || { v0: el.volume, n: 0 }, n = ++f.n, v0 = f.v0, t0 = performance.now();
    fades.set(el, f);
    if (!on) { el.volume = v0 * FLOOR; el.muted = false; }
    const step = () => {
      if (f.n !== n) return;
      const k = Math.min(1, (performance.now() - t0) / FADE_MS);
      if (k >= 1) { if (on) el.muted = true; el.volume = v0; fades.delete(el); return; }
      el.volume = v0 * Math.pow(FLOOR, on ? k : 1 - k);
      setTimeout(step, 1);
    };
    step();
  }

  // Equal-power pan matrix (Web Audio StereoPannerNode, stereo input) times gain. cos(pi/2) is 6e-17 in floats:
  // snapped to 0 so pan 0 and pan +1 give exact zeros.
  function matrix(g = mixG, pan = mixPan) {
    const th = (pan <= 0 ? pan + 1 : pan) * Math.PI / 2, c = Math.abs(Math.cos(th)) < 1e-9 ? 0 : Math.cos(th), s = Math.sin(th);
    return pan <= 0 ? { ll: g, rl: g * c, lr: 0, rr: g * s } : { ll: g * c, rl: 0, lr: g * s, rr: g };
  }
  // A linear 50 ms ramp, not setTargetAtTime: it reaches the exact target, so back at 100 % / pan 0 the path is
  // bit-exact again (an exponential approach never arrives). The ramp starts from an explicit setValueAtTime: with
  // cancelAndHoldAtTime alone (no event after t, so nothing held) Chromium ramped from the previous ramp's end time,
  // a step measured as a click (recurrence residual 0.11 at -24 dBFS).
  const RAMP_S = 0.05;
  function setMix(b) {
    const t = b.ctx.currentTime, v = matrix();
    for (const k in v) {
      const p = b.mix[k].gain;
      p.cancelScheduledValues(t); p.setValueAtTime(p.value, t); p.linearRampToValueAtTime(v[k], t + RAMP_S);
    }
  }
  // clamp at the trust boundary (the page world could post anything); a non-number keeps the current value
  const clamp = (x, lo, hi, cur) => (x == null || !Number.isFinite(+x) ? cur : Math.min(hi, Math.max(lo, +x)));
  const neutral = () => mixG === 1 && mixPan === 0;

  // --- tab gain/pan for <audio>/<video> played directly. Off neutral, each playing element is adopted once into its
  // context shared per sink (adoptCtx) through a bus like the page's, so the same matrix and recorder apply;
  // at neutral nothing is adopted (the browser's own path stays). Adoption is one-way (createMediaElementSource is
  // one-shot): back at neutral the matrix is 1/0/0/1 again. createMediaElementSource plays SILENCE for data that is
  // cross-origin without CORS, or EME-protected; captureStream() refuses exactly those (Chromium checks the same
  // flags), so it is the probe. Those elements, and any whose context cannot run on the element's sink, get
  // el.volume instead: gain <= 100 % only, pan and boost are reported as unadjusted.
  // volBase: el -> the page's own volume. shortcut: a volume the page sets while we scale it is overwritten at the next
  // gain change; upgrade = follow 'volumechange'
  // srcOf: adopted el -> { s: its MediaElementSource, b: its bus }; live: adopted elements whose source is connected
  // (the graph holds those anyway). An element that ends or is emptied is let go (source disconnected, volume or
  // recorder released) and taken back on 'play', so a playlist of new Audio() per track does not pile up.
  const srcOf = new WeakMap(), live = new Set(), volBase = new Map(), pending = new WeakSet(), watched = new WeakSet();
  function watch(el) {
    if (watched.has(el)) return;
    watched.add(el);
    const gone = () => {
      const a = srcOf.get(el);
      if (a && live.delete(el)) try { origDisc.call(a.s); } catch (e) {}
      if (volBase.has(el)) { vramps.set(el, (vramps.get(el) || 0) + 1); el.volume = volBase.get(el); volBase.delete(el); } // not playing: no step heard
      const m = media.get(el);
      if (m) { media.delete(el); dropMedia(m); if (m.mutedByUs) el.muted = false; }
    };
    el.addEventListener('ended', gone); el.addEventListener('emptied', gone);
    el.addEventListener('play', () => { const a = srcOf.get(el); if (a && !live.has(el)) { origConnect.call(a.s, a.b.node); live.add(el); } });
  }
  // el.volume ramp, in dB when both ends are > 0 (as fadeMute), linear otherwise; a newer ramp supersedes it
  const vramps = new WeakMap();
  // Chromium applies el.volume once per output buffer (21 ms at 1024 frames / 48 kHz, measured): a dB ramp is a
  // staircase, so it lasts at least VOL_MS_PER_DB per dB, steps of about 1 dB (2.5 dB steps measured as clicks)
  const VOL_MS_PER_DB = 25;
  function rampVol(el, to, ms) {
    const n = (vramps.get(el) || 0) + 1, from = el.volume, t0 = performance.now(), db = from > 0 && to > 0;
    if (db) ms = Math.max(ms, Math.abs(20 * Math.log10(to / from)) * VOL_MS_PER_DB);
    vramps.set(el, n);
    return new Promise((done) => {
      const step = () => {
        if (vramps.get(el) !== n) return done();
        const k = Math.min(1, (performance.now() - t0) / ms);
        el.volume = k >= 1 ? to : db ? from * Math.pow(to / from, k) : from + (to - from) * k;
        if (k >= 1) return done();
        setTimeout(step, 1);
      };
      step();
    });
  }
  const clean = (el) => { try { el.captureStream().getTracks().forEach((t) => t.stop()); return true; } catch (e) { return false; } };
  // One adoption context per sink, shared by every adopted element of the frame, opened with latencyHint 'playback'.
  // Measured (Chromium 139, macOS, device:BlackHole 16ch): a default ('interactive', 256-frame) context lowers the
  // device's IO buffer size, and CoreAudio restarts IO for EVERY client of the device: 10.7 ms of exact zeros, a
  // non-Chrome player included. A 'playback' context never did that; its start still cuts 18-23 ms out of this
  // browser's other streams on that sink, so route() opens it ahead (a sink switch is a cut anyway), not the first
  // gain change. Kept running: a suspend/resume would reopen the stream.
  // A context that ever took an element is never closed: closing it left that element playing silent for good
  // (measured: the element stays bound to its dead MediaElementSource). Unused ones close (closeUnused).
  // Looked up by the context's current sinkId, so a context route() moved is reused, not duplicated.
  const actxs = new Set(), opening = new Map(), usedCtx = new WeakSet();
  function adoptCtx(sink) {
    for (const c of actxs) if (c.state === 'closed') actxs.delete(c); else if ((c.sinkId || '') === sink) return Promise.resolve(c);
    if (opening.has(sink)) return opening.get(sink);
    const q = (async () => {
      let ctx;
      try { ctx = new OrigAC({ sinkId: sink, latencyHint: 'playback' }); } catch (e) { return null; }
      // never let the element's sound move device (a context without sinkId support would start on the default)
      if ((ctx.sinkId || '') !== sink) { ctx.close().catch(() => {}); return null; }
      await Promise.race([ctx.resume().catch(() => {}), new Promise((r) => setTimeout(r, 300))]);
      if (ctx.state !== 'running') { ctx.close().catch(() => {}); return null; } // no autoplay right: it would play silent
      return ctx;
    })().then((c) => { opening.delete(sink); if (c) actxs.add(c); return c; }); // null: retried later (after a gesture)
    opening.set(sink, q);
    return q;
  }
  function closeUnused(keepSink) {
    for (const c of actxs) if (!usedCtx.has(c) && (c.sinkId || '') !== keepSink) { actxs.delete(c); c.close().catch(() => {}); }
  }
  async function adopt(el) {
    if (!OrigAC || !origMES || !el.captureStream || !clean(el)) return false;
    // No el.volume dip: Chromium applies el.volume once per output buffer (1024 frames at 48 kHz, measured), so a
    // 10 ms dip was 2-3 hard steps (-23, -42, +59 dB), each a click. Into a context already running on the element's
    // sink (route() opens it), the switch measured sample-continuous (phase kept, no hole), so the graph takes over at
    // the direct path's level: a new bus starts at the neutral matrix and ramps to the tab's gain/pan in Web Audio.
    const ctx = await adoptCtx(el.sinkId || '');
    if (!ctx || el.paused || viaGraph.has(el)) return false;
    const s = origMES.call(ctx, el);
    viaGraph.add(el); usedCtx.add(ctx);
    const m = media.get(el); // its captureStream recorder: the bus records it from now on, after gain/pan
    if (m) { media.delete(el); dropMedia(m); if (m.mutedByUs) el.muted = false; } // the bus `out` mutes now
    const fresh = !buses.has(ctx), b = bus(ctx);
    if (fresh) { const v = matrix(1, 0); for (const k in v) b.mix[k].gain.value = v[k]; setMix(b); }
    origConnect.call(s, b.node);
    srcOf.set(el, { s, b }); live.add(el); watch(el);
    return true;
  }
  async function mixMedia(el) {
    if (srcOf.has(el) || pending.has(el) || (viaGraph.has(el) && !volBase.has(el))) return;
    if (!volBase.has(el) && !neutral()) {
      pending.add(el);
      const ok = await adopt(el).catch(() => false);
      pending.delete(el);
      if (ok) return;
    }
    if (!volBase.has(el)) { if (neutral()) return; volBase.set(el, el.volume); watch(el); }
    const base = volBase.get(el);
    if (neutral()) volBase.delete(el); // back to the page's own volume, exactly
    await rampVol(el, base * Math.min(mixG, 1), RAMP_S * 1000);
  }

  // --- commands from relay.js
  async function onCmd(m) {
    if (m.t === 'start') {
      // P: mach host clock minus this frame's performance clock, from the wall-minus-host pair k sent now (fresh: a
      // frame that joins late gets it as of its join). Both clocks stop in sleep, so P holds for the frame's life.
      rec = { mute: !!m.mute, P: Number.isFinite(m.k) ? uoEdge() - m.k : null };
      for (const b of buses.values()) { setOut(b, rec.mute ? 0 : 1); attach(b); }
      scan();
      if (!observer) { observer = new MutationObserver(scan); observer.observe(document, { childList: true, subtree: true }); }
    } else if (m.t === 'stop') {
      rec = null;
      observer?.disconnect(); observer = null;
      for (const b of buses.values()) { setOut(b, 1); detach(b); }
      for (const [el, b] of media) { dropMedia(b); if (b.mutedByUs) fadeMute(el, false); }
      media.clear();
      if (recCtx) { recCtx.close().catch(() => {}); recCtx = null; }
      closeUnused(routeId); // the routed sink keeps its context: the next gain change and heardShift() use it
    } else if (m.t === 'route') {
      try {
        const r = { n: m.keep ? 0 : await route(m.label) };
        if (m.gain_pct != null || m.pan != null) {
          mixG = clamp(m.gain_pct, 0, 400, mixG * 100) / 100; mixPan = clamp(m.pan, -1, 1, mixPan);
          let n = 0;
          for (const b of buses.values()) if (b.ctx.state !== 'closed') { setMix(b); n++; }
          // shortcut: only elements in the document or played after this call; a detached element already playing
          // is missed (no reference to it), upgrade = track elements from play()
          const els = new Set([...document.querySelectorAll('audio,video')].filter((el) => !el.paused));
          for (const el of volBase.keys()) els.add(el); // volume-only elements also go back to neutral while paused
          await Promise.all([...els].map(mixMedia));
          const playing = (s) => [...s].filter((el) => !el.paused).length;
          r.mixed = n; r.media_adjusted = playing(live); r.media_volume_only = playing(volBase.keys());
          r.media_unadjusted = mixG > 1 || mixPan !== 0 ? r.media_volume_only : 0; // their boost / pan is not applied
          r.gain_pct = mixG * 100; r.pan = mixPan;
          if (m.keep && neutral()) closeUnused(routeId); // back at neutral: only the routed sink's context stays
        }
        post({ t: 'routed', ...r });
      } catch (e) { post({ t: 'routed', error: String(e.message || e) }); }
    }
  }

  // setSinkId on this frame's AudioContexts and media elements; device ids are salted per origin, so match by label.
  async function route(label) {
    let id = '';
    if (label != null) {
      if (!enumDevs || !navigator.mediaDevices) throw new Error('no mediaDevices here (insecure http page?)');
      const outs = (await devices()).filter((d) => d.kind === 'audiooutput');
      if (!outs.some((d) => d.label)) throw new Error('output device labels are empty: allow microphone access for this site once (labels need it), then retry');
      const d = outs.find((x) => x.label === label) || outs.find((x) => x.label.includes(label));
      if (!d) throw new Error(`no output device labelled '${label}' (have: ${outs.map((x) => x.label).join(', ')})`);
      id = d.deviceId;
    }
    routeId = id;
    let n = 0;
    for (const ctx of buses.keys()) if (ctx.setSinkId && ctx.state !== 'closed') { await ctx.setSinkId(id); n++; }
    for (const el of document.querySelectorAll('audio,video')) if (el.setSinkId && !viaGraph.has(el)) { await el.setSinkId(id); n++; }
    closeUnused(id); // an unused context left on another sink (used ones moved with the buses above)
    if (OrigAC && origMES && document.querySelector('audio,video')) adoptCtx(id); // opened now: a later gain change adds no stream
    return n;
  }
})();
