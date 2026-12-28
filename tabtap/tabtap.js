// tabtap.js: per-tab audio recorder. Inject into a page BEFORE it builds its audio graph.
// Every connect() to an AudioDestinationNode is rerouted: node -> bus -> out(gain) -> destination,
// and the bus also feeds a recorder. mute(true) ramps only `out` to 0, so the owner hears nothing
// while the recording keeps the signal. API: window.__tabtap
// The recorder is a tap: it writes the float signal verbatim (32-bit float WAV, no clamp, no resample).
// Every block is stamped with its context frame; stop() places each context on one shared "heard"
// timeline (getOutputTimestamp) and reports every discontinuity as metadata (capture_holes).
(() => {
  if (window.__tabtap) return;
  const T = (window.__tabtap = { recording: false, muted: false, buses: new Map(), media: [], wav: null });
  const origConnect = AudioNode.prototype.connect, origDisc = AudioNode.prototype.disconnect;
  const BLOCK = 4096;
  const HOLE_MS = 3; // gaps under ~2 render quanta (2.7 ms at 48 kHz) are anchor jitter, not holes
  const WORKLET = `class R extends AudioWorkletProcessor{constructor(){super();this.on=false;this.n=0;this.f0=0;this.b=[new Float32Array(${BLOCK}),new Float32Array(${BLOCK})];
    this.port.onmessage=e=>{if(e.data==='on'){this.on=true;this.n=0;}else if(e.data==='off'){this.on=false;this.send();this.port.postMessage('flushed');}};}
    send(){if(!this.n)return;const l=this.b[0].slice(0,this.n),r=this.b[1].slice(0,this.n),f=this.f0;this.n=0;this.port.postMessage({f,l,r},[l.buffer,r.buffer]);}
    process(i){if(!this.on)return true;const c=i[0],m=128;
      if(this.n&&currentFrame!==this.f0+this.n)this.send();if(!this.n)this.f0=currentFrame;
      for(let k=0;k<m;k++){this.b[0][this.n]=c&&c[0]?c[0][k]:0;this.b[1][this.n]=c&&c[0]?(c[1]||c[0])[k]:0;this.n++;}
      if(this.n>=${BLOCK})this.send();return true;}}registerProcessor('tabtap-rec',R);`;

  // Anchor: ctx time c (s) is heard at performance time p (ms). Taken only while the context runs.
  function anchor(b) {
    const ctx = b.ctx, seg = b.segs[b.segs.length - 1];
    if (ctx.state !== 'running' || !seg) return;
    const ts = ctx.getOutputTimestamp ? ctx.getOutputTimestamp() : { contextTime: 0, performanceTime: 0 };
    seg.anchor = (ts.contextTime > 0 || ts.performanceTime > 0)
      ? { c: ts.contextTime, p: ts.performanceTime, exact: true }
      : { c: ctx.currentTime, p: performance.now(), exact: false };
  }
  // A suspend/resume cycle makes a new segment: ctx time freezes while wall time runs on, so each
  // segment keeps its own anchor and the wall-time gap between segments becomes a flagged hole.
  function track(b) {
    b.ctx.addEventListener('statechange', () => {
      const ctx = b.ctx, seg = b.segs[b.segs.length - 1];
      if (ctx.state === 'running') {
        if (seg.suspended) b.segs.push({ startFrame: seg.frozen, anchor: null }); // ctx time resumes where it froze
        anchor(b);
      } else {
        if (!seg.anchor) seg.anchor = { c: ctx.currentTime, p: performance.now(), exact: false };
        if (!seg.suspended) { seg.suspended = true; seg.frozen = Math.round(ctx.currentTime * ctx.sampleRate); }
      }
    });
    anchor(b);
  }
  setInterval(() => { for (const b of T.buses.values()) anchor(b); }, 100);

  function attachRecorder(ctx, b) {
    const sink = new GainNode(ctx, { gain: 0 });
    origConnect.call(sink, ctx.destination); // recorder nodes must reach the destination to be pulled
    const fallback = () => { // ScriptProcessor fallback (strict CSP or no AudioWorklet); frame is approximate
      const sp = ctx.createScriptProcessor(BLOCK, 2, 2);
      sp.onaudioprocess = (e) => {
        if (!T.recording) return;
        const l = e.inputBuffer.getChannelData(0).slice(), r = e.inputBuffer.getChannelData(1).slice();
        // playbackTime is when this callback's OUTPUT plays; its input began 2 buffers earlier (measured on
        // Chromium 139 at buffer sizes 256..4096, see extension/hook.js: onset = playbackTime * rate - 2 * bufferSize)
        b.blocks.push({ f: Math.round(e.playbackTime * ctx.sampleRate) - 2 * BLOCK, l, r });
      };
      origConnect.call(b.node, sp); origConnect.call(sp, sink); b.kind = 'scriptprocessor'; b.timing = 'approximate';
    };
    b.ready = (async () => {
      try {
        const url = URL.createObjectURL(new Blob([WORKLET], { type: 'text/javascript' }));
        await ctx.audioWorklet.addModule(url);
        const w = new AudioWorkletNode(ctx, 'tabtap-rec', { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 2, channelCountMode: 'explicit' });
        w.port.onmessage = (e) => {
          if (e.data === 'flushed') { if (b.flushed) b.flushed(); }
          else b.blocks.push(e.data);
        };
        origConnect.call(b.node, w); origConnect.call(w, sink); b.w = w; b.kind = 'worklet';
        if (T.recording) w.port.postMessage('on'); // context created (or recorder ready) after start()
      } catch (e) { fallback(); }
    })();
  }

  function bus(ctx) {
    let b = T.buses.get(ctx);
    if (b) return b;
    const node = new GainNode(ctx, { channelCount: 2, channelCountMode: 'explicit' });
    const out = new GainNode(ctx, { gain: T.muted ? 0 : 1 });
    origConnect.call(node, out); origConnect.call(out, ctx.destination);
    b = { ctx, node, out, rate: ctx.sampleRate, blocks: [], segs: [{ startFrame: 0, anchor: null }], kind: null, timing: 'exact',
      destCh: ctx.destination.channelCount, createdPerf: performance.now(), createdWhileRec: T.recording };
    T.buses.set(ctx, b);
    track(b); attachRecorder(ctx, b);
    return b;
  }

  const isDest = (d) => d instanceof AudioDestinationNode && !(d.context instanceof OfflineAudioContext);
  AudioNode.prototype.connect = function (d, ...a) {
    return origConnect.call(this, isDest(d) ? bus(d.context).node : d, ...a) && d;
  };
  AudioNode.prototype.disconnect = function (d, ...a) {
    return origDisc.call(this, d && isDest(d) ? bus(d.context).node : d, ...a);
  };

  // <audio>/<video> played directly (not via createMediaElementSource): capture their stream.
  function hookMedia() {
    for (const el of document.querySelectorAll('audio,video')) {
      if (T.media.some((m) => m.el === el) || !el.captureStream) continue;
      try {
        const stream = el.captureStream();
        if (!stream.getAudioTracks().length) continue;
        const ctx = new AudioContext(), src = ctx.createMediaStreamSource(stream);
        const b = { ctx, node: new GainNode(ctx, { channelCount: 2, channelCountMode: 'explicit' }), rate: ctx.sampleRate, blocks: [],
          segs: [{ startFrame: 0, anchor: null }], kind: null, timing: 'exact', destCh: 2, createdPerf: performance.now(), createdWhileRec: T.recording, el };
        origConnect.call(src, b.node); attachRecorder(ctx, b); track(b);
        T.media.push(b); T.buses.set(ctx, b);
        if (T.muted) fadeMute(el, true);
      } catch (e) {}
    }
  }

  // Media elements have no gain node of ours, and el.muted is a 0/1 step (a click): fade el.volume in dB, then mute.
  // captureStream() keeps full level whatever el.volume (> 0) or el.muted (measured, Chromium 139, extension/hook.js);
  // volume exactly 0 once dipped the captured level, so the fade stops at -60 dB. Time-based (throttled timers
  // shorten it, never stretch it); muteState() counts an element as muted only once its fade is done.
  const FADE_MS = 10, FLOOR = 1e-3, fades = new WeakMap();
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

  // Mute is ramped (5 ms time constant) so toggling does not click the owner's monitors.
  // lease: seconds after which a mute undoes itself, in case the controlling process dies.
  T.mute = (on = true, lease = 0) => {
    T.muted = !!on;
    clearTimeout(T.leaseTimer);
    if (on && lease > 0) T.leaseTimer = setTimeout(() => T.mute(false), lease * 1000);
    for (const b of T.buses.values()) {
      if (b.out) b.out.gain.setTargetAtTime(on ? 0 : 1, b.ctx.currentTime, 0.005);
      if (b.el && (fades.has(b.el) || b.el.muted !== !!on)) fadeMute(b.el, !!on);
    }
    return T.muted;
  };
  T.muteState = () => ({ muted: T.muted, gains: [...T.buses.values()].filter((b) => b.out && b.ctx.state === 'running').map((b) => b.out.gain.value),
    elements_muted: T.media.filter((b) => b.el.muted).length });

  T.start = async () => {
    hookMedia();
    await Promise.all([...T.buses.values()].map((b) => b.ready));
    T.recording = true; // before 'on' so a recorder that becomes ready now still starts
    for (const b of T.buses.values()) {
      b.blocks = []; b.createdWhileRec = false; anchor(b);
      if (b.w) b.w.port.postMessage('on');
    }
    T.wav = null; T.t0 = performance.now();
    return { contexts: T.buses.size, kinds: [...T.buses.values()].map((b) => b.kind) };
  };

  const dbfs = (v) => (v > 0 ? 20 * Math.log10(v) : null); // silence is null, never -999

  // assemble(buses, {rate}): pure function of recorded blocks -> shared timeline (no resampling, no clamp).
  const assemble = (bs, opts = {}, stopPerf = 0) => {
    const holes = [], excluded = [];
    const tOf = (seg, F, rate) => seg.anchor.p + (F / rate - seg.anchor.c) * 1000;
    // 1. cut each block at segment boundaries, stamp each piece with its heard time
    const per = bs.map((b, ci) => {
      const pieces = [];
      for (const blk of b.blocks) for (let s = 0; s < blk.l.length;) {
        const F = blk.f + s;
        let si = 0; while (si + 1 < b.segs.length && F >= b.segs[si + 1].startFrame) si++;
        const nxt = b.segs[si + 1], e = nxt ? Math.min(blk.l.length, nxt.startFrame - blk.f) : blk.l.length;
        if (b.segs[si].anchor) pieces.push({ ci, si, F, n: e - s, l: blk.l.subarray(s, e), r: blk.r.subarray(s, e), t: tOf(b.segs[si], F, b.rate) });
        s = e;
      }
      return pieces;
    });
    // 2. one rate only: mixed rates are flagged, not resampled
    const tot = {};
    bs.forEach((b, i) => { tot[b.rate] = (tot[b.rate] || 0) + per[i].reduce((s, p) => s + p.n, 0); });
    const rate = opts.rate || +Object.keys(tot).sort((a, b) => tot[b] - tot[a])[0] || 48000;
    const inc = [];
    bs.forEach((b, i) => {
      if (b.rate === rate) { inc.push(i); return; }
      const frames = per[i].reduce((s, p) => s + p.n, 0);
      excluded.push({ context: i, sampleRate: b.rate, frames, seconds: frames / b.rate, reason: `rate differs from ${rate}; not resampled` });
    });
    // 3. holes per included context
    let T0 = Infinity, T1 = -Infinity;
    for (const i of inc) for (const p of per[i]) { T0 = Math.min(T0, p.t); T1 = Math.max(T1, p.t + p.n * 1000 / rate); }
    for (const x of excluded) { const p = per[x.context]; if (p.length) { T0 = Math.min(T0, p[0].t); T1 = Math.max(T1, p[p.length - 1].t); } }
    if (!isFinite(T0)) { T0 = 0; T1 = 0; }
    // scope 'stream': the mixed clip itself has a discontinuity there (masks events). scope 'source': one context's
    // audio is missing from the mix while the mix stays continuous (reported per source, masks nothing).
    const hole = (t, dur, kind, ci, cause) => holes.push(cause
      ? { at_s: (t - T0) / 1000, dur_ms: dur, kind, context: ci, scope: 'source', source: `context:${ci}`, cause }
      : { at_s: (t - T0) / 1000, dur_ms: dur, kind, context: ci, scope: 'stream' });
    for (const i of inc) {
      const p = per[i];
      if (!p.length) { hole(T0, T1 - T0, 'gap', i, 'suspended'); continue; } // never ran (autoplay): no audio of it
      const b = bs[i];
      // created while recording: its frames before the recorder's first block were heard but not recorded.
      // Mapped from its own frames to heard time (not from the creation time, which is an output latency earlier).
      const s0 = b.segs[0];
      if (b.createdWhileRec && p[0].si === 0 && s0.anchor && p[0].F > s0.startFrame) {
        const t0 = tOf(s0, s0.startFrame, rate);
        if (p[0].t - t0 > HOLE_MS) hole(t0, p[0].t - t0, 'loss', i, 'late_join');
      }
      for (let k = 1; k < p.length; k++) {
        const a = p[k - 1], c = p[k], end = a.t + a.n * 1000 / rate;
        if (c.si === a.si) { // same segment: frames must be contiguous
          if (c.F !== a.F + a.n) hole(end, (c.F - a.F - a.n) * 1000 / rate, 'loss', i);
        } else if (c.t - end > HOLE_MS) hole(end, c.t - end, 'gap', i);
        else if (end - c.t > HOLE_MS) hole(c.t, end - c.t, 'reanchor', i);
      }
      const last = p[p.length - 1], lend = last.t + last.n * 1000 / rate;
      if (b.ctx.state !== 'running' && T1 - lend > HOLE_MS) hole(lend, T1 - lend, 'gap', i); // suspended at stop
    }
    for (const x of excluded) { const p = per[x.context]; if (p.length) hole(p[0].t, x.seconds * 1000, 'format', x.context, 'rate'); }
    // 4. place and sum in float. A segment keeps its frames contiguous: one rounded offset per segment.
    const n = Math.max(0, Math.round((T1 - T0) * rate / 1000));
    const L = new Float32Array(n), R = new Float32Array(n);
    for (const i of inc) {
      const base = {};
      for (const p of per[i]) {
        if (!(p.si in base)) base[p.si] = { F: p.F, pos: Math.round((p.t - T0) * rate / 1000) };
        const q = base[p.si], pos = q.pos + (p.F - q.F);
        for (let k = 0; k < p.n; k++) { const j = pos + k; if (j >= 0 && j < n) { L[j] += p.l[k]; R[j] += p.r[k]; } }
      }
    }
    const peak = [0, 0], ss = [0, 0];
    for (let j = 0; j < n; j++) { peak[0] = Math.max(peak[0], Math.abs(L[j])); peak[1] = Math.max(peak[1], Math.abs(R[j])); ss[0] += L[j] * L[j]; ss[1] += R[j] * R[j]; }
    const rms = ss.map((v) => Math.sqrt(v / Math.max(n, 1)));
    // 32-bit float WAV (format 3): 18-byte fmt, fact chunk, data. Samples written verbatim, overs included.
    const bytes = n * 8, wav = new Uint8Array(58 + bytes), dv = new DataView(wav.buffer);
    const s = (o, t) => [...t].forEach((c, i) => dv.setUint8(o + i, c.charCodeAt(0)));
    s(0, 'RIFF'); dv.setUint32(4, 50 + bytes, true); s(8, 'WAVEfmt '); dv.setUint32(16, 18, true);
    dv.setUint16(20, 3, true); dv.setUint16(22, 2, true); dv.setUint32(24, rate, true); dv.setUint32(28, rate * 8, true);
    dv.setUint16(32, 8, true); dv.setUint16(34, 32, true); dv.setUint16(36, 0, true);
    s(38, 'fact'); dv.setUint32(42, 4, true); dv.setUint32(46, n, true); s(50, 'data'); dv.setUint32(54, bytes, true);
    for (let j = 0; j < n; j++) { dv.setFloat32(58 + j * 8, L[j], true); dv.setFloat32(62 + j * 8, R[j], true); }
    const destCh = Math.max(0, ...inc.map((i) => bs[i].destCh || 2));
    holes.sort((a, b) => a.at_s - b.at_s);
    return { wav, meta: {
      frames: n, seconds: n / rate, sampleRate: rate, bytes: wav.length, contexts: bs.length, included_contexts: inc.length,
      kinds: bs.map((b) => b.kind), timing: bs.map((b) => b.timing),
      format: 'float32', clamped: 0, peak, rms, peak_dbfs: peak.map(dbfs), rms_dbfs: rms.map(dbfs),
      capture_holes: holes, excluded_contexts: excluded,
      // a >2-ch destination is folded into the 2-ch bus by Web Audio's speaker downmix: mixed in, nothing dropped
      time_reference: 'presentation', channels: 2, downmixed_from: destCh > 2 ? destCh : null, channels_dropped: 0,
    } };
  };
  T._assemble = assemble; // exposed for the offline test

  // stop(): finish recording, build a float32 stereo WAV of the SUM of all contexts, on one timeline.
  T.stop = async (opts = {}) => {
    T.recording = false;
    const stopPerf = performance.now(), bs = [...T.buses.values()];
    for (const b of bs) anchor(b);
    await Promise.all(bs.filter((b) => b.w).map((b) => new Promise((res) => { // wait for each worklet's last block, not a fixed delay
      const t = setTimeout(() => { b.flushTimeout = true; res(); }, 1000);
      b.flushed = () => { clearTimeout(t); res(); }; b.w.port.postMessage('off');
    })));
    if (T.muted) T.mute(false); // never leave the tab muted
    const { wav, meta } = assemble(bs, opts, stopPerf);
    const lat = bs.filter((b) => b.ctx.state === 'running' && b.segs[b.segs.length - 1].anchor)
      .map((b) => (b.ctx.currentTime - b.segs[b.segs.length - 1].anchor.c) * 1000);
    meta.latency_ms = lat.length ? Math.max(...lat) : null; // how far the render runs ahead of what is heard (getOutputTimestamp)
    meta.latency_basis = 'getOutputTimestamp: heard time = render time + latency_ms';
    meta.flush_timeouts = bs.filter((b) => b.flushTimeout).length;
    T.wav = wav;
    return meta;
  };

  // wavBase64(i, size): bytes [i*size, (i+1)*size) of the WAV as base64. Empty string past the end.
  T.wavBase64 = (i, size = 196608) => {
    if (!T.wav) return null;
    const part = T.wav.subarray(i * size, (i + 1) * size);
    let s = ''; for (let k = 0; k < part.length; k += 8192) s += String.fromCharCode.apply(null, part.subarray(k, k + 8192));
    return btoa(s);
  };
})();
