// earshot relay.js: ISOLATED world, document_start, every frame. Bridges hook.js (page world) and the extension.
// hook.js hands over one MessagePort synchronously at document_start (before page code runs); all traffic with
// hook.js goes over it. Only the first port is accepted, so a port page code dispatches later is ignored.
// While recording, PCM chunks go to the offscreen document over one runtime port per frame, as base64
// (runtime messaging is JSON). Page code can always mute itself; it cannot address other frames.
(() => {
  if (globalThis.__earshotRelay) return;
  let hook = null, port = null;
  const cmd = (o) => hook?.postMessage(o);
  const routeWaiters = [];
  const rates = new Set(); // sample rates of this frame's AudioContexts: the offscreen picks the stream rate from them
  const send = (m) => chrome.runtime.sendMessage(m).catch(() => {});

  function b64(l, r) {
    const u = new Uint8Array(l.byteLength + r.byteLength);
    u.set(new Uint8Array(l.buffer, l.byteOffset, l.byteLength), 0);
    u.set(new Uint8Array(r.buffer, r.byteOffset, r.byteLength), l.byteLength);
    let s = '';
    for (let k = 0; k < u.length; k += 8192) s += String.fromCharCode.apply(null, u.subarray(k, k + 8192));
    return btoa(s);
  }

  function onHook(e) {
    const m = e.data;
    if (!m) return;
    if (m.t === 'pcm') { if (port) port.postMessage({ src: m.src, rate: m.rate, ms: m.ms, f0: m.f0, epoch: m.epoch, path: m.path, lat: m.lat, ch: m.ch, n: m.l.length, b64: b64(m.l, m.r) }); }
    else if (m.t === 'ctx') rates.add(m.rate);
    else if (m.t === 'hooked') send({ to: 'sw', t: 'hooked' });
    else if (m.t === 'routed') routeWaiters.shift()?.(m);
  }
  window.addEventListener('earshot-port', function take(e) {
    if (hook || !e.ports?.[0]) return;
    hook = e.ports[0];
    hook.onmessage = onHook;
    window.removeEventListener('earshot-port', take);
    window.dispatchEvent(new Event('earshot-port-taken'));
  });
  window.dispatchEvent(new Event('earshot-relay-ready'));

  function start(cfg) {
    if (!port) {
      port = chrome.runtime.connect({ name: 'pcm' });
      port.onDisconnect.addListener(() => { port = null; });
    }
    cmd({ t: 'start', mute: !!cfg.mute, k: cfg.k ?? null });
    return { rates: [...rates] };
  }
  function stop() {
    cmd({ t: 'stop' });
    port?.disconnect(); port = null;
    return true;
  }
  // cfg: { label, keep (leave the device as is), gain_pct, pan }
  function route(cfg) {
    return new Promise((resolve) => {
      const timer = setTimeout(() => resolve({ error: 'frame did not answer' }), 4000);
      routeWaiters.push(({ t, ...r }) => { clearTimeout(timer); resolve(r.error ? { error: r.error } : r); });
      cmd({ t: 'route', label: cfg.label ?? null, keep: !!cfg.keep, gain_pct: cfg.gain_pct ?? null, pan: cfg.pan ?? null });
    });
  }
  // Called by the service worker through chrome.scripting.executeScript (same isolated world).
  globalThis.__earshotRelay = { start, stop, route };

  // Saved output device for this tab's top-level origin (route_tab remember=true; sw.js writes 'device:<origin>').
  // Every frame of a new document applies it itself, so new tabs and navigations of that origin start routed.
  // Device labels need the site's microphone permission, as for route_tab; without it this does nothing.
  const anc = location.ancestorOrigins, top = anc?.length ? anc[anc.length - 1] : location.origin;
  chrome.storage.local.get('device:' + top).then((v) => { if (v['device:' + top]) route({ label: v['device:' + top] }); }).catch(() => {});

  // A new page resets what the panel shows for this tab; asked only when some tab has a record, so idle pages
  // never wake the worker.
  if (window.top === window) chrome.storage.session.get('routes').then((v) => { if (Object.keys(v.routes || {}).length) send({ to: 'sw', t: 'page' }); }).catch(() => {});

  // A frame that loads while its tab is being recorded (reload, late iframe) joins the recording.
  // storage.session is readable here (sw.js sets the access level), so idle pages never wake the worker.
  chrome.storage.session.get('activeCount').then((v) => {
    if (v.activeCount > 0) chrome.runtime.sendMessage({ to: 'sw', t: 'frame-hello' }).then((r) => r?.start && start(r.start)).catch(() => {});
  }).catch(() => {});
})();
