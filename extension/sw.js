// earshot sw.js (MV3 service worker): tab list, tab commands (scripting/tabCapture need this context),
// user invocations for tabcapture, keeps the offscreen document (which owns the daemon WebSocket) alive.
// State that must survive the worker sleeping lives in chrome.storage.session.
const OFFSCREEN = 'offscreen.html';
const DEFAULT_PORT = 47821;
const TABCAPTURE_FIX = 'click the earshot icon on that tab (or press the shortcut) once, then retry';

chrome.storage.session.setAccessLevel({ accessLevel: 'TRUSTED_AND_UNTRUSTED_CONTEXTS' }).catch(() => {});

async function ensureOffscreen() {
  if (await chrome.offscreen.hasDocument()) return;
  try {
    await chrome.offscreen.createDocument({ url: OFFSCREEN, reasons: ['USER_MEDIA'],
      justification: 'Holds the WebSocket to the local earshot daemon and records tab audio.' });
  } catch (e) { if (!String(e).includes('single offscreen')) throw e; }
}
chrome.runtime.onInstalled.addListener(ensureOffscreen);
chrome.runtime.onStartup.addListener(ensureOffscreen);
chrome.alarms.create('earshot-keep', { periodInMinutes: 0.5 });
chrome.alarms.onAlarm.addListener(ensureOffscreen);
ensureOffscreen();

const session = async (k, d) => (await chrome.storage.session.get(k))[k] ?? d;
const setSession = (o) => chrome.storage.session.set(o);
// Every read-modify-write of session state runs through one chain: concurrent 'hooked' messages lost updates.
let chain = Promise.resolve();
const serial = (fn) => (chain = chain.then(fn, fn));
async function addToSet(k, v) { const s = new Set(await session(k, [])); if (!s.has(v)) { s.add(v); await setSession({ [k]: [...s] }); return true; } return false; }

// --- tab list -> offscreen -> daemon (debounced 300 ms)
let tabsTimer = null;
function pushTabs() { clearTimeout(tabsTimer); tabsTimer = setTimeout(sendTabs, 300); }
async function sendTabs() {
  const [tabs, hooked, invoked] = await Promise.all([chrome.tabs.query({}), session('hooked', []), session('invoked', [])]);
  const list = tabs.filter((t) => t.id >= 0).map((t) => ({ id: t.id, title: t.title || '', url: t.url || '', audible: !!t.audible,
    hooked: hooked.includes(t.id), invoked: invoked.includes(t.id) }));
  chrome.runtime.sendMessage({ to: 'off', t: 'tabs', tabs: list }).catch(() => {});
}
chrome.tabs.onCreated.addListener(pushTabs);
chrome.tabs.onUpdated.addListener((id, ch) => { if (ch.url) serial(() => dropFrom('invoked', id)); pushTabs(); });
chrome.tabs.onRemoved.addListener(async (id) => { await serial(async () => { await dropFrom('hooked', id); await dropFrom('invoked', id); await setRoute(id, null); }); pushTabs();
  chrome.runtime.sendMessage({ to: 'off', t: 'tab-closed', tab: id }).catch(() => {}); });
async function dropFrom(k, id) { const s = await session(k, []); if (s.includes(id)) await setSession({ [k]: s.filter((x) => x !== id) }); }

// --- what each tab was last set to, by whom, and the user's lock: session 'routes' {tab: {label, gain_pct, pan,
// muted, gain_before, locked, by, at}}. Panel and agents both write it only through handlers.route / lock.
// A new top-level document starts at 100 %, centre, and its site's saved device: relay.js sends 'page' (only when
// some tab has a record) and the record follows. The user's lock stays.
async function setRoute(tab, rec) {
  const r = await session('routes', {});
  if (rec) r[tab] = rec; else if (tab in r) delete r[tab]; else return;
  await setSession({ routes: r });
}
const LOCKED = 'locked by user in the earshot panel';

// --- opening the panel (toolbar icon / Alt+Shift+E = _execute_action) grants activeTab for the tab, which tabCapture
// needs: the popup reports the tab here. Same effect the old action click had.
async function invoke(tab) {
  await serial(() => addToSet('invoked', tab));
  chrome.action.setBadgeText({ tabId: tab, text: 'ok' }).catch(() => {});
  pushTabs();
}

// --- port setting (tests and a second daemon use another port); the offscreen doc has no storage API
chrome.storage.onChanged.addListener((ch, area) => {
  if (area === 'local' && ch.port) chrome.runtime.sendMessage({ to: 'off', t: 'config', port: ch.port.newValue || DEFAULT_PORT }).catch(() => {});
});

// Run fn(arg) in the relay.js world of every frame of the tab; returns per-frame results.
// arg defaults to null: executeScript rejects `args: [undefined]` (that silently broke stop).
async function inFrames(tab, fn, arg = null) {
  const res = await chrome.scripting.executeScript({ target: { tabId: tab, allFrames: true }, func: fn, args: [arg] });
  return res.map((r) => r.result);
}

async function active() { return session('active', {}); }
async function setActive(a) { await setSession({ active: a, activeCount: Object.keys(a).length }); }

const handlers = {
  async hooked(m, sender) { if (sender.tab && await addToSet('hooked', sender.tab.id)) pushTabs(); return {}; },
  async 'frame-hello'(m, sender) {
    const s = Object.values(await active()).find((a) => a.tab === sender.tab?.id && a.mode === 'hook');
    if (!s) return {};
    // the clock pair as of now, not as of the start: a sleep or a wall-clock step since then moved it
    const k = await chrome.runtime.sendMessage({ to: 'off', t: 'k?' }).catch(() => null);
    return { start: { mute: s.mute, k: Number.isFinite(k) ? k : null } };
  },
  async 'tabs?'() { sendTabs(); return {}; },
  async 'config?'() {
    // browser_id: stable across restarts and reconnects, so the daemon re-attaches tab streams to this browser
    const st = await chrome.storage.local.get(['port', 'browser_id']);
    let id = st.browser_id;
    if (!id) { id = crypto.randomUUID().replaceAll('-', ''); await chrome.storage.local.set({ browser_id: id }); }
    return { port: st.port || DEFAULT_PORT, ext: chrome.runtime.getManifest().version, browser_id: id };
  },
  async start(m) {
    try { await chrome.tabs.get(m.tab); } catch (e) { return { error: `no tab ${m.tab} in this browser` }; }
    if (m.mode === 'tabcapture') {
      try { return { streamId: await chrome.tabCapture.getMediaStreamId({ targetTabId: m.tab }) }; }
      catch (e) { return { error: `${TABCAPTURE_FIX} (chrome: ${e.message || e})` }; }
    }
    let res;
    try { res = (await inFrames(m.tab, (cfg) => globalThis.__earshotRelay?.start(cfg) || null, { mute: m.mute, k: m.k ?? null })).filter(Boolean); }
    catch (e) { return { error: `cannot reach tab ${m.tab}: ${e.message || e}` }; }
    const frames = res.length, rates = res.flatMap((r) => r.rates || []);
    if (!frames) return { error: 'earshot is not loaded in that tab: reload the tab once (pages open before the extension was installed need a reload)' };
    const a = await active(); a[m.stream] = { tab: m.tab, mode: 'hook', mute: !!m.mute }; await setActive(a);
    return { frames, rates };
  },
  async stop(m) {
    const a = await active(), s = a[m.stream];
    if (!s) return {};
    delete a[m.stream]; await setActive(a);
    if (!Object.values(a).some((x) => x.tab === s.tab && x.mode === 'hook')) {
      try { await inFrames(s.tab, () => !!globalThis.__earshotRelay?.stop()); } catch (e) {}
    }
    return {};
  },
  async 'stop-all'() { const a = await active(); for (const k of Object.keys(a)) await handlers.stop({ stream: k }); return {}; },
  // m: label (null resets), keep (leave the device), gain_pct, pan, remember / forget (the saved device of the tab's
  // origin, chrome.storage.local 'device:<origin>', applied by relay.js on every new document), list (all saved)
  // The user is the popup page (known by the sender, not by a field an agent could set); m.by is the agent's client
  // name. A tab the user locked refuses every change from an agent.
  async route(m, sender) {
    const out = {};
    const user = !!sender?.url?.startsWith(chrome.runtime.getURL('popup.html'));
    const changes = !(m.keep && m.gain_pct == null && m.pan == null) || m.remember || m.forget;
    const prev = (await session('routes', {}))[m.tab];
    if (changes && prev?.locked && !user) return { error: LOCKED, locked: true };
    if (m.list) {
      const all = await chrome.storage.local.get(null);
      out.saved = Object.fromEntries(Object.entries(all).filter(([k]) => k.startsWith('device:')).map(([k, v]) => [k.slice(7), v]));
    }
    let origin = null;
    if (m.remember || m.forget) {
      try { origin = new URL((await chrome.tabs.get(m.tab)).url).origin; } catch (e) { return { error: `no tab ${m.tab} in this browser` }; }
      if (origin === 'null') return { error: `tab ${m.tab} has no web origin to save a device for` };
      if (m.remember && !m.label) return { error: 'remember needs a device label' };
      out.origin = origin;
      if (m.forget) { await chrome.storage.local.remove('device:' + origin); out.forgot = true; }
    }
    if (m.keep && m.gain_pct == null && m.pan == null) return out;
    let res;
    const cfg = { label: m.label, keep: !!m.keep, gain_pct: m.gain_pct ?? null, pan: m.pan ?? null };
    try { res = await inFrames(m.tab, (c) => globalThis.__earshotRelay?.route(c) ?? { error: 'not loaded' }, cfg); }
    catch (e) { return { error: `cannot reach tab ${m.tab}: ${e.message || e}` }; }
    const ok = res.filter((r) => r && !r.error), bad = res.filter((r) => r?.error);
    if (!ok.length) return { error: bad[0]?.error || 'earshot is not loaded in that tab: reload it once' };
    Object.assign(out, { frames: ok.length, routed: ok.reduce((s, r) => s + r.n, 0), frame_errors: bad.map((r) => r.error) });
    if (cfg.gain_pct != null || cfg.pan != null) {
      Object.assign(out, { gain_pct: ok[0].gain_pct, pan: ok[0].pan, mixed: ok.reduce((s, r) => s + (r.mixed || 0), 0),
        ...Object.fromEntries(['media_adjusted', 'media_volume_only', 'media_unadjusted'].map((k) => [k, ok.reduce((s, r) => s + (r[k] || 0), 0)])) });
    }
    // saved only once the label matched in this tab (a typo is not remembered)
    if (m.remember) { await chrome.storage.local.set({ ['device:' + origin]: m.label }); out.remembered = m.label; }
    await serial(async () => {
      const p = (await session('routes', {}))[m.tab] || {};
      const muted = m.muted ?? (cfg.gain_pct != null ? false : p.muted);
      await setRoute(m.tab, { ...p, label: m.keep ? p.label ?? null : m.label ?? null,
        gain_pct: cfg.gain_pct ?? p.gain_pct ?? 100, pan: cfg.pan ?? p.pan ?? 0, muted: !!muted,
        gain_before: m.muted ? m.gain_before ?? p.gain_pct ?? 100 : null, by: user ? 'panel' : String(m.by && m.by !== 'panel' ? m.by : 'agent').slice(0, 40), at: Date.now() });
    });
    return out;
  },
  async lock(m, sender) {
    if (!sender?.url?.startsWith(chrome.runtime.getURL('popup.html'))) return { error: 'only the earshot panel can lock a tab' };
    await serial(async () => { const p = (await session('routes', {}))[m.tab] || { label: null, gain_pct: 100, pan: 0 };
      await setRoute(m.tab, { ...p, locked: !!m.locked, by: 'panel', at: Date.now() }); });
    return { locked: !!m.locked };
  },
  async page(m, sender) {
    if (sender?.frameId !== 0 || sender.tab?.id == null) return {};
    let origin = null; try { origin = new URL(sender.url).origin; } catch (e) {}
    const saved = origin ? (await chrome.storage.local.get('device:' + origin))['device:' + origin] ?? null : null;
    await serial(async () => { const p = (await session('routes', {}))[sender.tab.id];
      if (p) await setRoute(sender.tab.id, { label: saved, gain_pct: 100, pan: 0, muted: false, locked: !!p.locked }); });
    return {};
  },
  async invoke(m, sender) {
    if (!sender?.url?.startsWith(chrome.runtime.getURL('popup.html'))) return { error: 'only the earshot panel can allow capture' };
    await invoke(m.tab); return {};
  },
  // everything the panel shows, in one answer (the popup asks when it opens and when storage or tabs change)
  async 'panel?'() {
    const [tabs, routes, act, invoked, all, off] = await Promise.all([chrome.tabs.query({}), session('routes', {}), active(),
      session('invoked', []), chrome.storage.local.get(null),
      chrome.runtime.sendMessage({ to: 'off', t: 'link?' }).catch(() => null)]);
    const capturing = new Set([...Object.values(act).map((a) => a.tab), ...(off?.captures || [])]);
    return { tabs: tabs.filter((t) => t.id >= 0).map((t) => ({ id: t.id, title: t.title || '', url: t.url || '',
      audible: !!t.audible, invoked: invoked.includes(t.id),
      capturing: capturing.has(t.id), route: routes[t.id] || null })),
      saved: Object.fromEntries(Object.entries(all).filter(([k]) => k.startsWith('device:')).map(([k, v]) => [k.slice(7), v])),
      link: off || { linked: false, port: all.port || DEFAULT_PORT, captures: [] } };
  },
  // output devices as the page sees them (labels are empty until the site has microphone permission)
  async 'devices?'(m) {
    try {
      const [r] = await chrome.scripting.executeScript({ target: { tabId: m.tab }, world: 'MAIN',
        func: async () => (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'audiooutput')
          .map((d) => ({ id: d.deviceId, label: d.label })) });
      return { devices: r?.result || [] };
    } catch (e) { return { error: `cannot read devices in tab ${m.tab}: ${e.message || e}` }; }
  },
  async forget(m) { await chrome.storage.local.remove('device:' + m.origin); return {}; },
};

// start/stop/hooked read-modify-write session state: run them one at a time.
const SERIAL = new Set(['start', 'stop', 'stop-all', 'hooked', 'config?']); // route/lock serialise their own writes
chrome.runtime.onMessage.addListener((m, sender, reply) => {
  if (m?.to !== 'sw' || !handlers[m.t]) return false;
  const run = () => handlers[m.t](m, sender);
  const p = SERIAL.has(m.t) ? serial(run) : run();
  p.then(reply, (e) => reply({ error: String(e?.message || e) }));
  return true;
});
