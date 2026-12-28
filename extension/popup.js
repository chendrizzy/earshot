// earshot panel (toolbar popup). Alive only while open: no timers, it re-reads the state when storage or tabs change.
// Every change goes through the service worker's 'route' / 'lock' handlers, the same path agents use.
const send = (t, o = {}) => chrome.runtime.sendMessage({ to: 'sw', t, ...o });

// --- pure helpers (tests/test_panel.py runs these in node)
function ago(at, now) {
  const s = Math.max(0, Math.round((now - at) / 1000));
  return s < 10 ? 'just now' : s < 60 ? `${s} s ago` : s < 3600 ? `${Math.round(s / 60)} min ago` : `${Math.round(s / 3600)} h ago`;
}
function who(route, now) {
  if (!route?.at) return '';
  return `Set by ${route.by === 'panel' ? 'you' : route.by || 'an agent'}, ${ago(route.at, now)}`;
}
function site(url) { try { const u = new URL(url); return u.origin === 'null' ? url : u.host; } catch (e) { return url || ''; } }
function origin(url) { try { const o = new URL(url).origin; return o === 'null' ? null : o; } catch (e) { return null; } }
// tabs shown under "Other tabs": making sound, set by someone, or being recorded
function others(tabs, me) { return tabs.filter((t) => t.id !== me && (t.audible || t.route || t.capturing)); }
function panText(p) { p = Number(p) || 0; return Math.abs(p) < 0.005 ? 'C' : `${p < 0 ? 'L' : 'R'} ${Math.round(Math.abs(p) * 100)}`; }
// device choices: "Auto" first, then the page's devices; names hidden (no mic permission) are reported, not shown blank
function deviceChoices(devices, current) {
  const named = devices.filter((d) => d.label && d.id !== 'default');
  const opts = [{ value: '', text: 'Auto (default)' }, ...named.map((d) => ({ value: d.label, text: d.label }))];
  if (current && !named.some((d) => d.label === current)) opts.push({ value: current, text: current });
  return { opts, hidden: devices.length > 0 && !devices.some((d) => d.label) };
}
// the route message a panel action sends (null: nothing to send)
function action(kind, tab, route, value) {
  const r = route || {};
  switch (kind) {
    case 'device': return { tab, label: value || null, keep: false };
    case 'gain': return { tab, keep: true, gain_pct: Number(value) };
    case 'pan': return { tab, keep: true, pan: Number(value) };
    case 'mute': return value ? { tab, keep: true, gain_pct: 0, muted: true, gain_before: r.muted ? r.gain_before : r.gain_pct ?? 100 }
      : { tab, keep: true, gain_pct: r.gain_before ?? 100, muted: false };
    case 'remember': return value ? (r.label ? { tab, label: r.label, remember: true } : null) : { tab, keep: true, forget: true };
    case 'reset': return { tab, label: null, gain_pct: 100, pan: 0, muted: false };
  }
  return null;
}
if (typeof module !== 'undefined') module.exports = { ago, who, site, origin, others, panText, deviceChoices, action };

// --- page
if (typeof document !== 'undefined') {
  const forced = Number(new URLSearchParams(location.search).get('tab')) || null; // tests open popup.html?tab=<id>
  let me = forced, state = null, open = new Set();
  const devs = new Map(); // tab -> devices (read once per panel opening)
  const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids.filter((k) => k != null)); return e; };

  async function devices(tab) {
    if (!devs.has(tab)) { const r = await send('devices?', { tab }).catch(() => null); devs.set(tab, r?.devices || null); }
    return devs.get(tab);
  }
  async function act(kind, t, value, msgBox) {
    const m = action(kind, t.id, t.route, value);
    if (!m) { msgBox.textContent = 'Pick a device first, then tick remember.'; return; }
    const r = await send('route', m).catch((e) => ({ error: String(e) }));
    msgBox.textContent = r?.error ? `Could not change it: ${r.error}` : '';
  }
  function slider(id, label, min, max, step, value, fmt, onSet) {
    const out = el('output', { htmlFor: id, value: fmt(value) });
    const input = el('input', { type: 'range', id, min, max, step, value });
    input.addEventListener('input', () => { out.value = fmt(input.value); });
    input.addEventListener('change', () => onSet(input.value)); // on release / key step, not every pixel
    return el('div', { className: 'row' }, el('label', { htmlFor: id, textContent: label }), input, out);
  }
  async function card(t, now) {
    const r = t.route || {}, id = (k) => `t${t.id}-${k}`, msg = el('div', { role: 'alert' });
    const list = await devices(t.id);
    const { opts, hidden } = deviceChoices(list || [], r.label);
    const sel = el('select', { id: id('dev') }, ...opts.map((o) => el('option', { value: o.value, textContent: o.text, title: o.text, selected: o.value === (r.label || '') })));
    sel.addEventListener('change', () => act('device', t, sel.value, msg));
    const check = (k, text, checked, onSet, extra = {}) => {
      const c = el('input', { type: 'checkbox', id: id(k), checked: !!checked, ...extra });
      c.addEventListener('change', () => onSet(c.checked));
      return el('label', { htmlFor: id(k) }, c, text);
    };
    const o = origin(t.url), saved = o && state.saved[o];
    const reset = el('button', { type: 'button', id: id('reset'), textContent: 'Reset' });
    reset.addEventListener('click', () => act('reset', t, null, msg));
    return el('div', { className: 'card' },
      el('div', { className: 'row' }, el('label', { htmlFor: id('dev'), textContent: 'Output' }), sel),
      list == null ? el('div', { className: 'hint', textContent: 'Cannot read this page\'s devices (reload the tab once).' })
        : hidden ? el('div', { className: 'hint', textContent: 'Device names are hidden. To see them, allow the microphone for this site (lock icon in the address bar), then reopen this panel.' }) : null,
      slider(id('gain'), 'Volume', 0, 400, 1, r.muted ? 0 : r.gain_pct ?? 100, (v) => `${Math.round(v)} %`, (v) => act('gain', t, v, msg)),
      slider(id('pan'), 'Pan', -1, 1, 0.05, r.pan ?? 0, panText, (v) => act('pan', t, v, msg)),
      el('div', { className: 'checks' },
        check('mute', 'Mute', r.muted, (v) => act('mute', t, v, msg)),
        check('lock', 'Lock (agents cannot change it)', r.locked, async (v) => { const x = await send('lock', { tab: t.id, locked: v }); msg.textContent = x?.error || ''; }),
        o ? check('remember', `Remember device for ${site(t.url)}`, saved && saved === r.label, (v) => act('remember', t, v, msg),
          { title: saved ? `Saved: ${saved}` : 'Saves the chosen output for this site' }) : null),
      el('div', { className: 'btns' }, el('span', { className: 'who', textContent: who(r, now) || 'Automatic (nothing set)' }), reset),
      msg);
  }
  function summaryOf(t) {
    const r = t.route || {};
    const bits = [r.label || 'Auto', `${r.muted ? 'muted' : `${Math.round(r.gain_pct ?? 100)} %`}`, r.locked ? 'locked' : null, t.capturing ? 'recording' : null];
    return el('summary', {}, el('span', { className: 'title', textContent: t.title || site(t.url), title: `${t.title}\n${t.url}` }),
      el('span', { className: 'sub', textContent: bits.filter(Boolean).join(' · ') }));
  }
  async function render() {
    state = await send('panel?');
    if (!state?.tabs) return;
    const now = Date.now(), focused = document.activeElement?.id;
    const link = state.link, rec = state.tabs.filter((t) => t.capturing);
    const p = document.getElementById('link');
    p.className = link.linked ? 'ok' : 'bad';
    p.textContent = link.linked ? `Linked to earshot (port ${link.port}).${rec.length ? ` Recording ${rec.length} tab${rec.length > 1 ? 's' : ''}.` : ''}`
      : `Not linked. Start earshot: run "earshot-capture serve" (or any earshot command), port ${link.port}.`;
    const t = state.tabs.find((x) => x.id === me);
    const head = t ? el('div', { className: 'title', textContent: t.title || site(t.url), title: `${t.title}\n${t.url}` }) : null;
    document.getElementById('this').replaceChildren(...(t ? [head, el('div', { className: 'sub', textContent: site(t.url) + (t.capturing ? ' · recording' : '') }), await card(t, now)]
      : [el('p', { className: 'empty', textContent: 'No tab.' })]));
    const rows = [];
    for (const o of others(state.tabs, me)) {
      const d = el('details', { open: open.has(o.id) }, summaryOf(o));
      d.addEventListener('toggle', async () => { if (d.open) { open.add(o.id); if (d.children.length < 2) d.append(await card(o, Date.now())); } else open.delete(o.id); });
      if (open.has(o.id)) d.append(await card(o, now));
      rows.push(d);
    }
    document.getElementById('others').replaceChildren(...(rows.length ? rows : [el('p', { className: 'empty', textContent: 'None.' })]));
    const saved = Object.entries(state.saved);
    document.getElementById('saved').replaceChildren(...(saved.length ? saved.map(([o, label]) => {
      const b = el('button', { type: 'button', textContent: 'Remove', ariaLabel: `Remove saved device for ${o}` });
      b.addEventListener('click', () => send('forget', { origin: o }));
      return el('li', {}, el('span', { textContent: `${site(o)} → ${label}`, title: `${o} → ${label}` }), b);
    }) : [el('li', { className: 'empty', textContent: 'None. Tick "Remember device" on a tab to add one.' })]));
    if (focused) document.getElementById(focused)?.focus();
  }
  let pending = null;
  const later = () => { clearTimeout(pending); pending = setTimeout(render, 80); };
  chrome.storage.onChanged.addListener(later);
  chrome.tabs.onUpdated.addListener((id, ch) => { if ('audible' in ch || ch.title || ch.url) later(); });
  chrome.tabs.onRemoved.addListener(later);
  (async () => {
    if (!me) {
      const [t] = await chrome.tabs.query({ active: true, currentWindow: true });
      me = t?.id ?? null;
      if (me != null) await send('invoke', { tab: me }); // opening the panel is the click that allows tab capture here
    }
    render();
  })();
}
