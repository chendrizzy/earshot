"""Offline checks of the extension panel: popup.js helpers and the service worker's lock / who-set-it record.

Both run in node against the real extension files (no browser). The live panel test is in test_tabs.py
(test_live_panel_routes_locks_and_refuses_agent)."""
import json
import subprocess
import tempfile
from pathlib import Path

EXT = Path(__file__).resolve().parent.parent / "extension"

# sw.js in a vm with an in-memory chrome.storage and a stub executeScript that answers like relay.js route()
SW_SIM = r"""
const vm = require('vm'), fs = require('fs');
const listeners = [], session = {}, local = {};
const stub = () => new Proxy(function () {}, { get: (t, k) => (k === 'then' ? undefined : stub()), apply: () => Promise.resolve() });
const area = (o) => ({ get: async (k) => (k == null ? { ...o } : { [k]: o[k] }), set: async (x) => Object.assign(o, x),
  remove: async (k) => { delete o[k]; }, setAccessLevel: async () => {} });
const chrome = new Proxy({}, { get: (t, k) => ({
  runtime: { onMessage: { addListener: (f) => listeners.push(f) }, sendMessage: async () => null, getURL: (p) => 'chrome-extension://x/' + p,
    onInstalled: stub(), onStartup: stub(), getManifest: () => ({ version: 't' }) },
  storage: { session: area(session), local: area(local), onChanged: stub() },
  scripting: { executeScript: async ({ args }) => [{ result: { n: args[0].label ? 1 : 0, gain_pct: args[0].gain_pct ?? 100, pan: args[0].pan ?? 0, mixed: 1 } }] },
  tabs: { get: async (id) => ({ id, url: 'https://a.test/x' }), query: async () => [], onCreated: stub(), onUpdated: stub(), onRemoved: stub() },
}[k] ?? stub()) });
const sb = { chrome, console, Promise, setTimeout, clearTimeout, crypto: {}, URL };
vm.createContext(sb);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), sb);
const PANEL = { url: 'chrome-extension://x/popup.html?tab=3' }, OFF = { url: 'chrome-extension://x/offscreen.html' };
const msg = (m, sender) => new Promise((r) => listeners.forEach((f) => f({ to: 'sw', ...m }, sender, r)));
(async () => {
  const out = {};
  out.agent1 = await msg({ t: 'route', tab: 3, label: null, keep: true, gain_pct: 150, by: 'claude-a' }, OFF);
  out.rec1 = { ...session.routes[3] };
  out.panel1 = await msg({ t: 'route', tab: 3, label: 'BlackHole 16ch', keep: false, gain_pct: 200 }, PANEL);
  out.lockAgent = await msg({ t: 'lock', tab: 3, locked: true }, OFF);
  out.lock = await msg({ t: 'lock', tab: 3, locked: true }, PANEL);
  out.agent2 = await msg({ t: 'route', tab: 3, label: null, keep: true, gain_pct: 50, by: 'claude-a' }, OFF);
  out.agentFake = await msg({ t: 'route', tab: 3, label: null, keep: true, gain_pct: 50, by: 'panel' }, OFF);
  out.agentRemember = await msg({ t: 'route', tab: 3, label: 'X', remember: true, by: 'claude-a' }, OFF);
  out.agentList = await msg({ t: 'route', tab: 3, label: null, keep: true, list: true, by: 'claude-a' }, OFF);
  out.panel2 = await msg({ t: 'route', tab: 3, label: null, keep: true, pan: -0.5 }, PANEL);
  out.rec2 = { ...session.routes[3] };
  out.mute = await msg({ t: 'route', tab: 3, keep: true, gain_pct: 0, muted: true, gain_before: 200 }, PANEL);
  out.rec3 = { ...session.routes[3] };
  await msg({ t: 'lock', tab: 3, locked: false }, PANEL);
  out.agent3 = await msg({ t: 'route', tab: 3, label: null, keep: true, gain_pct: 80, by: 'claude-b' }, OFF);
  out.rec4 = { ...session.routes[3] };
  out.agentFake2 = await msg({ t: 'route', tab: 3, label: null, keep: true, gain_pct: 90, by: 'panel' }, OFF);
  out.rec5 = { ...session.routes[3] };
  await msg({ t: 'route', tab: 3, label: null, keep: true, gain_pct: 90, by: 'x'.repeat(200) }, OFF);
  out.rec6 = { ...session.routes[3] };
  out.invokeAgent = await msg({ t: 'invoke', tab: 9 }, OFF);
  await msg({ t: 'lock', tab: 3, locked: true }, PANEL);
  local['device:https://a.test'] = 'Saved Dev';
  out.pageSub = await msg({ t: 'page' }, { tab: { id: 3 }, frameId: 1, url: 'https://a.test/frame' });  // a subframe: no reset
  out.rec7 = { ...session.routes[3] };
  out.page = await msg({ t: 'page' }, { tab: { id: 3 }, frameId: 0, url: 'https://a.test/next' });  // new top document
  out.rec8 = { ...session.routes[3] };
  out.pageNone = await msg({ t: 'page' }, { tab: { id: 77 }, frameId: 0, url: 'https://b.test/' });
  out.rec9 = session.routes[77] ?? null;
  console.log(JSON.stringify(out));
})();
"""

POPUP_SIM = r"""
const p = require(process.argv[2]);
const now = 1e6, tabs = [{ id: 1, audible: true }, { id: 2 }, { id: 3, route: {} }, { id: 4, capturing: true }, { id: 5, audible: true }];
console.log(JSON.stringify({
  ago: [p.ago(now - 3e3, now), p.ago(now - 42e3, now), p.ago(now - 5 * 60e3, now), p.ago(now - 2 * 3600e3, now)],
  whoAgent: p.who({ by: 'claude-a', at: now - 120e3 }, now), whoUser: p.who({ by: 'panel', at: now }, now), whoNone: p.who(null, now),
  others: p.others(tabs, 5).map((t) => t.id),
  pan: [p.panText(0), p.panText(-0.3), p.panText(1)],
  devNamed: p.deviceChoices([{ id: 'default', label: 'Default - X' }, { id: 'a', label: 'BlackHole 16ch' }], 'Gone'),
  devHidden: p.deviceChoices([{ id: 'a', label: '' }, { id: 'b', label: '' }], null),
  mute: p.action('mute', 3, { gain_pct: 200 }, true), unmute: p.action('mute', 3, { gain_pct: 0, muted: true, gain_before: 200 }, false),
  muteTwice: p.action('mute', 3, { gain_pct: 0, muted: true, gain_before: 200 }, true),
  rememberNoLabel: p.action('remember', 3, {}, true), remember: p.action('remember', 3, { label: 'BlackHole 16ch' }, true),
  auto: p.action('device', 3, {}, ''), reset: p.action('reset', 3, {}, null),
  site: [p.site('https://www.youtube.com/watch?v=1'), p.origin('about:blank'), p.origin('chrome://newtab/')],
}));
"""


def node(script, *args):
    d = Path(tempfile.mkdtemp(prefix="earshot-panelsim-"))
    (d / "sim.js").write_text(script)
    r = subprocess.run(["node", str(d / "sim.js"), *map(str, args)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_sw_lock_refuses_agents_but_not_the_panel_and_records_who_set_it():
    o = node(SW_SIM, EXT / "sw.js")
    assert "error" not in o["agent1"] and o["rec1"]["by"] == "claude-a" and o["rec1"]["gain_pct"] == 150, o
    assert "error" not in o["panel1"], o
    assert o["lockAgent"]["error"] == "only the earshot panel can lock a tab", o  # an agent cannot lock
    assert o["lock"] == {"locked": True}, o
    for k in ("agent2", "agentFake", "agentRemember"):  # by:'panel' from an agent context is still an agent
        assert o[k] == {"error": "locked by user in the earshot panel", "locked": True}, (k, o[k])
    assert "saved" in o["agentList"], o  # reading the saved list is not a change
    r = o["rec2"]
    assert (r["label"], r["gain_pct"], r["pan"], r["locked"], r["by"]) == ("BlackHole 16ch", 200, -0.5, True, "panel"), r
    assert o["rec3"]["muted"] is True and o["rec3"]["gain_before"] == 200 and o["rec3"]["gain_pct"] == 0, o["rec3"]
    r = o["rec4"]
    assert "error" not in o["agent3"] and r["gain_pct"] == 80 and r["muted"] is False and r["by"] == "claude-b" and not r["locked"], r
    assert o["rec5"]["by"] == "agent" and o["rec5"]["gain_pct"] == 90, o["rec5"]  # an agent cannot claim to be "you"
    assert len(o["rec6"]["by"]) == 40, o["rec6"]  # long client names are capped
    assert o["rec7"]["gain_pct"] == 90, o["rec7"]
    r = o["rec8"]  # new page: values back to what the page really has, saved device shown, lock kept
    assert (r["label"], r["gain_pct"], r["pan"], r["muted"], r["locked"]) == ("Saved Dev", 100, 0, False, True), r
    assert "at" not in r and "by" not in r, r
    assert o["rec9"] is None, o
    assert o["invokeAgent"]["error"] == "only the earshot panel can allow capture", o


def test_popup_helpers():
    o = node(POPUP_SIM, EXT / "popup.js")
    assert o["ago"] == ["just now", "42 s ago", "5 min ago", "2 h ago"], o
    assert o["whoAgent"] == "Set by claude-a, 2 min ago" and o["whoUser"] == "Set by you, just now" and o["whoNone"] == "", o
    assert o["others"] == [1, 3, 4], o
    assert o["pan"] == ["C", "L 30", "R 100"], o
    assert [x["value"] for x in o["devNamed"]["opts"]] == ["", "BlackHole 16ch", "Gone"] and not o["devNamed"]["hidden"], o
    assert o["devHidden"] == {"opts": [{"value": "", "text": "Auto (default)"}], "hidden": True}, o
    assert o["mute"] == {"tab": 3, "keep": True, "gain_pct": 0, "muted": True, "gain_before": 200}, o
    assert o["unmute"] == {"tab": 3, "keep": True, "gain_pct": 200, "muted": False}, o
    assert o["muteTwice"]["gain_before"] == 200, o  # muting again keeps the level to come back to
    assert o["rememberNoLabel"] is None and o["remember"]["remember"] is True, o
    assert o["auto"] == {"tab": 3, "label": None, "keep": False}, o
    assert o["reset"]["gain_pct"] == 100 and o["reset"]["pan"] == 0 and o["reset"]["label"] is None, o
    assert o["site"] == ["www.youtube.com", None, None], o
