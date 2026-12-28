# earshot tab audio (Chrome extension)

Streams the audio of single browser tabs to the local earshot daemon (`earshot-capture serve`), so each
tab is its own stream (`tab:<browser>:<tab id>`). Chrome plays every tab through one audio process, so
process taps cannot split tabs. This extension can.

The extension talks only to `ws://127.0.0.1:<port>` (default 47821). The daemon accepts the connection
only when the `Origin` is this extension's id.

## Install

1. Open `chrome://extensions` and turn on **Developer mode** (top right).
2. Click **Load unpacked** and pick this `extension/` folder.
3. Check the id: it must be `klhgjkjnomhfihhfamfceanjhobkgcgl` (also in `ID`). The manifest `key` fixes
   it, and the daemon has it built in. A different id means the `key` was changed. In that case, start
   the daemon with `EARSHOT_EXTENSION_IDS=<id>`.
4. Reload the tabs that were already open (see limits).

The private key for the id is kept out of the repo, at
`~/Library/Application Support/earshot/extension-key.pem`. You need it only to pack a `.crx`.

Needs Chrome 120 or later (`minimum_chrome_version`): the keep-alive alarm uses a 30 s period, which
Chrome allows from 120.

Chrome 137 and later ignore `--load-extension` on the command line. To load the extension into an
agent-driven Google Chrome, start it with a temp `--user-data-dir`, `--remote-debugging-pipe` and
`--enable-unsafe-extension-debugging`, then send the CDP command `Extensions.loadUnpacked {path}`.
`tests/test_tabs.py` does this. Pages that were already open need a reload.

Daemon on another port: set `EARSHOT_TAB_PORT` for the daemon, and run
`chrome.storage.local.set({port: N})` in the extension's service worker console. The tests do this
over CDP.

## Modes

| mode | how | needs | covers |
|---|---|---|---|
| `hook` (default) | `hook.js` runs in the page (MAIN world, every frame, `document_start`). It sends Web Audio through a per-context bus and records `<audio>/<video>` with `captureStream()`. It stays dormant until a stream opens. | nothing (works in agent-driven browsers) | Web Audio and media elements in every frame, cross-origin iframes included. The extension mixes all frames of a tab into one stream. |
| `tabcapture` | `chrome.tabCapture.getMediaStreamId` in the worker, then `getUserMedia` in the offscreen document. | one user invocation per tab: click the earshot icon on the tab, or press **Alt+Shift+E**. Without it, `open` fails with "click the earshot icon on that tab (or press the shortcut) once, then retry". | The whole tab mix, whatever produced it. Several tabs can be captured at once (tested with 2). |
| `route` | `tab_route` calls `setSinkId` on the tab's AudioContexts and media elements, matched by device label. | device labels: Chrome hides them until the site has microphone permission. Without labels you get an error that says so. | Sends a tab to a device (e.g. BlackHole), which you then capture as `device:<name>`. `device_label: null` resets it to the default. |
| `route` gain / pan | `gain_pct` 0..400 and `pan` -1..+1 on the same call: a 2x2 gain matrix per AudioContext bus (StereoPannerNode's equal-power law, gain folded in), linear 50 ms ramps. Applies to what is heard AND to the tab stream (the recorder taps after it). | Media elements played directly are adopted into a context of their own once gain/pan leave neutral (a 20 ms volume dip at the switch, one-way). Cross-origin media without CORS, and EME media, would play silent that way: they get `el.volume` instead, gain <= 100 % only. The reply counts `media_adjusted`, `media_volume_only` and `media_unadjusted` (boost or pan not applied). Not kept across a reload or new frame. | At 100 / 0 the matrix is exactly 1/0/0/1: bit-exact. Hard pan of centred audio puts both channels in one (+6.02 dB), the other exactly 0. |
| `route` remember | `remember: true` (with a label) saves `device:<origin>` in `chrome.storage.local`; `relay.js` in every new document of that top-level origin routes itself there. `forget` clears it, `list` returns all. | Needs the site's microphone permission for labels, like `route`; without it the saved device silently does nothing. | Per origin, like AudioPick. |

`mute: true` on `open` silences the tab for the listener while it is captured. Hook mode sets the bus
output to 0 and mutes media elements. Tabcapture mode does not play the captured audio back. The tab's
normal output returns when the last stream on the tab closes.

## Files

- `manifest.json`: MV3 manifest, fixed `key`, two content scripts, the action, and the `Alt+Shift+E`
  command.
- `hook.js` (MAIN world): Web Audio and media hooks, plus a recorder (AudioWorklet from a blob URL,
  with a ScriptProcessor fallback when the page CSP blocks blob URLs).
- `relay.js` (ISOLATED world): talks to `hook.js` over a private `MessageChannel` (see Security), and
  sends PCM to the offscreen document (one runtime port per frame, base64 Float32).
- `sw.js` (service worker): keeps the tab list, records user invocations, calls `tabCapture` and
  `scripting`, and keeps the offscreen document alive (alarm every 30 s).
- `popup.html` / `popup.js` / `popup.css`: the panel (see Panel). Alive only while open.
- `offscreen.html` / `offscreen.js` / `rec-worklet.js`: hold the one WebSocket to the daemon
  (reconnect backoff 1 to 30 s), mix the frames of each tab on a wall-clock grid 250 ms behind real
  time, record tabcapture streams, and send the binary frames (28-byte header, planar float32, at most
  2048 frames each).

## Browser id and reconnects

The service worker makes a random `browser_id` once and keeps it in `chrome.storage.local`. The
offscreen document sends it in `hello`, so tab sources are `tab:<browser_id>:<tab id>` and stay the same
across browser restarts and reconnects.

When the WebSocket drops, the extension keeps its captures for up to 30 s but sends nothing (audio from
the gap is dropped, never sent late). On reconnect the daemon sends `start` again for each stream it still
holds; the extension answers `started` from the capture it kept. Streams the daemon does not start again
within 5 s are stopped. If the daemon restarted and reuses a stream number for another tab, the old use of
that number is stopped first.

## Security

`hook.js` and `relay.js` talk over a `MessageChannel`. `hook.js` makes it and hands `port2` to
`relay.js` with a synchronous `MessageEvent` on `window`; `relay.js` keeps only the first port, removes its
listener and confirms with a synchronous `earshot-port-taken` event, after which `hook.js` never hands the
port out again. Both scripts run at `document_start`, before any page script, so no page listener exists
during the handover and page code cannot get the port. (The old design passed a random token in a DOM
event, which page code could read.)

Residual risk: code that runs in the frame before the content scripts. At `document_start` there is none
for a normal document. The open case is an `about:blank` (or `srcdoc`) iframe that its parent scripts
synchronously right after creating it, before Chrome injects the content scripts: the parent could put a
listener on the child window first and see the handover. What it would get is a port to that one frame's
hook: it could start recording or re-route its own frame's audio, and read that frame's PCM. Same-origin
parent code can already do all of that to such a frame directly, so this adds no new access. Page code can
also always mute or re-route its own audio; earshot cannot stop that.

## Limits

- Pages that were open before the extension was installed (or reloaded) need a reload for hook mode.
  Until then, `open` says so.
- Hook mode cannot see audio that bypasses the page: plugins, and `<audio>` from a cross-origin source
  without CORS (`captureStream` throws). Use `tabcapture` for those.
- Hook mode does not record a media element the page routes through `createMediaElementSource`
  directly. The Web Audio bus records it instead.
- Chrome does not start `<audio>/<video>` in a tab that has never been in front. Such a tab has nothing
  to capture until it is shown once.
- `tabcapture` needs the invocation again after the tab navigates (Chrome's activeTab rule).
- Unmuted `tabcapture` keeps the tab audible by playing the captured audio into the offscreen
  document's AudioContext destination. This is not verified by ear, because the tests never play
  audio. Another extension reports that the destination stays silent until an explicit `setSinkId`.
- `route` reaches only frames where `setSinkId` is allowed. Cross-origin iframes usually are not
  (Permissions-Policy). It works only on secure pages (https or localhost).
- Headless test note: use `--disable-audio-output` (a fake output device). With `--mute-audio`,
  Chromium still opens a real CoreAudio output, only muted. The test's guard refuses that, so tabcapture
  under `--mute-audio` has not been measured. Hook capture under `--mute-audio` works (measured early on,
  -22.5 dB own tone).

Scale of the tone figures in this file: they are the test helper `tone_db` (Hann-windowed bin magnitude / n),
which reads a sine 12.0 dB below its dBFS level. So "-22.5 dB own tone" is a -10.5 dBFS tone, and "-40.6 / -31.5"
(tone / RMS) is a -28.6 dBFS tone. Separations between tones (e.g. "60 dB below") are the same on either scale.

## Timing, rate and loss (hook mode)

- The stream runs at the tab's own sample rate when all its AudioContexts agree (a page at 44.1 kHz gives a
  44.1 kHz stream). If they disagree, it runs at the offscreen context's rate and audio from a context at another
  rate is not mixed: it is reported as a `rate` loss. Nothing is ever resampled (`source.resampled` is null).
  The rate is fixed when the stream starts; a context created later at another rate is reported the same way.
- Each source is placed sample-continuously from its own frame counter after one wall-clock anchor. It is
  re-anchored only when that counter jumps, when its clock drifted out of the jitter buffer, or when its context
  was suspended and resumed with time skipped (a forward move of a chunk or more). Each re-anchor is a `reanchor`
  loss. A source is never summed onto its own audio.
- Audio whose slot was already sent (the page's main thread stalled longer than the jitter buffer) is a `late`
  loss with its exact time range, and the buffer deepens to cover that lateness plus one chunk (250 ms initial,
  1000 ms ceiling: each raise pauses the output, and the daemon calls a stream stalled after 2 s without writes).
  Audio more than about 5 s ahead is an `early` loss.
- Loss scope. `scope: "stream"`: the mixed stream itself has a discontinuity there (`late`, `early`, `reanchor`).
  `scope: "source"` (with `source` = the source id and `cause`): one source was left out while the mix stayed
  continuous (`rate`: another sample rate). Its `source` message then carries `omitted: "rate"` and a `warning`
  with the remedy (reopen the stream once the page's audio plays: the rate is fixed when the stream opens).
- Clock drift and latency. The page's audio clock runs some ppm off the host clock. The samples are never moved for
  it: each chunk's stamp is compared with where its source sits, and the mean residual is folded slowly
  (about 4 s time constant, at most half a frame per 2048 frames, so up to 244 ppm) into the stamps and the output
  pacing, so stamps follow the heard time and the buffer depth stays constant. A residual over 5 ms for 3 ticks
  (an output latency change after `setSinkId` / `route_tab`) moves the stamps in one step, reported as a
  zero-loss stream `reanchor` the width of the step. Every 10 s `{"t":"clock","stream":n,"drift_ppm",
  "correction_ms"}` reports the measured drift (positive = page clock fast). Offline test: 200 ppm for 10 min
  stays within 1.3 ms of the heard time, with no sample dropped or repeated (tests/test_tabs.py `test_mix_drift_*`).
- To the daemon: `{"t":"loss","stream":n,"from_ms","to_ms","kind":"late"|"early"|"reanchor"|"rate","scope",
  "source"?,"cause"?}` and, once per source, `{"t":"source","stream":n,"src","rate","path":"worklet"|
  "scriptprocessor"|"tabcapture","latency_ms","channels","downmixed_from","time_reference":"presentation",
  "resampled":null}`. `channels` is the source's own count before the 2-ch recorder bus folded it (the page's
  `destination.channelCount`, or the media/tab track's); `downmixed_from` is set when it is over 2. When a
  source's latency moves by more than 2 ms (re-read every chunk), the message is sent again with
  `update: "latency"` and `previous_latency_ms`. `started` carries `time_reference: "presentation"`.
- Media elements played directly are muted by a 10 ms fade of `el.volume` (in dB, down to -60 dB) and then
  `muted`, never a 0/1 step. Measured (Chromium 139): `captureStream()` keeps full level whatever `el.volume`
  (above 0) or `muted`; volume exactly 0 once dipped the captured level, so the fade stops short of it.
- Stamps are presentation time (when the frame is heard): `getOutputTimestamp`, with the unix offset read as
  `Date.now() - performance.now()` at send time (not the document's `timeOrigin`). After `setSinkId`, Chromium
  restarts `getOutputTimestamp().contextTime` near 0 (measured), so such a context is mapped from `currentTime` +
  `outputLatency` + `baseLatency` instead. The ScriptProcessor fallback stamps its input 2 buffers before
  `playbackTime` (measured: onset frame = playbackTime x rate - 2 x bufferSize at sizes 256..4096).
- Mute and unmute are 10 ms linear gain ramps (no click; the muted output is still digital zero).

## Tested

`EARSHOT_LIVE=1 uv run pytest -q tests/test_tabs.py` (8 tests, about 2 min) runs Playwright Chromium 139
headless, with a temp profile and `--disable-audio-output`. It checks that no Chromium process opens CoreAudio, so nothing is
heard. It opens 4 tabs on 2 origins: a 440 Hz oscillator, a 1000 Hz oscillator, a 660 Hz `<audio>`
WAV, and a cross-origin iframe at 1500 Hz. Results:

- hook mode: each clip has its own tone at -22.5 dB and every other tone at least 60 dB below it.
- tabcapture: fails without a gesture, with the documented message. After the `Alt+Shift+E` shortcut
  (sent as CDP key events), it captures 2 tabs at once, each with its own tone at least 150 dB above
  the others.
- tabcapture, two streams on one tab started at the same moment (muted and unmuted): they share one
  `getUserMedia` capture; both clips have the tone at -22.5 dB.
- route: reset to default, plus the label error path.
- reconnect: the offscreen document's WebSocket is closed mid-stream. The same `browser_id` comes back,
  the daemon re-sends `start`, the stream continues on the same source (440 Hz -22.5 dB vs 1000 Hz
  -192 dB after the reconnect; 1 timeline gap, the dropped seconds).
- hook `mute: true` on real output: a second Chromium WITHOUT `--disable-audio-output`
  (`--use-fake-ui-for-media-stream`, mic permission granted over CDP so labels show). The page plays
  1234 Hz at gain 0 until `route` has moved its AudioContext to BlackHole 16ch (checked through
  `ctx.sinkId`), so nothing reaches the speakers. Measured on an unmuted, read-only tap of that
  Chromium's audio-service process and on the `device:BlackHole 16ch` input (tone dB / RMS dB):
  not captured -40.6 / -31.5 (tap) and -22.5 / -13.5 (device); captured with `mute: true` -399.6 / -300
  on both, which is digital zero, while the tab stream itself still has -22.5 dB; after close the tone
  is back at the same levels. The tap reads about 18 dB below the device; that is its stereo mixdown of
  the 16-channel output (not looked into further; such a capture is labelled `downmixed_from` and its levels are
  `absolute_level_valid: false`). This is also the first end-to-end test of
  route -> BlackHole -> `device:` capture.
- real Google Chrome 158, loaded with `Extensions.loadUnpacked` over `--remote-debugging-pipe`: two tabs
  (440 Hz, 1000 Hz) in hook mode, each -22.5 dB with the other below -197 dB.

## Browser-side cost

Measured in that Chrome 158 test (headless, `--disable-audio-output`), two tabs each playing a Web Audio
oscillator, `ps` CPU time over 20 s, percent of one core. One run with the machine at load average
about 30, so treat differences under about 1 % as noise (a negative number is a helper process that
exited during the window).

| state | page renderers | extension process (worker + offscreen) | other Chrome processes |
|---|---|---|---|
| extension not installed | 1.2 | -0.3 (none running) | 5.2 |
| installed, dormant | 1.2 | 0.1 | 1.6 |
| recording both tabs (hook, muted) | 5.8 | 3.0 | 6.7 |

Dormant cost is not measurable on top of the pages' own audio. Recording two tabs costs about 4.6 % of a
core in the renderers (recorder worklet, base64 to the relay) and about 3 % in the extension process
(mixing, WebSocket frames). An earlier run gave 1.2 / 0.2 / 1.4 dormant and 4.4 / 2.3 / 5.5 recording.

Also tested:

- `test_live_bridge_accepts_only_the_built_in_extension_id`: with no `EARSHOT_EXTENSION_IDS`, the id from the
  manifest `key` is accepted by the daemon's built-in Origin allowlist; another extension id, a web
  origin and no Origin are refused.
- `tests/test_e2e_mixed.py`: one MCP `capture_many` call takes the 440 Hz tab and a muted afplay app
  (1000 Hz) over the same window; each clip goes through `analyze_clip`. Tab clip: 440 Hz -22.5 dB vs
  1000 Hz -190.4 dB. App clip: 1000 Hz -22.5 dB vs 440 Hz -211.3 dB.

## Panel

Click the earshot icon (or press Alt+Shift+E) to open the panel. Opening it on a tab also allows tab
capture there (that is the user action `tabCapture` needs; it used to be the plain icon click).

- **This tab**: output device ("Auto (default)" or a device by name), volume 0-400 %, pan, mute,
  "Remember device for <site>", Reset, and **Lock**. The line under it says who set it last: "you" or
  the agent's client name (`EARSHOT_CLIENT`), and when.
- **Other tabs with sound**: one line each (device, volume, locked, recording); click a line for the
  full controls.
- **Saved sites**: site -> device, with Remove.
- The top line says whether the earshot daemon is linked, and how many tabs are being recorded.

Device names come from the page. Chrome hides them until the site may use the microphone; the panel
then says so instead of showing blank names (allow the microphone in the site settings, then reopen).

Every panel change goes through the same `route` handler in `sw.js` that `route_tab` uses. **Lock**:
while a tab is locked, an agent's `route_tab` that would change it (device, gain, pan, remember, forget)
fails with `locked by user in the earshot panel`; `list_saved` still works. Only the panel page can
lock or pass a lock: the worker checks the message sender, so an agent cannot claim to be the panel.
Nothing changes unless you use the panel: without it, routing stays automatic as before.

When the page in a tab loads a new document, its volume and pan go back to 100 % and centre and its site's
saved device applies; the panel shows the same. The lock stays.

## Use

```sh
uv run earshot sources tabs                 # tab:<browser id>:<tab id> per tab, with title, url, audible, hooked
uv run earshot many tab:3f2a9c0e5b7d41e6a8c2f1d09e4b6a73:812 tab:3f2a9c0e5b7d41e6a8c2f1d09e4b6a73:813 --seconds 5 --mute   # one clip per tab, same wall window
uv run earshot open tab:3f2a9c0e5b7d41e6a8c2f1d09e4b6a73:812 --mode tabcapture   # after opening the earshot panel on that tab once
uv run earshot snap 1 --last 5; uv run earshot close 1           # the CLI lease outlives each command (TTL 900 s)
```

The browser id is the 32-hex `browser_id` the extension keeps in `chrome.storage.local` (stable across
restarts and reconnects); copy the exact `source` from `sources tabs`. An older extension without it gets
`b1`, `b2`, ... per connection.

Tab audio reaches the daemon about 0.3 s behind real time (the 250 ms jitter buffer; up to about 1 s after the buffer has deepened for a stalled page). `capture_many`
waits for it before it cuts the clips.
