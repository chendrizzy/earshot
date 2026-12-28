# tabtap: per-tab audio capture for cmux browser tabs

earshot captures per process, and cmux plays ALL browser tabs in one process, so it cannot split tabs.
tabtap records one tab at a time from inside the page (Web Audio graph tap) and writes a WAV.
Several agents can record their own tabs at the same time. The owner still hears the normal mix, or use `--mute`.

## Use

    python3 -I tabtap/tabtap.py record \
      --surface <surface-id-or-ref> --seconds 8 --out /path/clip.wav [--mute] [--arm] [--play '#play-btn'] [--eval 'js']

- `--mute`: this tab makes no sound while recording (recording still has the signal). The mute is ramped (5 ms), always undone in a `finally` (also on error, Ctrl-C, SIGTERM), checked (`mute_restored` in the result) and has a page-side lease that undoes it if the process is killed hard.
- `--rate HZ`: when contexts run at different rates, write this rate (default: the rate with most audio). The others are NOT resampled; they are listed in `excluded_contexts` and as `format` holes.
- `--play SEL`: focus that element and press Enter (a real key press is the user gesture WebKit needs; a scripted click does not start audio).
- `--eval JS`: JS to run after injection, before recording.
- `--arm`: install tabtap as an init script and reload first. Use it when the page builds its AudioContext at load, before tabtap can be injected. The init script stays on that surface until it is closed.
- Prints JSON (and writes `<out>.meta.json`): levels from the file's own samples (`peak_dbfs`/`rms_dbfs`, null when silent), `capture_holes` [{at_s, dur_ms, kind gap|loss|reanchor|format, context, scope}]: scope `stream` is a discontinuity in the clip; scope `source` (with `source` `context:<i>` and `cause` suspended|rate|late_join) is one context missing from a continuous mix (never run, another rate, or frames before a late recorder was ready), `time_reference: presentation` with `latency_ms`, `channels`, `downmixed_from`, `channels_dropped`. Warns if nothing was captured or holes exist.

Then analyse the file with earshot (any path works): `analyze_clip(path=clip.wav)`, or `compare_clips(a, b)`.
`python tabtap/check_tones.py clip.wav 440 660` prints per-channel dBFS of chosen frequencies (needs the ears uv env).

## How it works
tabtap.js hooks `AudioNode.connect/disconnect`: anything connected to `ctx.destination` goes through a bus node that feeds a recorder
(ScriptProcessor, or AudioWorklet when allowed) and a gain `out` (0 when muted) to the real destination.
`<audio>/<video>` elements not routed through Web Audio are captured with `captureStream()` (untested here).
tabtap.py sends the snippet in 3 KB pieces because `cmux browser eval` crashes the page on args over about 4 KB, then pulls the WAV back in base64 chunks.

## Known limits
- Connections made BEFORE injection stay direct and are not captured. Use `--arm` (works if the page can be reloaded).
- Same-origin and cross-origin iframes are not hooked (eval runs in the top frame only).
- Never call `ctx.resume()` on a suspended context from eval: in cmux's WKWebView it hangs the page. tabtap does not.
- The tab must be visible (selected in its pane). Background tabs in the same pane did not answer eval.
- Audio only starts after a real key press (`--play`), same as for the owner.
- Multiple AudioContexts in one tab are summed on one shared timeline (each block carries its context frame; contexts are placed by `getOutputTimestamp`, i.e. heard time). Suspended stretches are zero-filled and flagged `gap`, missing blocks `loss`. Placement is to the nearest sample (no resampling). Worklets created during recording get `on`; a context's frames before its late recorder was ready are a source-scoped `loss` (cause `late_join`), timed from its own frames, not from its creation; earshot's analysis masks only its join point (the hole's end, where the source enters mid-waveform). Hook mode (extension/offscreen.js Mix) reports the same `late_join` for a source whose frame 0 was heard after the stream opened. The ScriptProcessor fallback stamps blocks at `playbackTime * rate - 2 * bufferSize` (measured onset). Media elements are muted by a 10 ms volume fade, then `muted`.
- The ScriptProcessor fallback (used in cmux WKWebView pages here, `kinds` shows it) has approximate block frames (`timing: approximate`); the AudioWorklet path is exact.
- Mute/media-element (`captureStream`) path not verified by ear or by test. `el.muted` cannot be ramped.
- Recording is a little longer than `--seconds` (stop waits for each worklet's last block).
- Tests: `uv run --offline pytest tabtap/test_tabtap.py` (offline, node); live cmux check needs a selected workspace and `--mute`.
- Test safely: make your own workspace (`cmux workspace create`) and open tabs with `--workspace <id>`. A plain `cmux browser open` can land in another agent's pane (`placement=reuse`).
