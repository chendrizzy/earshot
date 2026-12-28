# Earshot

<p align="center">
  <img src="assets/earshot-mark.png" width="128" alt="Earshot mark: three separate sound lanes beside an ear">
</p>

Earshot gives a coding agent ears on a Mac. It can take several sounds at the same time, keep each one in its own lane, and return measured facts for each lane.

It reports loudness, peaks, clipping, clicks, dropouts, stereo, timing, frequency response, distortion, and plug-in behavior. It does not say if a mix sounds good. Captured audio stays on the Mac.

The mark is three lanes that stay apart, next to one ear. That is the job: many sources, one short listen, each source read on its own.

## Lanes

A lane is one source. A source can be an app, the whole mix, one device, one browser tab, or a file.

BlackHole, or any virtual audio device, can move sound into a lane. It does not measure the sound. Earshot does not rewire Live by itself. It reads the lane you name.

One short call can record several lanes over the same time window. Each lane comes back as its own clip. A quiet lane is a result, not a failure. A lane only helps if the sound is actually on that path.

A demo can play the mixed sound to the system output and keep a copy of each source in its own lane. You hear one mix. Each lane still returns its own peak. Do not use the time gap between lanes as proof. A device with no input cannot be read.

A plug-in check is different. `render_plugin` renders the named plug-in to audio in a helper process. That file is its own lane. It does not have to play through the speakers. The helper is not a security sandbox. Load only plug-ins you trust.

## Requirements

- Apple Silicon Mac.
- Python 3.13 or newer.
- macOS 14.2 or newer for basic system capture. Following an app bundle needs macOS 26 or newer.
- Tested on macOS 27.3. Other macOS versions were not tested.
- System Audio Recording permission for system and app capture.

The permission check uses an undocumented Apple API. Its behavior may change.

The v0.4.0 helper binaries are Developer ID signed. Apple accepted the helper ZIP for notarization. The ZIP cannot be stapled, so Gatekeeper may need network access to check its ticket.

## Install v0.4.0

```sh
uv tool install git+https://github.com/chendrizzy/earshot.git@v0.4.0
```

Download the helpers from the [v0.4.0 release](https://github.com/chendrizzy/earshot/releases/tag/v0.4.0), then copy them to `~/.local/bin`:

```sh
unzip -q earshot-0.4.0-macos-arm64.zip
mkdir -p ~/.local/bin
cp earshot-0.4.0-macos-arm64/earshot-capture earshot-0.4.0-macos-arm64/earshot-render ~/.local/bin/
```

Make sure `~/.local/bin` is on `PATH`. Check the install:

```sh
earshot apps
```

Add the MCP server to Claude Code:

```sh
claude mcp add earshot -- earshot-mcp
```

## First listen

1. Start the sound you care about.
2. Ask the agent to list playing apps and devices.
3. Ask it to record the named lanes for a few seconds. Do not mute a source unless you started that source.
4. Ask for the measured facts on each clip, and for the list of what was not measured.

A useful first read is: which lane has sound, which lane is silent, the peak, clipping, and dropouts. That is enough to see if the route is the one you think it is.

## Build from source

```sh
git clone https://github.com/chendrizzy/earshot.git
cd earshot
uv sync --extra test-ref
(cd capture && swift build -c release)
uv run pytest -q
```

The tests use synthetic signals. They can also use local audio you supply. This project does not ship audio samples. Use `tests/build_corpus.py` with your own folder and a JSON manifest for optional local checks.

## Limits

- Captures are not sample-exact. Use an offline bounce for a null test.
- Some sources need a virtual audio device or the browser extension.
- A result can be silent when the app is marked playing but the sound is on another device.
- Earshot does not measure every part of audio quality. Each result lists what it did not measure.

## License

Earshot source is MIT. Third-party components keep their own licenses.
