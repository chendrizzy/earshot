# Earshot

Earshot captures audio on a Mac and returns measured facts. It can report loudness, peaks, clipping, clicks, dropouts, stereo, timing, frequency response, distortion, and audio plug-in behavior. It works as a command-line tool and an MCP server.

Earshot reports measurements and their limits. It does not decide if a mix sounds good. Captured audio stays on the Mac.

## Requirements

- Apple Silicon Mac.
- Python 3.13 or newer.
- macOS 14.2 or newer for basic system capture. App bundle following needs macOS 26 or newer.
- Tested on macOS 27.3. Other macOS versions were not tested.
- System Audio Recording permission for system and app capture.

The native helper archive is for Apple Silicon. The v0.4.0 helper binaries are Developer ID signed, and Apple accepted the ZIP for notarization. The ZIP cannot be stapled, so Gatekeeper may need network access to check its ticket.

## Install v0.4.0

Install the Python package from the tagged source release:

```sh
uv tool install git+https://github.com/chendrizzy/earshot.git@v0.4.0
```

Download the native helpers from the [v0.4.0 release](https://github.com/chendrizzy/earshot/releases/tag/v0.4.0), then copy them to `~/.local/bin`:

```sh
unzip -q earshot-0.4.0-macos-arm64.zip
mkdir -p ~/.local/bin
cp earshot-0.4.0-macos-arm64/earshot-capture earshot-0.4.0-macos-arm64/earshot-render ~/.local/bin/
```

Make sure `~/.local/bin` is on `PATH`. Check the install:

```sh
earshot apps
```

To add the MCP server to Claude Code:

```sh
claude mcp add earshot -- earshot-mcp
```

## Build from source

```sh
git clone https://github.com/chendrizzy/earshot.git
cd earshot
uv sync --extra test-ref
(cd capture && swift build -c release)
uv run pytest -q
```

The test suite uses synthetic signals. It can also run optional checks with local audio supplied by the user. The project does not ship audio samples or a private test corpus. Use `tests/build_corpus.py` with your own source folder and JSON manifest for optional local corpus checks.

## Safety and limits

System capture needs the macOS permission. Its permission check uses an undocumented Apple API, so its behavior may change. Some sources also need a virtual audio device or the browser extension. Captures are not sample-exact; use offline bounces for null tests.

`render_plugin` runs the named plug-in in a helper process. It is not a security sandbox. Only load plug-ins you trust.

Earshot does not measure every part of audio quality. Each result lists what it did not measure. See the code and tool rules for the exact limits.

## License

Earshot source is licensed under MIT. Third-party components keep their own licenses.
