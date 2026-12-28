"""Build local corpus excerpts from an audio folder and a private JSON manifest.

Manifest example: {"files": [{"class": "dense_mix", "path": "mixes/example.wav", "start_fraction": 0.4}]}
Keep the manifest, source audio and generated corpus out of version control.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from earshot.analysis import loudness

EXCERPT_S = 25.0
AUDIO_SUFFIXES = {".wav", ".aif", ".aiff"}


def _source_path(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute():
        raise ValueError("manifest paths must be relative to --root")
    source = (root / path).resolve()
    try:
        source.relative_to(root)
    except ValueError as error:
        raise ValueError("manifest path leaves --root") from error
    if source.suffix.lower() not in AUDIO_SUFFIXES or not source.is_file():
        raise ValueError(f"audio file not found: {relative}")
    return source


def _excerpt(source: Path, start_fraction: float):
    info = sf.info(source)
    frame_count = min(int(EXCERPT_S * info.samplerate), info.frames)
    start = max(0, min(int(start_fraction * info.frames), info.frames - frame_count))
    audio, rate = sf.read(source, start=start, frames=frame_count, dtype="float32", always_2d=True)
    if float(np.abs(audio).max(initial=0)) < 1e-4 and info.frames > frame_count:
        full_audio, rate = sf.read(source, dtype="float32", always_2d=True)
        window_frames = min(frame_count, len(full_audio))
        energy = np.square(full_audio).mean(axis=1)
        moving = np.convolve(energy, np.ones(window_frames, dtype=np.float64) / window_frames, "valid")
        start = int(np.argmax(moving))
        audio = full_audio[start:start + frame_count]
    return audio, rate, start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="folder that contains the source audio")
    parser.add_argument("--manifest", required=True, type=Path, help="private JSON file with relative audio paths")
    parser.add_argument("--out", type=Path, default=ROOT / "tests" / "corpus")
    options = parser.parse_args()

    source_root = options.root.expanduser().resolve()
    manifest_path = options.manifest.expanduser().resolve()
    output_root = options.out.expanduser().resolve()
    source_manifest = json.loads(manifest_path.read_text())
    output_manifest_path = output_root / "manifest.json"
    output_manifest = json.loads(output_manifest_path.read_text()) if output_manifest_path.exists() else {}
    entries = {key: value for key, value in output_manifest.get("files", {}).items() if value.get("origin") != "own"}
    output_folder = output_root / "own"
    output_folder.mkdir(parents=True, exist_ok=True)

    for index, item in enumerate(source_manifest.get("files", []), start=1):
        relative = str(item["path"])
        category = str(item["class"])
        start_fraction = float(item.get("start_fraction", 0.0))
        if not 0.0 <= start_fraction <= 1.0:
            raise ValueError(f"start_fraction must be between 0 and 1: {relative}")
        source = _source_path(source_root, relative)
        audio, rate, start = _excerpt(source, start_fraction)
        stem = re.sub(r"[^A-Za-z0-9_.#-]", "_", source.stem[:28])
        name = f"own_{index:02d}_{category}_{stem}_{rate // 1000}k{audio.shape[1]}c.wav"
        destination = output_folder / name
        sf.write(destination, audio, rate, subtype="FLOAT")
        level = loudness(audio, rate)
        key = f"own/{name}"
        entries[key] = {
            "origin": "own",
            "class": category,
            "source": Path(relative).as_posix(),
            "start_s": round(start / rate, 2),
            "rate": rate,
            "channels": audio.shape[1],
            "duration_s": round(len(audio) / rate, 2),
            "peak_dbfs": round(20 * np.log10(max(float(np.abs(audio).max(initial=0)), 1e-12)), 2),
            "lufs_integrated": level["integrated_lufs"] if np.isfinite(level["integrated_lufs"]) else None,
        }
        print(name, rate, audio.shape[1], entries[key]["peak_dbfs"])

    output_root.mkdir(parents=True, exist_ok=True)
    output_manifest_path.write_text(json.dumps({"files": entries}, indent=1) + "\n")


if __name__ == "__main__":
    main()
