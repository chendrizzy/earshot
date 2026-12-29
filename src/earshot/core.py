"""Engine shared by the CLI and the MCP server: capture via the Swift helper, local clip store, analysis."""
from __future__ import annotations

import json
import math
import os
import secrets
import subprocess
import time
from pathlib import Path

import soundfile as sf

from .analysis import analyze
from .compare import compare
from .paths import resolve_helper

CLIP_DIR = Path(os.environ.get("EARSHOT_CLIPS", Path.home() / "Library/Application Support/earshot/clips"))
_REPO_HELPER = Path(__file__).resolve().parents[2] / "capture/.build/release/earshot-capture"
HELPER = resolve_helper("EARSHOT_CAPTURE_BIN", "earshot-capture", _REPO_HELPER)
MAX_SECONDS = 600


class EarshotError(Exception):
    pass


def to_json(obj, **kw) -> str:
    """Strict JSON for other agents' parsers: -inf/nan (silence, no data) become null."""
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, float):  # np.float64 is a float subclass
            return float(v) if math.isfinite(v) else None
        return v
    return json.dumps(clean(obj), allow_nan=False, **kw)


SILENCE_SENTINEL_DB = -998.0  # older helpers/daemons encode silence as -999; the protocol now says null
_DB_KEYS = ("_db", "_dbfs", "_dbtp")


def silence_null(obj):
    """Silence in dB is null everywhere: a number at or below -998 under a *_db/_dbfs/_dbtp key becomes None.

    The daemon sends null itself; this only normalises a helper binary built before that protocol decision
    (an old -999 looks like a valid level and breaks any arithmetic on it)."""
    if isinstance(obj, dict):
        return {k: (None if isinstance(v, (int, float)) and not isinstance(v, bool) and k.endswith(_DB_KEYS)
                    and v <= SILENCE_SENTINEL_DB else silence_null(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [silence_null(v) for v in obj]
    return obj


# Fields every clip carries (shared protocol). A binary that predates them gives None = unknown, never a guess.
FIDELITY_NOTE = ("captures are not sample-exact (the lag was seen to wander by about 1 sample, likely from the system "
                 "resampling to the clock device; cause not verified): use offline bounces for null tests; levels, event "
                 "times and A/B facts are measured on the capture")


def with_capture_meta(res: dict) -> dict:
    """Make capture_holes / time_reference / latency_ms / downmixed_from / channels_dropped present on a clip result.

    The one-shot helper reports holes as capture_gap_events [{at_s, missing_s}]; those become capture_holes."""
    res = dict(res)
    if "capture_holes" not in res:
        ev = res.get("capture_gap_events")
        res["capture_holes"] = ([{"at_s": e["at_s"], "dur_ms": e["missing_s"] * 1000.0, "kind": "gap"} for e in ev]
                                if ev is not None else None)
    for k in ("time_reference", "latency_ms", "downmixed_from", "channels_dropped", "channels"):
        res.setdefault(k, None)
    res["sample_exact"] = False
    if res["time_reference"] is None:
        res["capture_meta_warning"] = ("this capture binary does not report time_reference/capture_holes: hole masking "
                                       "and presentation-time alignment are unavailable; rebuild capture/")
    return res


def _helper(*args: str, timeout: float) -> dict:
    if not HELPER.exists():
        raise EarshotError(f"capture helper not built: {HELPER}. Run `swift build -c release` in capture/.")
    try:
        p = subprocess.run([str(HELPER), *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise EarshotError(
            f"The capture helper did not finish within {timeout:.0f} seconds and gave no result. "
            "Answer the System Audio Recording prompt if macOS showed one. "
            "Or open System Settings > Privacy & Security > Screen & System Audio Recording and allow Earshot. "
            "Then try the capture again."
        ) from e
    except OSError as e:
        raise EarshotError(
            f"The capture helper could not start ({e}). Install the Earshot helpers. "
            "Answer the System Audio Recording prompt if macOS showed one."
        ) from e
    try:
        out = json.loads(p.stdout)
    except json.JSONDecodeError:
        detail = p.stderr.strip() or p.stdout.strip()
        if not detail:
            raise EarshotError(
                "The capture helper failed and gave no reason. "
                "Answer the System Audio Recording prompt if macOS showed one. "
                "Or open System Settings > Privacy & Security > Screen & System Audio Recording and allow Earshot."
            )
        raise EarshotError(f"The capture helper failed: {detail}")
    if not out.get("ok"):
        err = out.get("error") or ""
        if not str(err).strip():
            raise EarshotError("The capture helper failed and gave no reason. Answer the System Audio Recording prompt if macOS showed one.")
        raise EarshotError(str(err))
    return silence_null(out)


def list_apps() -> list[dict]:
    """Processes Core Audio knows about; `playing` = currently sending audio to an output."""
    procs = _helper("list", timeout=15)["processes"]
    return sorted(procs, key=lambda p: (not p["playing"], p["name"].lower()))


SYSTEM_MUTE_ERROR = "mute on 'system' silences the whole Mac's output; pass allow_system_mute=True to really do that"


def capture(app: str = "system", seconds: float = 5.0, pid: int | None = None, mute: bool = False,
            allow_system_mute: bool = False) -> dict:
    """One-shot capture of `app` (or one `pid`) for `seconds`. mute with an app covers the WHOLE bundle (every process of
    that app, e.g. all of Chrome); only `pid` mutes one process narrowly. The clip carries capture_holes, time_reference,
    latency_ms, channels, downmixed_from, channels_dropped (null = the helper did not report it)."""
    if not 0 < seconds <= MAX_SECONDS:
        raise EarshotError(f"seconds must be in (0, {MAX_SECONDS}]")
    if mute and app == "system" and pid is None and not allow_system_mute:
        raise EarshotError(SYSTEM_MUTE_ERROR)
    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    _maybe_prune()
    clip_id = "clp_" + secrets.token_hex(4)
    path = CLIP_DIR / f"{clip_id}.wav"
    args = ["record", "--app", app, "--seconds", str(seconds), "--out", str(path)]
    if pid is not None:
        args += ["--pid", str(pid)]
    if mute:
        args.append("--mute")
    if allow_system_mute:
        args.append("--allow-system-mute")
    out = _helper(*args, timeout=seconds + 30)
    out.pop("ok", None)
    out["clip_id"] = clip_id
    out = with_capture_meta(out)
    (CLIP_DIR / f"{clip_id}.json").write_text(to_json(out, indent=1))
    return out


def resolve(clip: str) -> Path:
    """A clip id from capture(), or a path to any audio file soundfile can read."""
    p = CLIP_DIR / f"{clip}.wav" if clip.startswith("clp_") else Path(clip).expanduser()
    if not p.exists():
        hint = "" if clip.startswith("clp_") or p.is_absolute() else f" (looked in {Path.cwd()}; pass an absolute path)"
        raise EarshotError(f"no such clip or file: {clip}{hint}")
    return p


def _read(clip: str, start_s: float | None, end_s: float | None):
    path = resolve(clip)
    info = sf.info(str(path))
    a = int((start_s or 0) * info.samplerate)
    b = int(end_s * info.samplerate) if end_s is not None else None
    x, sr = sf.read(str(path), start=a, stop=b, dtype="float64", always_2d=True)
    if len(x) == 0:
        raise EarshotError(f"empty selection in {clip}")
    return x, sr


def _sidecar(clip: str) -> dict:
    """Capture metadata: <clip_id>.json for earshot clips, <file>.meta.json next to a file (tabtap writes one)."""
    meta = CLIP_DIR / f"{clip}.json" if clip.startswith("clp_") else Path(str(resolve(clip)) + ".meta.json")
    return json.loads(meta.read_text()) if meta.exists() else {}


def compare_clips(a: str, b: str, a_start_s: float | None = None, a_end_s: float | None = None,
                  b_start_s: float | None = None, b_end_s: float | None = None,
                  resample_to: int | None = None, layout: str | None = None,
                  channels: list[int] | None = None, null: bool = False) -> dict:
    """B relative to A. a and b may be the same clip with different time ranges (one capture, A/B toggled).

    Clips at different sample rates are refused unless resample_to (Hz) is given; compare() then resamples (band-limited,
    whole clip) and labels it under `resampled`. layout: BS.1770 channel layout for both sides' loudness.
    Each sidecar's downmix label (downmixed_from, channels_dropped) is read: across differently-mixed sides there is
    no level verdict and no match gain (a mixdown's gain is unknown). offset_ms: positive = B is later than A.
    channels: 0-based channel indices measured on both sides (the same selection analyze_clip takes).
    null: add the null test (compare.null_test); a side with capture metadata labels it an alignment floor."""
    xa, sra = _read(a, a_start_s, a_end_s)
    xb, srb = _read(b, b_start_s, b_end_s)
    if channels is not None:
        sel = [int(c) for c in channels]
        for side, x in (("A", xa), ("B", xb)):
            n = 1 if x.ndim == 1 else x.shape[1]
            if not sel or any(c < 0 or c >= n for c in sel):
                raise EarshotError(f"channels {sel} out of range for {side}'s {n}-channel clip (0-based)")
        xa, xb = (x.reshape(-1, 1)[:, sel] if x.ndim == 1 else x[:, sel] for x in (xa, xb))
    if resample_to is not None and not 8000 <= resample_to <= 384000:
        raise EarshotError("resample_to must be between 8000 and 384000 Hz")
    if sra != srb and resample_to is None:
        raise EarshotError(f"sample rates differ ({sra} vs {srb}); pass resample_to=<Hz> to resample both "
                           "(opt-in, band-limited, labelled in the result)")
    if min(len(xa) / sra, len(xb) / srb) < 0.4:
        raise EarshotError("each side needs at least 0.4 s for loudness")
    same = True if a == b else (False if a.startswith("clp_") and b.startswith("clp_") else None)
    metas = {side: _sidecar(c) for side, c in (("a", a), ("b", b))}
    try:
        r = compare(xa, xb, sra, sr_b=srb, resample_to=resample_to, same_capture=same, layout=layout,
                    mixdown=(metas["a"], metas["b"]), null=null, capture=any(metas.values()),
                    artifact_dir=CLIP_DIR)
    except ValueError as e:
        raise EarshotError(str(e))
    if channels is not None:
        r["channels_measured"] = sel
    r["a_ref"] = {"clip": a, "start_s": a_start_s, "end_s": a_end_s}
    r["b_ref"] = {"clip": b, "start_s": b_start_s, "end_s": b_end_s}
    if any(metas.values()):
        r["captures"] = {side: {k: m.get(k) for k in ("time_reference", "latency_ms", "source", "downmixed_from",
                                                      "channels_dropped", "upmixed_from")} for side, m in metas.items() if m}
        notes = r.setdefault("notes", [])
        notes.append("compared clips are captures: " + FIDELITY_NOTE)
        refs = {m.get("time_reference") for m in metas.values() if m}
        if len(refs) > 1:
            notes.append(f"the clips use different time references {sorted(map(str, refs))}: offset_ms mixes them")
    return r


CAPTURE_KEYS = ("source", "processes", "capture_timeline_gaps", "gaps_in_window", "digital_silence_ratio",
                "requested_s", "warning_short", "capture_holes", "time_reference", "latency_ms", "channels",
                "downmixed_from", "channels_dropped", "upmixed_from", "clock_device", "transport", "drift_compensation",
                "sample_exact", "capture_meta_warning", "tap_mode", "tap_device", "downmix_basis", "warning_levels",
                "clock_drift_ppm", "clock_correction_ms", "source_warnings", "rebuild_error", "browser_name",
                "browser_version", "warning_channels")


def stream_labels(res: dict) -> dict:
    """Downmix labels on a levels/wait reply: downmixed_from and channels_dropped always present (null = the daemon did
    not say); a mixdown's levels are not the source's, so absolute_level_valid is false there and inside `level`."""
    res = dict(res)
    for k in ("downmixed_from", "channels_dropped"):
        res.setdefault(k, None)
    if res["downmixed_from"]:
        res["absolute_level_valid"] = False
        if isinstance(res.get("level"), dict):
            res["level"] = {**res["level"], "absolute_level_valid": False}
    return res


def _holes_in_selection(holes: list[dict], start_s: float, dur_s: float) -> list[dict]:
    """Clip-relative capture holes -> selection-relative, dropping those wholly outside the selection."""
    out = []
    for h in holes:
        at = h["at_s"] - start_s
        if at + h["dur_ms"] / 1000.0 >= 0 and at <= dur_s:
            out.append({**h, "at_s": at})
    return out


def analyze_clip(clip: str, start_s: float | None = None, end_s: float | None = None,
                 switch_times_s: list[float] | None = None, mask_click_period_s: float | None = None,
                 layout: str | None = None, channels: list[int] | None = None) -> dict:
    """channels: 0-based channel indices to measure (analysis.analyze raises for an out-of-range index)."""
    x, sr = _read(clip, start_s, end_s)
    # switch_times_s are clip times; detectors work relative to the selection start.
    sw = [t - (start_s or 0) for t in switch_times_s] if switch_times_s else None
    cap = _sidecar(clip)
    holes = _holes_in_selection(cap.get("capture_holes") or [], start_s or 0, len(x) / sr)
    # protocol: analysis masks only scope 'stream' holes; scope 'source' ones become sources_missing + sources_warning
    try:
        r = analyze(x, sr, switch_times_s=sw, mask_click_period_s=mask_click_period_s, layout=layout,
                    channels=channels, **({"capture_holes": holes} if holes else {}))
    except ValueError as e:  # e.g. a layout that does not fit the channel count, or a channel out of range
        raise EarshotError(str(e))
    r["clip"] = clip
    if start_s:
        r["offset_s"] = start_s  # all at_s values are relative to this offset
    notes = r.setdefault("notes", [])
    r["loudness"]["absolute_level_valid"] = r["levels"]["absolute_level_valid"] = True  # explicit; false below
    if r.get("sources_missing"):
        notes.append("a sub-source of the mix was omitted or late (sources_missing: " + ", ".join(
            f"{m['source']} at {m['at_s']:.2f} s, {m['dur_ms']:.0f} ms, {m['cause']}" for m in r["sources_missing"])
            + "); the mix itself stayed continuous, so detector counts are not reduced (a late join's entry point "
              "is in capture_artefacts). Remedy: capture that source on its own, or re-capture once it plays")
    if cap:
        r["capture"] = {k: cap[k] for k in CAPTURE_KEYS if k in cap}
        if cap.get("capture_timeline_gaps") or cap.get("gaps_in_window") \
                or any(h.get("scope", "stream") == "stream" for h in cap.get("capture_holes") or []):
            r["capture"]["note"] = ("the capture has holes (see capture_holes); detector events overlapping a hole "
                                    "(+5 ms) are listed in capture_artefacts, not counted")
        if cap.get("warning_short"):  # the clip is shorter than asked: say so next to the numbers
            notes.append(f"capture is short: {cap['warning_short']}")
        if cap.get("upmixed_from"):  # a 1-ch output folded up to stereo: the fold gain is not reported either
            r["loudness"]["absolute_level_valid"] = False
            r["levels"]["absolute_level_valid"] = False
            notes.append(f"captured as an upmix of {cap['upmixed_from']} source channel(s) with an unknown fold gain: "
                         "absolute levels are NOT the source's; relative facts still hold")
        if cap.get("downmixed_from"):
            # the mixdown gain is not reported (a 16 ch device was measured 18 dB low): no absolute level claim
            r["loudness"]["absolute_level_valid"] = False
            r["levels"]["absolute_level_valid"] = False
            notes.append(f"captured as a mixdown of {cap['downmixed_from']} source channels "
                         f"({'unknown' if cap.get('channels_dropped') is None else cap['channels_dropped']} dropped) "
                         "with an unknown mixdown gain: absolute levels "
                         "(LUFS, dBFS, true peak) are NOT the source's; relative facts (steps, events, A/B on the same "
                         "path) still hold")
        elif cap.get("channels_dropped"):  # channels left out with no mixdown (a device over 32 ch, a native tap)
            r["loudness"]["absolute_level_valid"] = False
            notes.append(f"{cap['channels_dropped']} source channel(s) were not captured"
                         + (f" ({cap['warning_channels']})" if cap.get("warning_channels") else "")
                         + ": loudness covers only the captured channels, so it is NOT the source's programme "
                           "loudness; per-channel levels of the captured channels still hold")
        if cap.get("capture_meta_warning"):
            notes.append(cap["capture_meta_warning"])
        notes += cap.get("source_warnings") or []  # e.g. a page source at another rate, left out of the mix
        notes.append(FIDELITY_NOTE)
        notes.append(f"time reference: {cap.get('time_reference') or 'unknown'}"
                     + (f" (latency {cap['latency_ms']} ms estimated)" if cap.get("latency_ms") is not None else ""))
        notes.append("Levels are measured on the captured float signal at the tap or stream, before any output "
                     "device DAC; clipping that happens later is not visible.")
    return r


# ---- v0.3 multi-stream (daemon-backed) -------------------------------------------------------------

def _d(cmd: str, **kw) -> dict:
    from . import daemon  # lazy: keeps the one-shot path free of socket code
    return silence_null(daemon.call(cmd, **kw))


def list_sources(kind: str | None = None) -> dict:
    return _d("sources", kind=kind)


def permissions() -> dict:
    """System Audio Recording preflight (no IO, nothing recorded): granted true/false/null (null = not knowable),
    tcc_preflight (TCC's own answer), tap_create (a tap created and destroyed, Chorus's probe), basis."""
    return _d("permissions", timeout=10)


def is_system_source(src: str) -> bool:
    """`system` and `system-except:...`: muting either silences (nearly) everything the owner hears."""
    return src == "system" or src.startswith("system-except:")


def open_stream(source: str, ring_s: float = 30, mute: bool = False, mode: str | None = None,
                allow_system_mute: bool = False) -> dict:
    """Start buffering a source. mute on `app:<bundle>` covers the WHOLE bundle (later processes too); `pid:` and tab
    sources mute narrowly; mute on `system` / `system-except:` needs allow_system_mute.
    `system-except:<pid|app>[,<pid|app>...]` is everything the default output plays except those processes."""
    # the daemon enforces it too; allow_system_mute is sent only when set
    return _d("open", timeout=30, source=source, ring_s=ring_s, mute=mute, mode=mode,
              allow_system_mute=allow_system_mute or None)


def close_stream(stream_id: int) -> dict:
    return _d("close", stream_id=stream_id)


def streams() -> dict:
    return _d("streams")


def _clip(res: dict, meta: dict | None = None) -> dict:
    """The daemon already wrote the WAV; add the clip id sidecar the rest of earshot expects."""
    res = with_capture_meta({**res, **(meta or {})})
    clip_id = res["clip_id"]
    (CLIP_DIR / f"{clip_id}.json").write_text(to_json(res, indent=1))
    return res


CLIP_MAX_AGE_H = float(os.environ.get("EARSHOT_CLIP_MAX_AGE_H", "24"))   # 0 disables the age limit
CLIP_MAX_MB = float(os.environ.get("EARSHOT_CLIP_MAX_MB", "500"))        # 0 disables the size limit
CLIP_KEEP_RECENT_S = 600  # a clip this young may still be in use by an agent: never pruned
_last_prune = 0.0


def prune_clips(max_age_h: float = CLIP_MAX_AGE_H, max_mb: float = CLIP_MAX_MB, now: float | None = None) -> dict:
    """Bounds the clip store: drops clips (wav + json) older than max_age_h, then the oldest until the store is under
    max_mb. Clips younger than CLIP_KEEP_RECENT_S are always kept. Returns what was removed."""
    now = time.time() if now is None else now
    clips = []
    for w in CLIP_DIR.glob("clp_*.wav"):
        try:
            st = w.stat()
        except FileNotFoundError:
            continue
        side = [w.with_suffix(".json")]
        size = st.st_size + sum(f.stat().st_size for f in side if f.exists())
        clips.append((st.st_mtime, size, w, side))
    clips.sort(key=lambda c: c[0])
    total = sum(c[1] for c in clips)
    removed, freed = [], 0
    for mtime, size, w, side in clips:
        age = now - mtime
        if age < CLIP_KEEP_RECENT_S:
            break  # sorted oldest first: everything after is younger
        too_old = max_age_h > 0 and age > max_age_h * 3600
        too_big = max_mb > 0 and total - freed > max_mb * 1e6
        if not (too_old or too_big):
            continue
        for f in [w, *side]:
            f.unlink(missing_ok=True)
        removed.append(w.stem)
        freed += size
    return {"removed": len(removed), "freed_mb": round(freed / 1e6, 1), "kept_mb": round((total - freed) / 1e6, 1)}


def _maybe_prune() -> None:
    global _last_prune
    if time.time() - _last_prune < 60:
        return
    _last_prune = time.time()
    try:
        prune_clips()
    except OSError:
        pass  # pruning is housekeeping: it never fails a capture


def _new_clip() -> tuple[str, Path]:
    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    _maybe_prune()
    clip_id = "clp_" + secrets.token_hex(4)
    return clip_id, CLIP_DIR / f"{clip_id}.wav"


def snapshot(stream_id: int, last_s: float | None = None, from_unix: float | None = None,
             to_unix: float | None = None) -> dict:
    """Past audio from a stream's ring. Give last_s, or both from_unix and to_unix."""
    if (last_s is None) == (from_unix is None and to_unix is None) or ((from_unix is None) != (to_unix is None)):
        raise EarshotError("give last_s, or both from_unix and to_unix")
    clip_id, path = _new_clip()
    res = _d("snapshot", stream_id=stream_id, last_s=last_s, from_unix=from_unix, to_unix=to_unix, out=str(path))
    return _clip(res, {"clip_id": clip_id})


def record_stream(stream_id: int, seconds: float) -> dict:
    """Future audio: waits until `seconds` of new audio exists."""
    if not 0 < seconds <= MAX_SECONDS:
        raise EarshotError(f"seconds must be in (0, {MAX_SECONDS}]")
    clip_id, path = _new_clip()
    res = _d("record", timeout=seconds + 30, stream_id=stream_id, seconds=seconds, out=str(path))
    return _clip(res, {"clip_id": clip_id})


def levels(stream_id: int, window_s: float = 0.4) -> dict:
    return stream_labels(_d("levels", stream_id=stream_id, window_s=window_s))


def wait_for(stream_id: int, until: str = "sound", threshold_db: float = -50, hold_s: float = 0.2,
             timeout_s: float = 30) -> dict:
    return stream_labels(_d("wait", timeout=timeout_s + 15, stream_id=stream_id, until=until,
                            threshold_db=threshold_db, hold_s=hold_s, timeout_s=timeout_s))


def events(after_seq: int = 0, epoch: str | None = None, limit: int = 200,
           categories: list[str] | None = None) -> dict:
    """Event cursor: what changed since after_seq (process / device / stream / tab events). Pass back the returned
    epoch and next_after_seq. resync_required (first call, daemon restarted, or events dropped) comes with a snapshot."""
    return _d("events", after_seq=after_seq, epoch=epoch, limit=limit, categories=categories)


def diagnose(stream_id: int, window_s: float = 1.0, threshold_db: float = -60) -> dict:
    """Why a stream is silent: ordered checks, the first failing one is `cause` (with `remedy`)."""
    return stream_labels(_d("diagnose", stream_id=stream_id, window_s=window_s, threshold_db=threshold_db))


def route_tab(tab: str, device_label: str | None = None, gain_pct: float | None = None, pan: float | None = None,
              remember: bool = False, forget: bool = False, list_saved: bool = False) -> dict:
    """device_label null resets the device, unless the call only sets gain/pan or forgets/lists (then it is kept)."""
    for name, v, lo, hi in (("gain_pct", gain_pct, 0, 400), ("pan", pan, -1, 1)):
        if v is not None and not (lo <= v <= hi):  # also refuses NaN
            raise ValueError(f"{name} must be within {lo}..{hi}, got {v}")
    if remember and (device_label is None or forget):
        raise ValueError("remember needs a device_label (and not forget)")
    keep = device_label is None and (gain_pct is not None or pan is not None or forget or list_saved)
    return _d("tab_route", timeout=15, tab=tab, device_label=device_label, gain_pct=gain_pct, pan=pan,
              keep_device=keep, remember=remember, forget=forget, list=list_saved)


def play_to_device(device: str, clip: str, allow_default: bool = False) -> dict:
    """Play a clip_id or audio file into an output device (e.g. BlackHole 16ch) and return when it is done.
    The daemon refuses the default/system output unless allow_default (that would be heard aloud)."""
    path = resolve(clip).resolve()
    secs = sf.info(str(path)).duration
    return _d("play", timeout=secs + 30, device=device, file=str(path), allow_default=allow_default)


LATENCY_BASIS = {  # what each stream kind's latency_ms is, and why its error is unknown (engineer audit 2026-11-29)
    "tap": ("HAL-reported output latency + safety offset + stream latency added to the tap's input time; not "
            "measured against presentation and may omit about one IO buffer (UNVERIFIED); Bluetooth latency is the "
            "device's own report"),
    "device": "HAL-reported input latency + safety offset + stream latency; not measured against presentation",
    "tab": ("the page's reported output latency (AudioContext outputLatency + baseLatency), re-announced when it "
            "moves by more than 2 ms (e.g. after a route change); page-clock drift against the host clock is tracked "
            "in the stamps and reported as clock_drift_ppm. Not measured against presentation"),
}


def _latency_basis(src: str, latency_ms) -> str:
    if latency_ms is None:
        return "unknown: no latency was reported for this clip"
    return LATENCY_BASIS["tab" if src.startswith("tab:") else "device" if src.startswith("device:") else "tap"]


def rewrite_system_for_tabs(sources: list[str], browsers: list[dict], apps: list[dict]) -> tuple[list[str], dict[int, dict]]:
    """Pure. When `sources` has a `system` or `system-except:` item AND `tab:<browser id>:<tab>` items, the system item
    becomes system-except with the tabs' browsers added (their tab audio is already in the tab clips: not counted twice).
    A browser is excluded by the bundle ids of the running audio processes whose app name contains the browser's brand
    (browsers[].name, e.g. "Google Chrome"); an item already listed is not added twice. Returns (new sources,
    {index: {auto_excluded, auto_exclude_reason}}). shortcut: the brand-in-app-name match is a heuristic; a browser
    whose brand is not in its app name (and one with no audio process yet) is not excluded, and the note says so."""
    ids = {s.split(":")[1] for s in sources if s.startswith("tab:") and s.count(":") >= 2}
    if not ids or not any(is_system_source(s) for s in sources):
        return list(sources), {}
    names = {b["id"]: b.get("name") or "" for b in browsers}
    found, missing = [], []
    for bid in sorted(ids):
        brand = names.get(bid, "").lower()
        hit = sorted({a["bundle_id"] for a in apps if brand and a.get("bundle_id") and brand in str(a.get("name", "")).lower()})
        hit = [b for b in hit if not any(b.lower().startswith(o.lower() + ".") for o in hit)]  # the app's bundle covers its helpers
        (found.extend(hit) if hit else missing.append(names.get(bid) or bid))
    out, notes = list(sources), {}
    for i, s in enumerate(sources):
        if not is_system_source(s):
            continue
        have = s[len("system-except:"):].split(",") if s != "system" else []
        add = [b for b in dict.fromkeys(found) if b.lower() not in {h.strip().lower() for h in have}]
        if add:
            out[i] = "system-except:" + ",".join([h for h in have if h] + add)
        reason = ("tab sources are in this call, so their browser's audio is left out of system (it is in the tab clips); "
                  "this clip is not the full mix. exclude_tab_browsers=false keeps it in")
        if missing:
            reason += f". Not excluded (no audio process found for the browser: {', '.join(missing)}): its tabs' audio may be in this clip twice"
        notes[i] = {"auto_excluded": add, "auto_exclude_reason": reason}
    return out, notes


def capture_many(sources: list[str], seconds: float = 5.0, mute: bool = False, keep: bool = False,
                 mode: str | None = None, allow_system_mute: bool = False, exclude_tab_browsers: bool = True) -> dict:
    """Same wall window (identical from_unix/to_unix) from every source, one entry each, in input order.

    mute applies to every source except `system` / `system-except:`, which stay unmuted (entry note) unless
    allow_system_mute. With `system` (or system-except:) AND tab: items in the call, the system item automatically
    becomes system-except:<the tabs' browser bundle ids> (tab audio is in the tab clips, not counted twice); that clip
    carries auto_excluded [...], auto_exclude_reason and requested_source. exclude_tab_browsers=false turns it off.
    Muting `app:<bundle>` covers the WHOLE bundle (every process of that app, also ones launched later), so a
    browser app: source silences all of the browser; `pid:` and tab sources mute narrowly.

    Streams on different clocks do not mean the same instant by default. Every clip reports its time_reference
    ('presentation' = when the audio is heard at the output; taps add the output device latency, device inputs
    subtract their input latency, tabs use the output timestamp), the latency_ms estimated for it, and
    start_offset_ms (measured: the clip's start minus the requested window start). The latencies are reported by the
    HAL or the page, never measured against what is heard, so their error is unknown: each clip carries
    latency_error_ms null and latency_error_reason, and `alignment_uncertainty_ms` is null with
    `alignment_uncertainty_reason`. Cross-clip offsets are NOT known to any stated precision. `latency_spread_ms` is
    the spread of the latencies already applied (how much the corrections differ), not their error.
    Mixed sample rates are labelled (`mixed_rates`); compare_clips needs resample_to for those.

    An entry is a clip, or {source, error} when that source failed to open or snapshot: one bad source
    never costs the others. Everything it opened is closed (unless keep)."""
    if not sources:
        raise EarshotError("sources must not be empty")
    if not 0 < seconds <= MAX_SECONDS - 10:
        raise EarshotError(f"seconds must be in (0, {MAX_SECONDS - 10}]")
    notes: dict[int, dict] = {}
    requested = sources
    if exclude_tab_browsers:
        found = list_sources()
        sources, notes = rewrite_system_for_tabs(sources, found.get("browsers", []), found.get("apps", []))
    opened: list[dict | None] = []  # per input source: the open result, or None if it failed
    entries: list[dict] = [{"source": src, **notes.get(i, {}), **({"requested_source": requested[i]} if i in notes else {})}
                           for i, src in enumerate(sources)]
    try:
        for i, src in enumerate(sources):
            m = mute and (not is_system_source(src) or allow_system_mute)
            if mute and not m:
                entries[i]["note"] = "mute not applied to system (it would silence the whole Mac); pass allow_system_mute"
            try:
                opened.append(open_stream(src, ring_s=min(MAX_SECONDS, seconds + 10), mute=m, mode=mode,
                                          allow_system_mute=allow_system_mute))
            except EarshotError as e:
                opened.append(None)
                entries[i]["error"] = str(e)
        t0 = time.time() + 0.3  # after every open returned; streams are already filling their rings
        t1 = t0 + seconds
        time.sleep(max(0.0, t1 - time.time()))
        # wait until every ring holds audio up to t1: tab audio arrives ~0.3 s late (extension jitter buffer).
        # Quiet taps are zero-filled by the daemon; a source that still delivers nothing gets its short clip after 5 s.
        ids = {o["stream_id"] for o in opened if o}
        while ids and time.time() < t1 + 5 and any((s.get("last_write_unix") or 0) < t1
                                                   for s in streams()["streams"] if s["stream_id"] in ids):
            time.sleep(0.05)
        for e, o in zip(entries, opened):
            if o is None:
                continue
            e.update(stream_id=o["stream_id"], shared=o["shared"])
            try:
                e.update(snapshot(o["stream_id"], from_unix=t0, to_unix=t1))
            except EarshotError as x:
                e["error"] = str(x)
        clips = entries
    finally:
        if not keep:
            for o in opened:
                if o is None:
                    continue
                try:
                    close_stream(o["stream_id"])
                except EarshotError:
                    pass
    got = [c for c in clips if "error" not in c]
    for c in got:
        if c.get("start_unix") is not None:
            c["start_offset_ms"] = round((c["start_unix"] - t0) * 1000.0, 3)
    for src, c in zip(sources, clips):  # the requested source names the kind (a snapshot may overwrite `source`)
        if "error" not in c:
            c["latency_error_ms"] = None  # no stream measures its latency against presentation (LATENCY_BASIS)
            c["latency_error_reason"] = _latency_basis(src, c.get("latency_ms"))
    rates = {c["source"]: c.get("sample_rate") for c in got}
    lats = [c["latency_ms"] for c in got if c.get("latency_ms") is not None]
    refs = sorted({str(c.get("time_reference")) for c in got})
    out = {"clips": clips, "window": {"from_unix": t0, "to_unix": t1}, "kept_open": keep,
           "failed": sum("error" in c for c in clips), "sample_rates": rates,
           "mixed_rates": len({r for r in rates.values()}) > 1, "time_references": refs,
           "alignment_uncertainty_ms": None,
           "alignment_uncertainty_reason": (
               "unmeasured: every clip's latency is a reported estimate with an unknown error (see each clip's "
               "latency_error_reason), so cross-clip offsets have no stated bound; align on content "
               "(compare_clips offset_ms) or a shared click when timing matters"),
           "latency_spread_ms": round(max(lats) - min(lats), 3) if len(lats) > 1 else None}
    if out["mixed_rates"]:
        out["note"] = ("clips have different sample rates; nothing was resampled. compare_clips refuses them unless "
                       "resample_to is given (then it is labelled in the result)")
    return out


def describe_tone(clip: str, start_s: float | None = None, end_s: float | None = None, kind: str = "mix",
                  reference: str | None = None, ref_start_s: float | None = None, ref_end_s: float | None = None,
                  words: list[str] | None = None, use_clap: bool = True) -> dict:
    from .tone import describe
    if kind not in ("mix", "instrument"):
        raise EarshotError('kind must be "mix" or "instrument"')
    x, sr = _read(clip, start_s, end_s)
    ref = _read(reference, ref_start_s, ref_end_s) if reference else None
    return {"clip": clip, **({"reference": reference} if reference else {}),
            **describe(x, sr, words=words, use_clap=use_clap, kind=kind, reference=ref)}
