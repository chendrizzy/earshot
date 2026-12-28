"""render_plugin: offline Audio Unit, CLAP and VST3 rendering and the block-size / rate matrix (spec v0.4 section 4).

The Swift helper `earshot-render` (capture/, a separate executable from the capture daemon) instantiates the AU by
its component tuple, calls AUAudioUnit.renderBlock with renderingOffline=true and writes native float32. This module
generates stimuli (regenerated at each rate, never resampled), runs one helper process per (plugin, rate) with a
fresh instance per cell, and classifies each cell against the 4096-block reference:
  - static-parameter chunking residual (unaligned) vs the run-to-run floor of the same config rendered twice;
  - `block_dependent_latency` (cell lag vs the reference lag), `latency_mismatch` (measured vs reported + declared);
  - residual character `impulsive | smooth | indeterminate | below_floor` (classify_residual);
  - `nan_or_inf`, `crash`, `hang` (a crash or hang is a result, not an error).
CLAP (phase 6): a .clap bundle path (auto-detected by extension; '#<plugin id>' or '#<index>' picks one plugin of a
multi-plugin bundle) is hosted by the same helper (capture/Sources/CClapHost, CLAP 1.2.2 headers vendored, MIT) with the
same modes, cells, flags and record; only `conditions.host` and the CLAP lines of `not_measured` differ.
VST3: a .vst3 bundle path (auto-detected by extension; '#<class name>', '#<class id hex>' or
'#<index>' picks one audio class) is hosted by the same helper (capture/Sources/CVst3Host, C++ against the official
Steinberg VST3 SDK pluginterfaces, MIT since 3.8; pinned by capture/vst3/fetch-sdk.sh to v3.8.0_build_66 and kept
outside the repo tree) with the same modes, cells, flags and record. VST3 parameter and event values are NORMALIZED
(0..1, VST3's own representation). Limits: AAX is not hosted (an AAX plugin loads only in an Avid-signed host, which
needs Avid's host developer programme) and VST2 is not hosted (Steinberg withdrew the VST2 SDK; no licence to build a
host from it).
Never runs auval, never scans components, never opens an editor, installs nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
import plistlib
import signal
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import spectral as S
from .core import EarshotError
from .compare import THIRD_OCT_HZ, _align, _band_energy
from .paths import resolve_helper

VERSION = "0.4.0"
_REPO_HELPER = Path(__file__).resolve().parents[2] / "capture/.build/release/earshot-render"
HELPER = resolve_helper("EARSHOT_RENDER_BIN", "earshot-render", _REPO_HELPER)
CANARY_MANUFACTURER = "Ersh"  # earshot's in-process test AUs (capture/Sources/earshot-render/Canaries.swift)
MODES = ("info", "render", "matrix")

REF_BLOCK = 4096
BLOCKS_48K = [1, 2, 7, 37, 512, 4096, "variable"]
RATES = [44100, 48000, 88200, 96000, 192000]
CORNERS = [(1, 44100), (1, 192000), ("variable", 44100), ("variable", 192000), (37, 192000), (4096, 44100)]

LATENCY_TOL_SAMPLES = 1.0        # spec section 8 Phase 4: IR peak = set delay +-1 sample (builder-proposed, section 11);
                                 # the latency_mismatch FLAG only. Claim verdicts use latency_floor() (measured).
KNOWN_SHIFT_SAMPLES = 7.37       # latency_floor: a fractional known delay applied to the output (tests interpolation)
REPORT_ROUND_SAMPLES = 0.0005    # measured latencies are reported to 3 decimals: half a step of rounding
BLOCK_LAG_TOL_SAMPLES = 0.5      # a plugin against itself: any whole-sample lag change is block-dependent latency
NONDET_LIMIT_DB = -60.0          # spec section 4: floor above -60 dB re signal -> inconclusive_nondeterministic
FLOOR_MARGIN_DB = 3.0            # spec section 4: per-band max pairwise residual + 3 dB
FLOOR_RUNS = 8

# Residual classifier. Thresholds describe the rule below; results do not establish a third-party positive.
CLS_FRAME_S = 0.001
CLS_WIN_S = 0.005
CLS_IMPULSIVE_DB = 20.0
CLS_FLATNESS = 0.3
CLS_HF_HZ = 4000.0
CLS_HF_FRACTION = 0.5
CLS_SMOOTH_DB = 10.0
CLS_LF_HZ = 1000.0
CLS_LF_FRACTION = 0.9
CLS_UNEXPLAINED = 0.5
CLASSIFIER_RULE = (
    "classify_residual on r = cell - reference (unaligned), 1 ms frames: impulsive if the peak frame of the FIRST "
    "DIFFERENCE of r (a step becomes one impulse) is > 20 dB above the median frame (median floored at the run-to-run "
    "floor) AND the 5 ms window at that peak is broadband (spectral flatness > 0.3 OR >= 50 % of its energy above 4 kHz) "
    "AND >= 50 % of that window is NOT explained by a scaled copy of the reference's first difference (a control-rate "
    "gain difference is a scaled copy of the signal; a click or step is new content); smooth if r's peak frame is < 10 dB "
    "above its median and >= 90 % of r's energy is below 1 kHz; below_floor if r is at or under the floor; else "
    "indeterminate (reported, not passed). Tests use deterministic synthetic signals, planted single-sample steps "
    "and drops, and the project canaries. No third-party plugin is a verified real positive (real_positive: none).")

NOT_MEASURED = [
    "editor behaviour (no editor is ever opened)",
    "hidden or untouched parameters: a parameter tree is not the whole plugin (modes, menus, hidden state)",
    "oversampling modes",
    "MIDI (instruments are not driven; no scheduleMIDIEventBlock path yet)",
    "realtime behaviour: CPU overruns, audio-thread allocation, host quirks of Logic/Reaper/Ableton",
    "AUv3 app-extension/XPC behaviour unless a third-party AUv3 is rendered (Apple references are AUv2; canaries are "
    "in-process AUv3 subclasses, not extensions)",
    "sidechain / multiple input busses, musical-context and transport blocks, fullState round trip, bypass null",
    "channel layouts other than the one rendered",
    "real_positive: none (no third-party AU with a verified public block-size/click defect is in the test set); "
    "classifier positives are planted and builder canaries",
    "free-LFO plugins other than the earshot rlfo canary (the floor procedure has not run on a third-party plugin)",
]


CLAP_NOT_MEASURED = [
    "CLAP parameter ramps: CLAP parameter events carry no ramp, so an event with ramp > 0 is refused (unsupported), "
    "not approximated; parameter modulation (CLAP_EVENT_PARAM_MOD), note and MIDI events are not sent",
    "CLAP host extensions not offered: thread-check, state, audio-ports-config, surround, voice-info, render-mode, gui; "
    "one thread is both the main and the audio thread; transport is NULL (no tempo or position)",
    "CLAP 64-bit processing (float32 buffers only); non-main audio ports (sidechain, aux) get silence",
    "CLAP plugins without the latency extension are read as reporting 0 latency (result.latency_extension says which)",
    "AUv3 app-extension/XPC behaviour does not apply to CLAP; CLAP canaries are a builder-written bundle "
    "(capture/clap-canaries), loaded by path",
]


VST3_NOT_MEASURED = [
    "VST3 parameter ramps: this host sends parameter points, not ramps, so an event with ramp > 0 is refused "
    "(unsupported), not approximated; note, MIDI and note-expression events are not sent (instruments are not driven)",
    "VST3 host services not offered: IMessage/IAttributeList creation (host createInstance), IPlugInterfaceSupport, "
    "unit/program lists, bus activation requests; restartComponent is recorded (result.restart_flags), not acted on; "
    "one thread is both the UI and the audio thread; transport stopped, no tempo or musical position",
    "VST3 64-bit processing (kSample32 buffers only); non-main audio busses (sidechain, aux) get silence; only mono and "
    "stereo main busses are requested",
    "VST3 parameter values are normalized 0..1 (plain values are reported by info, not accepted)",
    "AAX (loads only in an Avid-signed host) and VST2 (SDK withdrawn by Steinberg) are not hosted",
    "AUv3 app-extension/XPC behaviour does not apply to VST3; VST3 canaries are a builder-written bundle "
    "(capture/vst3-canaries), loaded by path",
]

BUNDLE_FORMATS = {".clap": "clap", ".vst3": "vst3"}


class RenderError(EarshotError):  # the MCP/CLI error paths already report EarshotError
    pass


# ---- plugin resolution (no scan, no auval) ----------------------------------------------------------------------

def _plist_components(bundle: Path) -> list[dict]:
    """AudioComponents from the bundle Info.plist (reads a file; loads nothing)."""
    info = bundle / "Contents/Info.plist"
    if not info.exists():
        raise RenderError(f"{bundle}: no Contents/Info.plist")
    with open(info, "rb") as f:
        comps = plistlib.load(f).get("AudioComponents") or []
    return [c for c in comps if all(len(str(c.get(k, ""))) == 4 for k in ("type", "subtype", "manufacturer"))]


PROTECTION_MARKERS = (b"PACE Anti-Piracy", b"iLok", b"com.paceap")


def protection_markers(bundle: Path) -> list[str]:
    """Static check for PACE/iLok wrapping (bundle file names and Mach-O bytes; nothing is loaded)."""
    hits = []
    for p in bundle.rglob("*"):
        if "pace" in p.name.lower() or "ilok" in p.name.lower():
            hits.append(str(p.relative_to(bundle)))
        elif p.is_file() and p.parent.name == "MacOS":
            data = p.read_bytes()
            hits += [f"{p.name}: {m.decode()}" for m in PROTECTION_MARKERS if m in data]
    return hits


def resolve_plugin(plugin: str, allow_protected: bool = False) -> dict:
    """'type:subtype:manufacturer', a .component bundle path (its Info.plist AudioComponents, first entry or '#n') or
    a .clap bundle path ('#<plugin id>' or '#<index>', default the first plugin) or a .vst3 bundle path ('#<class
    name>', '#<class id hex>' or '#<index>', default the first audio class); nothing is loaded here. A bundle with
    PACE/iLok markers is denied unless explicitly allowed by the caller."""
    path, _, sel = plugin.partition("#")
    fmt = BUNDLE_FORMATS.get(Path(path.rstrip("/")).suffix)
    if fmt:
        bundle = Path(path.rstrip("/")).expanduser()
        if not (bundle / "Contents/Info.plist").exists():
            raise RenderError(f"{bundle}: not a {fmt.upper()} bundle (no Contents/Info.plist)")
        marks = protection_markers(bundle)
        if marks and not allow_protected:
            raise RenderError(f"{bundle} looks licence-protected ({marks[:3]}); denied by default. Pass "
                              "allow_protected=True only for a plugin the caller explicitly requested.")
        return {"format": fmt, "component": f"{fmt}:{bundle.name}#{sel or '0'}", "canaries": False,
                "bundle": str(bundle), "plugin_id": (f"#{sel}" if sel.isdigit() and len(sel) < 32 else sel) or None,
                "protection_markers": marks}
    if ":" in plugin and not plugin.endswith(".component") and len(plugin.split(":")) == 3:
        t, s, m = plugin.split(":")
        if not all(len(v) == 4 for v in (t, s, m)):
            raise RenderError("plugin tuple must be type:subtype:manufacturer, four characters each")
        return {"format": "au", "component": plugin, "canaries": m == CANARY_MANUFACTURER, "bundle": None}
    idx = sel
    bundle = Path(path).expanduser()
    comps = _plist_components(bundle)
    if not comps:
        raise RenderError(f"{bundle}: no AudioComponents in Info.plist")
    c = comps[int(idx or 0)]
    marks = protection_markers(bundle)
    if marks and not allow_protected:
        raise RenderError(f"{bundle} looks licence-protected ({marks[:3]}); denied by default. Pass allow_protected=True "
                          "only for a plugin the caller explicitly requested.")
    return {"format": "au", "component": f"{c['type']}:{c['subtype']}:{c['manufacturer']}", "canaries": False, "bundle": str(bundle),
            "name": c.get("name"), "protection_markers": marks}


# ---- helper process ---------------------------------------------------------------------------------------------

def _helper(args: list[str], timeout: float, helper: Path | None = None) -> dict:
    """Run earshot-render in its own process group; wall-clock timeout kills the whole group. A crash or hang is
    returned as {outcome: crash|hang}, not raised."""
    helper = Path(helper or HELPER)
    if not helper.exists():
        raise RenderError(f"render helper not built: {helper}. Run `swift build -c release --product earshot-render` "
                          "in capture/.")
    p = subprocess.Popen([str(helper), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        return {"ok": False, "outcome": "hang", "timeout_s": timeout}
    if p.returncode < 0:
        return {"ok": False, "outcome": "crash", "signal": -p.returncode, "stderr": err.strip()[-500:]}
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return {"ok": False, "outcome": "crash", "exit": p.returncode, "stderr": (err or out).strip()[-500:]}


def _plugin_args(pl: dict) -> list[str]:
    if pl.get("format") in ("clap", "vst3"):
        return [f"--{pl['format']}", pl["bundle"]] + (["--plugin-id", pl["plugin_id"]] if pl.get("plugin_id") else [])
    return ["--component", pl["component"]] + (["--canaries"] if pl["canaries"] else [])


def _not_measured(pl: dict) -> list[str]:
    return NOT_MEASURED + {"clap": CLAP_NOT_MEASURED, "vst3": VST3_NOT_MEASURED}.get(pl.get("format"), [])


def info(plugin: str, allow_protected: bool = False, timeout_s: float = 60) -> dict:
    pl = resolve_plugin(plugin, allow_protected)
    r = _helper(["info", *_plugin_args(pl)], timeout_s)
    if not r.get("ok"):
        raise RenderError(r.get("error") or f"helper {r.get('outcome')}")
    return {"plugin": pl, "info": r["info"]}


def variable_blocks(seed: int, frames: int) -> list[int]:
    """The 'variable' cell: a fixed pseudo-random sequence of block lengths in 1..4096 (seed in the record)."""
    rng = np.random.default_rng(seed)
    out, tot = [], 0
    while tot < frames:
        out.append(int(rng.integers(1, 4097)))
        tot += out[-1]
    return out


def render_many(plugin: dict, rate: int, x: np.ndarray, cells: list[dict], timeout_s: float = 300,
                helper: Path | None = None) -> list[dict]:
    """Render x (n, ch) once per cell on a fresh instance, one process for all cells at this rate. A cell dict:
    {block: int|'variable'|'whole', seed, params, events}. Returns per cell {ok, y, meta...}; on a crash or hang the
    cells are rerun one process each so the outcome lands on the cell that caused it."""
    x = np.asarray(x, dtype=np.float32)
    x = x[:, None] if x.ndim == 1 else x
    n, ch = x.shape
    with tempfile.TemporaryDirectory(prefix="earshot-render-") as td:
        inp = Path(td) / "in.f32"
        np.ascontiguousarray(x.T).astype("<f4").tofile(inp)
        jobs = []
        for i, c in enumerate(cells):
            j = {"in": str(inp), "out": str(Path(td) / f"out{i}.f32"), "frames": n,
                 "params": {str(k): float(v) for k, v in (c.get("params") or {}).items()},
                 "events": [{**e, "param": str(e["param"]), "value": float(e["value"])} for e in c.get("events") or []]}
            b = c["block"]
            if b == "whole":
                j["whole"] = True
            elif b == "variable":
                j["blocks"] = variable_blocks(c["seed"], n)
            else:
                j["block"] = int(b)
            jobs.append(j)

        def run(js):
            jp = Path(td) / f"jobs{secrets_hex()}.json"
            jp.write_text(json.dumps(js))
            args = ["render", *_plugin_args(plugin), "--rate", str(rate), "--channels", str(ch), "--jobs", str(jp)]
            return _helper(args, timeout_s, helper)

        r = run(jobs)
        if r.get("ok"):
            results = r["results"]
        elif r.get("outcome") == "crash" and len(jobs) > 1:  # respawn per cell to attribute the crash
            # (a hang is not respawned per cell: each retry costs the whole timeout; every cell is marked hang)
            results = []
            for j in jobs:
                rr = run([j])
                results.append(rr["results"][0] if rr.get("ok") else rr)
        elif r.get("outcome"):
            results = [r] * len(jobs)
        else:
            raise RenderError(r.get("error", "render failed"))
        out = []
        for j, res in zip(jobs, results):
            res = dict(res)
            if res.get("ok"):
                res["y"] = np.fromfile(j["out"], dtype="<f4").reshape(ch, n).T.astype(np.float64)
            out.append(res)
        return out


def secrets_hex() -> str:
    return os.urandom(4).hex()


# ---- measurements on rendered output ----------------------------------------------------------------------------

def _db10(p: float) -> float | None:
    return float(10 * np.log10(p)) if p > 0 else None


def rounding_floor_db(y: np.ndarray) -> float | None:
    """Closed form: one float32 rounding of y (round-to-nearest, variance spacing^2/12), dB re y's energy."""
    s = np.spacing(np.abs(y).astype(np.float32)).astype(np.float64)
    e = float(np.sum(y * y))
    return _db10(float(np.sum(s * s / 12)) / e) if e > 0 else None


def residual_db(a: np.ndarray, b: np.ndarray, ref: np.ndarray) -> float | None:
    """Energy of b - a in dB re ref's energy (None = digital silence, i.e. bit-identical)."""
    r = b - a
    e = float(np.sum(ref * ref))
    return _db10(float(np.sum(r * r)) / e) if e > 0 else None


def band_edges(sr: int):
    fc = [c for c in THIRD_OCT_HZ if c * 2 ** (1 / 6) <= sr / 2]
    return fc, [(c * 2 ** (-1 / 6), c * 2 ** (1 / 6)) for c in fc]


def band_residual_db(r: np.ndarray, ref: np.ndarray, sr: int) -> np.ndarray:
    """Third-octave residual power minus reference power (dB), per band (compare._band_energy, channel-summed: every sample counts)."""
    _, edges = band_edges(sr)
    return _band_energy(r, sr, edges) - _band_energy(ref, sr, edges)


def lag_samples(x: np.ndarray, y: np.ndarray, sr: int) -> float | None:
    """Sub-sample lag of y relative to x (positive = y later), compare._align; None if they do not correlate."""
    off, sharp, sim, _ = _align(np.atleast_2d(x.T).T if x.ndim == 1 else x, y if y.ndim == 2 else y[:, None], sr)
    live = [abs(s) for s in sim if s is not None]
    return None if not live or min(live) < 0.3 else float(off * sr)


def classify_residual(r: np.ndarray, ref: np.ndarray, sr: int, floor_db: float | None = None,
                      unexplained: bool = True) -> dict:
    """Residual character (CLASSIFIER_RULE). r, ref: (n,) or (n, ch); channels summed in power. floor_db: run-to-run
    floor in dB re ref energy (None = bit-identical runs: the float32 rounding floor of ref is used).
    unexplained=False is the spec-literal rule (kept for the test that shows why the clause exists)."""
    r = np.asarray(r, np.float64).reshape(len(r), -1)
    ref = np.asarray(ref, np.float64).reshape(len(ref), -1)
    if floor_db is None:
        floor_db = rounding_floor_db(ref) or -300.0
    e_ref = float(np.sum(ref * ref))
    e_r = float(np.sum(r * r))
    rel = _db10(e_r / e_ref) if e_ref > 0 else None
    out = {"class": None, "residual_db_re_signal": rel, "floor_db": floor_db}
    if rel is None or rel <= floor_db:
        return {**out, "class": "below_floor"}
    fl = max(1, int(round(CLS_FRAME_S * sr)))
    nfr = len(r) // fl

    def frames(v):
        return np.sum((v[: nfr * fl] ** 2).reshape(nfr, fl, -1), axis=(1, 2))

    d = np.diff(r, axis=0, prepend=0.0)
    dref = np.diff(ref, axis=0, prepend=0.0)
    Ed, Edref = frames(d), frames(dref)
    floor_e = 10 ** (floor_db / 10) * float(np.mean(Edref))
    k = int(np.argmax(Ed))
    pm_d = 10 * np.log10(Ed[k] / max(float(np.median(Ed)), floor_e, 1e-300))
    half = int(round(CLS_WIN_S * sr / 2))
    c = k * fl + fl // 2
    lo, hi = max(0, c - half), min(len(d), c + half)
    w, wref = d[lo:hi], dref[lo:hi]
    P = np.sum(np.abs(np.fft.rfft(w * np.hanning(len(w))[:, None], axis=0)) ** 2, axis=1)[1:]
    f = np.fft.rfftfreq(len(w), 1 / sr)[1:]
    flat = float(np.exp(np.mean(np.log(P + 1e-300))) / max(np.mean(P), 1e-300))
    hf = float(np.sum(P[f >= CLS_HF_HZ]) / max(np.sum(P), 1e-300))
    ww, rr = float(np.sum(w * w)), float(np.sum(wref * wref))
    expl = float(np.sum(w * wref)) ** 2 / (ww * rr) if ww > 0 and rr > 0 else 0.0
    Er = frames(r)
    pm_r = 10 * np.log10(Er.max() / max(float(np.median(Er)), 10 ** (floor_db / 10) * float(np.mean(frames(ref))), 1e-300))
    R = np.sum(np.abs(np.fft.rfft(r, axis=0)) ** 2, axis=1)
    fr = np.fft.rfftfreq(len(r), 1 / sr)
    lf = float(np.sum(R[fr < CLS_LF_HZ]) / max(np.sum(R), 1e-300))
    feats = {"peak_over_median_diff_db": round(float(pm_d), 2), "peak_at_s": round(c / sr, 4),
             "flatness": round(flat, 3), "hf_fraction": round(hf, 3), "unexplained_fraction": round(1 - expl, 3),
             "peak_over_median_db": round(float(pm_r), 2), "lf_fraction": round(lf, 3)}
    broadband = flat > CLS_FLATNESS or hf >= CLS_HF_FRACTION
    if pm_d > CLS_IMPULSIVE_DB and broadband and (not unexplained or 1 - expl >= CLS_UNEXPLAINED):
        cls = "impulsive"
    elif pm_r < CLS_SMOOTH_DB and lf >= CLS_LF_FRACTION:
        cls = "smooth"
    else:
        cls = "indeterminate"
    return {**out, "class": cls, "features": feats}


def latency_floor(x: np.ndarray, ys: list, sr: int) -> dict:
    """Measured latency floor (spec section 5: a claim tolerance comes from a measured floor, never author-set).
    = run-to-run spread of the measured lag over the repeated renders + the estimator's error on the first render
    delayed by a known fractional amount (FFT phase shift, zero-padded) + the 3-decimal reporting rounding."""
    lags = [lag_samples(x, y, sr) for y in ys]
    rule = (f"run-to-run lag spread over {len(ys)} fresh renders + |lag error| on the output shifted by a known "
            f"{KNOWN_SHIFT_SAMPLES} samples + {REPORT_ROUND_SAMPLES} reporting rounding")
    if not ys or any(v is None for v in lags):
        return {"samples": None, "rule": rule, "reason": "output does not correlate with the input: no latency"}
    y = ys[0] if ys[0].ndim == 2 else ys[0][:, None]
    n = len(y)
    Y = np.fft.rfft(y, 2 * n, axis=0)
    ph = np.exp(-2j * np.pi * np.arange(Y.shape[0]) * KNOWN_SHIFT_SAMPLES / (2 * n))[:, None]
    shifted = np.fft.irfft(Y * ph, 2 * n, axis=0)[:n]
    est = lag_samples(x, shifted, sr)
    if est is None:
        return {"samples": None, "rule": rule, "reason": "the known-shift copy does not correlate"}
    spread, err = max(lags) - min(lags), abs(est - lags[0] - KNOWN_SHIFT_SAMPLES)
    return {"samples": float(spread + err + REPORT_ROUND_SAMPLES), "run_to_run_spread": float(spread),
            "estimator_error_known_shift": float(err), "rule": rule}


# ---- run-to-run floor --------------------------------------------------------------------------------------------

def floor_procedure(plugin: dict, rate: int, x: np.ndarray, cell: dict, runs: int = FLOOR_RUNS,
                    timeout_s: float = 300) -> dict:
    """Spec section 4 [R2]: render the identical config `runs` times, a fresh instance each (each instance is reset()
    before rendering: the deterministic-start attempt). If all outputs are bit-identical or within one float32
    rounding, the floor is that rounding floor. Otherwise floor = per-third-octave MAX pairwise residual + 3 dB re
    signal (never the mean); a floor above -60 dB re signal makes the verdict inconclusive_nondeterministic."""
    rs = render_many(plugin, rate, x, [dict(cell) for _ in range(runs)], timeout_s)
    bad = [r for r in rs if not r.get("ok")]
    if bad:
        return {"ok": False, "outcome": bad[0].get("outcome") or bad[0].get("error") or bad[0].get("unsupported")}
    ys = [r["y"] for r in rs]
    if not all(np.all(np.isfinite(y)) for y in ys):
        return {"ok": True, "deterministic": None, "runs": runs, "floor_db": None, "verdict": "nonfinite_output"}
    ref = ys[0]
    lat = latency_floor(x, ys, rate)
    q = rounding_floor_db(ref)
    pair = [(i, j) for i in range(runs) for j in range(i + 1, runs)]
    pair_db = [residual_db(ys[i], ys[j], ref) for i, j in pair]
    worst = max((p for p in pair_db if p is not None), default=None)
    fc, _ = band_edges(rate)
    if worst is None or (q is not None and worst <= q + FLOOR_MARGIN_DB):
        return {"ok": True, "deterministic": True, "runs": runs, "pairs": len(pair), "deterministic_start": "reset()",
                "max_pairwise_db": worst, "floor_db": q, "rounding_floor_db": q, "bands_db": None,
                "verdict": "deterministic", "latency_floor": lat}
    bands = np.max([band_residual_db(ys[j] - ys[i], ref, rate) for i, j in pair], axis=0) + FLOOR_MARGIN_DB
    floor = float(worst + FLOOR_MARGIN_DB)
    return {"ok": True, "deterministic": False, "runs": runs, "pairs": len(pair),
            "deterministic_start": "reset() before render did not make runs identical",
            "max_pairwise_db": worst, "floor_db": floor, "rounding_floor_db": q,
            "bands_db": [{"fc_hz": round(f, 1), "floor_db": round(float(b), 2)} for f, b in zip(fc, bands)],
            "verdict": "inconclusive_nondeterministic" if floor > NONDET_LIMIT_DB else "nondeterministic_within_limit",
            "latency_floor": lat}


# ---- stimuli ----------------------------------------------------------------------------------------------------

def stimulus(kind: str, rate: int, seconds: float, channels: int = 2, seed: int = 0, level_dbfs: float = -20.0):
    """Regenerated at each rate (never resampled). noise: white, `level_dbfs` RMS per channel (independent channels);
    impulse: one sample of amplitude 10^(level/20) at sample 0; sine: 997 Hz at level RMS."""
    amp = 10 ** (level_dbfs / 20)
    if kind == "noise":
        x = np.stack([S.white(rate, seconds, rms=amp, seed=seed + c) for c in range(channels)], axis=1)
    elif kind == "impulse":
        x = np.repeat(S.impulse(rate, seconds, at=0, amp=amp)[:, None], channels, axis=1)
    elif kind == "sine":
        x = np.repeat(S.sine(rate, seconds, 997.0, amp=amp * np.sqrt(2))[:, None], channels, axis=1)
    else:
        raise RenderError("stimulus must be noise, impulse or sine (or pass input=<clip>)")
    return x


def reduced_cells() -> list[tuple]:
    cells = [(b, 48000) for b in BLOCKS_48K] + [(512, r) for r in RATES if r != 48000] + CORNERS
    seen, out = set(), []
    for c in cells:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def full_cells() -> list[tuple]:
    return [(b, r) for r in RATES for b in BLOCKS_48K]


def evaluate_cell(y: np.ndarray, ref: dict, x: np.ndarray, sr: int, floor: dict, reported_latency_s: float,
                  expect_delay_s: float) -> dict:
    """One cell against the reference: unaligned residual vs floor, lag change, latency vs reported+declared,
    residual class."""
    flags = []
    yref = ref["y"]
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(yref))):  # NaN/Inf poison every residual: say so
        return {"residual_db_re_signal": None, "chunking": "not_measured: non-finite output", "residual_class": None,
                "flags": ["nan_or_inf"]}
    lag = lag_samples(yref, y, sr)
    res_db = residual_db(yref, y, yref)
    out = {"residual_db_re_signal": res_db, "lag_vs_reference_samples": None if lag is None else round(lag, 3)}
    if lag is not None and abs(lag) >= BLOCK_LAG_TOL_SAMPLES:
        flags.append("block_dependent_latency")
        L = int(round(lag))
        a, b = (yref[: len(yref) - L], y[L:]) if L >= 0 else (yref[-L:], y[: len(y) + L])
        out["aligned_residual_db_re_signal"] = residual_db(a, b, a)  # reported; the verdict uses the unaligned one
    meas = lag_samples(x, y, sr)
    out["measured_latency_samples"] = None if meas is None else round(meas, 3)
    exp = (reported_latency_s + expect_delay_s) * sr
    out["expected_latency_samples"] = round(exp, 3)
    out["latency_tol_samples"] = LATENCY_TOL_SAMPLES  # for the latency_mismatch flag
    out["latency_floor_samples"] = (floor.get("latency_floor") or {}).get("samples")  # for claim verdicts
    if meas is not None and abs(meas - exp) > LATENCY_TOL_SAMPLES:
        flags.append("latency_mismatch")
    fdb = floor["floor_db"]
    cls = classify_residual(y - yref, yref, sr, fdb)
    out["residual_class"] = cls["class"]
    out["residual_features"] = cls.get("features")
    if cls["class"] == "impulsive":
        flags.append("impulsive")
    if floor.get("verdict") == "inconclusive_nondeterministic":
        out["chunking"] = "inconclusive_nondeterministic"
    elif res_db is None or (fdb is not None and res_db <= fdb):
        out["chunking"] = "within_floor"
    else:
        out["chunking"] = "above_floor"
        flags.append("chunking_residual_above_floor")
    out["flags"] = flags
    return out


def _input(input: str | None, kind: str, rate: int, seconds: float, channels: int, seed: int):
    if input is None:
        return stimulus(kind, rate, seconds, channels, seed), {"kind": kind, "seconds": seconds, "seed": seed,
                                                                "rate": rate, "channels": channels}
    from . import core
    x, sr = core._read(input, None, None)
    if sr != rate:
        raise RenderError(f"{input} is at {sr} Hz; a clip is never resampled for a render (rate cells regenerate a "
                          "stimulus instead). Pass rate equal to the clip's rate.")
    return x, {"kind": "clip", "clip": input, "rate": sr, "channels": x.shape[1],
               "sha256": hashlib.sha256(core.resolve(input).read_bytes()).hexdigest()}


def _flags_summary(cells):
    flags = {}
    for c in cells:
        for f in c.get("flags", []):
            flags.setdefault(f, []).append(c["cell"])
    return flags


def _finish(rec: dict, x: np.ndarray, rate: int) -> dict:
    """Shared envelope fields: inputs (sha256 of the float32 stimulus as rendered) and record_id
    (spectrum._record_id: canonical JSON without timestamps or paths)."""
    from .spectrum import _record_id
    x32 = np.ascontiguousarray(np.asarray(x, np.float32))
    rec["inputs"] = {"clip_ids": [rec["stimulus"].get("clip")] if rec["stimulus"].get("clip") else [],
                     "sha256": [hashlib.sha256(x32.tobytes()).hexdigest()], "rate": rate,
                     "channels": int(x32.shape[1]) if x32.ndim == 2 else 1, "duration_s": len(x32) / rate}
    rec["artifacts"] = []
    volatile = {"clip_id", "path", "render_wall_s"}  # ids, paths and timings never enter the record id

    def strip(v):
        if isinstance(v, dict):
            return {k: strip(w) for k, w in v.items() if k not in volatile}
        return [strip(w) for w in v] if isinstance(v, list) else v
    rec["record_id"] = _record_id(strip(rec))
    return rec


def render_plugin(plugin: str, mode: str = "info", *args, claims_file: str | None = None, claim_id: str | None = None,
                  emit_evidence: str | None = None, **kw) -> dict:
    """render_plugin plus the claim args (spec section 5): claims_file (+ claim_id) attaches earshot.verdict/1 results
    for the claims about this record's subject; emit_evidence appends the record and verdicts to a JSONL file."""
    rec = _render_plugin(plugin, mode, *args, **kw)
    if (claims_file or emit_evidence) and mode != "info":
        from .claims import attach
        rec = attach(rec, claims_file, claim_id, emit_evidence)
    return rec


def _render_plugin(plugin: str, mode: str = "info", input: str | None = None, rate: int = 48000,
                  block: int | str = 512, params: dict | None = None, events: list | None = None,
                  matrix: str = "reduced", stimulus_kind: str = "noise", seconds: float = 2.0, channels: int = 2,
                  seed: int = 0, variable_seed: int = 1, expect_delay_s: float = 0.0, allow_protected: bool = False,
                  timeout_s: float = 300, out_dir: str | None = None) -> dict:
    """Clip-level entry (MCP/CLI). info: parameters, latency, tail, AU version. render: one render -> a new clip.
    matrix: the reduced (default) or full block/rate matrix with per-cell verdicts and flags."""
    if mode not in MODES:
        raise RenderError(f"mode must be one of {', '.join(MODES)}")
    if mode == "info":
        return {"tool": "render_plugin", "mode": mode, "version": VERSION, **info(plugin, allow_protected)}
    pl = resolve_plugin(plugin, allow_protected)
    from .claims import SCHEMA_MEASUREMENT, plugin_subject
    head = {"schema": SCHEMA_MEASUREMENT, "subject": plugin_subject(pl, HELPER, params, events)}  # subject.sha256: the join key
    host = ("earshot-render CLAP host (CLAP 1.2.2 headers; params.flush before activate, process() on one thread, "
            "float32, no dither)" if pl.get("format") == "clap"
            else "earshot-render VST3 host (Steinberg VST3 SDK v3.8.0_build_66 interfaces; kOffline, kSample32, "
            "parameter flush by process(numSamples=0) before audio, one thread, no dither)" if pl.get("format") == "vst3"
            else "earshot-render (AUAudioUnit.renderBlock, renderingOffline, float32, no dither)")
    nm = _not_measured(pl)
    conditions = {"host": host,
                  "plugin": pl, "params": params or {}, "events": events or [],
                  "ftz": "platform default (FPCR not modified); denormals counted in the output"}
    if mode == "render":
        x, stim = _input(input, stimulus_kind, rate, seconds, channels, seed)
        cell = {"block": block, "seed": variable_seed, "params": params, "events": events}
        r = render_many(pl, rate, x, [cell], timeout_s)[0]
        env = {**head, "tool": "render_plugin", "mode": mode, "version": VERSION, "stimulus": stim,
               "conditions": {**conditions, "rate": rate, "block": block,
                              "variable_seed": variable_seed if block == "variable" else None}}
        if not r.get("ok"):
            return _finish({**env, "result": {k: v for k, v in r.items() if k != "y"}, "not_measured": nm},
                           x, rate)
        from .core import _new_clip
        clip_id, path = _new_clip()
        sha = S.write_wav(path, r["y"], rate)  # PEAK timestamp zeroed: same audio -> same sha256
        meta = {k: v for k, v in r.items() if k != "y"}
        flags = (["nan_or_inf"] if meta["nan"] or meta["inf"] else [])
        res = {**meta, "clip_id": clip_id, "path": str(path), "flags": flags, "sha256": sha}
        return _finish({**env, "result": res, "not_measured": nm}, x, rate)
    # matrix
    cells = reduced_cells() if matrix == "reduced" else full_cells() if matrix == "full" else None
    if cells is None:
        raise RenderError("matrix must be reduced or full")
    if input is not None:
        x0, _ = _input(input, stimulus_kind, rate, seconds, channels, seed)
        cells = [c for c in cells if c[1] == rate]
    by_rate: dict[int, list] = {}
    for b, r in cells:
        by_rate.setdefault(r, []).append(b)
    out_cells, floors, refs = [], {}, {}
    base = {"seed": variable_seed, "params": params, "events": events}
    for r, blocks in by_rate.items():
        x = x0 if input is not None else stimulus(stimulus_kind, r, seconds, channels, seed)
        fl = floor_procedure(pl, r, x, {**base, "block": REF_BLOCK}, runs=2, timeout_s=timeout_s)
        if fl.get("ok") and not fl["deterministic"]:
            fl = floor_procedure(pl, r, x, {**base, "block": REF_BLOCK}, runs=FLOOR_RUNS, timeout_s=timeout_s)
        if not fl.get("ok"):
            out_cells += [{"cell": f"{b}@{r}", "block": b, "rate": r, "outcome": fl["outcome"],
                           "flags": [fl["outcome"]] if fl["outcome"] in ("crash", "hang") else ["unsupported"]}
                          for b in blocks]
            floors[r] = fl
            continue
        floors[r] = fl
        rendered = render_many(pl, r, x, [{**base, "block": REF_BLOCK}, {**base, "block": "whole"}]
                               + [{**base, "block": b} for b in blocks], timeout_s)
        ref, whole = rendered[0], rendered[1]
        if not ref.get("ok"):
            out_cells += [{"cell": f"{b}@{r}", "block": b, "rate": r, "outcome": ref.get("outcome", "error"),
                           "flags": [ref.get("outcome") or "unsupported"], "detail": ref.get("error") or ref.get("unsupported")}
                          for b in blocks]
            continue
        rep_lat = ref["latency_s"]
        refs[r] = {"block": REF_BLOCK, "whole_file": None, "reported_latency_s": rep_lat,
                   "reported_tail_s": ref.get("tail_s")}
        if whole.get("ok"):
            w = evaluate_cell(whole["y"], ref, x, r, fl, rep_lat, expect_delay_s)
            refs[r]["whole_file"] = {"residual_db_re_signal": w["residual_db_re_signal"], "flags": w["flags"]}
        else:
            refs[r]["whole_file"] = {"refused": whole.get("unsupported") or whole.get("error") or whole.get("outcome"),
                                     "note": "the reference is block 4096 only"}
        for b, res in zip(blocks, rendered[2:]):
            cell = {"cell": f"{b}@{r}", "block": b, "rate": r}
            if b == "variable":
                cell["variable_seed"] = variable_seed
            if not res.get("ok"):
                o = res.get("outcome")
                cell.update({"outcome": o or "error", "detail": res.get("error") or res.get("unsupported"),
                             "flags": [o] if o else ["unsupported" if res.get("unsupported") else "error"]})
            else:
                cell.update(evaluate_cell(res["y"], ref, x, r, fl, res["latency_s"], expect_delay_s))
                cell["reported_latency_s"] = res["latency_s"]
                if (res["nan"] or res["inf"]) and "nan_or_inf" not in cell["flags"]:
                    cell["flags"].append("nan_or_inf")
                cell.update({k: res[k] for k in ("nan", "inf", "denormal", "render_wall_s")})
            out_cells.append(cell)
    env = {**head, "tool": "render_plugin", "mode": "matrix", "version": VERSION,
           "stimulus": {"kind": "clip" if input else stimulus_kind, "seconds": seconds, "seed": seed,
                        "channels": channels, "regenerated_per_rate": input is None},
           "conditions": {**conditions, "matrix": matrix, "reference_block": REF_BLOCK, "variable_seed": variable_seed,
                          "expect_delay_s": expect_delay_s},
           "result": {"cells": out_cells, "floors": {str(k): v for k, v in floors.items()},
                      "references": {str(k): v for k, v in refs.items()}, "flags": _flags_summary(out_cells),
                      "classifier_rule": CLASSIFIER_RULE},
           "floor": {"rule": "per rate: the 4096-block config rendered twice on fresh instances; bit-identical or within "
                             "one float32 rounding -> floor = that rounding; else 8 runs, per-third-octave max pairwise "
                             "+3 dB (spec section 4)"},
           "not_measured": nm}
    # inputs: the 48 kHz stimulus (or the clip); the other rates regenerate it from the same kind and seed
    return _finish(env, x0 if input is not None else stimulus(stimulus_kind, 48000, seconds, channels, seed),
                   rate if input is not None else 48000)
