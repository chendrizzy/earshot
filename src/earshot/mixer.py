"""earshot v0.5 mixer bridge: drive SoundBoard's Debug dev socket, then listen to prove the change (spec 2.2, 2.3).

earshot has no mixer engine of its own. It sends SoundBoard's own `Command`s over the M21a socket
(`~/Library/Application Support/SoundBoard/dev/control.sock`, Debug builds only) and verifies the result in a closed
loop: PRE = an unmuted earshot tap of the app (its raw output), POST = the loopback device the source is routed to,
captured over one capture_many window; the gain is a latency-aligned least-squares fit of POST against PRE.
SoundBoard's own slot meters come back as a second opinion only.
"""
from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np

from . import core
from .compare import resample
from .core import EarshotError

BUNDLE = os.environ.get("EARSHOT_SB_BUNDLE", "com.soundboard.app.debug")
SETTLE_S = 0.25  # after the query shows the target: EQ smoother ~65-100 ms, gain ramp 10 ms, boost glide 20 ms
APPLY_TIMEOUT_S = 3.0
MUTE_FLOOR_DB = -60.0  # mute is verified when the fitted gain is at least this far down
VOLUME_TOL_DB = 0.1
EQ_TOL_DB = 0.5
MAX_BOOST = 4.0  # SourceSettings.boost is 1...4 (Overdrive stage)
BUILTIN_KINDS = ("eq10", "eq31", "parametricEQ", "balancePan", "lift", "overdrive", "loudnessComp", "monoSplit",
                 "headphoneEQ")
BAND_KINDS = ("peak", "lowShelf", "highShelf", "lowPass", "highPass", "notch")

# Test hook (not a product path): a gain offset in dB added to what mix_set sends, so a test can prove a broken
# gain mapping is caught as `mismatch`. Never set outside tests.
_GAIN_MAPPING_ERROR_DB = 0.0


def sock_path() -> str:
    return os.environ.get("EARSHOT_SB_SOCK") or str(
        Path.home() / "Library/Application Support/SoundBoard/dev/control.sock")


# ---- pure parts (unit-tested without SoundBoard) -------------------------------------------------------------------

def db_to_linear(db: float) -> float:
    """Amplitude dB -> linear factor (SoundBoard's volume and boost are linear amplitude). -inf -> 0."""
    return 0.0 if db == -math.inf else 10.0 ** (db / 20.0)


def linear_to_db(x: float) -> float:
    return -math.inf if x <= 0 else 20.0 * math.log10(x)


def volume_from_db(db: float) -> float:
    if not db <= 0:
        raise EarshotError(f"volume_db must be <= 0 (volume is 0..1); for gain above unity use boost_db (got {db})")
    return db_to_linear(db)


def boost_from_db(db: float) -> float:
    lin = db_to_linear(db)
    if not 1.0 <= lin <= MAX_BOOST + 1e-9:
        raise EarshotError(f"boost_db must be in [0, {linear_to_db(MAX_BOOST):.2f}] (boost is 1..4); got {db}")
    return min(lin, MAX_BOOST)


# Swift's synthesized Codable for `Command`: {"<case>": {"_0": a, "_1": b, "<label>": c}}.
def cmd(case: str, *args, **labelled) -> dict:
    return {case: {**{f"_{i}": a for i, a in enumerate(args)}, **labelled}}


def route_target(uid: str | None) -> dict:
    return {"followSystem": {}} if uid is None else {"device": {"_0": uid}}


def effect_spec(kind: str, name: str | None = None, params: dict | None = None, bands: list[dict] | None = None,
                enabled: bool = True) -> dict:
    if kind not in BUILTIN_KINDS:
        raise EarshotError(f"built-in effects only: {', '.join(BUILTIN_KINDS)} (Audio Units are blocked on the socket)")
    return {"id": str(uuid.uuid4()).upper(), "kind": {"builtin": {"_0": kind}}, "enabled": enabled,
            "name": name or kind, "params": dict(params or {}), "bands": [band(**b) for b in (bands or [])]}


def band(frequency: float, gain: float = 0.0, q: float = 0.7071067811865476, kind: str = "peak",
         enabled: bool = True) -> dict:
    if kind not in BAND_KINDS:
        raise EarshotError(f"band kind must be one of {BAND_KINDS}")
    return {"enabled": enabled, "kind": kind, "frequency": float(frequency), "gain": float(gain), "q": float(q)}


def biquad_db(kind: str, f0: float, gain_db: float, q: float, f: float, sr: float) -> float:
    """|H(f)| in dB of SoundBoard's RBJ design (`SBDSP/BiquadDesign.swift`, same clamps)."""
    f0 = min(max(f0, 1.0), sr * 0.499)
    q = max(q, 0.01)
    w0 = 2 * math.pi * f0 / sr
    cw, sw = math.cos(w0), math.sin(w0)
    al = sw / (2 * q)
    A = 10 ** (gain_db / 40)
    if kind == "peak":
        b, a = (1 + al * A, -2 * cw, 1 - al * A), (1 + al / A, -2 * cw, 1 - al / A)
    elif kind in ("lowShelf", "highShelf"):
        s = 1 if kind == "lowShelf" else -1
        t = 2 * math.sqrt(A) * al
        b = (A * ((A + 1) - s * (A - 1) * cw + t), s * 2 * A * ((A - 1) - s * (A + 1) * cw), A * ((A + 1) - s * (A - 1) * cw - t))
        a = ((A + 1) + s * (A - 1) * cw + t, -s * 2 * ((A - 1) + s * (A + 1) * cw), (A + 1) + s * (A - 1) * cw - t)
    elif kind == "lowPass":
        b, a = ((1 - cw) / 2, 1 - cw, (1 - cw) / 2), (1 + al, -2 * cw, 1 - al)
    elif kind == "highPass":
        b, a = ((1 + cw) / 2, -(1 + cw), (1 + cw) / 2), (1 + al, -2 * cw, 1 - al)
    elif kind == "notch":
        b, a = (1, -2 * cw, 1), (1 + al, -2 * cw, 1 - al)
    else:
        raise ValueError(kind)
    z = np.exp(-1j * 2 * math.pi * f / sr)
    h = (b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z)
    return float(20 * math.log10(abs(h)))


def expected_gain_db(settings: dict, tone_hz: float | None, sr: float, now: float | None = None,
                     requested: dict | None = None) -> tuple[float | None, str | None]:
    """The gain SoundBoard should apply to this source, from its stored settings: volume x boost x enabled effects.
    requested {volume_db, boost_db}: the caller's own dB values replace the stored ones, so a wrong dB -> linear
    mapping on the way in shows up as a mismatch instead of being checked against itself.
    Returns (dB, None), (-inf, None) when muted, or (None, reason) when part of the chain has no model here."""
    req = requested or {}
    now = time.time() if now is None else now
    muted_until = settings.get("mutedUntil")
    if settings.get("mute") or (muted_until is not None and _apple_date(muted_until) > now):
        return -math.inf, None
    g = (req["volume_db"] if req.get("volume_db") is not None else linear_to_db(float(settings.get("volume", 1)))) + \
        (req["boost_db"] if req.get("boost_db") is not None else linear_to_db(float(settings.get("boost", 1))))
    if g == -math.inf or settings.get("bypassAll"):
        return g, None
    for e in settings.get("effects", []):
        if not e.get("enabled", True):
            continue
        kind = next(iter(e["kind"].get("builtin", {}).values()), None)
        if kind != "parametricEQ":
            return None, f"no gain model for effect {kind or 'audioUnit'} ({e.get('name')}); measured only"
        if e.get("presetRef"):
            return None, f"parametric EQ preset {e['presetRef']} bands are not modelled here; measured only"
        g += float(e.get("params", {}).get("preamp", 0))
        bands = [b for b in e.get("bands", []) if b.get("enabled", True)]
        if bands and tone_hz is None:
            return None, "EQ gain is frequency dependent and the source is not a steady tone"
        for b in bands:
            g += biquad_db(b["kind"], b["frequency"], b.get("gain", 0), b.get("q", 0.7071067811865476), tone_hz, sr)
    return g, None


def _apple_date(v) -> float:
    """Swift's default Date encoding: seconds since 2001-01-01."""
    return float(v) + 978307200.0


def _frac_shift(x: np.ndarray, d: float) -> np.ndarray:
    """x delayed by d samples (fractional), band-limited (FFT linear phase on a zero-padded copy)."""
    n = len(x)
    m = 1 << int(math.ceil(math.log2(2 * n)))
    X = np.fft.rfft(x, m)
    k = np.arange(len(X))
    return np.fft.irfft(X * np.exp(-2j * np.pi * k * d / m), m)[:n]


def tone_hz(x: np.ndarray, sr: float) -> tuple[float | None, float]:
    """Dominant frequency (parabolic peak on a Hann spectrum) and the share of power within +-3 bins of it."""
    w = np.hanning(len(x))
    P = np.abs(np.fft.rfft(x * w)) ** 2
    if P.sum() <= 0:
        return None, 0.0
    i = int(np.argmax(P[1:]) + 1)
    share = float(P[max(0, i - 3): i + 4].sum() / P.sum())
    if 1 <= i < len(P) - 1:
        a, b, c = np.log(P[i - 1] + 1e-300), np.log(P[i] + 1e-300), np.log(P[i + 1] + 1e-300)
        i = i + 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else i
    return float(i * sr / len(x)), share


def fit_gain(pre: np.ndarray, post: np.ndarray, sr: float, window_s: float = 1.0, max_lag_s: float = 0.25) -> dict:
    """Least-squares gain of POST against PRE, latency-aligned.

    pre, post: mono, same rate, same nominal start. The lag (POST behind PRE, can be negative) is found by
    cross-correlation within +-max_lag_s, refined to a fraction of a sample, PRE is shifted by it, and
    g = <post, pre'> / <pre', pre'> over a central window_s window. r2 is the share of POST's power the fit explains
    (low when other audio shares the device, which the projection ignores)."""
    n = min(len(pre), len(post))
    pre, post = np.asarray(pre[:n], float), np.asarray(post[:n], float)
    w = int(round(window_s * sr))
    L = int(round(max_lag_s * sr))
    if n < w + 2 * L:
        raise EarshotError(f"clips too short for a {window_s} s fit window with +-{max_lag_s} s lag search "
                           f"({n / sr:.2f} s)")
    m = 1 << int(math.ceil(math.log2(2 * n)))
    xc = np.fft.irfft(np.fft.rfft(post, m) * np.conj(np.fft.rfft(pre, m)), m)
    lags = np.r_[np.arange(0, L + 1), np.arange(-L, 0)]
    vals = np.r_[xc[:L + 1], xc[m - L:]]
    j = int(np.argmax(np.abs(vals)))
    d = float(lags[j])
    k = (j - 1) % len(vals), (j + 1) % len(vals)
    if abs(lags[k[0]] - d) == 1 and abs(lags[k[1]] - d) == 1:  # parabolic refinement on |xc|
        a, b, c = abs(vals[k[0]]), abs(vals[j]), abs(vals[k[1]])
        den = a - 2 * b + c
        if den != 0:
            d += 0.5 * (a - c) / den
    pre_s = _frac_shift(pre, d)  # d < 0 works too: the zero padding (m >= 2n) keeps the wrap out of [:n]
    s0 = (n - w) // 2
    a_, b_ = pre_s[s0:s0 + w], post[s0:s0 + w]
    pp = float(a_ @ a_)
    if pp <= 0:
        raise EarshotError("PRE is digital silence in the fit window")
    g = float(a_ @ b_) / pp
    res = b_ - g * a_
    bb = float(b_ @ b_)
    return {"gain": abs(g), "gain_db": linear_to_db(abs(g)), "polarity_inverted": g < 0, "lag_ms": d / sr * 1000,
            "r2": 1 - float(res @ res) / bb if bb > 0 else None,
            "pre_rms_db": linear_to_db(math.sqrt(pp / w)), "post_rms_db": linear_to_db(math.sqrt(bb / w))}


def stationarity_db(x: np.ndarray, parts: int = 4) -> float:
    """Spread (max - min) of the RMS level in dB over `parts` equal parts: a steady source is a fraction of a dB."""
    r = [linear_to_db(float(np.sqrt(np.mean(p ** 2)))) for p in np.array_split(x, parts)]
    return float("inf") if any(v == -math.inf for v in r) else max(r) - min(r)


def verdict(expected_db: float | None, measured: dict, tol_db: float) -> tuple[str, str | None]:
    """verified | mismatch | unverifiable, with a reason."""
    if expected_db is None:
        return "unverifiable", "no expected gain"
    if expected_db == -math.inf:
        ok = measured["gain_db"] <= MUTE_FLOOR_DB
        return ("verified", None) if ok else ("mismatch", f"expected silence (<= {MUTE_FLOOR_DB} dB), measured "
                                                          f"{measured['gain_db']:.2f} dB")
    err = measured["gain_db"] - expected_db
    if abs(err) <= tol_db:
        return "verified", None
    if measured.get("r2") is not None and measured["r2"] < 0.5:
        return "unverifiable", (f"POST is dominated by other audio (r2 {measured['r2']:.2f}); measured "
                                f"{measured['gain_db']:.2f} dB vs expected {expected_db:.2f} dB")
    return "mismatch", f"measured {measured['gain_db']:.2f} dB, expected {expected_db:.2f} dB (error {err:+.2f} dB)"


# ---- socket client ------------------------------------------------------------------------------------------------

def request(obj: dict, timeout: float = 10.0) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(sock_path())
        s.sendall((json.dumps(obj) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(1 << 20)
            if not chunk:
                raise ConnectionError("SoundBoard closed the connection")
            buf += chunk
    finally:
        s.close()
    return json.loads(buf)


def query() -> dict:
    r = request({"v": 1, "query": "state"})
    if not r.get("ok"):
        raise EarshotError(f"SoundBoard state query failed: {r.get('error')} ({r.get('code')})")
    return r


def send(command: dict) -> dict:
    r = request({"v": 1, "command": command})
    if not r.get("ok"):
        raise EarshotError(f"SoundBoard refused the command: {r.get('error')} (code {r.get('code')})")
    return r


def ensure_running(timeout_s: float = 20.0) -> dict:
    """The state query, starting SoundBoard (`open -b`, or exec of the app at $EARSHOT_SB_APP) if its socket does not answer.
    A socket file left by a crash does not answer; SoundBoard removes it on its next start."""
    try:
        return {**query(), "launched": False}
    except (FileNotFoundError, ConnectionRefusedError):
        pass
    app = os.environ.get("EARSHOT_SB_APP")
    if app:
        # Exec the binary, not `open`: a child process uses its launching terminal's System Audio Recording grant
        # (TCC responsible process), so a rebuilt dev app does not stop on a fresh prompt (SB ARCHITECTURE 12.3).
        exe = Path(app) / "Contents" / "MacOS" / Path(app).stem
        subprocess.Popen([str(exe)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    else:
        subprocess.run(["open", "-b", BUNDLE], check=True, capture_output=True, timeout=15)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            return {**query(), "launched": True}
        except (FileNotFoundError, ConnectionRefusedError):
            time.sleep(0.25)
    raise EarshotError(
        f"SoundBoard's dev socket did not answer within {timeout_s:.0f} s of opening {app or BUNDLE}. It exists only in "
        "Debug builds; a first launch of a new build can also be waiting on the System Audio Recording prompt")


# ---- state views --------------------------------------------------------------------------------------------------

def _device(st: dict, uid: str | None) -> dict | None:
    return next((d for d in st["engine"]["devices"] if d["uid"] == uid), None) if uid else None


def _device_by(st: dict, name_or_uid: str) -> dict:
    devs = st["engine"]["devices"]
    d = next((d for d in devs if d["uid"] == name_or_uid), None) or next(
        (d for d in devs if d["name"].lower() == name_or_uid.lower()), None)
    if d is None:
        raise EarshotError(f"no device {name_or_uid!r}; present: {', '.join(x['name'] for x in devs)}")
    return d


def route_uid(st: dict, key: str) -> str | None:
    """The device the source's bus feeds now (a missing stored device falls back to the default, like Routing)."""
    t = st["state"]["sources"].get(key, {}).get("routeTarget", {"followSystem": {}})
    if "device" in t and _device(st, t["device"]["_0"]):
        return t["device"]["_0"]
    if "device" in t or "followSystem" in t:
        return st["engine"]["defaultOutput"]
    return None  # group / noRedirect


def view(st: dict) -> dict:
    """mix_state's answer: each source with its SoundBoard key, name, pids, settings in dB and route by name."""
    out = []
    for s in st["slots"]:
        k = s["key"]
        cfg = st["state"]["sources"].get(k, {})
        uid = route_uid(st, k)
        dev = _device(st, uid)
        out.append({
            "key": k, "name": s["name"], "pids": s["pids"], "audible": s["audible"], "commandable": s["commandable"],
            "volume_db": linear_to_db(float(cfg.get("volume", 1))), "boost_db": linear_to_db(float(cfg.get("boost", 1))),
            "mute": bool(cfg.get("mute", False)), "route": cfg.get("routeTarget", {"followSystem": {}}),
            "route_device": dev["name"] if dev else None, "route_device_uid": uid,
            "effects": [{"id": e["id"], "name": e["name"], "kind": next(iter(e["kind"].values())),
                         "enabled": e["enabled"], "params": e.get("params", {}), "bands": e.get("bands", [])}
                        for e in cfg.get("effects", [])],
            "bypass_all": bool(cfg.get("bypassAll", False)),
            "soundboard_meters": {"pre_peak": s.get("prePeak"), "post_peak": s.get("postPeak"), "post_rms": s.get("postRMS")},
        })
    return {"revision": st["revision"], "permission": st["permission"], "process_audio": st["processAudio"],
            "default_output": (_device(st, st["engine"]["defaultOutput"]) or {}).get("name"),
            "sources": out}


def resolve(st: dict, source: str) -> dict:
    """A slot by SoundBoard key, display name (case-insensitive) or pid ("pid:123" or "123"). Never guessed from
    earshot's app:/pid: source syntax beyond that."""
    slots = st["slots"]
    s = source.removeprefix("pid:")
    hits = ([x for x in slots if x["key"] == source] or [x for x in slots if x["name"].lower() == source.lower()]
            or ([x for x in slots if int(s) in x["pids"]] if s.isdigit() else []))
    if len(hits) != 1:
        names = ", ".join(f"{x['name']} ({x['key']})" for x in slots)
        raise EarshotError(f"{'no' if not hits else 'ambiguous'} SoundBoard source {source!r}; sources: {names}")
    return hits[0]


# ---- closed-loop verify -------------------------------------------------------------------------------------------

def _mono(clip_id: str, chans: tuple[int, int] = (0, 1)) -> tuple[np.ndarray, int]:
    x, sr = core._read(clip_id, None, None)
    c = [i for i in chans if i < x.shape[1]] or [0]
    return x[:, c].mean(axis=1), sr


def _channels(st: dict, uid: str) -> tuple[int, int]:
    cm = (st["state"]["devices"].get(uid) or {}).get("channelMap")
    return (cm["left"] - 1, cm["right"] - 1) if cm else (0, 1)


def preconditions(st: dict, slot: dict | None) -> str | None:
    """Why a verify cannot be trusted, or None."""
    if st["permission"] != "granted":
        return f"SoundBoard's System Audio Recording permission is {st['permission']}"
    if not st.get("processAudio", True):
        return "SoundBoard's audio processing is off"
    if slot is None:
        return "SoundBoard has no slot for this source (not running, excluded or untapped)"
    if not slot["commandable"]:
        return "SoundBoard cannot command this source key"
    if not slot["pids"]:
        return "the source has no running process to tap"
    if not slot["audible"]:
        return "SoundBoard does not report this source audible"
    if slot.get("postPeak") is None:
        return "the source has no processed slot (excluded or not on a bus)"
    return None


def wait_applied(pred, timeout_s: float = APPLY_TIMEOUT_S) -> dict:
    """Polls the state query until pred(state) holds, then waits SETTLE_S."""
    deadline = time.time() + timeout_s
    while True:
        st = query()
        if pred(st):
            time.sleep(SETTLE_S)
            return st
        if time.time() > deadline:
            raise EarshotError("SoundBoard's state did not show the change within "
                               f"{timeout_s} s")
        time.sleep(0.05)


def measure(st: dict, key: str, devices: list[str], seconds: float = 1.6, window_s: float = 1.0) -> dict:
    """One simultaneous capture of PRE (the app, unmuted) and each POST device; fits each POST against PRE."""
    slot = next(s for s in st["slots"] if s["key"] == key)
    pre_src = f"pid:{slot['pids'][0]}" if len(slot["pids"]) == 1 else f"app:{key}"
    srcs = [pre_src] + [f"device:{d}" for d in devices]
    cap = core.capture_many(srcs, seconds=seconds)  # never muted: muting a source SoundBoard processes is untested (0b)
    bad = [c for c in cap["clips"] if "error" in c]
    if bad:
        raise EarshotError(f"capture failed: {bad}")
    holes = {c["source"]: c.get("capture_holes") for c in cap["clips"] if c.get("capture_holes")}
    pre, sr = _mono(cap["clips"][0]["clip_id"])
    out = {"pre_source": pre_src, "pre_clip": cap["clips"][0]["clip_id"], "capture_holes": holes, "sample_rate": sr,
           "pre_stationarity_db": stationarity_db(pre), "posts": {}}
    out["tone_hz"], out["tone_share"] = tone_hz(pre, sr)
    for name, c in zip(devices, cap["clips"][1:]):
        d = _device_by(st, name)
        post, psr = _mono(c["clip_id"], _channels(st, d["uid"]))
        if psr != sr:  # e.g. Loopback at 44.1 kHz vs the app at 48 kHz: band-limited resample to PRE's rate
            post = resample(post, psr, sr)
        out["posts"][name] = {"clip": c["clip_id"], **({"resampled_from": psr} if psr != sr else {}),
                              **fit_gain(pre, post, sr, window_s=window_s)}
    return out


def device_gain_db(dev: dict) -> float:
    """What the HAL applies to a device's output after SoundBoard: -inf muted, outputVolumeDB, else 0 (no volume control)."""
    if dev.get("outputMuted"):
        return -math.inf
    return float(dev.get("outputVolumeDB") or 0.0)


def verify(key: str, expect_on: str, expect_off: list[str] | None = None, tol_db: float = VOLUME_TOL_DB,
           rev_before: int | None = None, requested: dict | None = None) -> dict:
    """Closed loop after a change has settled: measure, compare with the gain the stored settings imply."""
    st = query()
    slot = next((s for s in st["slots"] if s["key"] == key), None)
    meters = {"pre_peak": slot.get("prePeak"), "post_peak": slot.get("postPeak"), "post_rms": slot.get("postRMS")} if slot else None
    res = {"source": key, "post_device": expect_on, "revision": st["revision"], "soundboard_meters": meters}
    why = preconditions(st, slot)
    dev = next((d for d in st["engine"]["devices"] if d["name"] == expect_on), None)
    if why is None and dev is None:
        why = f"POST device {expect_on!r} is missing"
    if why is None and dev["transport"] != "virtual":
        why = f"POST device {expect_on!r} is not a loopback, its output cannot be captured"
    if why:
        return {**res, "outcome": "unverifiable", "reason": why}
    try:
        m = measure(st, key, [expect_on] + list(expect_off or []))
        if m["capture_holes"]:  # one transient capture gap (system load) earns one re-measure, never a pass
            m = measure(st, key, [expect_on] + list(expect_off or []))
    except EarshotError as e:
        return {**res, "outcome": "unverifiable", "reason": str(e)}
    st2 = query()
    res.update(measured=m, revision_after=st2["revision"])
    base = rev_before if rev_before is not None else st["revision"]
    if st2["revision"] != base:
        return {**res, "outcome": "changed_by_other_writer",
                "reason": f"SoundBoard's state revision moved {base} -> {st2['revision']} during the window"}
    if m["capture_holes"]:
        return {**res, "outcome": "unverifiable", "reason": f"capture holes {m['capture_holes']}"}
    if m["posts"][expect_on]["pre_rms_db"] < -70:
        return {**res, "outcome": "unverifiable", "reason": "the source is silent (PRE below -70 dBFS)"}
    if m["pre_stationarity_db"] > 1.0:
        return {**res, "outcome": "unverifiable", "reason": f"the source is not stationary (level spread "
                                                            f"{m['pre_stationarity_db']:.2f} dB over the window)"}
    tone = m["tone_hz"] if m["tone_share"] > 0.9 else None
    exp, why = expected_gain_db(st2["state"]["sources"].get(key, {}), tone, m["sample_rate"], requested=requested)
    dev_db = device_gain_db(next((d for d in st2["engine"]["devices"] if d["name"] == expect_on), dev))
    res["post_device_volume_db"] = dev_db
    res["expected_gain_db"] = exp if exp is None else exp + dev_db
    exp = res["expected_gain_db"]
    if exp is None:
        return {**res, "outcome": "unverifiable", "reason": why}
    outcome, reason = verdict(exp, m["posts"][expect_on], tol_db)
    for off in expect_off or []:
        if outcome == "verified" and m["posts"][off]["gain_db"] > MUTE_FLOOR_DB:
            outcome, reason = "mismatch", f"the source is still on {off} ({m['posts'][off]['gain_db']:.2f} dB)"
    return {**res, "outcome": outcome, "reason": reason}


# ---- tool entry points --------------------------------------------------------------------------------------------

def mix_state() -> dict:
    st = ensure_running()
    return {**view(st), "launched": st["launched"]}


def mix_set(source: str, volume_db: float | None = None, boost_db: float | None = None, mute: bool | None = None,
            route: str | None = None, follow_system: bool = False, verify_change: bool = True) -> dict:
    st = ensure_running()
    slot = resolve(st, source)
    key = slot["key"]
    old_uid = route_uid(st, key)
    sent, checks = [], []
    if route is not None or follow_system:
        uid = None if follow_system else _device_by(st, route)["uid"]
        sent.append(send(cmd("setSourceRoute", key, route_target(uid))))
        checks.append(lambda s: s["state"]["sources"].get(key, {}).get("routeTarget") == route_target(uid))
    if volume_db is not None:
        v = volume_from_db(volume_db + _GAIN_MAPPING_ERROR_DB) if volume_db != -math.inf else 0.0
        sent.append(send(cmd("setSourceVolume", key, v)))
        checks.append(lambda s: abs(s["state"]["sources"].get(key, {}).get("volume", -1) - v) < 1e-6)
    if boost_db is not None:
        b = boost_from_db(boost_db)
        sent.append(send(cmd("setSourceBoost", key, b)))
        checks.append(lambda s: abs(s["state"]["sources"].get(key, {}).get("boost", -1) - b) < 1e-6)
    if mute is not None:
        sent.append(send(cmd("setSourceMute", key, bool(mute))))
        checks.append(lambda s: s["state"]["sources"].get(key, {}).get("mute") == bool(mute))
    if not sent:
        raise EarshotError("nothing to set: give volume_db, boost_db, mute, route or follow_system")
    st = wait_applied(lambda s: all(c(s) for c in checks))
    out = {"source": key, "name": slot["name"], "sent": len(sent), "revision": sent[-1]["revision"]}
    if not verify_change:
        return out
    new_uid = route_uid(st, key)
    new = _device(st, new_uid)
    off = [_device(st, old_uid)["name"]] if old_uid and old_uid != new_uid and _device(st, old_uid) else []
    if new is None:
        return {**out, "verify": {"outcome": "unverifiable", "reason": "the source has no output device"}}
    if off or route is not None:
        _wait_post(key, new["name"])
    return {**out, "verify": verify(key, new["name"], off, rev_before=st["revision"],
                                    requested={"volume_db": volume_db, "boost_db": boost_db})}


def _wait_post(key: str, device: str, timeout_s: float = 3.0) -> None:
    """A route change rebuilds the bus; the query has no rebuild-done flag, so wait until the new device carries
    sound (bounded), then settle."""
    o = core.open_stream(f"device:{device}", ring_s=5)
    try:
        core.wait_for(o["stream_id"], until="sound", threshold_db=-80, hold_s=0.2, timeout_s=timeout_s)
    finally:
        core.close_stream(o["stream_id"])
    time.sleep(SETTLE_S)


def mix_effect(source: str, action: str, kind: str | None = None, effect_id: str | None = None,
               parameter: str | None = None, value: float | None = None, bands: list[dict] | None = None,
               params: dict | None = None, bypass: bool | None = None, name: str | None = None,
               verify_change: bool = True) -> dict:
    st = ensure_running()
    slot = resolve(st, source)
    key = slot["key"]
    if action == "add":
        spec = effect_spec(kind or "", name=name, params=params, bands=bands)
        r = send(cmd("addEffect", key, spec))
        effect_id = r.get("effectId", spec["id"])
        pred = lambda s: any(e["id"] == effect_id for e in s["state"]["sources"].get(key, {}).get("effects", []))
    elif action == "set":
        if not (effect_id and parameter is not None and value is not None):
            raise EarshotError("set needs effect_id, parameter and value")
        if parameter.startswith("au:"):
            raise EarshotError("Audio Unit parameters are blocked on the dev socket")
        r = send(cmd("setEffectParameter", key, effect_id, parameter=parameter, value=float(value)))
        pred = lambda s: _param(s, key, effect_id, parameter) == float(value)
    elif action == "bypass":
        if not effect_id or bypass is None:
            raise EarshotError("bypass needs effect_id and bypass")
        r = send(cmd("setEffectBypass", key, effect_id, bool(bypass)))
        pred = lambda s: any(e["id"] == effect_id and e["enabled"] == (not bypass)
                             for e in s["state"]["sources"].get(key, {}).get("effects", []))
    else:
        raise EarshotError("action must be add, set or bypass (remove is blocked on the dev socket)")
    st = wait_applied(pred)
    out = {"source": key, "action": action, "effect_id": effect_id, "revision": r["revision"]}
    if not verify_change:
        return out
    dev = _device(st, route_uid(st, key))
    if dev is None:
        return {**out, "verify": {"outcome": "unverifiable", "reason": "the source has no output device"}}
    return {**out, "verify": verify(key, dev["name"], tol_db=EQ_TOL_DB, rev_before=st["revision"])}


def _param(st: dict, key: str, effect_id: str, p: str):
    e = next((e for e in st["state"]["sources"].get(key, {}).get("effects", []) if e["id"] == effect_id), None)
    if e is None:
        return None
    if p.startswith("b") and "." in p and p[1:p.index(".")].isdigit():
        n, f = int(p[1:p.index(".")]), p[p.index(".") + 1:]
        return e["bands"][n].get(f) if n < len(e["bands"]) else None
    return e.get("params", {}).get(p)
