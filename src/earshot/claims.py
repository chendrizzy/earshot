"""Claim / verdict contract (spec v0.4 section 5, fallback form: no rea bundle import, see
.omc/research/rea-spike-v04.md).

earshot owns three versioned JSON shapes and works alone; any reverse-engineering tool is an adapter listed in
adapters.json and loaded only on request (this module never imports one):
  earshot.measurement/1  a render_plugin record (it carries subject.sha256 = the plugin binary's sha256, the join key
                         to an external tool's target sha256)
  earshot.claim/1        {claim_id, subject_ref{sha256, component, state_sha256?}, statement, claim_type, predicted{metric, expected,
                         unit, tolerance: "measured_floor", conditions_required{cells}}, origin{tool, unk_id|evidence_id,
                         authority, confidence}}
  earshot.verdict/1      {claim_id, status: supported|refuted|inconclusive|not_covered, measurement_ids, coverage_met,
                         reason}
`supported` is never emitted when coverage falls short (fail-closed): an uncovered obligation is `not_covered`.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import plistlib
from pathlib import Path

SCHEMA_MEASUREMENT = "earshot.measurement/1"
SCHEMA_CLAIM = "earshot.claim/1"
SCHEMA_VERDICT = "earshot.verdict/1"
SCHEMA_DIFF = "earshot.behaviour_diff/1"
CLAIM_TYPES = ("oversampling", "latency", "buffer_invariance", "nonlinearity", "param_mapping")
# claim types this build can measure (render_plugin matrix cells); the others need measure_distortion (Phase 5) or an
# instrumented host (flow 3) and are answered not_covered, never guessed
MEASURABLE = {"latency": "measured_latency_samples", "buffer_invariance": "chunking"}
MANIFEST = Path(__file__).with_name("adapters.json")


class ClaimError(ValueError):
    pass


# ---- subject: which binary produced a render ----------------------------------------------------------------------

def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _bundle_executable(bundle: Path) -> Path:
    with open(bundle / "Contents/Info.plist", "rb") as f:
        return bundle / "Contents/MacOS" / plistlib.load(f)["CFBundleExecutable"]


def state_sha256(params: dict | None = None, events: list | None = None) -> str:
    return hashlib.sha256(json.dumps({"params": params or {}, "events": events or []}, sort_keys=True).encode()).hexdigest()


def plugin_subject(pl: dict, helper: Path, params: dict | None = None, events: list | None = None) -> dict:
    """subject of a render: the binary that holds the AU code, the component in it and the state it ran in (one
    binary holds many AUs, e.g. CoreAudio.component; one AU renders differently per state). Canaries live in the
    render helper itself; a bundle path names its executable; an Apple tuple is looked up in
    /System/Library/Components Info.plists (no load)."""
    exe = None
    if pl.get("canaries"):
        exe = Path(helper)
    elif pl.get("bundle"):
        exe = _bundle_executable(Path(pl["bundle"]))
    else:
        t, s, m = pl["component"].split(":")
        for b in sorted(Path("/System/Library/Components").glob("*.component")):
            try:
                with open(b / "Contents/Info.plist", "rb") as f:
                    comps = plistlib.load(f).get("AudioComponents") or []
            except OSError:
                continue
            if any((c.get("type"), c.get("subtype"), c.get("manufacturer")) == (t, s, m) for c in comps):
                exe = _bundle_executable(b)
                break
    sub = {"kind": "plugin_render", "component": pl["component"], "state_sha256": state_sha256(params, events)}
    if exe is None or not exe.exists():
        return {**sub, "sha256": None, "reason": "binary not found: pass the .component bundle path"}
    return {**sub, "sha256": _sha256(exe), "binary": exe.name, "path": str(exe)}


# ---- claims and verdicts ------------------------------------------------------------------------------------------

def load_claims(path: str) -> list[dict]:
    """JSON (one claim, a list, or {claims: [...]}) or JSONL."""
    text = Path(path).read_text()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return obj if isinstance(obj, list) else obj.get("claims", [obj])


def check_claim(c: dict) -> str | None:
    """None if the claim is well formed, else the reason it cannot be judged."""
    if c.get("schema") != SCHEMA_CLAIM:
        return f"schema must be {SCHEMA_CLAIM}"
    if c.get("claim_type") not in CLAIM_TYPES:
        return f"claim_type must be one of {CLAIM_TYPES}"
    if not (c.get("subject_ref") or {}).get("sha256"):
        return "subject_ref.sha256 is required (the join key to the binary)"
    p = c.get("predicted") or {}
    if p.get("tolerance") != "measured_floor":
        return "predicted.tolerance must be 'measured_floor' (spec section 5: never author-set)"
    if c["claim_type"] == "latency" and (not isinstance(p.get("expected"), (int, float)) or p.get("unit") not in ("samples", "s")):
        return "a latency claim needs numeric predicted.expected and unit samples|s"
    return None


def _verdict(c: dict, status: str, ids: list, covered: bool, reason: str, **extra) -> dict:
    return {"schema": SCHEMA_VERDICT, "claim_id": c.get("claim_id"), "status": status, "measurement_ids": ids,
            "coverage_met": covered, "reason": reason, **extra}


def _records_for(c: dict, records: list[dict]) -> list[dict]:
    ref = c["subject_ref"]
    return [r for r in records if r.get("mode") == "matrix" and (r.get("subject") or {}).get("sha256") == ref["sha256"]
            and all(not ref.get(k) or r["subject"].get(k) == ref[k] for k in ("component", "state_sha256"))]


def verify(c: dict, records: list[dict]) -> dict:
    """One claim against earshot.measurement/1 records (render_plugin matrix). Fail-closed on coverage."""
    bad = check_claim(c)
    if bad:
        return _verdict(c, "inconclusive", [], False, f"claim not judgeable: {bad}")
    if c["claim_type"] not in MEASURABLE:
        return _verdict(c, "not_covered", [], False,
                        f"earshot has no measurement for claim_type {c['claim_type']} in this build (measure_distortion "
                        "is Phase 5; param_mapping needs the flow 3 test host); the claim stays open")
    recs = _records_for(c, records)
    ids = [r["record_id"] for r in recs]
    split = {(r["subject"].get("component"), r["subject"].get("state_sha256")) for r in recs}
    if len(split) > 1:  # pooling renders of different AUs or states would judge one claim on mixed subjects
        return _verdict(c, "inconclusive", ids, False, f"records cover {len(split)} component/state pairs of binary "
                        f"{c['subject_ref']['sha256'][:12]}: name subject_ref.component and subject_ref.state_sha256")
    want = c["predicted"].get("conditions_required", {}).get("cells") or []
    if not want:
        return _verdict(c, "not_covered", ids, False, "conditions_required.cells is empty: nothing says what covers it")
    seen: dict[str, list[dict]] = {}
    for r in recs:
        for cell in r["result"]["cells"]:
            seen.setdefault(cell["cell"], []).append(cell)
    missing = [w for w in want if w not in seen]
    if missing:
        return _verdict(c, "not_covered", ids, False, f"no measurement for cells {missing} on subject "
                        f"{c['subject_ref']['sha256'][:12]} (records seen: {len(recs)})", uncovered_cells=missing)
    per_cell, refuted, unknown = {}, [], []
    for w in want:
        rate = int(w.split("@")[1])
        vals = []
        for cell in seen[w]:
            if c["claim_type"] == "latency":
                m = cell.get("measured_latency_samples")
                exp = c["predicted"]["expected"] * (rate if c["predicted"]["unit"] == "s" else 1)
                tol = cell.get("latency_floor_samples")  # measured (render.latency_floor), never author-set
                vals.append(m)
                if m is None or tol is None:
                    unknown.append(w)
                elif abs(m - exp) > tol:
                    refuted.append(w)
            else:  # buffer_invariance: unaligned residual within the run-to-run floor, no lag change
                ch = cell.get("chunking")
                vals.append(ch)
                if "block_dependent_latency" in cell.get("flags", []) or ch == "above_floor":
                    refuted.append(w)
                elif ch != "within_floor":
                    unknown.append(w)
        per_cell[w] = vals
    if refuted:
        return _verdict(c, "refuted", ids, True, f"outside the measured floor in cells {sorted(set(refuted))}",
                        per_cell=per_cell)
    if unknown:
        return _verdict(c, "inconclusive", ids, True, f"no usable value in cells {sorted(set(unknown))}",
                        per_cell=per_cell)
    return _verdict(c, "supported", ids, True, f"all {len(want)} required cells within the measured floor on "
                    f"{len(recs)} render record(s)", per_cell=per_cell)


def verify_ledger(ledger: dict | list, records: list[dict]) -> list[dict]:
    """One verdict per obligation. A ledger: {obligations: [{obligation_id, claim}]} or a list of claims."""
    obs = ledger if isinstance(ledger, list) else ledger.get("obligations", [])
    out = []
    for o in obs:
        claim = o.get("claim", o)
        out.append({**verify(claim, records), "obligation_id": o.get("obligation_id", claim.get("claim_id"))})
    return out


# ---- flow 4: behaviour diff between two binaries -------------------------------------------------------------------

def classify_diff(measured_delta: bool | None, static_changed: bool | None) -> str:
    """Spec section 5 flow 4. static_changed None = no static comparison supplied."""
    if measured_delta is None:
        return "inconclusive"
    if measured_delta:
        return "explained" if static_changed else "unexplained" if static_changed is False else "delta_no_static_input"
    return "no effect in covered space" if static_changed else "unchanged" if static_changed is False \
        else "no_delta_no_static_input"


def diff_binaries(component: str, helper_a: str, helper_b: str, cells: list[tuple], static_changed: bool | None,
                  params: dict | None = None, seconds: float = 0.5, seed: int = 0,
                  params_b: dict | None = None) -> dict:
    """Identical stimulus (white noise, regenerated per rate, never resampled) through the same component on two
    sides: two builds of the binary that holds it, and/or two states (params_b; default = params), e.g. AUDelay with
    its time changed inside one system binary. Each side renders twice on fresh instances. Per cell: latency of each
    side (sub-sample lag vs the input) with its measured latency floor (render.latency_floor; a latency delta counts
    above floor_a + floor_b), the unaligned b - a residual against a's run-to-run floor (one float32 rounding when the
    runs are identical, else max pairwise + 3 dB, as render.floor_procedure), and the flow 4 class.
    Covered space = the listed cells, this stimulus and these params; nothing else is claimed."""
    from . import render as R
    pl = R.resolve_plugin(component)
    pb = params if params_b is None else params_b
    sub_a, sub_b = plugin_subject(pl, Path(helper_a), params), plugin_subject(pl, Path(helper_b), pb)
    out = []
    for b, rate in cells:
        x = R.stimulus("noise", rate, seconds, 2, seed)
        cell = {"block": b, "seed": 1, "params": params}
        a1, a2 = R.render_many(pl, rate, x, [cell, dict(cell)], helper=Path(helper_a))
        bb, b2 = R.render_many(pl, rate, x, [{**cell, "params": pb}, {**cell, "params": pb}], helper=Path(helper_b))
        row = {"cell": f"{b}@{rate}"}
        if not (a1.get("ok") and a2.get("ok") and bb.get("ok") and b2.get("ok")):
            out.append({**row, "class": "inconclusive", "detail": "a render failed"})
            continue
        ya, yb = a1["y"], bb["y"]
        q = R.rounding_floor_db(ya)
        pair = R.residual_db(ya, a2["y"], ya)
        floor = q if pair is None or (q is not None and pair <= q + R.FLOOR_MARGIN_DB) else pair + R.FLOOR_MARGIN_DB
        la, lb = R.lag_samples(x, ya, rate), R.lag_samples(x, yb, rate)
        res = R.residual_db(ya, yb, ya)
        fa, fb = R.latency_floor(x, [ya, a2["y"]], rate)["samples"], R.latency_floor(x, [yb, b2["y"]], rate)["samples"]
        lat_tol = None if fa is None or fb is None else fa + fb
        lat_delta = None if la is None or lb is None else round(lb - la, 3)
        delta = None if lat_delta is None or lat_tol is None else bool(
            abs(lat_delta) > lat_tol or (res is not None and (floor is None or res > floor)))
        out.append({**row, "latency_a_samples": la, "latency_b_samples": lb, "latency_delta_samples": lat_delta,
                    "latency_floor_samples": lat_tol, "residual_db_re_signal": res, "floor_db": floor,
                    "measured_delta": delta, "class": classify_diff(delta, static_changed)})
    rec = {"schema": SCHEMA_DIFF, "kind": "behaviour_diff", "component": component, "subject_a": sub_a,
           "subject_b": sub_b, "static_changed": static_changed,
           "stimulus": {"kind": "noise", "seconds": seconds, "seed": seed, "level_dbfs": -20, "params": params or {},
                        "params_b": pb or {}},
           "cells": out,
           "not_measured": ["other parameter settings, automation and stimuli than the listed ones",
                            "cells not listed", "distortion and level dependence (one -20 dBFS noise level)"]}
    from .core import to_json
    rec["record_id"] = "sha256:" + hashlib.sha256(to_json(
        {k: v for k, v in rec.items() if k not in ("subject_a", "subject_b")} |
        {"a": sub_a.get("sha256"), "b": sub_b.get("sha256")}, sort_keys=True).encode()).hexdigest()
    return rec


# ---- adapter registry ---------------------------------------------------------------------------------------------

def capabilities(manifest: Path = MANIFEST) -> list[dict]:
    return json.loads(Path(manifest).read_text())["adapters"]


def load_adapter(name: str, version: str | None = None, manifest: Path = MANIFEST) -> dict:
    """{ok, adapter, module} or {ok: False, error: unknown_adapter|version_mismatch|load_failed, detail}: a result,
    never a crash, so earshot keeps working when an adapter (or the tool behind it) is absent."""
    try:
        entries = {a["adapter"]: a for a in capabilities(manifest)}
    except (OSError, ValueError, KeyError) as e:
        return {"ok": False, "error": "manifest_unreadable", "detail": f"{type(e).__name__}: {e}"}
    a = entries.get(name)
    if a is None:
        return {"ok": False, "error": "unknown_adapter", "detail": f"{name!r} not in {sorted(entries)}"}
    if version is not None and version != a["version"]:
        return {"ok": False, "error": "version_mismatch", "detail": f"asked {version}, manifest has {a['version']}"}
    try:
        mod = importlib.import_module(a["entry"])
    except ImportError as e:
        return {"ok": False, "error": "load_failed", "detail": f"{a['entry']}: {e}"}
    if getattr(mod, "ADAPTER_VERSION", None) != a["version"]:
        return {"ok": False, "error": "version_mismatch",
                "detail": f"{a['entry']} is version {getattr(mod, 'ADAPTER_VERSION', None)}, manifest {a['version']}"}
    return {"ok": True, "adapter": a, "module": mod}


# ---- MCP / CLI claim args on a record ------------------------------------------------------------------------------

def attach(rec: dict, claims_file: str | None = None, claim_id: str | None = None,
           emit_evidence: str | None = None) -> dict:
    """claims_file (+ optional claim_id): verdicts of the matching claims against this record, under rec['verdicts'].
    emit_evidence: append the record (and its verdicts) as JSONL lines to that path."""
    if claims_file:
        cs = [c for c in load_claims(claims_file) if claim_id is None or c.get("claim_id") == claim_id]
        if claim_id is not None and not cs:
            raise ClaimError(f"claim_id {claim_id!r} not in {claims_file}")
        rec["verdicts"] = [verify(c, [rec]) for c in cs]
    if emit_evidence:
        from .core import to_json
        with open(emit_evidence, "a") as f:
            f.write(to_json({k: v for k, v in rec.items() if k != "verdicts"}, sort_keys=True) + "\n")
            for v in rec.get("verdicts", []):
                f.write(to_json(v, sort_keys=True) + "\n")
        rec["evidence_file"] = emit_evidence
    return rec


def read_records(path: str) -> list[dict]:
    return [r for r in (json.loads(l) for l in Path(path).read_text().splitlines() if l.strip())
            if r.get("schema") == SCHEMA_MEASUREMENT]
