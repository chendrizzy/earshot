"""Claim/verdict contract and the rea adapter (spec v0.4 section 5 and Phase 7, fallback form: no bundle import).

Flows 1, 2, 4, 5 run on FRESH renders: the in-process canaries of the repo helper, plus a deliberately changed copy of
the helper built here in a temp dir (ltcy delay 64 -> 80 samples, smth time constant 10 -> 20 ms); flows 2, 4 and 5 also
run on Apple AUDelay (inside the shared CoreAudio.component binary) with a deliberately changed state (time 10 -> 15 ms). The rea fixtures
are trimmed real rea 6.10.1 outputs from 2026-11-30 (record_unknown, compare_functions of those two builds); rea
itself is never called by earshot or by these tests (the agent makes rea calls; earshot only converts JSON).
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from earshot import adapter_rea as A
from earshot import claims as C
from earshot import render as R

FIX = Path(__file__).parent / "fixtures/rea"
REPO = Path(__file__).resolve().parents[1]
CELLS = [f"{b}@{r}" for b, r in R.reduced_cells()]
DELAY = {"0": 100.0, "1": 0.01, "2": 0.0, "3": 22050.0}  # as test_render: 100 % wet, 10 ms, no feedback, LP at max
DELAY_B = {**DELAY, "1": 0.015}                           # the deliberately changed copy: time 10 -> 15 ms


def claim(sha, ctype="latency", cells=CELLS, expected=64, tolerance="measured_floor", component="aufx:ltcy:Ersh"):
    pred = {"metric": ctype, "tolerance": tolerance, "conditions_required": {"cells": cells}}
    if ctype == "latency":
        pred.update(expected=expected, unit="samples")
    return {"schema": C.SCHEMA_CLAIM, "claim_id": f"c-{ctype}", "subject_ref": {"sha256": sha, "component": component},
            "statement": "test", "claim_type": ctype, "predicted": pred,
            "origin": {"tool": "test", "authority": "controlled-replay", "confidence": "observed"}}


def record(sha, lat=64.0, cells=CELLS, chunking="within_floor", flags=(), rid="r1", component="aufx:ltcy:Ersh",
           state=None, lat_floor=0.001):
    return {"schema": C.SCHEMA_MEASUREMENT, "record_id": rid, "mode": "matrix",
            "subject": {"kind": "plugin_render", "sha256": sha, "component": component,
                        "state_sha256": state or C.state_sha256()},
            "result": {"cells": [{"cell": c, "measured_latency_samples": lat, "latency_tol_samples": 1.0,
                                  "latency_floor_samples": lat_floor,
                                  "chunking": chunking, "flags": list(flags)} for c in cells]}}


SHA = "a" * 64


# ---- verdict rules (no renders) ----------------------------------------------------------------------------------

def test_latency_supported_refuted_by_measured_floor():
    assert C.verify(claim(SHA), [record(SHA, 64.0009)])["status"] == "supported"
    # 0.4 samples off is inside the 1-sample FLAG tolerance but outside the measured floor: refuted
    v = C.verify(claim(SHA), [record(SHA, 64.4)])
    assert v["status"] == "refuted" and v["coverage_met"]
    assert C.verify(claim(SHA), [record(SHA, 64.4, lat_floor=0.5)])["status"] == "supported"
    assert C.verify(claim(SHA), [record(SHA, lat_floor=None)])["status"] == "inconclusive"  # no floor, no verdict


def test_mixed_states_of_one_binary_are_not_pooled():
    """One system binary holds many AUs, and one AU renders differently per state: a claim that does not name the
    state is never judged on pooled renders of two states."""
    s1, s2 = C.state_sha256(DELAY), C.state_sha256(DELAY_B)
    recs = [record(SHA, state=s1, rid="1"), record(SHA, 80.0, state=s2, rid="2")]
    v = C.verify(claim(SHA), recs)
    assert v["status"] == "inconclusive" and v["coverage_met"] is False and "state_sha256" in v["reason"]
    named = claim(SHA)
    named["subject_ref"]["state_sha256"] = s1
    assert C.verify(named, recs)["status"] == "supported"
    named["subject_ref"]["state_sha256"] = s2
    assert C.verify(named, recs)["status"] == "refuted"


def test_uncovered_obligation_is_not_covered_never_supported():
    v = C.verify(claim(SHA), [record(SHA, cells=CELLS[:-1])])
    assert v["status"] == "not_covered" and v["coverage_met"] is False and v["uncovered_cells"] == [CELLS[-1]]
    # another binary's record never covers this subject (the join is by sha256)
    assert C.verify(claim(SHA), [record("b" * 64)])["status"] == "not_covered"
    assert C.verify(claim(SHA, cells=[]), [record(SHA)])["status"] == "not_covered"


def test_unmeasurable_claim_type_is_not_covered():
    for t in ("nonlinearity", "oversampling", "param_mapping"):
        v = C.verify(claim(SHA, t), [record(SHA)])
        assert v["status"] == "not_covered" and not v["coverage_met"]


def test_author_set_tolerance_is_refused():
    v = C.verify(claim(SHA, tolerance=5), [record(SHA, 66)])
    assert v["status"] == "inconclusive" and "measured_floor" in v["reason"]


def test_buffer_invariance_rules():
    assert C.verify(claim(SHA, "buffer_invariance"), [record(SHA)])["status"] == "supported"
    assert C.verify(claim(SHA, "buffer_invariance"), [record(SHA, flags=["block_dependent_latency"])])["status"] == "refuted"
    assert C.verify(claim(SHA, "buffer_invariance"), [record(SHA, chunking="above_floor")])["status"] == "refuted"
    nd = record(SHA, chunking="inconclusive_nondeterministic")
    assert C.verify(claim(SHA, "buffer_invariance"), [nd])["status"] == "inconclusive"


def test_classify_diff_table():
    assert C.classify_diff(True, True) == "explained"
    assert C.classify_diff(True, False) == "unexplained"
    assert C.classify_diff(False, True) == "no effect in covered space"
    assert C.classify_diff(False, False) == "unchanged"
    assert C.classify_diff(None, True) == "inconclusive"


# ---- adapter registry --------------------------------------------------------------------------------------------

def test_registry_loads_rea():
    r = C.load_adapter("rea")
    assert r["ok"] and r["module"] is A and "claim_source" in r["adapter"]["capabilities"]


def test_registry_unknown_adapter_and_version_mismatch(tmp_path):
    assert C.load_adapter("ghidra")["error"] == "unknown_adapter"
    assert C.load_adapter("rea", version="2")["error"] == "version_mismatch"
    m = tmp_path / "adapters.json"
    m.write_text(json.dumps({"adapters": [{"adapter": "rea", "version": "9", "capabilities": [], "entry": "earshot.adapter_rea"},
                                          {"adapter": "gone", "version": "1", "capabilities": [], "entry": "earshot.no_such_adapter"}]}))
    r = C.load_adapter("rea", manifest=m)  # module says 1, manifest says 9
    assert r["ok"] is False and r["error"] == "version_mismatch"
    assert C.load_adapter("gone", manifest=m)["error"] == "load_failed"
    (tmp_path / "bad.json").write_text("{")
    assert C.load_adapter("rea", manifest=tmp_path / "bad.json")["error"] == "manifest_unreadable"


def test_earshot_works_with_rea_adapter_absent(tmp_path):
    """Block the adapter module entirely; claims, verdicts and the CLI path still work, and the registry answers with
    an error result instead of crashing."""
    recs = tmp_path / "r.jsonl"
    recs.write_text(json.dumps(record(SHA)) + "\n")
    led = tmp_path / "l.json"
    led.write_text(json.dumps({"obligations": [{"obligation_id": "o1", "claim": claim(SHA)}]}))
    code = (f"import sys, json; sys.modules['earshot.adapter_rea'] = None; sys.argv = ['earshot', 'claims', 'verify', "
            f"{str(led)!r}, '--records', {str(recs)!r}]\n"
            "from earshot import claims as C, render\n"
            "assert C.load_adapter('rea')['error'] == 'load_failed'\n"
            "from earshot.cli import main; main()")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["verdicts"][0]["status"] == "supported"


def test_core_modules_do_not_import_the_adapter():
    out = subprocess.run([sys.executable, "-c", "import sys; import earshot.claims, earshot.render, earshot.cli, "
                          "earshot.server; print('earshot.adapter_rea' in sys.modules)"], capture_output=True, text=True,
                         timeout=60)
    assert out.stdout.strip() == "False", out.stderr


# ---- rea adapter conversions (real rea output shapes) ------------------------------------------------------------

def unknown():
    return json.loads((FIX / "unknown_ltcy.json").read_text())


def test_claim_from_rea_unknown_joins_by_scope_digest():
    u = unknown()
    c = A.claim_from_unknown(u, "aufx:ltcy:Ersh", "latency", claim(SHA)["predicted"])
    assert C.check_claim(c) is None
    assert c["subject_ref"]["sha256"] == u["scope_digest"] and c["origin"]["unk_id"] == u["unknown_id"]
    assert c["origin"]["authority"] == "controlled-replay"


def test_unknown_update_cites_records_and_never_resolves():
    u = unknown()
    sha = u["scope_digest"]
    recs = [record(sha, rid="1" * 64), record(sha, rid="2" * 64)]
    v = C.verify(A.claim_from_unknown(u, "aufx:ltcy:Ersh", "latency", claim(sha)["predicted"]), recs)
    upd = A.unknown_update(u, v, recs)
    assert upd["status"] == "investigating" and upd["resolution"] is None and upd["expected_revision"] == u["revision"]
    assert upd["recommended_probes"][:-1] == u["recommended_probes"]
    # the join back: the revision's free-text field resolves to exactly these records, and only on the same subject
    rev = {**u, "recommended_probes": upd["recommended_probes"]}
    other = record("c" * 64, rid="1" * 64)
    assert [r["record_id"] for r in A.cited_records(rev, recs + [other])] == ["1" * 64, "2" * 64]


def test_static_changed_from_rea_compare_functions():
    comps = json.loads((FIX / "compare_functions_v1_v2.json").read_text())
    a, b = comps[0]["normalized_result"]["left_subject_sha256"], comps[0]["normalized_result"]["right_subject_sha256"]
    assert A.static_changed(comps, a, b) is True
    assert A.static_changed(comps, b, a) is None  # direction matters: no comparison for (b, a)
    same = [{**c, "normalized_result": {**c["normalized_result"], "status": "unchanged"}} for c in comps]
    assert A.static_changed(same, a, b) is False


# ---- flows on fresh renders ----------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def helper_v2(tmp_path_factory):
    """A deliberately changed copy of the render helper: ltcy delay 64 -> 80, smth time constant 10 -> 20 ms.
    Built in a temp dir (never in capture/); one swift build."""
    assert shutil.which("swift"), "swift missing: the changed copy cannot be built (a missing tool fails)"
    d = tmp_path_factory.mktemp("helper-v2")
    # the real package layout (the helper links the CClapHost target, which reads the vendored CLAP headers)
    for sub in ("Sources", "Vendor"):
        shutil.copytree(REPO / "capture" / sub, d / sub)
    shutil.copy(REPO / "capture/Package.swift", d / "Package.swift")
    src = d / "Sources/earshot-render/Canaries.swift"
    s = src.read_text()
    a, b = 'st.kind == "ltcy" ? 64 : 0', "exp(-Double(n) / (0.01 * s.rate))"
    assert s.count(a) == 1 and s.count(b) == 1
    src.write_text(s.replace(a, 'st.kind == "ltcy" ? 80 : 0').replace(b, "exp(-Double(n) / (0.02 * s.rate))"))
    subprocess.run(["swift", "build", "-c", "release", "--product", "earshot-render"], cwd=d, check=True,
                   capture_output=True, timeout=900)
    return d / ".build/release/earshot-render"


def test_render_record_carries_subject_sha256_and_measured_latency_floor():
    r = R.render_plugin("aufx:ltcy:Ersh", mode="matrix", seconds=0.25)
    assert r["schema"] == C.SCHEMA_MEASUREMENT
    assert r["subject"]["sha256"] == hashlib.sha256(R.HELPER.read_bytes()).hexdigest()
    assert r["subject"]["state_sha256"] == C.state_sha256()
    for rate, fl in r["result"]["floors"].items():
        lf = fl["latency_floor"]
        assert lf["samples"] == lf["run_to_run_spread"] + lf["estimator_error_known_shift"] + R.REPORT_ROUND_SAMPLES
    for c in r["result"]["cells"]:
        assert c["latency_floor_samples"] == r["result"]["floors"][str(c["rate"])]["latency_floor"]["samples"]
    exe = Path("/System/Library/Components/CoreAudio.component/Contents/MacOS/CoreAudio")
    sub = C.plugin_subject(R.resolve_plugin("aufx:dely:appl"), R.HELPER)
    assert sub["sha256"] == hashlib.sha256(exe.read_bytes()).hexdigest()


def test_flow1_rea_unknown_to_verdict_on_two_renders(tmp_path):
    """Flow 1. Target: the ltcy canary (no third-party plugin is named). rea's claim (fixture: reset stores 64 for ltcy)
    becomes an earshot claim; two fresh renders (different noise seeds) each support it in all 17 reduced cells; the
    records cited in the rea update resolve back by record sha256 and subject.sha256."""
    u = unknown()
    sha = hashlib.sha256(R.HELPER.read_bytes()).hexdigest()
    u["scope_digest"] = sha  # the fixture's scope is the helper rea analysed; a rebuilt helper has a new sha
    c = A.claim_from_unknown(u, "aufx:ltcy:Ersh", "latency", claim(sha)["predicted"])
    cf, ev = tmp_path / "claims.json", tmp_path / "ev.jsonl"
    cf.write_text(json.dumps(c))
    recs = []
    for seed in (0, 7):
        r = R.render_plugin("aufx:ltcy:Ersh", mode="matrix", seconds=0.25, seed=seed, claims_file=str(cf),
                            emit_evidence=str(ev))
        assert [v["status"] for v in r["verdicts"]] == ["supported"]
        recs.append(r)
    read = C.read_records(str(ev))
    assert [r["record_id"] for r in read] == [r["record_id"] for r in recs]
    v = C.verify(c, read)
    assert v["status"] == "supported" and len(v["measurement_ids"]) == 2
    rev = {**u, "recommended_probes": A.unknown_update(u, v, read)["recommended_probes"]}
    assert C.verify(c, A.cited_records(rev, read))["status"] == "supported"


def test_flow2_impulsive_anomaly_gives_rea_seeds():
    r = R.render_plugin("aufx:clik:Ersh", mode="matrix", seconds=0.25, seed=3)
    s = A.explainer_seeds(r)
    assert s["target_sha256"] == r["subject"]["sha256"] and "impulsive" in s["anomaly"]["flags"]
    assert any(c["tool"] == "search_procedures" and c["for_flag"] == "impulsive" for c in s["rea_calls"])


def test_flow4_known_delta_and_no_effect(helper_v2):
    comps = json.loads((FIX / "compare_functions_v1_v2.json").read_text())
    cells = [(1, 48000), (37, 48000), ("variable", 48000), (512, 96000)]
    ltcy = C.diff_binaries("aufx:ltcy:Ersh", str(R.HELPER), str(helper_v2), cells, True)
    for c in ltcy["cells"]:
        assert abs(c["latency_delta_samples"] - 16) <= 1 and c["class"] == "explained"
    smth = C.diff_binaries("aufx:smth:Ersh", str(R.HELPER), str(helper_v2), cells, True)
    assert {c["class"] for c in smth["cells"]} == {"no effect in covered space"}
    # same binary on both sides with a static diff saying "unchanged": no delta, class unchanged
    same = C.diff_binaries("aufx:ltcy:Ersh", str(R.HELPER), str(R.HELPER), cells[:1], False)
    assert same["cells"][0]["class"] == "unchanged" and same["cells"][0]["latency_delta_samples"] == 0
    assert A.static_changed(comps, comps[0]["normalized_result"]["left_subject_sha256"],
                            comps[0]["normalized_result"]["right_subject_sha256"]) is True


def test_flow5_cli_ledger_keeps_uncovered_obligations_open(helper_v2, tmp_path):
    ev = tmp_path / "clone.jsonl"
    env = {**__import__("os").environ, "EARSHOT_RENDER_BIN": str(helper_v2)}
    r = subprocess.run([sys.executable, "-m", "earshot.cli", "render", "aufx:ltcy:Ersh", "--mode", "matrix",
                        "--seconds", "0.25", "--emit-evidence", str(ev)], capture_output=True, text=True, env=env,
                       timeout=600)
    assert r.returncode == 0, r.stderr
    sha = hashlib.sha256(helper_v2.read_bytes()).hexdigest()
    led = tmp_path / "ledger.json"
    led.write_text(json.dumps({"obligations": [
        {"obligation_id": "O1", "claim": claim(sha)},                                   # clone must match original 64
        {"obligation_id": "O2", "claim": claim(sha, "buffer_invariance")},
        {"obligation_id": "O3", "claim": claim(sha, "nonlinearity", cells=["512@48000"])},
        {"obligation_id": "O4", "claim": claim(sha, cells=["32@48000"])}]}))
    out = subprocess.run([sys.executable, "-m", "earshot.cli", "claims", "verify", str(led), "--records", str(ev)],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    st = {v["obligation_id"]: v["status"] for v in json.loads(out.stdout)["verdicts"]}
    assert st == {"O1": "refuted", "O2": "supported", "O3": "not_covered", "O4": "not_covered"}


# ---- flows 2, 4, 5 on Apple AUDelay (shared CoreAudio.component binary) with a deliberately changed state ---------

def test_flow2_clean_apple_au_gives_no_seeds_canary_does():
    r = R.render_plugin("aufx:dely:appl", mode="matrix", params=DELAY, expect_delay_s=0.01, seconds=0.25, seed=5)
    s = A.explainer_seeds(r)
    assert s["target_sha256"] == C.plugin_subject(R.resolve_plugin("aufx:dely:appl"), R.HELPER)["sha256"]
    assert s["anomaly"]["flags"] == {} and s["rea_calls"] == []  # a clean reference raises nothing to explain


def test_flow4_apple_audelay_time_changed():
    """Known delta, hand computed: 15 ms - 10 ms = 0.005 s = 240 samples at 48 kHz, 480 at 96 kHz. Both sides live in
    the same binary (subject sha256 equal), only the state differs. With the wet mix at 0 % the same time change has
    no measurable effect: 'no effect in covered space'."""
    cells = [(37, 48000), ("variable", 48000), (512, 48000), (512, 96000)]
    d = C.diff_binaries("aufx:dely:appl", str(R.HELPER), str(R.HELPER), cells, True, params=DELAY, params_b=DELAY_B)
    assert d["subject_a"]["sha256"] == d["subject_b"]["sha256"]
    assert d["subject_a"]["state_sha256"] != d["subject_b"]["state_sha256"]
    for c in d["cells"]:
        want = 0.005 * int(c["cell"].split("@")[1])
        assert abs(c["latency_delta_samples"] - want) <= 1 and c["class"] == "explained", c
    dry, dry_b = {**DELAY, "0": 0.0}, {**DELAY_B, "0": 0.0}
    n = C.diff_binaries("aufx:dely:appl", str(R.HELPER), str(R.HELPER), cells, True, params=dry, params_b=dry_b)
    assert {c["class"] for c in n["cells"]} == {"no effect in covered space"}, n["cells"]


def test_flow5_apple_clone_ledger(tmp_path):
    """Original and clone (time changed) of AUDelay rendered through the CLI into ONE evidence file; obligations name
    the clone's state. Uncovered obligations stay open; a claim that names no state is not judged on pooled states."""
    ev = tmp_path / "ev.jsonl"
    for p in (DELAY, DELAY_B):
        r = subprocess.run([sys.executable, "-m", "earshot.cli", "render", "aufx:dely:appl", "--mode", "matrix",
                            "--params", json.dumps(p), "--seconds", "0.25", "--emit-evidence", str(ev)],
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr
    sha = C.plugin_subject(R.resolve_plugin("aufx:dely:appl"), R.HELPER)["sha256"]

    def cl(*a, **k):
        c = claim(sha, *a, component="aufx:dely:appl", **k)
        c["subject_ref"]["state_sha256"] = C.state_sha256(DELAY_B)
        return c
    o1 = cl()
    o1["predicted"].update(expected=0.01, unit="s")  # clone must keep the original's 10 ms
    anon = claim(sha, "buffer_invariance", component="aufx:dely:appl")
    led = tmp_path / "ledger.json"
    led.write_text(json.dumps({"obligations": [
        {"obligation_id": "O1", "claim": o1}, {"obligation_id": "O2", "claim": cl("buffer_invariance")},
        {"obligation_id": "O3", "claim": cl("nonlinearity", cells=["512@48000"])},
        {"obligation_id": "O4", "claim": cl("buffer_invariance", cells=["32@48000"])},
        {"obligation_id": "O5", "claim": anon}]}))
    out = subprocess.run([sys.executable, "-m", "earshot.cli", "claims", "verify", str(led), "--records", str(ev)],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    st = {v["obligation_id"]: v["status"] for v in json.loads(out.stdout)["verdicts"]}
    assert st == {"O1": "refuted", "O2": "supported", "O3": "not_covered", "O4": "not_covered", "O5": "inconclusive"}
