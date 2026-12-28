"""rea adapter (spec v0.4 section 5, fallback form). The only module that knows rea's shapes and tool names.

No bundle import: rea rejects earshot-built Evidence (its ID rule is undocumented; .omc/research/rea-spike-v04.md).
So the agent makes the rea calls and this module only converts JSON both ways:
  rea Unknown (record_unknown / list_unknowns row)  -> earshot.claim/1      (ClaimSource; join key scope_digest =
                                                                            the target sha256 = subject.sha256)
  earshot.verdict/1 + records                       -> update_unknown args (the earshot record sha256 goes in a
                                                                            recommended_probes rationale, the one
                                                                            free-text field update_unknown keeps)
  compare_functions results                         -> static_changed      (flow 4 input)
  an anomalous render record                        -> rea search seeds    (ExplainerHook, flow 2)
A rea Unknown is never set to resolved from earshot data: a 'verified' resolution needs rea ev_ ids, which earshot
cannot mint. It goes to 'investigating' with the verdict cited; earshot's verdict stays authoritative.
"""
from __future__ import annotations

import re

ADAPTER_VERSION = "1"
_CITE = re.compile(r"earshot record sha256:([0-9a-f]{64})")


def claim_from_unknown(unknown: dict, component: str, claim_type: str, predicted: dict, claim_id: str | None = None) -> dict:
    """The agent supplies what rea cannot say in audio terms (component, claim_type, predicted); rea supplies the
    question, the binary (scope_digest) and the authority the answer must have."""
    from .claims import SCHEMA_CLAIM
    return {"schema": SCHEMA_CLAIM, "claim_id": claim_id or f"rea:{unknown['unknown_id']}",
            "subject_ref": {"sha256": unknown["scope_digest"], "component": component},
            "statement": unknown["question"], "claim_type": claim_type, "predicted": predicted,
            "origin": {"tool": "rea", "unk_id": unknown["unknown_id"], "authority": unknown.get("required_authority"),
                       "confidence": unknown.get("required_confidence")}}


def unknown_update(unknown: dict, verdict: dict, records: list[dict]) -> dict:
    """Arguments for rea update_unknown citing the earshot verdict and record sha256s (agent performs the call)."""
    cites = "; ".join(f"earshot record sha256:{r['record_id']}" for r in records if r["record_id"] in verdict["measurement_ids"])
    sub = records[0]["subject"]["sha256"] if records else None
    probe = {"operation": "earshot.verdict",
             "rationale": f"earshot verdict {verdict['status']} for claim {verdict['claim_id']} "
                          f"(coverage_met={verdict['coverage_met']}): {verdict['reason']}. {cites}. "
                          f"join subject.sha256={sub}"}
    return {"unknown_id": unknown["unknown_id"], "expected_revision": unknown["revision"], "status": "investigating",
            "severity": unknown["severity"], "supporting_evidence_ids": unknown["supporting_evidence_ids"],
            "contradicting_evidence_ids": unknown["contradicting_evidence_ids"],
            "required_authority": unknown["required_authority"], "required_confidence": unknown["required_confidence"],
            "required_environment": unknown["required_environment"],
            "recommended_probes": list(unknown["recommended_probes"]) + [probe],
            "relationships": unknown["relationships"], "resolution": None}


def cited_records(unknown: dict, records: list[dict]) -> list[dict]:
    """The join, back from rea: the earshot records an Unknown revision cites, matched by record sha256 AND subject."""
    ids = {m for p in unknown.get("recommended_probes", []) for m in _CITE.findall(p.get("rationale", ""))}
    return [r for r in records if r.get("record_id") in ids
            and (r.get("subject") or {}).get("sha256") == unknown.get("scope_digest")]


def static_changed(comparisons: list[dict], sha_a: str, sha_b: str) -> bool | None:
    """From rea compare_functions results between the two binaries: True if any matched function changed,
    False if every one is unchanged, None if none applies to (sha_a, sha_b) or a status is unknown."""
    st = [c["normalized_result"]["status"] for c in comparisons
          if c.get("operation") == "compare_functions"
          and c["normalized_result"].get("left_subject_sha256") == sha_a
          and c["normalized_result"].get("right_subject_sha256") == sha_b]
    if not st:
        return None
    if "changed" in st:
        return True
    return False if all(s == "unchanged" for s in st) else None


_SEEDS = {  # flag -> what to look for statically (render-path code, block size handling, latency reporting)
    "impulsive": [("search_procedures", r"(?i)(internalRenderBlock|renderBlock|process)"),
                  ("search_strings", r"(?i)maximumFramesToRender")],
    "block_dependent_latency": [("search_procedures", r"(?i)(internalRenderBlock|latency)"),
                                ("search_strings", r"(?i)(frameCount|maximumFramesToRender)")],
    "latency_mismatch": [("search_procedures", r"(?i)latency")],
    "chunking_residual_above_floor": [("search_procedures", r"(?i)(internalRenderBlock|renderBlock|smooth|ramp)")],
}


def explainer_seeds(record: dict) -> dict:
    """Flow 2 anomaly -> rea calls on the same binary (subject.sha256). Static location only: any link the agent
    records is a hypothesis (correlate_static_and_runtime), never causation."""
    flagged = {}
    for c in record["result"]["cells"]:
        for f in c.get("flags", []):
            flagged.setdefault(f, []).append(c["cell"])
    calls = [{"tool": t, "args": {"pattern": p, "mode": "regex"}, "for_flag": f}
             for f in flagged for t, p in _SEEDS.get(f, [])]
    return {"target_sha256": record["subject"]["sha256"], "component": record["subject"]["component"],
            "anomaly": {"record_id": record["record_id"], "flags": flagged,
                        "reproduce": {"stimulus": record["stimulus"], "conditions": {
                            k: record["conditions"][k] for k in ("params", "events", "variable_seed")
                            if k in record["conditions"]}}},
            "rea_calls": calls}
