"""render_plugin CLAP host (spec v0.4 section 4 CLAP parts, section 8 phase 6 gate).

- Builder canaries: the six AU canaries rebuilt as one CLAP bundle (capture/clap-canaries, built into
  capture/.build/clap-canaries by build.sh, loaded by path, never installed) must each be caught (6/6).
- Third-party CLAP: Riverflux RF-EQ1-A (/Library/Audio/Plug-Ins/CLAP, read-only, no editor) runs the reduced matrix.
  It is installed as both CLAP and AU, so the AU/CLAP pair is compared: per third-octave response within 0.2 dB and
  measured latency within 1 sample. Independent reference: the plugin's OWN reported latency and tail (the builder did
  not write it), checked against the measured lag at every cell.
The helper, the canary build and the third-party bundles are required: a missing one fails, it is not skipped.
"""
import subprocess
from pathlib import Path

import numpy as np
import pytest

from earshot import render as R

CAPTURE = Path(__file__).resolve().parents[1] / "capture"
CANARIES = CAPTURE / ".build/clap-canaries/earshot-canaries.clap"
RF_CLAP = "/Library/Audio/Plug-Ins/CLAP/RF-EQ1-A.clap"
RF_AU = "/Library/Audio/Plug-Ins/Components/RF-EQ1-A.component"
# Low boost and High boost at half: the same parameter ids and 0..1 ranges in both formats (read from info), so the
# pair renders one state, and the response is not flat (a flat response would make the pair check trivially pass)
RF_PARAMS = {"85371312": 0.5, "1704064564": 0.5}


@pytest.fixture(scope="module", autouse=True)
def built():
    assert R.HELPER.exists(), f"{R.HELPER} missing: swift build -c release --product earshot-render"
    subprocess.run([str(CAPTURE / "clap-canaries/build.sh")], check=True, capture_output=True)
    assert (CANARIES / "Contents/MacOS/earshot-canaries").exists()
    for p in (RF_CLAP, RF_AU):
        assert Path(p).exists(), f"{p} missing (the third-party reference; a missing one fails)"


def canary(kind):
    return f"{CANARIES}#earshot.canary.{kind}"


# ---- resolution (nothing loaded) ----------------------------------------------------------------------------------

def test_clap_bundle_auto_detected_by_extension():
    pl = R.resolve_plugin(canary("gain"))
    assert pl["format"] == "clap" and pl["plugin_id"] == "earshot.canary.gain" and pl["bundle"] == str(CANARIES)
    assert R._plugin_args(pl) == ["--clap", str(CANARIES), "--plugin-id", "earshot.canary.gain"]
    assert R.resolve_plugin(f"{CANARIES}#2")["plugin_id"] == "#2"
    assert R.resolve_plugin(str(CANARIES))["plugin_id"] is None
    assert R.resolve_plugin("aufx:dely:appl")["format"] == "au"
    rf = R.resolve_plugin(RF_CLAP)
    assert rf["protection_markers"] == [] and rf["format"] == "clap"
    with pytest.raises(R.RenderError, match="not a CLAP bundle"):
        R.resolve_plugin("/nonexistent/x.clap")


def test_clap_info_and_index_selection():
    inf = R.info(canary("ltcy"))["info"]
    assert inf["format"] == "clap" and inf["plugin_id"] == "earshot.canary.ltcy"
    assert len(inf["plugins_in_bundle"]) == 7 and inf["latency_s"] == 0  # the lie: it delays 64
    assert [p["name"] for p in inf["parameters"]] == ["gain"]
    assert R.info(f"{CANARIES}#2")["info"]["plugin_id"] == "earshot.canary.ltcy"
    with pytest.raises(R.RenderError, match="no CLAP plugin"):
        R.info(f"{CANARIES}#earshot.canary.none")
    rf = R.info(RF_CLAP)["info"]
    assert rf["name"] == "RF-EQ1-A EQ" and rf["main_input_channels"] == rf["main_output_channels"] == 2
    assert rf["latency_s"] * 48000 == pytest.approx(64) and rf["tail_s"] == 2  # the plugin's own report


# ---- parameters and events (clean gain canary: y = gain * x exactly) ---------------------------------------------

def test_clap_params_flush_and_sample_accurate_events():
    x = R.stimulus("noise", 48000, 0.5)
    x32 = x.astype(np.float32).astype(np.float64)
    pl = R.resolve_plugin(canary("gain"))
    k = 1000
    rs = R.render_many(pl, 48000, x, [
        {"block": 37, "params": {"gain": 0.5}},
        {"block": "variable", "seed": 3, "events": [{"sample": k, "param": "0", "value": 0.25, "mode": "scheduled"}]},
        {"block": 512, "events": [{"sample": k, "param": "gain", "value": 0.25, "mode": "host_step"}]},
        {"block": 512, "events": [{"sample": k, "param": "gain", "value": 0.25, "ramp": 100}]},
        {"block": 512, "params": {"nope": 1.0}},
    ])
    assert rs[0]["params_delivery"] == "params.flush before activate" and rs[0]["params_set"] == {"gain": 0.5}
    assert np.array_equal(rs[0]["y"], 0.5 * x32)
    y = rs[1]["y"]  # scheduled: exact sample
    assert np.array_equal(y[:k], x32[:k]) and np.array_equal(y[k:], 0.25 * x32[k:])
    y, b0 = rs[2]["y"], (k // 512) * 512  # host_step: start of the block holding the sample
    assert np.array_equal(y[:b0], x32[:b0]) and np.array_equal(y[b0:], 0.25 * x32[b0:])
    assert rs[3]["ok"] is False and "ramp" in rs[3]["unsupported"]
    assert rs[4]["ok"] is False and "no parameter" in rs[4]["error"]


def test_clap_channel_mismatch_is_unsupported():
    r = R.render_many(R.resolve_plugin(canary("gain")), 48000, R.stimulus("noise", 48000, 0.1, 1), [{"block": 512}])[0]
    assert r["ok"] is False and "2 channels, 1 requested" in r["unsupported"]


# ---- builder canaries as CLAP: each must be caught (6/6) --------------------------------------------------------

def test_clap_clean_canary_reads_clean():
    env = R.render_plugin(canary("gain"), mode="matrix")
    res = env["result"]
    assert res["flags"] == {} and len(res["cells"]) == 17
    assert all(c["chunking"] == "within_floor" for c in res["cells"])
    assert "CLAP host" in env["conditions"]["host"] and set(R.CLAP_NOT_MEASURED) <= set(env["not_measured"])


def test_clap_block_dependent_latency_canary_caught():
    res = R.render_plugin(canary("cbsz"), mode="matrix")["result"]
    bad = [c["cell"] for c in res["cells"] if c["block"] != 4096]
    assert sorted(res["flags"]["block_dependent_latency"]) == sorted(bad)
    c1 = next(c for c in res["cells"] if c["cell"] == "1@48000")
    assert c1["lag_vs_reference_samples"] == -4095.0 and c1["chunking"] == "above_floor"


def test_clap_click_canary_caught():
    res = R.render_plugin(canary("clik"), mode="matrix")["result"]
    assert len(res["flags"]["chunking_residual_above_floor"]) == 15 and "impulsive" in res["flags"]
    assert "impulsive" in res["references"]["48000"]["whole_file"]["flags"]


def test_clap_latency_misreport_canary_caught(monkeypatch):
    res = R.render_plugin(canary("ltcy"), mode="matrix")["result"]
    assert len(res["flags"]["latency_mismatch"]) == 17 and list(res["flags"]) == ["latency_mismatch"]
    assert all(c["measured_latency_samples"] == 64.0 and c["reported_latency_s"] == 0 for c in res["cells"])
    # control: the same canary reporting its true 64 samples is not flagged (the flag follows the report)
    monkeypatch.setenv("EARSHOT_LTCY_REPORT", "64")
    res = R.render_plugin(canary("ltcy"), mode="matrix")["result"]
    assert res["flags"] == {}


def test_clap_nan_canary_caught():
    res = R.render_plugin(canary("nans"), mode="matrix")["result"]
    assert len(res["flags"]["nan_or_inf"]) == 17
    assert all(c["chunking"].startswith("not_measured") for c in res["cells"])


def test_clap_crash_canary_is_a_result():
    res = R.render_plugin(canary("crsh"), mode="matrix")["result"]
    assert len(res["flags"]["crash"]) == 17


def test_clap_hang_canary_is_a_result():
    r = R.render_plugin(canary("hang"), mode="render", timeout_s=5)["result"]
    assert r["outcome"] == "hang" and r["timeout_s"] == 5


# ---- third-party CLAP: reduced matrix and the AU/CLAP pair -------------------------------------------------------

def test_third_party_clap_reduced_matrix_against_its_own_report():
    """RF-EQ1-A reports 64 samples latency (CLAP latency extension) and a 2 s tail: the measured lag must equal its
    report within 1 sample in every cell (latency_mismatch otherwise), and every cell must null against the 4096
    reference within the run-to-run floor."""
    res = R.render_plugin(RF_CLAP, mode="matrix", params=RF_PARAMS)["result"]
    assert len(res["cells"]) == 17 and res["flags"] == {}, res["flags"]
    for c in res["cells"]:
        assert c["chunking"] == "within_floor" and c["residual_class"] == "below_floor", c
        assert c["reported_latency_s"] * c["rate"] == pytest.approx(64)
        assert abs(c["measured_latency_samples"] - 64) <= 1
    for ref in res["references"].values():
        assert ref["reported_tail_s"] == 2 and ref["whole_file"]["flags"] == []


@pytest.mark.parametrize("rate", R.RATES)
def test_au_clap_pair_same_response_and_latency(rate):
    x = R.stimulus("noise", rate, 2.0)
    out = {}
    for fmt, p in (("clap", RF_CLAP), ("au", RF_AU)):
        r = R.render_many(R.resolve_plugin(p), rate, x, [{"block": 512, "params": RF_PARAMS}])[0]
        assert r["ok"], (fmt, r)
        out[fmt] = r
    resp = {f: R.band_residual_db(r["y"], x, rate) for f, r in out.items()}  # output re input per third octave
    assert np.ptp(resp["clap"]) > 3  # a real, non-flat response is being compared
    assert np.max(np.abs(resp["clap"] - resp["au"])) <= 0.2
    lat = {f: R.lag_samples(x, r["y"], rate) for f, r in out.items()}
    assert abs(lat["clap"] - lat["au"]) <= 1
    assert out["clap"]["latency_s"] == pytest.approx(out["au"]["latency_s"])  # both report the same latency
    assert out["clap"]["tail_s"] == out["au"]["tail_s"]
