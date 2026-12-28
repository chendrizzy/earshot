"""render_plugin VST3 host (spec v0.4 section 4, section 8 phase 6b gate; VST3 host test scope).

- SDK: the official Steinberg VST3 SDK, MIT, pinned by capture/vst3/fetch-sdk.sh (tag + commit sha) and kept OUTSIDE
  the repo tree; without it the host compiles to a stub that says so.
- Builder canaries: the six AU/CLAP canaries rebuilt as one VST3 bundle (capture/vst3-canaries, built into
  capture/.build/vst3-canaries by build.sh, loaded by path, never installed) must each be caught (6/6).
- Third-party VST3: Riverflux RF-EQ1-A (/Library/Audio/Plug-Ins/VST3, read-only, no editor) runs the reduced matrix.
  It is installed as AU too, so the AU/VST3 pair is compared: per third-octave response within 0.2 dB and measured
  latency within 1 sample. Independent reference: the plugin's OWN reported latency and tail, checked at every cell.
The helper, the SDK, the canary build and the third-party bundles are required: a missing one fails, it is not skipped.
"""
import subprocess
from pathlib import Path

import numpy as np
import pytest

from earshot import render as R

ROOT = Path(__file__).resolve().parents[1]
CAPTURE = ROOT / "capture"
CANARIES = CAPTURE / ".build/vst3-canaries/earshot-canaries.vst3"
RF_VST3 = "/Library/Audio/Plug-Ins/VST3/RF-EQ1-A.vst3"
RF_AU = "/Library/Audio/Plug-Ins/Components/RF-EQ1-A.component"
# Low boost and High boost at half: the same parameter ids in both formats and 0..1 in both (VST3 normalized, AU range
# read from info), so the pair renders one state and the response is not flat (a flat one would pass trivially)
RF_PARAMS = {"85371312": 0.5, "1704064564": 0.5}
SDK_TAG, SDK_SHA, PI_SHA = "v3.8.0_build_66", "9fad9770f2ae8542ab1a548a68c1ad1ac690abe0", \
    "31d6eeba6daaa3e2a8bfbe3e7a90ca0b7fbfbc1c"


@pytest.fixture(scope="module", autouse=True)
def built():
    assert R.HELPER.exists(), f"{R.HELPER} missing: swift build -c release --product earshot-render"
    subprocess.run([str(CAPTURE / "vst3-canaries/build.sh")], check=True, capture_output=True)
    assert (CANARIES / "Contents/MacOS/earshot-canaries").exists()
    for p in (RF_VST3, RF_AU):
        assert Path(p).exists(), f"{p} missing (the third-party reference; a missing one fails)"


def canary(kind):
    return f"{CANARIES}#earshot.canary.{kind}"


# ---- SDK pin, licence, out-of-tree, stub ------------------------------------------------------------------------

def test_sdk_pinned_mit_and_outside_the_repo():
    sdk = Path(subprocess.run([str(CAPTURE / "vst3/fetch-sdk.sh")], check=True, capture_output=True,
                              text=True).stdout.strip())
    assert ROOT not in sdk.resolve().parents  # never inside the repo tree
    git = lambda d: subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True,
                                   check=True).stdout.strip()
    assert git(sdk) == SDK_SHA and git(sdk / "pluginterfaces") == PI_SHA
    for lic in (sdk / "LICENSE.txt", sdk / "pluginterfaces/LICENSE.txt"):
        assert lic.read_text().lstrip("/- \n").startswith("MIT License")
    script = (CAPTURE / "vst3/fetch-sdk.sh").read_text()
    assert SDK_TAG in script and SDK_SHA in script and PI_SHA in script
    assert not list(ROOT.glob("capture/**/pluginterfaces"))  # no SDK copy in the tree


def test_host_built_without_sdk_reports_it(tmp_path):
    """The host source compiled with no SDK on the path is a stub whose calls say how to get the SDK (so the capture
    daemon and AU/CLAP builds never depend on it)."""
    main = tmp_path / "m.c"
    main.write_text('#include "CVst3Host.h"\n#include <stdio.h>\nint main(void){char e[512];'
                    'ev3_lib *l = ev3_open("/x.vst3", e, 512); printf("%d %d %s", ev3_available(), l == 0, e);}\n')
    src = CAPTURE / "Sources/CVst3Host"
    exe = tmp_path / "m"
    inc = ["-I", str(src / "include")]
    subprocess.run(["clang++", "-std=c++17", *inc, "-c", str(src / "vst3_host.cpp"), "-o", str(tmp_path / "h.o")],
                   check=True, capture_output=True)  # no SDK path: the stub
    subprocess.run(["clang", *inc, "-c", str(main), "-o", str(tmp_path / "m.o")], check=True, capture_output=True)
    subprocess.run(["clang++", str(tmp_path / "h.o"), str(tmp_path / "m.o"), "-o", str(exe)], check=True,
                   capture_output=True)
    out = subprocess.run([str(exe)], capture_output=True, text=True).stdout
    assert out.startswith("0 1 ") and "without the VST3 SDK" in out and "fetch-sdk.sh" in out


def test_limits_stated():
    assert "AAX" in R.__doc__ and "VST2" in R.__doc__
    assert any("AAX" in m and "VST2" in m for m in R.VST3_NOT_MEASURED)


# ---- resolution (nothing loaded) ----------------------------------------------------------------------------------

def test_vst3_bundle_auto_detected_by_extension():
    pl = R.resolve_plugin(canary("gain"))
    assert pl["format"] == "vst3" and pl["plugin_id"] == "earshot.canary.gain" and pl["bundle"] == str(CANARIES)
    assert R._plugin_args(pl) == ["--vst3", str(CANARIES), "--plugin-id", "earshot.canary.gain"]
    assert R.resolve_plugin(f"{CANARIES}#2")["plugin_id"] == "#2"
    assert R.resolve_plugin(str(CANARIES))["plugin_id"] is None
    rf = R.resolve_plugin(RF_VST3)
    assert rf["protection_markers"] == [] and rf["format"] == "vst3"
    with pytest.raises(R.RenderError, match="not a VST3 bundle"):
        R.resolve_plugin("/nonexistent/x.vst3")


def test_vst3_info_and_class_selection():
    inf = R.info(canary("ltcy"))["info"]
    assert inf["format"] == "vst3" and inf["name"] == "earshot.canary.ltcy"
    assert len(inf["plugins_in_bundle"]) == 7 and inf["latency_s"] == 0  # the lie: it delays 64
    assert [(p["name"], p["value"], p["plain_value"]) for p in inf["parameters"]] == [("gain", 0.5, 1.0)]
    assert R.info(f"{CANARIES}#2")["info"]["name"] == "earshot.canary.ltcy"
    assert R.info(f"{CANARIES}#{inf['plugin_id'].lower()}")["info"]["name"] == "earshot.canary.ltcy"  # by class id
    with pytest.raises(R.RenderError, match="no VST3 audio class"):
        R.info(f"{CANARIES}#earshot.canary.none")
    rf = R.info(RF_VST3)["info"]
    assert rf["name"] == "RF-EQ1-A EQ" and rf["main_input_channels"] == rf["main_output_channels"] == 2
    assert rf["latency_s"] * 48000 == pytest.approx(64) and rf["tail_s"] == 2  # the plugin's own report


# ---- parameters and events (clean gain canary: y = 2 * normalized * x exactly) -----------------------------------

def test_vst3_param_flush_and_sample_accurate_events():
    x = R.stimulus("noise", 48000, 0.5)
    x32 = x.astype(np.float32).astype(np.float64)
    pl = R.resolve_plugin(canary("gain"))
    k = 1000
    rs = R.render_many(pl, 48000, x, [
        {"block": 37, "params": {"gain": 0.25}},
        {"block": "variable", "seed": 3, "events": [{"sample": k, "param": "0", "value": 0.125, "mode": "scheduled"}]},
        {"block": 512, "events": [{"sample": k, "param": "gain", "value": 0.125, "mode": "host_step"}]},
        {"block": 512, "events": [{"sample": k, "param": "gain", "value": 0.125, "ramp": 100}]},
        {"block": 512, "params": {"nope": 0.5}},
        {"block": 512, "params": {"gain": 1.5}},
    ])
    assert rs[0]["params_delivery"].startswith("process(numSamples=0) flush") and rs[0]["params_set"] == {"gain": 0.25}
    assert np.array_equal(rs[0]["y"], 0.5 * x32)
    y = rs[1]["y"]  # scheduled: exact sample
    assert np.array_equal(y[:k], x32[:k]) and np.array_equal(y[k:], 0.25 * x32[k:])
    y, b0 = rs[2]["y"], (k // 512) * 512  # host_step: start of the block holding the sample
    assert np.array_equal(y[:b0], x32[:b0]) and np.array_equal(y[b0:], 0.25 * x32[b0:])
    assert rs[3]["ok"] is False and "ramp" in rs[3]["unsupported"]
    assert rs[4]["ok"] is False and "no parameter" in rs[4]["error"]
    assert rs[5]["ok"] is False and "normalized" in rs[5]["error"]


def test_vst3_channel_mismatch_is_unsupported():
    r = R.render_many(R.resolve_plugin(canary("gain")), 48000, R.stimulus("noise", 48000, 0.1, 1), [{"block": 512}])[0]
    assert r["ok"] is False and "2 channels, 1 requested" in r["unsupported"]


# ---- builder canaries as VST3: each must be caught (6/6) --------------------------------------------------------

def test_vst3_clean_canary_reads_clean():
    env = R.render_plugin(canary("gain"), mode="matrix")
    res = env["result"]
    assert res["flags"] == {} and len(res["cells"]) == 17
    assert all(c["chunking"] == "within_floor" for c in res["cells"])
    assert "VST3 host" in env["conditions"]["host"] and set(R.VST3_NOT_MEASURED) <= set(env["not_measured"])
    assert not set(R.CLAP_NOT_MEASURED) & set(env["not_measured"])


def test_vst3_block_dependent_latency_canary_caught():
    res = R.render_plugin(canary("cbsz"), mode="matrix")["result"]
    bad = [c["cell"] for c in res["cells"] if c["block"] != 4096]
    assert sorted(res["flags"]["block_dependent_latency"]) == sorted(bad)
    c1 = next(c for c in res["cells"] if c["cell"] == "1@48000")
    assert c1["lag_vs_reference_samples"] == -4095.0 and c1["chunking"] == "above_floor"


def test_vst3_click_canary_caught():
    res = R.render_plugin(canary("clik"), mode="matrix")["result"]
    assert len(res["flags"]["chunking_residual_above_floor"]) == 15 and "impulsive" in res["flags"]
    assert "impulsive" in res["references"]["48000"]["whole_file"]["flags"]


def test_vst3_latency_misreport_canary_caught(monkeypatch):
    res = R.render_plugin(canary("ltcy"), mode="matrix")["result"]
    assert len(res["flags"]["latency_mismatch"]) == 17 and list(res["flags"]) == ["latency_mismatch"]
    assert all(c["measured_latency_samples"] == 64.0 and c["reported_latency_s"] == 0 for c in res["cells"])
    # control: the same canary reporting its true 64 samples is not flagged (the flag follows the report)
    monkeypatch.setenv("EARSHOT_LTCY_REPORT", "64")
    res = R.render_plugin(canary("ltcy"), mode="matrix")["result"]
    assert res["flags"] == {}


def test_vst3_nan_canary_caught():
    res = R.render_plugin(canary("nans"), mode="matrix")["result"]
    assert len(res["flags"]["nan_or_inf"]) == 17
    assert all(c["chunking"].startswith("not_measured") for c in res["cells"])


def test_vst3_crash_canary_is_a_result():
    res = R.render_plugin(canary("crsh"), mode="matrix")["result"]
    assert len(res["flags"]["crash"]) == 17


def test_vst3_hang_canary_is_a_result():
    r = R.render_plugin(canary("hang"), mode="render", timeout_s=5)["result"]
    assert r["outcome"] == "hang" and r["timeout_s"] == 5


# ---- third-party VST3: reduced matrix and the AU/VST3 pair -------------------------------------------------------

def test_third_party_vst3_reduced_matrix_against_its_own_report():
    """RF-EQ1-A reports 64 samples latency (getLatencySamples) and a 2 s tail (getTailSamples): the measured lag must
    equal its report within 1 sample in every cell, and every cell must null against the 4096 reference within the
    run-to-run floor."""
    res = R.render_plugin(RF_VST3, mode="matrix", params=RF_PARAMS)["result"]
    assert len(res["cells"]) == 17 and res["flags"] == {}, res["flags"]
    for c in res["cells"]:
        assert c["chunking"] == "within_floor" and c["residual_class"] == "below_floor", c
        assert c["reported_latency_s"] * c["rate"] == pytest.approx(64)
        assert abs(c["measured_latency_samples"] - 64) <= 1
    for ref in res["references"].values():
        assert ref["reported_tail_s"] == 2 and ref["whole_file"]["flags"] == []


@pytest.mark.parametrize("rate", R.RATES)
def test_au_vst3_pair_same_response_and_latency(rate):
    x = R.stimulus("noise", rate, 2.0)
    out = {}
    for fmt, p in (("vst3", RF_VST3), ("au", RF_AU)):
        r = R.render_many(R.resolve_plugin(p), rate, x, [{"block": 512, "params": RF_PARAMS}])[0]
        assert r["ok"], (fmt, r)
        out[fmt] = r
    resp = {f: R.band_residual_db(r["y"], x, rate) for f, r in out.items()}  # output re input per third octave
    assert np.ptp(resp["vst3"]) > 3  # a real, non-flat response is being compared
    assert np.max(np.abs(resp["vst3"] - resp["au"])) <= 0.2
    lat = {f: R.lag_samples(x, r["y"], rate) for f, r in out.items()}
    assert abs(lat["vst3"] - lat["au"]) <= 1
    assert out["vst3"]["latency_s"] == pytest.approx(out["au"]["latency_s"])  # both report the same latency
    assert out["vst3"]["tail_s"] == out["au"]["tail_s"]
