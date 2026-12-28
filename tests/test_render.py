"""render_plugin tests for the native helper and optional local audio samples.

Synthetic canaries check host behavior. The helper and local corpus are not shipped with the source package.
"""
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.optimize import minimize_scalar
from scipy.signal import freqz

from earshot import core, render as R
from earshot import spectral as S

CORPUS = Path(__file__).parent / "corpus"
DELAY = {"0": 100.0, "1": 0.01, "2": 0.0, "3": 22050.0}  # 100 % wet, 10 ms, no feedback, low-pass at its maximum
PMEQ = {"0": 1000.0, "1": 2.0, "2": 6.0}                  # 1 kHz, Q 2, +6 dB


@pytest.fixture(scope="module", autouse=True)
def helper_built():
    if not R.HELPER.exists():
        pytest.skip("build earshot-render before running native helper tests")


def corpus(tag, seconds=4.0):
    hits = [path for path in sorted(CORPUS.glob(f"own/*{tag}*.wav"))
            if sf.info(path).samplerate == 48000 and sf.info(path).channels == 2]
    if not hits:
        pytest.skip("matching 48 kHz stereo local corpus sample is not available")
    audio, sample_rate = sf.read(hits[0], dtype="float64", always_2d=True)
    return audio[: int(seconds * sample_rate)], sample_rate


def cells_by_rate():
    out = {}
    for b, r in R.reduced_cells():
        out.setdefault(r, []).append(b)
    return out


# ---- resolution and info (no scan, no auval) ---------------------------------------------------------------------

def test_reduced_matrix_cells():
    c = R.reduced_cells()
    assert [(b, 48000) for b in R.BLOCKS_48K] == c[:7]
    for r in (44100, 88200, 96000, 192000):
        assert (512, r) in c
    for corner in R.CORNERS:
        assert corner in c
    assert len(c) == len(set(c)) == 17


def test_bundle_tuple_read_from_info_plist():
    bundle = Path("/System/Library/Components/CoreAudio.component")
    comps = R._plist_components(bundle)
    i = next(k for k, c in enumerate(comps) if c["subtype"] == "dely")
    pl = R.resolve_plugin(f"{bundle}#{i}")
    assert pl["component"] == "aufx:dely:appl" and pl["protection_markers"] == []


def test_info_audelay():
    inf = R.info("aufx:dely:appl")["info"]
    names = {p["name"] for p in inf["parameters"]}
    assert {"Dry/Wet Mix", "Delay Time", "Feedback"} <= names
    assert inf["au_version"] == 2 and inf["latency_s"] == 0


# ---- Apple references: numeric checks in every reduced-matrix cell ----------------------------------------------

def test_audelay_ir_peak_equals_set_delay_every_cell():
    for rate, blocks in cells_by_rate().items():
        x = R.stimulus("impulse", rate, 0.25, 2, level_dbfs=0.0)
        rs = R.render_many(R.resolve_plugin("aufx:dely:appl"), rate, x,
                           [{"block": b, "seed": 1, "params": DELAY} for b in blocks])
        for b, r in zip(blocks, rs):
            assert r["ok"], (b, rate, r)
            for c in range(2):
                assert abs(int(np.argmax(np.abs(r["y"][:, c]))) - 0.01 * rate) <= 1, (b, rate)


def rbj_peaking(f, sr, fc, gain_db, alpha):
    A, w0 = 10 ** (gain_db / 40), 2 * np.pi * fc / sr
    b = [1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A]
    a = [1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A]
    return 20 * np.log10(np.abs(freqz(b, a, worN=f, fs=sr)[1]))


def test_pmeq_magnitude_matches_analytic_every_cell():
    """Analytic: RBJ peaking biquad at the SET centre and gain (freqz). Apple's Q->bandwidth mapping is undocumented
    (measured: effective Q depends on |gain|), so the one shape parameter alpha is fitted on the 4096 reference at each
    rate; every block cell must then match freqz within 0.2 dB, and the fit-free facts hold in every cell:
    |H(fc)| = set gain +-0.2 dB and the RBJ family describes the response within 0.2 dB."""
    fc, g = PMEQ["0"], PMEQ["2"]
    for rate, blocks in cells_by_rate().items():
        x = R.stimulus("impulse", rate, 0.5, 1, level_dbfs=0.0)
        rs = R.render_many(R.resolve_plugin("aufx:pmeq:appl"), rate, x,
                           [{"block": b, "seed": 1, "params": PMEQ} for b in [4096] + blocks])
        f = np.geomspace(20, 0.45 * rate, 400)
        mags = [S.ir_response({"ir": r["y"][:, 0], "pre": 0}, rate, f)["mag_db"] for r in rs]
        fit = minimize_scalar(lambda la: np.max(np.abs(mags[0] - rbj_peaking(f, rate, fc, g, np.exp(la)))),
                              bounds=(-8, 2), method="bounded")
        assert fit.fun <= 0.2, (rate, fit.fun)
        ana = rbj_peaking(f, rate, fc, g, np.exp(fit.x))
        for b, m, r in zip(blocks, mags[1:], rs[1:]):
            assert np.max(np.abs(m - ana)) <= 0.2, (b, rate)
            hc = S.ir_response({"ir": r["y"][:, 0], "pre": 0}, rate, [fc])["mag_db"][0]
            assert abs(hc - g) <= 0.2, (b, rate, hc)


@pytest.mark.parametrize("plugin,params,delay", [("aufx:dely:appl", DELAY, 0.01), ("aufx:pmeq:appl", PMEQ, 0.0),
                                                 ("aufx:hshf:appl", None, 0.0)])
def test_clean_references_read_clean_across_reduced_matrix(plugin, params, delay):
    env = R.render_plugin(plugin, mode="matrix", params=params, expect_delay_s=delay)
    res = env["result"]
    assert res["flags"] == {}, res["flags"]
    assert len(res["cells"]) == 17
    for c in res["cells"]:
        assert c["chunking"] == "within_floor" and c["residual_class"] == "below_floor", c
    for r, ref in res["references"].items():
        wf = ref["whole_file"]
        assert "refused" not in wf and wf["flags"] == [], wf  # the whole-file render backs the 4096 reference
        assert wf["residual_db_re_signal"] is None or wf["residual_db_re_signal"] <= res["floors"][r]["floor_db"]
        assert res["floors"][r]["deterministic"] is True


def test_offline_render_twice_nulls_at_floor():
    """Section 3.4 real pair (3): the same Apple AU, same state, rendered twice offline -> valid null at the floor."""
    a = R.render_plugin("aufx:pmeq:appl", mode="render", params=PMEQ, seconds=2.0)["result"]
    b = R.render_plugin("aufx:pmeq:appl", mode="render", params=PMEQ, seconds=2.0)["result"]
    n = core.compare_clips(a["clip_id"], b["clip_id"], null=True)["null"]
    assert n["kind"] == "offline: valid null" and n["lag_samples"] == 0
    y = sf.read(a["path"], dtype="float64")[0]
    floor = R.rounding_floor_db(y)
    for k in ("unfitted", "fitted"):
        assert n[k]["db_below_a"] is None or n[k]["db_below_a"] <= floor, (k, n[k], floor)


# ---- builder canaries: each must be caught (6/6) ----------------------------------------------------------------

def test_block_dependent_latency_canary_caught():
    res = R.render_plugin("aufx:cbsz:Ersh", mode="matrix")["result"]
    bad = [c["cell"] for c in res["cells"] if c["block"] != 4096]
    assert sorted(res["flags"]["block_dependent_latency"]) == sorted(bad)
    c1 = next(c for c in res["cells"] if c["cell"] == "1@48000")
    assert c1["lag_vs_reference_samples"] == -4095.0 and c1["chunking"] == "above_floor"


def test_click_canary_caught():
    res = R.render_plugin("aufx:clik:Ersh", mode="matrix")["result"]
    assert len(res["flags"]["chunking_residual_above_floor"]) == 15  # every cell whose blocks are not 4096
    assert "impulsive" in res["flags"]
    assert "impulsive" in res["references"]["48000"]["whole_file"]["flags"]  # the 4096 reference itself clicks


def test_latency_misreport_canary_caught():
    res = R.render_plugin("aufx:ltcy:Ersh", mode="matrix")["result"]
    assert len(res["flags"]["latency_mismatch"]) == 17 and list(res["flags"]) == ["latency_mismatch"]
    assert all(c["measured_latency_samples"] == 64.0 for c in res["cells"])


def test_nan_canary_caught():
    res = R.render_plugin("aufx:nans:Ersh", mode="matrix")["result"]
    assert len(res["flags"]["nan_or_inf"]) == 17
    assert all(c["chunking"].startswith("not_measured") for c in res["cells"])


def test_crash_canary_is_a_result():
    res = R.render_plugin("aufx:crsh:Ersh", mode="matrix")["result"]
    assert len(res["flags"]["crash"]) == 17


def test_hang_canary_is_a_result():
    r = R.render_plugin("aufx:hang:Ersh", mode="render", timeout_s=5)["result"]
    assert r["outcome"] == "hang" and r["timeout_s"] == 5


# ---- run-to-run floor procedure ---------------------------------------------------------------------------------

def test_floor_procedure_free_lfo_is_inconclusive():
    x = R.stimulus("noise", 48000, 1.0)
    fl = R.floor_procedure(R.resolve_plugin("aufx:rlfo:Ersh"), 48000, x, {"block": 4096}, runs=R.FLOOR_RUNS)
    assert fl["deterministic"] is False and fl["pairs"] == 28
    assert fl["verdict"] == "inconclusive_nondeterministic" and fl["floor_db"] > R.NONDET_LIMIT_DB
    assert fl["bands_db"] and fl["floor_db"] == pytest.approx(fl["max_pairwise_db"] + R.FLOOR_MARGIN_DB)


def test_floor_procedure_deterministic_apple_au():
    x = R.stimulus("noise", 48000, 1.0)
    fl = R.floor_procedure(R.resolve_plugin("aufx:pmeq:appl"), 48000, x, {"block": 4096, "params": PMEQ}, runs=2)
    assert fl["deterministic"] is True and fl["max_pairwise_db"] is None  # bit-identical runs
    assert fl["floor_db"] == fl["rounding_floor_db"] is not None


# ---- residual classifier: tuning set (drums, vocal; seeds 0-99) ---------------------------------------------------

def plant(x, sr, seed, kind, amp):
    """Planted discontinuity at a seeded position: step x[n>=k] += a, or 1-sample drop x[k] -= a. float32 out."""
    k = int(np.random.default_rng(seed).integers(int(0.05 * sr), len(x) - int(0.05 * sr)))
    y = x.copy()
    if kind == "step":
        y[k:] += amp
    else:
        y[k] -= amp
    return y.astype(np.float32).astype(np.float64), k


@pytest.mark.parametrize("cls,tag", [("drums", "kick_drums"), ("vocal", "vocal")])
def test_classifier_detects_planted_discontinuities_tuning_set(cls, tag):
    x, sr = corpus(tag)
    ref = x.astype(np.float32).astype(np.float64)
    for amp, need in ((1e-3, 0.95), (1e-2, 1.0), (1e-1, 1.0)):
        for kind in ("step", "drop"):
            hits = 0
            for seed in range(100):
                y, k = plant(x, sr, seed, kind, amp)
                c = R.classify_residual(y - ref, ref, sr)
                located = c["class"] == "impulsive" and abs(c["features"]["peak_at_s"] - k / sr) <= R.CLS_WIN_S / 2
                hits += located
            assert hits / 100 >= need, (cls, kind, amp, hits)


@pytest.mark.parametrize("tag", ["kick_drums", "vocal"])
def test_classifier_negatives_zero_impulsive(tag):
    """Control-rate smoothing and scheduled gain automation stay below the impulsive class."""
    x, sr = corpus(tag)
    for comp, params, ev in [
            ("aufx:smth:Ersh", None, [{"sample": 48000, "param": "gain", "value": 0.5, "mode": "host_step"}]),
            ("aufx:pmeq:appl", {"0": 1000, "1": 2, "2": 0},
             [{"sample": 48000, "param": "2", "value": 12.0, "ramp": 2400, "mode": "scheduled"}])]:
        rs = R.render_many(R.resolve_plugin(comp), sr, x,
                           [{"block": b, "params": params, "events": ev} for b in (4096, 1, 37, 4096)])
        ref = rs[0]["y"]
        for r in rs[1:]:
            assert R.classify_residual(r["y"] - ref, ref, sr)["class"] != "impulsive", comp


def test_spec_literal_rule_false_alarms_on_gain_residual():
    """A scaled copy of the signal is not new impulsive content."""
    x, sr = corpus("vocal")
    ev = [{"sample": 48000, "param": "gain", "value": 0.5, "mode": "host_step"}]
    rs = R.render_many(R.resolve_plugin("aufx:smth:Ersh"), sr, x, [{"block": b, "events": ev} for b in (4096, 37)])
    r, ref = rs[1]["y"] - rs[0]["y"], rs[0]["y"]
    assert R.classify_residual(r, ref, sr, unexplained=False)["class"] == "impulsive"
    assert R.classify_residual(r, ref, sr)["class"] != "impulsive"


def test_render_plugin_over_mcp():
    """MCP stdio: render_plugin is listed, info works, a bad plugin is an {ok: false} error, a hang is a result."""
    import asyncio
    import json
    import os
    import sys

    from mcp import ClientSession, StdioServerParameters, stdio_client

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "earshot.server"], env=dict(os.environ))
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                assert "render_plugin" in {t.name for t in (await s.list_tools()).tools}
                call = lambda a: s.call_tool("render_plugin", a)  # noqa: E731
                return [json.loads((await call(a)).content[0].text) for a in (
                    {"plugin": "aufx:dely:appl"}, {"plugin": "aufx:dely"},
                    {"plugin": "aufx:hang:Ersh", "mode": "render", "timeout_s": 3})]

    info, bad, hang = asyncio.run(go())
    assert info["ok"] and info["info"]["name"] == "Apple: AUDelay"
    assert bad["ok"] is False and "error" in bad
    assert hang["ok"] and hang["result"]["outcome"] == "hang"


def test_record_id_stable_and_excludes_paths():
    a = R.render_plugin("aufx:pmeq:appl", mode="render", params=PMEQ, seconds=0.5)
    b = R.render_plugin("aufx:pmeq:appl", mode="render", params=PMEQ, seconds=0.5)
    assert a["result"]["clip_id"] != b["result"]["clip_id"] and a["record_id"] == b["record_id"]
    assert a["inputs"]["sha256"][0] == b["inputs"]["sha256"][0] and a["result"]["sha256"] == b["result"]["sha256"]
