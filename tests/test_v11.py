"""Ground truth for v1.1: flams (onset pairs), level bumps (crossfade), A/B compare."""
import numpy as np
import pytest

from earshot.analysis import flams, level_bumps
from earshot.compare import compare

SR = 48000
rng = np.random.default_rng(11)


def hit(sr=SR):
    env = np.exp(-np.arange(int(0.08 * sr)) / (0.012 * sr))
    b = env * rng.standard_normal(len(env)) * 0.3
    b[: int(0.001 * sr)] *= np.linspace(0, 1, int(0.001 * sr))
    return b


def drums(seconds=4.0, every=0.25, flam_at=None, flam_ms=20.0, flam_gain=1.0):
    """Mono-ish stereo drum loop; optionally one hit (flam_at = its time) or every hit (flam_at="all": a delayed
    copy of the whole bus, the fault) doubled `flam_ms` later."""
    n = int(seconds * SR)
    x = np.zeros(n)
    h = hit()
    t = np.sin(2 * np.pi * 220 * np.arange(n) / SR) * 0.05  # tonal bed (no onsets)
    for s in range(0, n - len(h) - SR // 10, int(every * SR)):
        x[s : s + len(h)] += h
        if flam_at == "all" or (flam_at is not None and abs(s / SR - flam_at) < 1e-6):
            d = s + int(flam_ms / 1000 * SR)
            x[d : d + len(h)] += flam_gain * h
    y = x + t
    return np.stack([y, y], axis=1)


def test_clean_loop_has_no_flams():
    r = flams(drums(), SR)
    assert r["onsets"] == 15, r  # one onset per hit (hits at 0..3.5 s; last slot skipped)
    assert r["pairs"] == 0


@pytest.mark.parametrize("ms", [2.0, 5.0, 10.0, 20.354, 30.0, 45.0])  # 20.354 ms = OQ2's 977 frames
def test_flam_gap_is_measured(ms):
    r = flams(drums(flam_at="all", flam_ms=ms), SR)  # the bus summed with its own delayed copy
    true_ms = int(ms / 1000 * SR) / SR * 1000  # drums() delays by whole frames
    assert r["delayed_copy"] is not None and abs(r["delayed_copy"]["gap_ms"] - true_ms) < 0.02, r
    assert r["pairs"] >= 12, r  # the copy is localised on (nearly) every hit
    assert all(abs(e["gap_ms"] - true_ms) < 0.05 for e in r["events"])
    assert all(abs(e["at_s"] * 4 - round(e["at_s"] * 4)) < 0.002 for e in r["events"])  # at the hits (every 0.25 s)


def test_single_double_hit_is_a_double_attack_not_a_fault():
    # One hit played twice 20 ms apart is a musical flam: two onsets close in time are no evidence of a copy.
    r = flams(drums(flam_at=1.0, flam_ms=20.0), SR)
    assert r["delayed_copy"] is None and r["pairs"] == 0 and r["double_attacks"] == 1, r


def test_quieter_copy_still_found():
    r = flams(drums(flam_at="all", flam_ms=20.0, flam_gain=0.5), SR)  # -6 dB copy
    assert r["delayed_copy"] is not None and abs(r["delayed_copy"]["gap_ms"] - 20.0) < 0.02, r
    assert -9 < r["delayed_copy"]["copy_db"] < -3, r


def test_flam_verdict_bands():
    assert flams(drums(flam_at="all", flam_ms=25.0), SR)["delayed_copy"]["verdict"] == "audible flam / echo"
    assert flams(drums(flam_at="all", flam_ms=5.0), SR)["delayed_copy"]["verdict"] == "image shift / comb colouring"


def test_copy_on_steady_noise_is_found_without_onsets():
    # Pink-ish noise has no attacks, so onset pairing cannot see a copy; the whitened autocorrelation does.
    from scipy.signal import lfilter
    w = lfilter([0.3], [1, -0.7], np.random.default_rng(5).standard_normal(4 * SR))
    d = int(0.003 * SR)
    y = w.copy()
    y[d:] += 10 ** (-3 / 20) * w[:-d]
    r = flams(np.stack([y, y], axis=1), SR)
    assert r["onsets"] == 0 and r["delayed_copy"] is not None, r
    assert abs(r["delayed_copy"]["gap_ms"] - 3.0) < 0.02, r
    assert flams(np.stack([w, w], axis=1), SR)["delayed_copy"] is None


def steady(kind, seconds=2.0):
    n = int(seconds * SR)
    if kind == "tone":
        s = 0.3 * np.sin(2 * np.pi * 440 * np.arange(n) / SR)
        return np.stack([s, s], axis=1)
    w = 0.1 * rng.standard_normal((n, 2))
    # pink-ish: 1st-order lowpass blend
    from scipy.signal import lfilter
    return lfilter([0.3], [1, -0.7], w, axis=0)


def crossfade_bump(x, at_s, ms=20.0, gain=0.118):
    """Equal-power crossfade of correlated paths: up to +11.8% (~+0.97 dB) mid-fade."""
    y = x.copy()
    s, n = int(at_s * SR), int(ms / 1000 * SR)
    y[s : s + n] *= (1 + gain * np.sin(np.pi * np.arange(n) / n))[:, None]
    return y


@pytest.mark.parametrize("kind", ["tone", "noise"])
def test_steady_signal_has_no_bumps(kind):
    r = level_bumps(steady(kind), SR)
    assert r["count"] == 0, r
    assert r["steady_fraction"] > 0.9


def test_one_db_crossfade_bump_found_on_tone():
    r = level_bumps(crossfade_bump(steady("tone"), 1.0), SR)
    assert r["count"] == 1, r
    ev = r["events"][0]
    assert ev["type"] == "bump" and abs(ev["at_s"] - 1.01) < 0.006
    assert 0.8 <= ev["peak_db"] <= 1.05  # +0.97 dB, smoothed by the 10 ms window


def test_noise_reports_its_floor_instead_of_guessing():
    x = steady("noise")
    r = level_bumps(crossfade_bump(x, 1.0), SR)  # +0.97 dB: below noise's floor
    assert r["count"] == 0 and r["min_detectable_db"] > 0.97
    r = level_bumps(crossfade_bump(x, 1.0, gain=0.41), SR)  # +3 dB: above it
    assert r["count"] == 1 and r["events"][0]["peak_db"] > r["min_detectable_db"]


def test_dip_found_on_tone():
    r = level_bumps(crossfade_bump(steady("tone"), 1.0, gain=-0.2), SR)  # ~-1.9 dB dip
    assert r["count"] == 1 and r["events"][0]["type"] == "dip"


def test_drum_hits_are_not_bumps():
    r = level_bumps(drums(), SR)
    assert r["count"] == 0 and "steady" in r["note"]


def test_music_is_refused_not_guessed():
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from test_analysis import music
    r = level_bumps(music(8.0), SR)
    assert r["count"] == 0 and r["min_detectable_db"] is None


def test_compare_level_and_match_gain():
    a = steady("noise", 4.0)
    r = compare(a, a * 10 ** (1 / 20), SR)
    assert abs(r["delta"]["loudness_lu"] - 1.0) < 0.05
    assert abs(r["match_gain_db_for_b"] + 1.0) < 0.05
    assert "audible level difference" in r["verdict"][0]
    r = compare(a, a * 10 ** (0.3 / 20), SR)  # below the JND but not matched (audit: matched only < 0.1 LU)
    assert "not matched" in r["verdict"][0] and r["verdict"][0].startswith("match_gain_db_for_b -0.30")
    r = compare(a, a * 10 ** (0.05 / 20), SR)
    assert "loudness matched" in r["verdict"][0]


def test_compare_width():
    m = rng.standard_normal(4 * SR) * 0.1
    side = rng.standard_normal(4 * SR) * 0.05
    narrow = np.stack([m + 0.2 * side, m - 0.2 * side], axis=1)
    wide = np.stack([m + side, m - side], axis=1)
    r = compare(narrow, wide, SR)
    assert r["delta"]["stereo"]["side_to_mid_db"] > 10
    assert any("wider" in v for v in r["verdict"])


def test_compare_offset_matches_plugin_group_delay():
    a = drums(4.0, every=0.3711)  # irregular-ish spacing keeps the alignment unique
    b = np.concatenate([np.zeros((977, 2)), a[:-977]])  # 977 frames = 20.354 ms at 48 kHz
    r = compare(a, b, SR)
    assert abs(r["offset_ms"] - 977 / SR * 1000) < 0.05


def test_compare_tonal_balance():
    from scipy.signal import butter, sosfilt
    a = steady("noise", 4.0)
    dull = sosfilt(butter(4, 3000, fs=SR, output="sos"), a, axis=0)
    r = compare(a, dull, SR)
    assert r["delta"]["bands_db"]["air"] < -10
    assert any("tonal balance" in v for v in r["verdict"])


def test_beating_chord_is_not_onsets():
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    import test_analysis as T
    for seed in range(8):  # seeds 1, 4, 7 once paired a drum hit with chord beating 46-50 ms later
        T.rng = np.random.default_rng(seed)
        r = flams(T.music(4.0), SR)  # 16 drum hits over a 4-tone chord that beats at 110 Hz
        assert r["onsets"] in (15, 16), r  # one per hit (the hit at sample 0 sits on the edge)
        assert r["pairs"] == 0, (seed, r["events"])


def test_ringing_hit_is_not_a_flam():
    # A tom/bell-like hit: noise click + 1.5 kHz ring decaying over ~60 ms. Its self-match repeats
    # every 0.67 ms, so no single lag stands out: not a delayed copy.
    n = 4 * SR
    t = np.arange(int(0.12 * SR)) / SR
    ring = 0.3 * np.sin(2 * np.pi * 1500 * t) * np.exp(-t / 0.03)
    ring[: int(0.002 * SR)] += 0.2 * rng.standard_normal(int(0.002 * SR))
    x = np.zeros(n)
    for s in range(SR // 10, n - len(ring), int(0.4 * SR)):
        x[s : s + len(ring)] += ring
    r = flams(np.stack([x, x], axis=1), SR)
    assert r["onsets"] >= 9 and r["pairs"] == 0, r


@pytest.mark.parametrize("seed", range(6))
def test_hrtf_filtered_copy_is_paired_by_onsets(seed):
    # Their OQ2 rig: pink-ish bed + 1 ms Hann click every 0.5 s; the second path is a filtered
    # (HRTF-like) copy 1022 frames = 21.29 ms later, so the waveform self-match fails.
    from scipy.signal import lfilter
    g = np.random.default_rng(seed)
    n = 6 * SR
    bed = lfilter([0.3], [1, -0.95], 0.02 * g.standard_normal(n))
    clicks = np.zeros(n)
    for k in range(SR // 4, n - SR // 4, SR // 2):
        clicks[k : k + 48] += 0.5 * np.hanning(48)
    taps = g.standard_normal(64) * np.exp(-np.arange(64) / 6.0)
    taps[0] = 2.0  # direct sound first, then a short decaying smear
    d = 1022
    wet = np.concatenate([np.zeros(d), lfilter(taps / np.abs(taps).sum(), [1], clicks)[:-d]])
    y = bed + clicks + 1.5 * wet
    r = flams(np.stack([y, y], axis=1), SR)
    # 11 clicks. Seed 3's random filter leaves the copy 16 dB quieter above 1 kHz: below the pairing
    # rule (15 dB), so 7/11 pair there; the others pair 11/11. What is reported must be right.
    assert r["pairs"] >= 6, r
    gaps = [e["gap_ms"] for e in r["events"]]
    # A filtered copy has no single "true" time: its envelope peak moves by the filter's smear (~0.1 ms).
    assert abs(r["median_gap_ms"] - d / SR * 1000) < 0.2, gaps
    assert sum(abs(x - d / SR * 1000) < 0.3 for x in gaps) >= 0.8 * len(gaps), gaps


def _tone_with_switch(step_db=0.0, bump_gain=0.0, at=3.0, seconds=6.0):
    """Sine whose level steps by step_db over 20 ms at `at`, optionally with a mid-fade bump."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    g = np.ones(n)
    s, m = int(at * SR), int(0.020 * SR)
    ramp = np.linspace(0, 1, m)
    target = 10 ** (step_db / 20)
    g[s : s + m] = 1 + (target - 1) * ramp
    g[s + m :] = target
    g[s : s + m] *= 1 + bump_gain * np.sin(np.pi * ramp)
    y = 0.3 * np.sin(2 * np.pi * 440 * t) * g
    return np.stack([y, y], axis=1)


def test_switch_step_without_bump():
    from earshot.analysis import bumps_at
    ev = bumps_at(_tone_with_switch(step_db=1.5), SR, [3.0])["switches"][0]
    assert abs(ev["step_db"] - 1.5) < 0.05 and ev["bump_db"] is None and ev["dip_db"] is None, ev


def test_switch_bump_on_level_match():
    from earshot.analysis import bumps_at
    ev = bumps_at(_tone_with_switch(bump_gain=0.118), SR, [3.0])["switches"][0]  # the +0.97 dB design bump
    assert abs(ev["step_db"]) < 0.05 and 0.8 <= ev["bump_db"] <= 1.05, ev
    assert abs(ev["bump_at_s"] - 3.01) < 0.006


def test_switch_bump_on_top_of_a_step():
    from earshot.analysis import bumps_at
    ev = bumps_at(_tone_with_switch(step_db=1.5, bump_gain=0.2), SR, [3.0])["switches"][0]
    assert abs(ev["step_db"] - 1.5) < 0.05 and ev["bump_db"] is not None, ev  # bump beyond the louder side


def test_switch_dip():
    from earshot.analysis import bumps_at
    ev = bumps_at(_tone_with_switch(bump_gain=-0.2), SR, [3.0])["switches"][0]  # ~-1.9 dB dip
    assert ev["dip_db"] is not None and ev["dip_db"] < -1.0 and ev["bump_db"] is None, ev


def test_sub_2ms_pair_is_called_comb_filtered_with_its_first_notch():
    r = flams(drums(flam_at="all", flam_ms=1.8), SR)
    ev = [e for e in r["events"] if abs(e["at_s"] - 1.0) < 0.002] + [r["delayed_copy"]]
    assert ev[0] and "comb" in ev[0]["verdict"] and "fused: heard as one hit" not in ev[0]["verdict"], r
    assert abs(ev[0]["first_notch_hz"] - 500 / ev[0]["gap_ms"]) < 1
    assert "NOT detected" in r["rule"]  # gaps under 1.5 ms are stated as unmeasured
