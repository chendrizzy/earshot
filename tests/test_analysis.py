"""Ground-truth tests: each plants a known fault in a synthetic signal."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))  # corpus_faults (deterministic fault generator)

from earshot.analysis import analyze, clicks, clipping, dropouts, loudness, loudness_jumps, stereo

SR = 48000
rng = np.random.default_rng(7)


def music(seconds=4.0, sr=SR):
    """Busy test bed: chord + soft noise + decaying drum hits every 250 ms (stereo)."""
    t = np.arange(int(seconds * sr)) / sr
    tone = sum(0.08 * np.sin(2 * np.pi * f * t + p) for f, p in [(110, 0), (220.5, 1), (330.2, 2), (440.7, 3)])
    noise = 0.002 * rng.standard_normal(len(t))  # ~ -54 dBFS floor
    drums = np.zeros_like(t)
    hit = int(0.25 * sr)
    env = np.exp(-np.arange(int(0.08 * sr)) / (0.012 * sr))
    burst = env * rng.standard_normal(len(env)) * 0.3
    # A real kick/snare has an attack ramp (~1 ms), not a sample-0 step.
    burst[: int(0.001 * sr)] *= np.linspace(0, 1, int(0.001 * sr))
    for s in range(0, len(t) - len(env), hit):
        drums[s : s + len(env)] += burst
    l = tone + noise + drums
    r = tone + 0.002 * rng.standard_normal(len(t)) + drums
    return np.stack([l, r], axis=1)


def test_clean_music_has_no_false_alarms():
    r = analyze(music(), SR)
    assert r["clicks"]["count"] == 0, r["clicks"]
    assert r["dropouts"]["count"] == 0
    assert r["clipping"]["clipped_runs"] == 0


@pytest.mark.parametrize("amp", [0.05, 0.1])  # 25x and 50x the -54 dBFS floor
def test_click_is_found_at_the_right_time(amp):
    x = music()
    n = int(1.2345 * SR)
    x[n, :] += amp  # one-sample click on both channels
    r = clicks(x, SR)
    assert r["count"] == 1, r
    assert abs(r["events"][0]["at_s"] - 1.2345) < 0.001


def test_step_discontinuity_is_a_click():
    x = music()
    x[int(2.1234 * SR) :, :] += 0.05  # DC jump off the beat, like a buffer glitch
    r = clicks(x, SR)
    assert r["count"] >= 1 and abs(r["events"][0]["at_s"] - 2.1234) < 0.001


def test_dropout_found_with_length():
    x = music()
    s = int(1.5 * SR)
    x[s : s + int(0.005 * SR)] = 0.0  # 5 ms gap
    r = dropouts(x, SR)
    assert r["count"] == 1
    assert abs(r["events"][0]["at_s"] - 1.5) < 0.001
    assert abs(r["events"][0]["length_ms"] - 5.0) < 0.1


def test_trailing_silence_is_not_a_dropout():
    x = music()
    x[-SR:] = 0.0
    assert dropouts(x, SR)["count"] == 0


def test_clipping_on_hot_master():
    x = np.clip(music() * 4.0, -1.0, 1.0)
    r = clipping(x, SR)
    assert r["clipped_runs"] > 0
    assert loudness(x, SR)["sample_peak_dbfs"] == 0.0


def test_loudness_reference_and_1db_gain():
    # EBU Tech 3341 case: 1 kHz sine, -23 dBFS peak, both channels -> -23.0 LUFS.
    t = np.arange(10 * SR) / SR
    s = 10 ** (-23 / 20) * np.sin(2 * np.pi * 1000 * t)
    x = np.stack([s, s], axis=1)
    a = loudness(x, SR)["integrated_lufs"]
    b = loudness(x * 10 ** (1 / 20), SR)["integrated_lufs"]
    assert abs(a - -23.0) < 0.1
    assert abs((b - a) - 1.0) < 0.05


def test_true_peak_exceeds_sample_peak_on_intersample_peak():
    # fs/4 sine at 45 degrees phase: samples at 0.707, true peak 1.0 (+3 dB).
    n = np.arange(SR)
    s = 0.5 * np.sin(np.pi / 2 * n + np.pi / 4)
    x = np.stack([s, s], axis=1)
    r = loudness(x, SR)
    assert r["true_peak_dbtp"] - r["sample_peak_dbfs"] > 2.5


def test_one_lu_jump_is_located():
    x = music(6.0)
    x[3 * SR :] *= 10 ** (1 / 20)
    r = loudness_jumps(x, SR)
    top = r["largest_steps"][0]
    assert abs(top["delta_lu"] - 1.0) < 0.3, r
    assert 2.6 <= top["at_s"] <= 3.4


def test_stereo_width():
    mono = music()[:, :1].repeat(2, axis=1)
    assert stereo(mono)["correlation"] == 1.0
    wide = rng.standard_normal((SR, 2))
    assert abs(stereo(wide)["correlation"]) < 0.05
    assert abs(stereo(wide)["side_to_mid_db"]) < 0.5


def test_click_below_detection_limit_is_not_claimed():
    x = music()
    x[int(1.2345 * SR), :] += 0.01  # 5x the floor: below the documented limit
    assert clicks(x, SR)["count"] == 0


def test_clip_starting_mid_signal_has_no_edge_click():
    x = music()[12345:]  # capture that begins in the middle of the music
    assert clicks(x, SR)["count"] == 0


def pink_bed(seconds=6.0, peak=0.005):
    """The spatial-audio-algo UAT rig's bed (their gen.py): 1/sqrt(f) noise; quiet, as in their Live capture."""
    n = int(seconds * SR)
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = 1
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal((n, 2)), axis=0) / np.sqrt(f)[:, None], n, axis=0)
    return x / np.abs(x).max() * peak


def test_test_signal_click_train_is_masked_but_a_glitch_is_not():
    x = pink_bed()
    for k in range(int(0.3 * SR), len(x) - SR // 4, SR // 2):  # the rig's own 1 ms Hann click every 0.5 s
        x[k : k + 48] += 0.5 * np.hanning(48)[:, None]
    plain = clicks(x, SR)
    assert plain["count"] >= 10 and "regular train" in plain["note"]
    x[int(2.1234 * SR), :] += 0.1  # a real glitch off the grid
    r = clicks(x, SR, mask_period_s=0.5)
    assert r["count"] == 1 and abs(r["events"][0]["at_s"] - 2.1234) < 0.001, r
    assert r["expected"]["count"] >= 10


def test_mask_takes_every_phase_of_the_train():
    x = pink_bed()
    for k in range(int(0.3 * SR), len(x) - SR // 4, SR // 2):
        x[k : k + 48] += 0.5 * np.hanning(48)[:, None]                 # dry click
        x[k + 1022 : k + 1070] += 0.4 * np.hanning(48)[:, None]        # delayed copy, 21.3 ms later
    r = clicks(x, SR, mask_period_s=0.5)
    assert r["count"] == 0 and len(r["expected"]["phases_s"]) == 2, r


# ---------------------------------------------------------------- audit 2026-11-29: clipping is a flat top
def _sine(f, amp, sr=SR, sec=2.0, phase=0.0):
    s = amp * np.sin(2 * np.pi * f * np.arange(int(sec * sr)) / sr + phase)
    return np.stack([s, s], axis=1).astype(np.float32)


@pytest.mark.parametrize("sr", [44100, 48000, 96000])
def test_clean_full_scale_low_sine_is_not_clipped(sr):
    r = clipping(_sine(50, 1.0, sr), sr)
    assert r["clipped_runs"] == 0, r
    assert r["at_full_scale_runs"] > 0  # near full scale is reported as a separate fact, not as clipping


def test_hot_float_sine_is_not_clipped_but_over_full_scale():
    r = clipping(_sine(100, 1.3), SR)
    assert r["clipped_runs"] == 0 and r["over_full_scale_samples"] > 0, r


def test_clip_turned_down_is_found_with_its_level():
    x = np.clip(_sine(100, 1.5), -1, 1) * np.float32(10 ** (-3 / 20))
    r = clipping(x, SR)
    assert r["clipped_runs"] > 0 and r["flat_top_levels_dbfs"][0] == -3.0, r


def test_hard_clip_below_full_scale_is_found():
    r = clipping(np.clip(3 * music(), -0.7, 0.7).astype(np.float32), SR)  # driven 3x into a 0.7 ceiling
    assert r["clipped_runs"] > 0 and abs(r["flat_top_levels_dbfs"][0] - 20 * np.log10(0.7)) < 0.1, r


def test_quantised_crest_is_not_clipping_at_any_gain():
    # a 16-bit sine repeats its crest value with 1-LSB edges: not a clip, and still not one after a fader move
    # (off the 16-bit grid) -- a gain change must not turn a quantized crest into a clipping claim.
    t = np.arange(SR) / SR
    q = (np.round(0.12 * np.sin(2 * np.pi * 40 * t) * 32768) / 32768).astype(np.float32)
    for g in (1.0, 1.9952623, 0.7071):
        y = (q * np.float32(g)).astype(np.float32)
        assert clipping(y, SR)["clipped_runs"] == 0, g
        hard = np.clip(4 * y, -0.4 * g, 0.4 * g).astype(np.float32)  # and a real clip of it is still found
        assert clipping(hard, SR)["clipped_runs"] > 0, g


def test_clean_brickwall_limiter_is_not_clipped():
    import corpus_faults as F
    x = (0.3 * rng.standard_normal((2 * SR, 2))).astype(np.float32)
    y, _ = F.brickwall_limit(x, SR, ceiling_db=-0.1)
    assert clipping(y, SR)["clipped_runs"] == 0


def test_true_peak_of_a_clip_cut_at_the_crest():
    x = _sine(1000, 0.9, sec=0.1, phase=np.pi / 2)  # starts on its crest: no edge ringing may be read
    assert abs(loudness(x, SR)["true_peak_dbtp"] - 20 * np.log10(0.9)) < 0.1


# ---------------------------------------------------------------- clicks: periodic waveforms are not clicks
def _saw(f, sr, sec=3.0, amp=0.3):
    t = np.arange(int(sec * sr)) / sr
    s = sum(amp * np.sin(2 * np.pi * k * f * t) / k for k in range(1, int(sr / 2 / f)))  # band-limited
    return np.stack([s, s], axis=1)


@pytest.mark.parametrize("sr", [44100, 48000])
@pytest.mark.parametrize("f", [55, 110, 220])
def test_band_limited_saw_has_no_clicks_but_a_click_on_it_is_found(f, sr):
    x = _saw(f, sr)
    assert clicks(x, sr)["count"] == 0
    n = int(1.2345 * sr) + 7
    x[n, :] += 1.0  # well above the saw's own 0.6 peak-to-peak reset; a click near that size is masked (see rule)
    r = clicks(x, sr)
    assert r["count"] == 1 and abs(r["events"][0]["at_s"] - n / sr) < 0.001, r


@pytest.mark.parametrize("sr", [44100, 48000, 96000, 192000])
def test_click_detector_at_every_rate(sr):
    x = music(sr=sr)
    assert clicks(x, sr)["count"] == 0
    n = int(1.2345 * sr)
    x[n, :] += 0.05
    r = clicks(x, sr)
    assert r["count"] == 1 and abs(r["events"][0]["at_s"] - 1.2345) < 0.001, r


# ---------------------------------------------------------------- dropouts: short, per channel, DC-proof
def test_one_64_frame_buffer_dropout_is_found():
    x = music()
    s = int(1.5 * SR)
    x[s : s + 64] = 0.0  # 1.33 ms
    r = dropouts(x, SR)
    assert r["count"] == 1 and abs(r["events"][0]["length_ms"] - 64 / SR * 1000) < 0.01, r


def test_one_channel_dropout_is_found_and_named():
    x = music()
    x[int(1.5 * SR) : int(1.5 * SR) + 200, 1] = 0.0
    r = dropouts(x, SR)
    assert r["count"] == 1 and r["events"][0]["channels"] == [1], r


def test_dropout_survives_dc_offset_and_held_value():
    x = music() + 0.001
    x[int(1.5 * SR) : int(1.5 * SR) + 500] = 0.001  # digital zero, then +0.001 DC on everything
    assert dropouts(x, SR)["count"] == 1
    x = music()
    x[int(2.0 * SR) : int(2.0 * SR) + 100] = x[int(2.0 * SR) - 1]  # frozen value
    assert dropouts(x, SR)["events"][0]["kind"] == "held"


# ---------------------------------------------------------------- DC, stereo, multichannel, facts, masking
def test_dc_is_measured_and_removed_before_stereo_stats():
    n = rng.standard_normal(SR) * 0.01
    x = np.stack([n + 0.05, n - 0.05], axis=1)
    r = analyze(x, SR)
    assert r["levels"]["dc"]["offset"] and abs(r["levels"]["dc"]["dbfs"][0] - 20 * np.log10(0.05)) < 0.1
    assert r["stereo"]["correlation"] > 0.99 and "phase_warning" not in r["stereo"], r["stereo"]


def test_polarity_flip_and_mono_sum_loss():
    m = music()
    flipped = np.stack([m[:, 0], -m[:, 1]], axis=1)
    st = stereo(flipped, SR)
    assert st["correlation"] < 0 and "phase_warning" in st and st["band_correlation"]["low"] < -0.9, st
    assert stereo(m, SR)["mono_sum_loss_db"] < 0.1
    wide = rng.standard_normal((SR, 2))
    assert abs(stereo(wide, SR)["mono_sum_loss_db"] - 3.0) < 0.2
    mono = m[:, :1].repeat(2, axis=1)
    assert stereo(mono)["side_to_mid_db"] is None  # no side: null, never -inf


def test_sixteen_channel_clip_measures_like_stereo():
    x = music()
    x16 = np.zeros((len(x), 16))
    x16[:, :2] = x
    a, b = analyze(x16, SR), analyze(x, SR)
    assert a["loudness"]["integrated_lufs"] == b["loudness"]["integrated_lufs"]
    assert len(a["levels"]["per_channel"]) == 16 and "stereo_note" in a


def test_surround_layout_weights_and_wrong_layout():
    x = music()
    five = np.zeros((len(x), 5))
    five[:, 3:5] = x  # an interface's inputs 4-5: with no layout they weigh 1, like stereo
    assert abs(loudness(five, SR)["integrated_lufs"] - loudness(x, SR)["integrated_lufs"]) < 0.01
    assert abs(loudness(five, SR, layout="5.0")["integrated_lufs"] - loudness(x, SR)["integrated_lufs"]
               - 10 * np.log10(1.41)) < 0.02
    with pytest.raises(ValueError):
        loudness(five, SR, layout="5.1")


def test_loudness_matches_pyloudnorm_and_lra():
    import pyloudnorm as pyln
    x = music(8.0)
    assert abs(loudness(x, SR)["integrated_lufs"] - pyln.Meter(SR).integrated_loudness(x)) < 0.01
    n = rng.standard_normal((20 * SR, 2)) * 0.1
    n[10 * SR :] *= 10 ** (-10 / 20)  # 10 s, then 10 s 10 dB quieter
    r = loudness(n, SR)
    assert abs(r["lra_lu"] - 10.0) < 0.5 and r["plr_db"] is not None


def test_true_peak_overs_are_counted():
    n = np.arange(SR)
    s = 1.0 * np.sin(np.pi / 2 * n + np.pi / 4)  # samples at 0.707, true peak 1.0... scaled over full scale
    r = loudness(np.stack([s * 1.2, s * 1.2], axis=1), SR)
    assert r["true_peak_overs"] > 0 and r["true_peak_dbtp"] > 0


def test_capture_holes_are_masked_out_of_the_counts():
    x = music()
    s = int(1.5 * SR)
    x[s : s + 480] = 0.0
    plain = analyze(x, SR)
    assert plain["dropouts"]["count"] == 1
    r = analyze(x, SR, capture_holes=[{"at_s": 1.5, "dur_ms": 10.0, "kind": "gap"}])
    assert r["dropouts"]["count"] == 0 and r["clicks"]["count"] == 0, r  # the hole's edges click too
    assert {a["detector"] for a in r["capture_artefacts"]} == {"dropouts", "clicks"}, r["capture_artefacts"]


def test_result_is_strict_json_with_null_silence_and_not_measured():
    import json
    r = analyze(np.zeros((SR, 2)), SR)
    json.dumps(r, allow_nan=False)  # no inf / nan anywhere
    assert r["loudness"]["integrated_lufs"] is None and r["loudness"]["sample_peak_dbfs"] is None
    assert any("distortion" in m for m in r["not_measured"]) and any("aliasing" in m for m in r["not_measured"])


# ---------------------------------------------------------------- round 2 (2026-11-29): detectors lane
@pytest.mark.parametrize("n", [256, 512, 1024])
def test_buffer_boundary_click_train_is_counted_and_named(n):
    # Underrun signature: a 1-sample glitch on every IO buffer boundary. The clicks must not supply their own
    # "waveform period" and be rejected as the waveform's edges (old code: nearly all went to periodic_rejected).
    x = pink_bed()
    pos = np.arange(2000, len(x) - 2000, n)
    x[pos, :] += 0.5
    r = clicks(x, SR, max_report=10**6)
    assert r["count"] >= 0.9 * len(pos), (r["count"], len(pos), r["periodic_rejected"])
    assert r["train"]["period_frames"] == n and r["train"]["buffer_sized"], r.get("train")
    assert "underrun" in r["note"]


def test_beat_grid_is_a_train_but_not_called_an_underrun():
    x = pink_bed()
    for k in range(int(0.3 * SR), len(x) - SR // 4, SR // 2):
        x[k : k + 48] += 0.5 * np.hanning(48)[:, None]
    r = clicks(x, SR)
    assert r["train"]["period_frames"] == SR // 2 and not r["train"]["buffer_sized"] and "underrun" not in r["note"]


def test_crest_removes_dc_from_peak_and_rms():
    from earshot.analysis import crest_db
    n = rng.standard_normal(SR) * 0.1
    ac = crest_db(np.stack([n - n.mean(), np.zeros(SR)], axis=1))
    for dc in (0.0, 0.05, -0.05):
        r = analyze(np.stack([n + dc, np.zeros(SR)], axis=1), SR)
        assert abs(r["levels"]["crest_db"] - ac) < 1e-6, (dc, r["levels"]["crest_db"], ac)


def test_sub_noise_levels_are_null():
    x = np.full((SR, 2), 1e-17)  # float dust, not a -340 dBFS DC
    r = analyze(x, SR)
    assert r["levels"]["dc"]["dbfs"] == [None, None] and r["levels"]["dc"]["offset"] is False, r["levels"]["dc"]
    assert r["levels"]["per_channel"][0]["peak_dbfs"] is None


def test_asymmetric_bass_is_not_a_dc_offset_but_a_constant_offset_is():
    # A 5 s asymmetric sub section shifts the whole-clip mean while the rest stays near zero mean.
    x = rng.standard_normal((25 * SR, 2)) * 0.1
    x[18 * SR : 23 * SR] += 0.06
    r = analyze(x, SR)["levels"]["dc"]
    assert max(r["dbfs"]) > -40 and not r["offset"], r
    assert analyze(x + 0.02, SR)["levels"]["dc"]["offset"]


def test_capture_hole_masks_clipping_stats_too():
    x = music()
    s = int(1.5 * SR)
    x[s : s + 20] = 0.6  # a flat top inside the hole's span
    assert analyze(x, SR)["clipping"]["clipped_samples"] > 0
    c = analyze(x, SR, capture_holes=[{"at_s": 1.5, "dur_ms": 1.0, "kind": "gap"}])["clipping"]
    assert c["clipped_runs"] == 0 and c["clipped_samples"] == 0 and c["flat_top_levels_dbfs"] == [] \
        and c["channels"] == [], c


def test_source_scoped_hole_masks_nothing_and_is_reported():
    x = music()
    s = int(1.5 * SR)
    x[s : s + 480] = 0.0
    x[int(2.2345 * SR), :] += 0.1
    plain = analyze(x, SR)
    hole = {"at_s": 0.0, "dur_ms": 4000.0, "kind": "loss", "cause": "rate", "scope": "source", "source": "ctx2"}
    r = analyze(x, SR, capture_holes=[hole])
    assert (r["dropouts"]["count"], r["clicks"]["count"]) == (plain["dropouts"]["count"], plain["clicks"]["count"])
    assert r["capture_artefacts"] == [] and r["sources_missing"] == [
        {"source": "ctx2", "at_s": 0.0, "dur_ms": 4000.0, "cause": "rate"}]
    assert "reopen" in r["sources_warning"]
    # the default scope is the stream: that hole masks
    assert analyze(x, SR, capture_holes=[{**hole, "scope": "stream"}])["dropouts"]["count"] == 0


def test_late_join_masks_only_the_join_point():
    """A source joining the mix late (tabtap / hook 'late_join', scope 'source') enters mid-waveform: the step at its
    hole's end is capture-made, so it goes to capture_artefacts, not clicks. A real click elsewhere in the source
    span still counts (the span itself holds the other sources' real audio)."""
    t = np.arange(4 * SR) / SR
    x = 0.2 * np.sin(2 * np.pi * 3000 * t)
    j = 2 * SR
    x[j:] += 0.4 * np.cos(2 * np.pi * 200 * t[j:])  # cos: joins at its peak, a 0.4 step
    x[int(1.0 * SR)] += 0.3  # a real click inside the late source's hole
    x = np.stack([x, x], axis=1)
    hole = {"at_s": 0.5, "dur_ms": 1500.0, "kind": "loss", "scope": "source", "source": "context:1", "cause": "late_join"}
    plain = analyze(x, SR)
    r = analyze(x, SR, capture_holes=[hole])
    assert [round(e["at_s"], 2) for e in plain["clicks"]["events"]] == [1.0, 2.0], plain["clicks"]["events"]
    assert r["clicks"]["count"] == 1 and round(r["clicks"]["events"][0]["at_s"], 2) == 1.0, r["clicks"]
    assert [round(a["at_s"], 2) for a in r["capture_artefacts"] if a["detector"] == "clicks"] == [2.0], r["capture_artefacts"]
    assert r["sources_missing"][0]["cause"] == "late_join"


def test_71_rear_surrounds_weigh_one():
    x = music()
    seven = np.zeros((len(x), 8))
    seven[:, 6] = x[:, 0]  # Lrs only (135-150 deg)
    assert abs(loudness(seven, SR, layout="7.1")["integrated_lufs"] - loudness(seven, SR)["integrated_lufs"]) < 0.01
    seven[:, 6], seven[:, 4] = 0, x[:, 0]  # Lss (90-110 deg): +1.5 dB
    assert abs(loudness(seven, SR, layout="7.1")["integrated_lufs"] - loudness(seven, SR)["integrated_lufs"]
               - 10 * np.log10(1.41)) < 0.02


def test_channels_selects_the_programme_pair():
    x = music()
    x16 = np.zeros((len(x), 16))
    x16[:, 4:6] = x  # the programme on inputs 5-6
    whole = analyze(x16, SR)
    assert whole["stereo"]["correlation"] is None and "both channels 0 and 1 are silent" in whole["stereo"]["note"]
    a, b = analyze(x16, SR, channels=[4, 5]), analyze(x, SR)
    assert a["loudness"]["integrated_lufs"] == b["loudness"]["integrated_lufs"]
    assert a["stereo"]["correlation"] == b["stereo"]["correlation"] and a["stereo"]["channels"] == [4, 5]
    assert a["channels_measured"] == [4, 5] and a["channels"] == 16
    with pytest.raises(ValueError):
        analyze(x16, SR, channels=[16])


def test_analyze_clip_dropped_channels_and_explicit_level_validity(tmp_path, monkeypatch):
    """channels_dropped > 0 with no mixdown (a device over 32 ch) gets a note carrying DeviceStream's warning_channels,
    and loudness is not the source's; a plain capture says absolute_level_valid true, not by omission."""
    import json
    import soundfile as sf
    from earshot import core
    monkeypatch.setattr(core, "CLIP_DIR", tmp_path)
    sf.write(tmp_path / "clp_d.wav", music(2.0).astype(np.float32), SR, subtype="FLOAT")
    meta = {"downmixed_from": None, "channels_dropped": 0, "time_reference": "presentation"}
    (tmp_path / "clp_d.json").write_text(json.dumps(meta))
    r = core.analyze_clip("clp_d")
    assert r["loudness"]["absolute_level_valid"] is True and r["levels"]["absolute_level_valid"] is True
    w = "only the first 32 of 64 input channels are captured"
    (tmp_path / "clp_d.json").write_text(json.dumps({**meta, "channels_dropped": 32, "warning_channels": w}))
    r = core.analyze_clip("clp_d")
    assert r["capture"]["warning_channels"] == w
    note = next(n for n in r["notes"] if "not captured" in n)
    assert note.startswith("32 source channel(s) were not captured") and w in note, note
    assert r["loudness"]["absolute_level_valid"] is False and r["levels"]["absolute_level_valid"] is True
    # a mixdown whose dropped count the helper did not report says unknown, not 0
    (tmp_path / "clp_d.json").write_text(json.dumps({**meta, "downmixed_from": 16, "channels_dropped": None}))
    assert any("(unknown dropped)" in n for n in core.analyze_clip("clp_d")["notes"])


def test_rule_and_basis_texts_state_their_consequences():
    from earshot import core, server
    x = music(1.0)
    assert "one silent channel of a stereo pair reads 3 dB below" in analyze(x, SR)["levels"]["noise_floor_rule"]
    tab = core.LATENCY_BASIS["tab"]
    assert "re-announced" in tab and "clock_drift_ppm" in tab and "unflagged" not in tab, tab
    doc = (server.wait_for_sound.fn if hasattr(server.wait_for_sound, "fn") else server.wait_for_sound).__doc__
    assert "threshold_db is applied to that mixdown level" in doc, doc
