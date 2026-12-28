"""A/B compare: ground truth on synthetic signals (exact) and on the real-material corpus (tests/corpus, local).

Synthetic cases use FFT-domain edits so the truth is exact: a boost confined below a frequency, a fractional
delay, a polarity flip. Corpus cases recheck the measured thresholds in compare.py on a subset of files.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import sosfilt

from earshot.compare import MIN_SIMILARITY, compare

sys.path.insert(0, os.path.dirname(__file__))
import corpus_faults as F  # noqa: E402

SR = 48000
CORPUS = Path(__file__).parent / "corpus"
OTHER = ("low_mid", "mid", "upper_mid", "presence", "air")


def pink(seconds=8.0, ch=2, seed=0, sr=SR):
    n = int(seconds * sr)
    X = np.fft.rfft(np.random.default_rng(seed).standard_normal((n, ch)), axis=0)
    f = np.fft.rfftfreq(n, 1 / sr)
    f[0] = 1
    y = np.fft.irfft(X / np.sqrt(f)[:, None], n, axis=0)
    return 0.1 * y / np.sqrt(np.mean(y * y))


def boost_below(x, fc, db, sr=SR):
    X = np.fft.rfft(x, axis=0)
    X[np.fft.rfftfreq(len(x), 1 / sr) < fc] *= 10 ** (db / 20)
    return np.fft.irfft(X, len(x), axis=0)


def fshift(x, seconds, sr=SR):
    """Circular fractional delay (exact, band-limited)."""
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return np.fft.irfft(X * np.exp(-2j * np.pi * f * seconds)[:, None], len(x), axis=0)


def low_shelf(x, sr, f0, db):  # RBJ cookbook low shelf, S = 1
    A, w = 10 ** (db / 40), 2 * np.pi * f0 / sr
    al, c = np.sin(w) / 2 * np.sqrt(2), np.cos(w)
    b = [A * ((A + 1) - (A - 1) * c + 2 * np.sqrt(A) * al), 2 * A * ((A - 1) - (A + 1) * c),
         A * ((A + 1) - (A - 1) * c - 2 * np.sqrt(A) * al)]
    a = [(A + 1) + (A - 1) * c + 2 * np.sqrt(A) * al, -2 * ((A - 1) + (A + 1) * c),
         (A + 1) + (A - 1) * c - 2 * np.sqrt(A) * al]
    return sosfilt(np.array([b + a]) / a[0], x, axis=0)


def correlated_stereo(seconds=8.0):
    m, s = pink(seconds, 1, 1), pink(seconds, 1, 2)
    return np.hstack([m + 0.3 * s, m - 0.3 * s])


# --- band balance: one changed band reads alone (audit: total-power reference spread it everywhere)

@pytest.mark.parametrize("fc,db", [(150, 3), (150, 6), (250, 3), (250, 6)])
def test_boost_below_only_moves_those_bands(fc, db):
    a = pink()
    r = compare(a, boost_below(a, fc, db), SR)
    d = r["delta"]["bands_db"]
    assert abs(d["sub"] - db) < 0.05  # sub (20-60 Hz) is wholly inside the boost
    assert d["bass"] > db / 2  # bass (60-250) is wholly (250) or mostly (150) inside
    assert all(abs(d[k]) < 0.2 for k in OTHER), d  # nothing above 250 Hz changed
    assert abs(r["delta"]["band_reference_gain_db"]) < 0.05
    tone = [v for v in r["verdict"] if v.startswith("tonal balance")]
    assert tone and not any(k in tone[0] for k in OTHER)


def test_shelf_bleeds_only_into_its_neighbour():
    a = pink()
    d = compare(a, low_shelf(a, SR, 150, 6), SR)["delta"]["bands_db"]
    assert d["sub"] > 5 and d["bass"] > 2
    assert d["low_mid"] < 1 and all(abs(d[k]) < 0.3 for k in OTHER[1:]), d


def test_bands_ignore_polarity():
    a = correlated_stereo()
    b = a.copy()
    b[:, 1] *= -1
    assert all(abs(v) < 0.05 for v in compare(a, b, SR)["delta"]["bands_db"].values())


# --- polarity and offset

@pytest.mark.parametrize("ms", [0.1, 1.0, 1.02, 20.3541])
def test_inverted_delayed_copy(ms):
    a = pink()
    r = compare(a, -fshift(a, ms / 1000), SR)
    assert r["polarity"] == "inverted"
    assert r["verdict"][0] == "B is polarity-inverted relative to A"
    assert abs(r["offset_ms"] - ms) < 0.005, r["offset_ms"]


def test_one_channel_flip_is_polarity_not_width():
    a = correlated_stereo()
    b = a.copy()
    b[:, 1] *= -1
    r = compare(a, b, SR)
    assert r["polarity"] == "R inverted" and r["verdict"][0].startswith("B is polarity-R inverted")
    assert not any("wider" in v or "narrower" in v or "phase change" in v for v in r["verdict"])
    assert any("B is side-heavy" in n for n in r["notes"])  # the mono fold-down consequence is stated


def test_different_material_reports_no_offset_or_polarity():
    r = compare(pink(seed=3), pink(seed=4), SR)
    assert r["offset_ms"] is None and r["polarity"] is None
    assert max(abs(s) for s in r["similarity"]) < MIN_SIMILARITY


# --- loudness verdict

def test_matched_only_within_a_tenth():
    a = pink(4.0)
    v = compare(a, a * 10 ** (0.05 / 20), SR)["verdict"][0]
    assert v.startswith("match_gain_db_for_b -0.05 dB") and "matched within 0.1 LU" in v
    v = compare(a, a * 10 ** (0.3 / 20), SR)["verdict"][0]
    assert v.startswith("match_gain_db_for_b -0.30 dB") and "not matched" in v


def test_capture_uncertainty_note():
    a = pink(4.0)
    b = a * 10 ** (0.3 / 20)
    two = compare(a, b, SR, same_capture=False)["notes"]
    assert any(n.startswith("A and B are different captures") and "0.2 LU" in n for n in two)
    assert not any("capture error" in n for n in compare(a, b, SR, same_capture=True)["notes"])


# --- dynamics in the verdict

def test_limiter_shows_in_dynamics_not_plain_gain():
    a = pink(8.0) * 3  # peaks well above 0 dBFS before the limiter
    lim = F.brickwall_limit(a, SR, ceiling_db=-1.0, drive_db=0.0)[0].astype(np.float64)
    r = compare(a, lim, SR)
    assert r["delta"]["dynamics"]["crest_db"] <= -1.0 and r["delta"]["true_peak_db"] < -3
    assert any(v.startswith("B crest factor -") and "limiting" in v for v in r["verdict"])
    r = compare(a, a * 0.5, SR)
    assert r["delta"]["dynamics"]["crest_db"] == 0.0 and not any("crest" in v for v in r["verdict"])


def test_lra_of_a_level_step():
    a = pink(12.0)
    b = a.copy()
    b[len(b) // 2:] *= 10 ** (-6 / 20)  # half the clip 6 dB down: loudness range opens up by ~6 LU
    r = compare(a, b, SR)
    assert 4.5 < r["delta"]["dynamics"]["lra_lu"] < 6.5
    assert any(v.startswith("B loudness range +") for v in r["verdict"])


# --- width

def test_width_never_from_non_finite_values():
    m = pink(4.0, 1)
    mono = np.hstack([m, m])  # side = 0: side/mid is undefined, not -inf
    wide = correlated_stereo(4.0)
    r = compare(mono, wide, SR)
    assert r["a"]["stereo"]["side_to_mid_db"] is None
    json.dumps(r, allow_nan=False)  # strict JSON: no inf / nan anywhere
    assert not any("wider" in v for v in r["verdict"])


def test_per_band_correlation_sign_change():
    a = correlated_stereo()
    hi = boost_below(a, 2000, -200)  # the >2 kHz part
    b = a - hi
    b[:, 1] += -hi[:, 1]  # R high band inverted
    b[:, 0] += hi[:, 0]
    r = compare(a, b, SR)
    assert r["a"]["stereo"]["bands"]["high"]["correlation"] > 0 > r["b"]["stereo"]["bands"]["high"]["correlation"]
    assert any(v.startswith("B phase change") and "high" in v for v in r["verdict"])
    assert r["b"]["stereo"]["bands"]["high"]["mono_sum_loss_db"] > 3  # positive = dB lost (analysis convention)


def test_width_is_per_band_not_bass_dominated():
    a = correlated_stereo()
    r = compare(a, boost_below(a, 150, 6), SR)  # same boost on both channels: width unchanged per band
    assert not any("width" in v for v in r["verdict"])


# --- sample rates

def test_mixed_rates_refused_by_default_and_resampled_on_request():
    a = pink(4.0)
    a = a - boost_below(a, 20000, -400)  # keep < 20 kHz only: content both rates can carry (pink above 20 kHz
    from earshot.compare import resample  # is ~0.16 LU of K-weighted loudness that 44.1 kHz cannot hold)
    b44 = resample(a, SR, 44100)  # the same audio, delivered at 44.1 kHz
    with pytest.raises(ValueError, match="sample rates differ"):
        compare(a, b44, SR, sr_b=44100)
    r = compare(a, b44, SR, sr_b=44100, resample_to=48000)
    assert [(x["side"], x["from"], x["to"]) for x in r["resampled"]] == [("b", 44100, 48000)]
    assert "resample_poly" in r["resampled"][0]["method"]
    assert abs(r["delta"]["loudness_lu"]) < 0.1 and r["polarity"] == "normal" and abs(r["offset_ms"]) < 0.01
    assert any("resampled to 48000" in n for n in r["notes"])


# --- real material (corpus is local only; tests/build_corpus.py and fetch_free_corpus.py rebuild it)

CORPUS_CLASSES = ("dense_mix", "mastered", "vocal", "bass", "kick_drums", "distorted_guitar")
CORPUS_FILES = [
    category for category in CORPUS_CLASSES
    if any(sf.info(path).channels == 2 for path in CORPUS.glob(f"own/*{category}*.wav"))
]


def _corpus(pattern, seconds=8.0):
    hits = sorted(path for path in CORPUS.glob(f"own/*{pattern}*.wav") if sf.info(path).channels == 2)
    if not hits:
        pytest.skip("corpus not built (tests/build_corpus.py)")
    x, sr = sf.read(hits[0], dtype="float64", always_2d=True)
    return x[: int(seconds * sr)], sr


@pytest.mark.parametrize("pat", CORPUS_FILES)
def test_corpus_inverted_delay_and_one_channel_flip(pat):
    x, sr = _corpus(pat)
    for ms in (12.3456, 0.98765):  # 12.3 ms is half a period of ~40 Hz: GCC-PHAT read the bass files here wrong
        r = compare(x, -fshift(x, ms / 1000, sr), sr)
        assert r["polarity"] == "inverted" and abs(r["offset_ms"] - ms) < 0.005, (ms, r["offset_ms"])
    b = x.copy()
    b[:, 1] *= -1
    assert compare(x, b, sr)["polarity"] == "R inverted"


@pytest.mark.parametrize("pat", CORPUS_FILES)
def test_corpus_bass_boost_reads_in_the_bass(pat):
    x, sr = _corpus(pat)
    r = compare(x, boost_below(x, 150, 6, sr), sr)
    d = r["delta"]["bands_db"]
    # An EQ with no gain keeps an unchanged octave, so the reference is not removed on sub-only material.
    assert r["delta"]["band_reference"] == "none" and r["delta"]["band_reference_gain_db"] == 0
    assert d["sub"] > 5.5 and all(abs(d[k]) < 0.2 for k in OTHER), d


def test_corpus_similarity_separates_processed_from_different_material():
    if len(CORPUS_FILES) < 2:
        pytest.skip("at least two local corpus files are needed")
    sims_proc, sims_other = [], []
    prev = None
    for pat in CORPUS_FILES:
        x, sr = _corpus(pat)
        peak = np.abs(x).max()
        for b in (np.clip(x, -0.5 * peak, 0.5 * peak), F.brickwall_limit(x, sr)[0].astype(np.float64)):
            sims_proc.append(min(abs(s) for s in compare(x, b, sr)["similarity"]))
        if prev is not None and prev[1] == sr:
            n = min(len(x), len(prev[0]))
            r = compare(x[:n], prev[0][:n], sr)
            sims_other.append(max(abs(s) for s in r["similarity"]))
            assert r["offset_ms"] is None
        prev = (x, sr)
    assert min(sims_proc) > MIN_SIMILARITY > max(sims_other), (sims_proc, sims_other)


# --- round 2 (engineer re-audit 2026-11-29)

def test_silent_in_both_channel_is_left_out_not_scored_zero():
    a = pink(4.0)
    a[:, 1] = 0  # mono source on L only
    r = compare(a, -fshift(a, 0.001), SR)
    assert r["similarity"][1] is None and r["similarity"][0] < -0.99
    assert r["polarity"] == "inverted" and r["verdict"][0] == "B is polarity-inverted relative to A"
    assert abs(r["offset_ms"] - 1.0) < 0.005 and r["offset_confidence"] > 0.99
    assert any(n.startswith("R silent in A and B") for n in r["notes"])
    assert not any("not the same material" in n for n in r["notes"])
    b = a.copy()
    b[:, 1] = pink(4.0, 1, seed=9)[:, 0]  # R silent only in A: that IS a difference, still scored
    assert compare(a, b, SR)["similarity"][1] == 0.0


def test_mono_in_stereo_vs_wide_is_no_phase_change():
    # mono A (corr +1) vs uncorrelated B (corr ~0, either sign by chance): not a phase change
    m = pink(8.0, 1)
    for seed in range(6):
        b = np.hstack([m, pink(8.0, 1, seed=seed + 10)])
        r = compare(np.hstack([m, m]), b, SR)
        assert not any("phase change" in v for v in r["verdict"]), (seed, r["verdict"])


def test_side_heavy_needs_a_real_negative_correlation():
    for seed in range(5):  # uncorrelated noise: mono loss ~3 dB, exactly what uncorrelated content loses
        r = compare(pink(4.0, seed=seed), pink(4.0, seed=seed), SR)
        assert not any("side-heavy" in n for n in r["notes"]), seed
        # positive = loss (analysis convention); the high band, as broadband pink is a few bass cycles wide
        assert 2.9 < r["a"]["stereo"]["bands"]["high"]["mono_sum_loss_db"] < 3.1
    m, s = pink(4.0, 1, 1), pink(4.0, 1, 2)
    neg = np.hstack([0.6 * m + s, 0.6 * m - s])  # correlation (0.36-1)/(1.36) = -0.47
    r = compare(neg, neg, SR)
    assert any(n.startswith("A is side-heavy") for n in r["notes"])


def test_side_heavy_flags_only_clear_negatives():
    time_s = np.arange(12 * SR) / SR
    shared_low = 0.25 * np.sin(2 * np.pi * 100 * time_s)
    left_high = 0.15 * np.sin(2 * np.pi * 5000 * time_s)
    unrelated_high = 0.15 * np.sin(2 * np.pi * 7000 * time_s + 0.3)
    uncorrelated = np.column_stack((shared_low + left_high, shared_low + unrelated_high))
    anti_phase = np.column_stack((shared_low + left_high, shared_low - left_high))
    assert not any("side-heavy" in note for note in compare(uncorrelated, uncorrelated, SR)["notes"])
    assert any(note.startswith("A is side-heavy") and "high" in note
               for note in compare(anti_phase, anti_phase, SR)["notes"])


def high_shelf(x, sr, f0, db):  # RBJ high shelf = low shelf of -db plus +db gain (same shape)
    return low_shelf(x, sr, f0, -db) * 10 ** (db / 20)


@pytest.mark.parametrize("pat", CORPUS_FILES)
def test_corpus_broad_lift_does_not_spread_into_unchanged_bands(pat):
    x, sr = _corpus(pat, 12.0)
    b = boost_below(x, 500, -3, sr) * 10 ** (3 / 20)  # exact +3 dB above 500 Hz, nothing below touched
    r = compare(x, b, sr)
    d = r["delta"]["bands_db"]
    assert r["delta"]["band_reference"] == "none"
    assert all(abs(d[k]) < 0.2 for k in ("sub", "bass")) and all(abs(d[k] - 3) < 0.2 for k in OTHER[1:]), d
    tone = [v for v in r["verdict"] if v.startswith("tonal balance")]
    assert tone and "bass" not in tone[0] and "sub" not in tone[0], tone


def test_sincerely_high_shelf_reads_in_the_highs_only():
    x, sr = _corpus("dense_mix", 12.0)
    d = compare(x, high_shelf(x, sr, 500, 3), sr)["delta"]["bands_db"]
    assert all(abs(d[k]) < 0.3 for k in ("sub", "bass")), d  # audit: was sub -1.7, bass -1.9
    assert d["upper_mid"] > 2.5 and d["presence"] > 2.5


def test_broad_lift_plus_gain_names_the_removed_gain():
    x, sr = _corpus("dense_mix", 12.0)
    b = boost_below(x, 500, -3, sr) * 10 ** (3 / 20) * 10 ** (-4 / 20)  # no octave is unchanged
    r = compare(x, b, sr)
    assert r["delta"]["band_reference"] == "median"
    assert any("after removing a broadband" in v and "cannot be told" in v for v in r["verdict"])


def test_crest_is_the_analysis_definition_and_ignores_dc():
    a = pink(4.0)
    a[:, 1] = 0  # audit probe: R silent
    ac = a[:, 0] - a[:, 0].mean()
    want = 20 * np.log10(np.abs(ac).max() / np.sqrt(np.mean(ac * ac)))
    r = compare(a, a + 0.05, SR)
    assert abs(r["a"]["crest_db"] - want) < 0.01 and abs(r["b"]["crest_db"] - want) < 0.02
    assert abs(r["delta"]["dynamics"]["crest_db"]) < 0.02


def test_loudness_facts_come_from_analysis_once_with_layout():
    a = pink(4.0)
    r = compare(a, a, SR)
    assert "dynamics" not in r["a"]  # no second copy of LRA / short-term / momentary under other names
    assert set(r["delta"]["dynamics"]) == {"crest_db", "lra_lu", "plr_db", "short_term_max_lufs", "momentary_max_lufs"}
    six = np.hstack([pink(4.0, 2, seed=s) for s in range(3)])
    r = compare(six, six * 0.5, SR, layout="5.1")
    assert "5.1" in r["a"]["loudness"]["channel_weights"]
    with pytest.raises(ValueError):
        compare(six, six, SR, layout="7.1")


def test_offset_sign_is_stated():
    a = pink(4.0)
    r = compare(a, fshift(a, 0.002), SR)  # B 2 ms late
    assert abs(r["offset_ms"] - 2.0) < 0.005
    assert any("positive = B is later than A" in n for n in r["notes"])
    from earshot.compare import compare as fn
    assert "positive = B is later than A" in fn.__doc__


def test_different_mixdowns_get_no_level_verdict():
    a = pink(4.0)
    r = compare(a, a / 8, SR, mixdown=(None, {"downmixed_from": 16, "channels_dropped": 0}))
    assert r["match_gain_db_for_b"] is None and r["delta"]["loudness_lu"] is None and not r["level_comparable"]
    assert r["verdict"][0].startswith("level not compared: A is not a mixdown, B is a mixdown of 16 channels")
    assert r["b"]["loudness"]["absolute_level_valid"] is False and r["a"]["loudness"]["absolute_level_valid"] is True
    same = {"downmixed_from": 16, "channels_dropped": 0}
    r = compare(a, a / 8, SR, mixdown=(same, dict(same)))  # same path: the relative level holds
    assert abs(r["match_gain_db_for_b"] - 18.06) < 0.01
    assert r["a"]["loudness"]["absolute_level_valid"] is False
    assert any(n.startswith("both sides are a mixdown of 16 channels") for n in r["notes"])


def test_silent_side_gets_no_tonal_verdict():
    """Audit repro: compare(zeros, music) gave 'tonal balance differs: sub +10.5 dB ...' with a +256.6 dB reference
    gain from the -300 dB floor. A silent side gives no band delta at all; a band silent on one side is null."""
    a = pink(4.0)
    r = compare(np.zeros_like(a), a, SR)
    assert r["delta"]["bands_db"] is None and r["delta"]["band_reference_gain_db"] is None, r["delta"]
    assert not any(v.startswith("tonal balance") for v in r["verdict"]), r["verdict"]
    assert any(n.startswith("tonal balance not compared") for n in r["notes"])
    r = compare(a, a / 2, SR)  # a live pair keeps every band (a gain is removed as the reference, bands 0)
    assert all(v is not None and abs(v) < 0.05 for v in r["delta"]["bands_db"].values()), r["delta"]


def test_channel_count_difference_is_named_in_the_level_line():
    """Mono A vs the same signal as dual-mono B: BS.1770 sums channel power, so B reads +3.01 LU. The level line
    must say the channel counts differ and why, not only 'audible level difference'."""
    n = 0.1 * np.random.default_rng(1).standard_normal(4 * SR)
    r = compare(n[:, None], np.stack([n, n], axis=1), SR)
    lvl = next(v for v in r["verdict"] if v.startswith("match_gain_db_for_b"))
    assert abs(r["delta"]["loudness_lu"] - 3.01) < 0.02
    assert "channel counts differ, A 1 ch, B 2 ch" in lvl and "sums channel power" in lvl, lvl


def test_compare_echoes_channels_and_hints_when_channels_are_silent(tmp_path, monkeypatch):
    from earshot import core
    monkeypatch.setattr(core, "CLIP_DIR", tmp_path)
    p = pink(2.0).astype(np.float32)
    x = np.zeros((len(p), 6), np.float32)
    x[:, 4:] = p
    sf.write(tmp_path / "clp_m.wav", x, SR, subtype="FLOAT")
    sf.write(tmp_path / "clp_n.wav", x * 0.5, SR, subtype="FLOAT")
    r = core.compare_clips("clp_m", "clp_n")
    note = next(n for n in r["notes"] if "silent in A and B" in n)
    assert note.startswith("ch1, ch2, ch3, ch4 silent") and "pass channels=" in note, note
    assert "channels_measured" not in r
    r = core.compare_clips("clp_m", "clp_n", channels=[4, 5])
    assert r["channels_measured"] == [4, 5]


def test_mix_labels_keep_unknown_dropped_null():
    from earshot import core
    from earshot.compare import _mix_label
    assert _mix_label({"downmixed_from": 16, "channels_dropped": None}) == "a mixdown of 16 channels (unknown dropped)"
    assert _mix_label({"time_reference": "presentation"}).startswith("of unknown mixdown")
    assert _mix_label({}) == _mix_label(None) == "not a mixdown"
    lab = core.stream_labels({"level": {"rms_dbfs": -20}})  # an old daemon said nothing: unknown stays null
    assert lab["channels_dropped"] is None


def test_compare_clips_reads_both_sidecars_downmix(tmp_path, monkeypatch):
    from earshot import core
    monkeypatch.setattr(core, "CLIP_DIR", tmp_path)
    a = pink(2.0).astype(np.float32)
    sf.write(tmp_path / "clp_a.wav", a, SR, subtype="FLOAT")
    sf.write(tmp_path / "clp_b.wav", a / 8, SR, subtype="FLOAT")
    (tmp_path / "clp_a.json").write_text(json.dumps({"downmixed_from": None, "time_reference": "presentation"}))
    (tmp_path / "clp_b.json").write_text(json.dumps({"downmixed_from": 16, "channels_dropped": 0,
                                                     "tap_mode": "stereo_mixdown", "time_reference": "presentation"}))
    r = core.compare_clips("clp_a", "clp_b")  # audit repro: was 'match_gain_db_for_b +18.06 dB ... quieter'
    assert r["match_gain_db_for_b"] is None and r["verdict"][0].startswith("level not compared")
    assert r["captures"]["b"]["downmixed_from"] == 16


def test_compare_clips_channel_selection_and_upmix_label(tmp_path, monkeypatch):
    """channels= measures the same 0-based pair on both sides (programme on inputs 3-4 of a 4-ch capture); an
    upmixed side (1-ch output folded to stereo, fold gain unknown) gets no level verdict, like a mixdown."""
    from earshot import core
    monkeypatch.setattr(core, "CLIP_DIR", tmp_path)
    p = pink(2.0).astype(np.float32)
    quad = np.zeros((len(p), 4), np.float32)
    quad[:, 2:] = p
    sf.write(tmp_path / "clp_q.wav", quad, SR, subtype="FLOAT")
    sf.write(tmp_path / "clp_s.wav", p * 10 ** (1 / 20), SR, subtype="FLOAT")
    with pytest.raises(core.EarshotError, match="out of range"):
        core.compare_clips("clp_q", "clp_s", channels=[2, 3])  # B has only 2 channels
    sf.write(tmp_path / "clp_q2.wav", quad * 10 ** (1 / 20), SR, subtype="FLOAT")
    r = core.compare_clips("clp_q", "clp_q2", channels=[2, 3])
    assert abs(r["delta"]["loudness_lu"] - 1.0) <= 0.05 and r["level_comparable"]
    (tmp_path / "clp_s.json").write_text(json.dumps({"upmixed_from": 1, "time_reference": "presentation"}))
    sf.write(tmp_path / "clp_p.wav", p, SR, subtype="FLOAT")
    r = core.compare_clips("clp_p", "clp_s")
    assert not r["level_comparable"] and r["match_gain_db_for_b"] is None and r["b"]["mixdown"].startswith("an upmix")


def test_capture_many_alignment_uncertainty_is_honest(monkeypatch):
    import time
    from earshot import core
    t = time.time()
    snaps = {1: {"clip_id": "clp_1", "start_unix": None, "sample_rate": 48000, "time_reference": "presentation",
                 "latency_ms": 12.0},
             2: {"clip_id": "clp_2", "start_unix": None, "sample_rate": 48000, "time_reference": "presentation",
                 "latency_ms": 12.0},
             3: {"clip_id": "clp_3", "start_unix": None, "sample_rate": 48000, "time_reference": "presentation",
                 "latency_ms": None}}
    ids = {"pid:1": 1, "device:mic": 2, "tab:c:1": 3}
    monkeypatch.setattr(core, "open_stream", lambda src, **kw: {"stream_id": ids[src], "shared": False})
    monkeypatch.setattr(core, "streams", lambda: {"streams": [{"stream_id": i, "last_write_unix": t + 1e6}
                                                               for i in ids.values()]})
    monkeypatch.setattr(core, "close_stream", lambda i: {})
    monkeypatch.setattr(core, "snapshot", lambda i, from_unix, to_unix: {**snaps[i], "start_unix": from_unix})
    r = core.capture_many(list(ids), seconds=0.1)
    # two taps-or-devices with equal latency gave 0 before: 'every offset is real'. The error is unknown.
    assert r["alignment_uncertainty_ms"] is None and r["alignment_uncertainty_reason"].startswith("unmeasured")
    assert r["latency_spread_ms"] == 0.0
    c = r["clips"]
    assert all(x["latency_error_ms"] is None for x in c)
    assert c[0]["latency_error_reason"].startswith("HAL-reported output latency")
    assert c[1]["latency_error_reason"].startswith("HAL-reported input latency")
    assert c[2]["latency_error_reason"].startswith("unknown")


def test_excerpt_cut_at_a_bass_peak_keeps_a_bass_boost_out_of_the_highs():
    # c0 regression (30 Nov): a zero-padded band estimator saw the cut edge as a step whose broadband leakage
    # scales with the bass, so +6 dB below 150 Hz read +0.3..2.8 dB in every upper band on sub-heavy samples.
    n = int(4.0 * SR) + 300  # 40 Hz period is 1200 samples: the excerpt ends at the sine's peak
    x = 0.5 * np.sin(2 * np.pi * 40 * np.arange(n) / SR)[:, None] + 0.1 * pink((n + 1) / SR)[:n]
    r = compare(x, boost_below(x, 150, 6), SR)
    d = r["delta"]["bands_db"]
    assert r["delta"]["band_reference"] == "none" and d["sub"] > 5.5 and all(abs(d[k]) < 0.2 for k in OTHER), d
