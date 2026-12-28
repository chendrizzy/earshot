import numpy as np
from scipy.signal import butter, sosfilt
from earshot.tone import measured

SR = 48000


def _mix_noise(seed=0):  # noise with a typical mix tilt (-4.5 dB/oct)
    rng = np.random.default_rng(seed)
    n = SR * 6
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR); f[0] = 1
    spec *= (f / 1000) ** (-4.5 / 3.0103 / 2)  # amplitude exponent for -4.5 dB/oct power
    x = np.fft.irfft(spec, n)
    return x / np.abs(x).max() * 0.5


def _boost(x, lo, hi, db):  # an exact band boost (an EQ bell's flat top), zero phase so nothing cancels
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    spec[(f >= lo) & (f < hi)] *= 10 ** (db / 20)
    return np.fft.irfft(spec, len(x))


def words(x):
    return {w["word"] for w in measured(x, SR)["words"]}


def test_balanced_mix_noise_has_no_band_words():
    assert not words(_mix_noise()) & {"harsh", "muddy", "boxy", "boomy", "thin", "sibilant", "honky"}


def test_harsh_boost_reads_harsh_only():
    w = words(_boost(_mix_noise(), 2200, 4500, 8))
    assert "harsh" in w and "muddy" not in w


def test_mud_boost_reads_muddy():
    assert "muddy" in words(_boost(_mix_noise(), 220, 450, 8))


def test_lowpassed_reads_lofi_and_dark():
    sos = butter(8, 4000, "low", fs=SR, output="sos")
    w = words(sosfilt(sos, _mix_noise()))
    assert {"lo-fi", "dark"} <= w


def test_silence():
    assert measured(np.zeros(SR), SR)["words"] == []


def test_instrument_without_reference_gives_no_words():
    r = measured(_boost(_mix_noise(), 220, 450, 8), SR, kind="instrument")
    assert r["words"] == [] and r["bands_db"]["muddy"] > 3


def test_reference_names_the_difference_both_ways():
    ref = _mix_noise(1)
    w = {x["word"] for x in measured(_boost(_mix_noise(), 2200, 4500, 6), SR, reference=(ref, SR))["words"]}
    assert "harsh" in w
    w2 = {x["word"] for x in measured(_boost(_mix_noise(), 220, 450, -8), SR, reference=(ref, SR))["words"]}
    assert "less muddy" in w2


def test_same_source_as_reference_is_quiet():
    assert measured(_mix_noise(2), SR, reference=(_mix_noise(3), SR))["words"] == []
