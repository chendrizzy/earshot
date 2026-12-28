"""Mixer bridge (spec v0.5 sections 2.2-2.3), no SoundBoard and no audio needed: dB mapping, command encoding, the
EQ model against SoundBoard's own Swift design, the latency-aligned gain fit, verdicts and preconditions."""
import asyncio
import math
import os
import sys

import numpy as np
import pytest

from earshot import mixer
from earshot.core import EarshotError

SR = 48000


def test_db_to_linear_mapping():
    assert mixer.db_to_linear(0) == 1.0
    assert mixer.db_to_linear(-6) == pytest.approx(0.501187, abs=1e-6)
    assert mixer.db_to_linear(-20) == pytest.approx(0.1)
    assert mixer.db_to_linear(-math.inf) == 0.0
    for db in (-0.5, -6, -12, -20, -60):
        assert mixer.linear_to_db(mixer.volume_from_db(db)) == pytest.approx(db, abs=1e-9)
    assert mixer.boost_from_db(0) == 1.0 and mixer.boost_from_db(20 * math.log10(4)) == pytest.approx(4.0)
    with pytest.raises(EarshotError):
        mixer.volume_from_db(1.0)  # above unity is boost's job
    with pytest.raises(EarshotError):
        mixer.boost_from_db(13.0)  # boost caps at 4x


def test_command_encoding_matches_swift_synthesized_codable():
    # Verified against SoundBoard's CommandCodec.decode on 8 Dec 2026 (scratch swiftc build): all decode.
    k = "com.soundboard.earshot-testplayer"
    assert mixer.cmd("setSourceVolume", k, 0.5) == {"setSourceVolume": {"_0": k, "_1": 0.5}}
    assert mixer.cmd("setSourceRoute", k, mixer.route_target("UID")) == {
        "setSourceRoute": {"_0": k, "_1": {"device": {"_0": "UID"}}}}
    assert mixer.route_target(None) == {"followSystem": {}}
    e = mixer.cmd("setEffectParameter", k, "ID", parameter="b0.gain", value=3.0)
    assert e == {"setEffectParameter": {"_0": k, "_1": "ID", "parameter": "b0.gain", "value": 3.0}}
    spec = mixer.effect_spec("parametricEQ", bands=[{"frequency": 1000, "gain": 6, "q": 1}])
    assert spec["kind"] == {"builtin": {"_0": "parametricEQ"}} and spec["bands"][0]["kind"] == "peak"
    with pytest.raises(EarshotError):
        mixer.effect_spec("audioUnit")


@pytest.mark.parametrize("kind,f0,g,q,f,swift_db", [  # SBDSP BiquadDesign.magnitudeDB at 48 kHz (swiftc, 8 Dec 2026)
    ("peak", 1000, 6, 1, 1000, 5.999999999999984),
    ("peak", 1000, 6, 1, 1500, 3.5080442443584103),
    ("lowShelf", 200, -4, 0.7071, 100, -3.757798105500783),
    ("highShelf", 5000, 3, 0.7071, 8000, 2.6752849540202703),
    ("lowPass", 2000, 0, 0.7071, 3000, -7.9317575826508255),
    ("highPass", 300, 0, 2, 200, -3.275395205613097),
    ("notch", 1000, 0, 5, 1100, -3.2027018875740243),
])
def test_biquad_model_matches_soundboard_design(kind, f0, g, q, f, swift_db):
    assert mixer.biquad_db(kind, f0, g, q, f, SR) == pytest.approx(swift_db, abs=1e-9)


def test_expected_gain_from_settings():
    s = {"volume": mixer.db_to_linear(-12), "boost": 2.0, "mute": False, "effects": []}
    db, why = mixer.expected_gain_db(s, None, SR)
    assert why is None and db == pytest.approx(-12 + 20 * math.log10(2))
    assert mixer.expected_gain_db({**s, "mute": True}, None, SR)[0] == -math.inf
    assert mixer.expected_gain_db({**s, "mutedUntil": time_apple(+60)}, None, SR)[0] == -math.inf
    assert mixer.expected_gain_db({**s, "mutedUntil": time_apple(-60)}, None, SR)[0] != -math.inf
    eq = {"id": "X", "name": "eq", "enabled": True, "kind": {"builtin": {"_0": "parametricEQ"}}, "params": {"preamp": -1},
          "bands": [{"enabled": True, "kind": "peak", "frequency": 997, "gain": 6, "q": 1}]}
    db, _ = mixer.expected_gain_db({"volume": 1, "boost": 1, "effects": [eq]}, 997.0, SR)
    assert db == pytest.approx(5.0, abs=1e-9)
    assert mixer.expected_gain_db({"volume": 1, "boost": 1, "effects": [eq]}, None, SR)[0] is None  # not a tone
    assert mixer.expected_gain_db({"volume": 1, "boost": 1, "effects": [{**eq, "enabled": False}]}, None, SR)[0] == 0
    lift = {**eq, "kind": {"builtin": {"_0": "lift"}}}
    db, why = mixer.expected_gain_db({"volume": 1, "boost": 1, "effects": [lift]}, 997.0, SR)
    assert db is None and "lift" in why


def time_apple(offset_s):
    import time
    return time.time() + offset_s - 978307200.0


def _sine(f, s, amp=0.1, phase=0.0):
    t = np.arange(int(s * SR)) / SR
    return amp * np.sin(2 * np.pi * f * t + phase)


@pytest.mark.parametrize("gain_db,delay", [(-6, 0), (-12, 37.4), (-20, 1203.25), (0, -250.6)])
def test_fit_gain_recovers_gain_and_fractional_lag(gain_db, delay):
    rng = np.random.default_rng(1)
    pre = _sine(1013.7, 1.6) + 0.02 * rng.standard_normal(int(1.6 * SR))  # tone + broadband so the lag is unique
    post = mixer.db_to_linear(gain_db) * mixer._frac_shift(pre, delay)
    m = mixer.fit_gain(pre, post, SR)
    assert m["gain_db"] == pytest.approx(gain_db, abs=0.01)
    assert m["lag_ms"] == pytest.approx(delay / SR * 1000, abs=0.01)
    assert m["r2"] > 0.99  # parabolic lag refinement leaves ~0.2 % residual on broadband; gain is unaffected


def test_fit_gain_pure_tone_any_subsample_lag_within_0_01_db():
    pre = _sine(997.3, 1.6)
    for d in (0.3, 0.5, 12.77):
        m = mixer.fit_gain(pre, 0.5 * mixer._frac_shift(pre, d), SR)
        assert m["gain_db"] == pytest.approx(20 * math.log10(0.5), abs=0.01)


def test_fit_gain_ignores_uncorrelated_audio_on_the_device():
    # BlackHole is shared: another session's tone on the POST device must not move the fitted gain.
    pre = _sine(1021.0, 1.6)
    other = _sine(700.0, 1.6, amp=0.2)
    m = mixer.fit_gain(pre, 0.25 * mixer._frac_shift(pre, 100) + other, SR)
    assert m["gain_db"] == pytest.approx(20 * math.log10(0.25), abs=0.05)
    assert m["r2"] < 0.5


def test_mute_verdict_needs_60_db_down():
    pre = _sine(1000.0, 1.6)
    rng = np.random.default_rng(2)
    floor = 1e-5 * rng.standard_normal(len(pre))  # -100 dBFS noise, no tone
    m = mixer.fit_gain(pre, floor, SR)
    assert mixer.verdict(-math.inf, m, 0.1)[0] == "verified"
    m = mixer.fit_gain(pre, 0.01 * pre + floor, SR)  # -40 dB leak
    assert mixer.verdict(-math.inf, m, 0.1)[0] == "mismatch"


def test_verdicts():
    m = {"gain_db": -12.05, "r2": 0.999}
    assert mixer.verdict(-12.0, m, 0.1) == ("verified", None)
    assert mixer.verdict(-6.0, m, 0.1)[0] == "mismatch"
    assert mixer.verdict(-6.0, {"gain_db": -12.0, "r2": 0.2}, 0.1)[0] == "unverifiable"
    assert mixer.verdict(None, m, 0.1)[0] == "unverifiable"


def test_broken_gain_mapping_is_a_mismatch():
    # The live test's mutation hook, offline: SoundBoard applies what earshot sent; a mapping 1 dB off is caught.
    pre = _sine(1000.0, 1.6)
    sent = mixer.db_to_linear(-12 + 1.0)  # what a broken mapping sends for a -12 dB request
    m = mixer.fit_gain(pre, sent * pre, SR)
    assert mixer.verdict(-12.0, m, mixer.VOLUME_TOL_DB)[0] == "mismatch"


def _state(**slot_over):
    slot = {"key": "com.x", "name": "X", "pids": [123], "audible": True, "commandable": True, "prePeak": 0.1,
            "postPeak": 0.1, "postRMS": 0.07, **slot_over}
    return {"permission": "granted", "processAudio": True, "slots": [slot]}, slot


def test_preconditions_give_unverifiable_reasons():
    st, slot = _state()
    assert mixer.preconditions(st, slot) is None
    assert "permission" in mixer.preconditions({**st, "permission": "denied"}, slot)
    assert "permission" in mixer.preconditions({**st, "permission": "unknown"}, slot)
    assert "audible" in mixer.preconditions(*_state(audible=False))
    assert "no slot" in mixer.preconditions(st, None)  # excluded / untapped sources have no slot
    assert "excluded" in mixer.preconditions(*_state(postPeak=None))
    assert "process" in mixer.preconditions(*_state(pids=[]))


def test_resolve_by_key_name_pid():
    st, _ = _state()
    assert mixer.resolve(st, "com.x")["key"] == "com.x"
    assert mixer.resolve(st, "x")["key"] == "com.x"
    assert mixer.resolve(st, "pid:123")["key"] == "com.x"
    with pytest.raises(EarshotError):
        mixer.resolve(st, "app:com.x")  # never guessed from earshot source syntax


def test_stationarity():
    assert mixer.stationarity_db(_sine(1000, 1.0)) < 0.01
    x = _sine(1000, 1.0)
    x[: len(x) // 4] *= 0.5
    assert mixer.stationarity_db(x) > 5


def test_mix_tools_are_registered_over_mcp():
    from mcp import ClientSession, StdioServerParameters, stdio_client

    async def go():
        p = StdioServerParameters(command=sys.executable, args=["-m", "earshot.server"], env=dict(os.environ))
        async with stdio_client(p) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                return {t.name for t in (await s.list_tools()).tools}
    assert {"mix_state", "mix_set", "mix_effect"} <= asyncio.run(go())


def test_requested_db_replaces_stored_gain_so_mapping_errors_show():
    """A dB -> linear mapping bug stores the wrong volume; checking against the request (not the store) exposes it."""
    stored = {"volume": mixer.volume_from_db(-11.0), "boost": 1}  # the request was -12 dB, 1 dB went missing
    assert abs(mixer.expected_gain_db(stored, None, SR)[0] - -11.0) < 1e-6
    assert mixer.expected_gain_db(stored, None, SR, requested={"volume_db": -12.0, "boost_db": None})[0] == -12.0
    assert abs(mixer.expected_gain_db({"volume": 1, "boost": 2}, None, SR, requested={"boost_db": 3.0})[0] - 3.0) < 1e-9


def test_post_device_output_volume_is_part_of_the_expected_gain():
    """Loopback Audio 4 sits at -7.476 dB (scalar 0.65): the HAL applies it before the POST capture."""
    assert mixer.device_gain_db({"name": "Loopback Audio 4", "outputVolumeDB": -7.476}) == -7.476
    assert mixer.device_gain_db({"name": "BlackHole 16ch"}) == 0.0  # field absent: no volume control
    assert mixer.device_gain_db({"outputVolumeDB": -3.0, "outputMuted": True}) == -float("inf")
    exp, _ = mixer.expected_gain_db({"volume": 1, "boost": 1}, None, SR)
    assert abs(exp + mixer.device_gain_db({"outputVolumeDB": -7.476}) - -7.476) < 1e-9


def test_prune_clips_bounds_age_and_size_and_keeps_recent(tmp_path, monkeypatch):
    import os
    from earshot import core
    monkeypatch.setattr(core, "CLIP_DIR", tmp_path)
    now = 1_000_000.0

    def clip(name, age_s, mb):
        w = tmp_path / f"clp_{name}.wav"
        w.write_bytes(b"\0" * int(mb * 1e6))
        (tmp_path / f"clp_{name}.json").write_text("{}")
        os.utime(w, (now - age_s, now - age_s))
    clip("old", 30 * 3600, 1)      # older than 24 h: goes
    clip("mid1", 5 * 3600, 2)      # oldest under the age limit: goes for size
    clip("mid2", 4 * 3600, 2)
    clip("fresh", 60, 3)           # younger than 10 min: kept even though the store is over the limit
    r = core.prune_clips(max_age_h=24, max_mb=5.5, now=now)  # 8 MB -> drop old (age), mid1 (size) -> 5 MB
    left = sorted(p.stem for p in tmp_path.glob("clp_*.wav"))
    assert left == ["clp_fresh", "clp_mid2"], left
    assert not (tmp_path / "clp_old.json").exists() and r["removed"] == 2
    assert core.prune_clips(max_age_h=0, max_mb=0, now=now)["removed"] == 0  # both limits off: nothing goes
