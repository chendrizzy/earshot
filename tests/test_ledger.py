"""judgment ledger: predict before the owner speaks, record the verdict, report agreement, replay metrics."""
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, sosfilt

from earshot import ledger

SR = 48000

def _noise(path, shelf_db=0.0, seed=1):
    """3 s stereo pink-ish noise; shelf_db lifts everything above 8 kHz by that much."""
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.standard_normal((3 * SR, 2)), axis=0) * 0.0005
    x = sosfilt(butter(2, 20, "highpass", fs=SR, output="sos"), x, axis=0)
    x += rng.standard_normal((3 * SR, 2)) * 0.01
    if shelf_db:
        hi = sosfilt(butter(4, 8000, "highpass", fs=SR, output="sos"), x, axis=0)
        x = x + hi * (10 ** (shelf_db / 20) - 1)
    sf.write(path, x.astype(np.float32), SR, subtype="FLOAT")
    return str(path)


@pytest.fixture
def led(tmp_path, monkeypatch):
    monkeypatch.setenv("EARSHOT_LEDGER", str(tmp_path / "judgments.jsonl"))
    return tmp_path


def test_predict_reads_air_from_metrics(led):
    a, b = _noise(led / "a.wav"), _noise(led / "b.wav", shelf_db=3)
    p = ledger.predict(a, b)
    assert p["calls"]["air"]["more"] == "b"
    assert p["calls"]["air"]["db"] > 0.5
    assert p["preference"] is None  # taste is not measured: no guess
    assert p["pair_id"] and len(p["sha256"]["a"]) == 64


def test_predict_then_record_is_blind_and_scored(led):
    a, b = _noise(led / "a.wav"), _noise(led / "b.wav", shelf_db=3)
    ledger.predict(a, b)
    r = ledger.record(a, b, owner_words="B is airier", calls={"air": "b"}, preference="b", context="unit")
    assert r["blind"] is True
    rep = ledger.report()
    assert rep["blind"]["words"]["air"] == {"agree": 1, "total": 1, "rate": 1.0}
    assert rep["retro"]["words"] == {}


def test_record_without_prediction_is_retro_not_blind(led):
    a, b = _noise(led / "a.wav"), _noise(led / "b.wav", shelf_db=3)
    r = ledger.record(a, b, owner_words="A is airier", calls={"air": "a"}, preference="a")
    assert r["blind"] is False
    rep = ledger.report()
    assert rep["blind"]["verdicts"] == 0
    assert rep["retro"]["words"]["air"] == {"agree": 0, "total": 1, "rate": 0.0}


def test_prediction_for_other_pair_does_not_count(led):
    a, b, c = (_noise(led / f"{n}.wav", shelf_db=s, seed=i) for i, (n, s) in enumerate((("a", 0), ("b", 3), ("c", -3))))
    ledger.predict(a, c)
    assert ledger.record(a, b, owner_words="x", calls={"air": "b"})["blind"] is False


def test_record_rejects_bad_input(led):
    a, b = _noise(led / "a.wav"), _noise(led / "b.wav", shelf_db=3)
    with pytest.raises(ValueError):
        ledger.record(a, b, owner_words="x", calls={"air": "left"})
    with pytest.raises(ValueError):
        ledger.record(a, b, owner_words="x", preference="maybe")
    assert not Path(ledger.path()).exists() or ledger.report()["verdicts"] == 0


def test_replay_reproduces_stored_metrics_and_catches_a_changed_file(led):
    a, b = _noise(led / "a.wav"), _noise(led / "b.wav", shelf_db=3)
    ledger.record(a, b, owner_words="B airier", calls={"air": "b"})
    rep = ledger.replay()
    assert rep["checked"] == 1 and rep["mismatches"] == []
    _noise(led / "b.wav", shelf_db=6)  # the file changed after the verdict
    rep = ledger.replay()
    assert rep["mismatches"] and rep["mismatches"][0]["reason"].startswith("sha256")


def test_ledger_lines_are_json(led):
    a, b = _noise(led / "a.wav"), _noise(led / "b.wav", shelf_db=3)
    ledger.predict(a, b)
    ledger.record(a, b, owner_words="B airier", calls={"air": "b"}, context={"round": 1})
    kinds = [json.loads(line)["kind"] for line in Path(ledger.path()).read_text().splitlines()]
    assert kinds == ["prediction", "verdict"]


def test_judgment_ledger_over_mcp(led):
    import asyncio
    from test_mcp import _call, _text
    a, b = _noise(led / "a.wav"), _noise(led / "b.wav", shelf_db=3)

    async def steps(s):
        p = _text(await s.call_tool("judgment_ledger", {"action": "predict", "a": a, "b": b}))
        r = _text(await s.call_tool("judgment_ledger", {"action": "record", "a": a, "b": b, "owner_words": "B airier",
                                                         "calls": {"airy": "b"}, "preference": "b"}))
        rep = _text(await s.call_tool("judgment_ledger", {"action": "report"}))
        bad = _text(await s.call_tool("judgment_ledger", {"action": "nope"}))
        return p, r, rep, bad

    p, r, rep, bad = asyncio.run(_call(steps))
    assert p["ok"] and p["calls"]["air"]["more"] == "b"
    assert r["ok"] and r["blind"] is True
    assert rep["blind"]["words"]["air"]["rate"] == 1.0
    assert bad["ok"] is False


def test_prediction_after_a_verdict_never_makes_a_later_verdict_blind(led):
    a, b = _noise(led / "a.wav"), _noise(led / "b.wav", shelf_db=3)
    assert ledger.record(a, b, owner_words="B airier", calls={"air": "b"})["blind"] is False
    ledger.predict(a, b)  # made after the owner spoke on this pair
    assert ledger.record(a, b, owner_words="B airier", calls={"air": "b"})["blind"] is False
    assert ledger.report()["blind"]["verdicts"] == 0


def test_empty_verdict_is_refused(led):
    a, b = _noise(led / "a.wav"), _noise(led / "b.wav", shelf_db=3)
    with pytest.raises(ValueError):
        ledger.record(a, b, owner_words="")
    assert not Path(ledger.path()).exists()


def test_corrupt_line_is_reported_not_fatal(led):
    a, b = _noise(led / "a.wav"), _noise(led / "b.wav", shelf_db=3)
    ledger.record(a, b, owner_words="B airier", calls={"air": "b"})
    with open(ledger.path(), "a") as fh:
        fh.write('{"kind": "verdict", "trunc')  # a crash mid-write: no newline
    ledger.record(a, b, owner_words="B airier again", calls={"air": "b"})
    rep = ledger.report()
    assert rep["verdicts"] == 2 and rep["corrupt_lines"] == [2]


def test_replay_reports_a_missing_file_and_checks_the_rest(led):
    a, b, c = (_noise(led / f"{n}.wav", shelf_db=s, seed=i) for i, (n, s) in enumerate((("a", 0), ("b", 3), ("c", -3))))
    ledger.record(a, b, owner_words="x", calls={"air": "b"})
    ledger.record(a, c, owner_words="y", calls={"air": "a"})
    Path(b).unlink()
    rep = ledger.replay()
    assert rep["checked"] == 2 and len(rep["mismatches"]) == 1
    assert rep["mismatches"][0]["reason"].startswith("file missing")
