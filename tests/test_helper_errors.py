"""Capture helper failures must say what the user should do."""
import subprocess

import pytest

from earshot import core


def test_helper_timeout_names_the_permission_prompt(monkeypatch, tmp_path):
    helper = tmp_path / "earshot-capture"
    helper.write_bytes(b"")
    monkeypatch.setattr(core, "HELPER", helper)

    def boom(*_a, **_k):
        raise subprocess.TimeoutExpired(cmd=[str(helper)], timeout=35)

    monkeypatch.setattr(core.subprocess, "run", boom)
    with pytest.raises(core.EarshotError, match="System Audio Recording"):
        core._helper("record", timeout=35)


def test_helper_empty_failure_names_the_permission_prompt(monkeypatch, tmp_path):
    helper = tmp_path / "earshot-capture"
    helper.write_bytes(b"")
    monkeypatch.setattr(core, "HELPER", helper)

    class Done:
        stdout = ""
        stderr = ""

    monkeypatch.setattr(core.subprocess, "run", lambda *_a, **_k: Done())
    with pytest.raises(core.EarshotError, match="gave no reason"):
        core._helper("record", timeout=35)
