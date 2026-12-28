from earshot import paths


def test_resolve_helper_uses_environment_override(tmp_path, monkeypatch):
    override = tmp_path / "custom-helper"
    repository_helper = tmp_path / "repository-helper"
    monkeypatch.setenv("EARSHOT_HELPER_PATH", str(override))
    monkeypatch.setattr(paths.shutil, "which", lambda _: None)

    assert paths.resolve_helper("EARSHOT_HELPER_PATH", "helper", repository_helper) == override


def test_resolve_helper_prefers_repository_binary(tmp_path, monkeypatch):
    repository_helper = tmp_path / "repository-helper"
    repository_helper.write_text("helper")
    monkeypatch.delenv("EARSHOT_HELPER_PATH", raising=False)
    monkeypatch.setattr(paths.shutil, "which", lambda _: "/usr/local/bin/helper")

    assert paths.resolve_helper("EARSHOT_HELPER_PATH", "helper", repository_helper) == repository_helper


def test_resolve_helper_finds_installed_binary(tmp_path, monkeypatch):
    repository_helper = tmp_path / "missing-repository-helper"
    installed_helper = tmp_path / "installed-helper"
    installed_helper.write_text("helper")
    monkeypatch.delenv("EARSHOT_HELPER_PATH", raising=False)
    monkeypatch.setattr(paths.shutil, "which", lambda _: str(installed_helper))

    assert paths.resolve_helper("EARSHOT_HELPER_PATH", "helper", repository_helper) == installed_helper


def test_resolve_helper_keeps_expected_path_when_missing(tmp_path, monkeypatch):
    repository_helper = tmp_path / "missing-repository-helper"
    monkeypatch.delenv("EARSHOT_HELPER_PATH", raising=False)
    monkeypatch.setattr(paths.shutil, "which", lambda _: None)

    assert paths.resolve_helper("EARSHOT_HELPER_PATH", "helper", repository_helper) == repository_helper
