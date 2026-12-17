"""Exercise configuration using synthetic folders only."""

from pathlib import Path

import pytest

from lordosis import config


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate local settings from the real dataset."""
    path = tmp_path / "paths.yaml"
    monkeypatch.delenv("LORDOSIS_DATA_ROOT", raising=False)
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "PATHS_FILE", path)
    return path


def test_yaml_relative_to_project(paths: Path) -> None:
    folder = paths.parent / "sample data"
    folder.mkdir()
    paths.write_text("data_root: sample data", encoding="utf-8")
    assert config.get_data_root() == folder


def test_override(paths: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths.write_text("data_root: missing", encoding="utf-8")
    monkeypatch.setenv("LORDOSIS_DATA_ROOT", str(paths.parent))
    assert config.get_data_root() == paths.parent


def test_missing_configuration(paths: Path) -> None:
    with pytest.raises(ValueError, match="LORDOSIS_DATA_ROOT"):
        config.get_data_root()


def test_file_is_not_a_directory(paths: Path) -> None:
    paths.write_text("data_root: paths.yaml", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        config.get_data_root()
