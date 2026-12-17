"""Local dataset configuration."""

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PATHS_FILE = PROJECT_ROOT / "configs" / "paths.yaml"


def get_data_root() -> Path:
    """Resolve the environment override or the private YAML setting."""
    value = os.getenv("LORDOSIS_DATA_ROOT")
    if not value and PATHS_FILE.is_file():
        settings = yaml.safe_load(PATHS_FILE.read_text(encoding="utf-8"))
        if isinstance(settings, dict):
            value = settings.get("data_root")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Set LORDOSIS_DATA_ROOT or data_root in configs/paths.yaml")

    root = (PROJECT_ROOT / Path(value).expanduser()).resolve()
    if not root.is_dir():
        raise FileNotFoundError("The configured data root is not a directory")
    return root
