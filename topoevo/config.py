"""Portable filesystem configuration for TopoEvo."""
from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name, "").strip()
    return Path(value).expanduser().resolve() if value else default.resolve()


DATA_ROOT = _env_path("TOPOEVO_DATA_ROOT", PROJECT_ROOT / "data")
OUTPUT_ROOT = _env_path("TOPOEVO_OUTPUT_ROOT", PROJECT_ROOT / "outputs")


def dataset_dir(name: str) -> Path:
    """Resolve a dataset directory from a dataset-specific or shared setting."""
    env_name = f"TOPOEVO_{name.upper()}_DATA_DIR"
    return _env_path(env_name, DATA_ROOT / name)

