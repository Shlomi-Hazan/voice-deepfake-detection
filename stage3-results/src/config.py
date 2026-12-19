"""Central path configuration (no absolute paths in code).

Resolution order for each setting:
  1. environment variable            (DATA_DIR, SPLITS_DIR, OUTPUT_DIR, FROZEN_ASSIGNMENTS_DIR)
  2. stage3-results/configs/paths.local.yaml   (git-ignored; copy of paths.example.yaml)
  3. built-in default (SPLITS_DIR and OUTPUT_DIR only; DATA_DIR has no default)

DATA_DIR is the folder that contains ASVspoof5/, CodecFake/, M-AILABS/, ... and
_integration/ (the "Recordings" folder, or its copy downloaded from the private
shared drive). ``audio_path`` values in the split CSVs are relative to DATA_DIR.
The experiment code only READS from DATA_DIR; every output goes to OUTPUT_DIR.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_CONFIG = REPO_ROOT / "stage3-results" / "configs" / "paths.local.yaml"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "stage1-review" / "results" / "_local"  # git-ignored
SPLITS_SUBPATH = Path("_integration/experiments/stage1_m0/splits")


def _from_local_yaml(key: str):
    if not LOCAL_CONFIG.is_file():
        return None
    try:
        import yaml  # optional dependency
    except ImportError:
        return None
    data = yaml.safe_load(LOCAL_CONFIG.read_text(encoding="utf-8")) or {}
    return data.get(key)


def _setting(key: str):
    return os.environ.get(key) or _from_local_yaml(key)


def get_data_dir() -> Path:
    value = _setting("DATA_DIR")
    if not value:
        raise RuntimeError(
            "DATA_DIR is not set. Set the environment variable (export DATA_DIR=/path/to/Recordings) "
            "or create stage3-results/configs/paths.local.yaml from paths.example.yaml."
        )
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"DATA_DIR does not exist or is not a directory: {path}")
    return path


def get_splits_dir() -> Path:
    value = _setting("SPLITS_DIR")
    path = Path(value).expanduser().resolve() if value else get_data_dir() / SPLITS_SUBPATH
    if not path.is_dir():
        raise FileNotFoundError(f"Splits directory not found: {path} (set SPLITS_DIR or check DATA_DIR)")
    return path


def get_output_dir() -> Path:
    value = _setting("OUTPUT_DIR")
    path = Path(value).expanduser().resolve() if value else DEFAULT_OUTPUT_DIR
    data_dir = _setting("DATA_DIR")
    if data_dir and Path(data_dir).expanduser().resolve() in (path, *path.parents):
        raise ValueError("OUTPUT_DIR must not be inside DATA_DIR: research data is read-only.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_frozen_assignments_dir():
    """Folder with the frozen per-clip fold-assignment files (FROZEN_ASSIGNMENTS_DIR), or None.

    The files are per-clip, so they are never committed. The folder must be outside DATA_DIR
    (the research data stays read-only) and outside this repository.
    """
    value = _setting("FROZEN_ASSIGNMENTS_DIR")
    if not value:
        return None
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"FROZEN_ASSIGNMENTS_DIR is not a directory: {path}")
    data_dir = _setting("DATA_DIR")
    if data_dir and Path(data_dir).expanduser().resolve() in (path, *path.parents):
        raise ValueError("FROZEN_ASSIGNMENTS_DIR must not be inside DATA_DIR.")
    if REPO_ROOT in (path, *path.parents):
        raise ValueError("FROZEN_ASSIGNMENTS_DIR must be outside the repository (per-clip data).")
    return path
