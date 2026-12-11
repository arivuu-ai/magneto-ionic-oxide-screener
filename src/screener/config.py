"""Paths and threshold loading."""
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(relpath: str) -> dict:
    with open(ROOT / relpath) as fh:
        return yaml.safe_load(fh)


def working_ion(th: dict) -> dict:
    """Symbol and settings of the working ion selected in the thresholds file."""
    w = th["working_ion"]
    return {"symbol": w["symbol"], **w["ions"][w["symbol"]]}


def thresholds() -> dict:
    return load_yaml("config/thresholds.yaml")


SCREEN_ONLY_SECTIONS = ("stage0", "screen")


def calibration_config_hash(th: dict | None = None) -> str:
    """Hash of every threshold the calibration reads.

    Screening-only sections are left out, so tuning the host filter or the
    candidate list does not invalidate a passed calibration.
    """
    th = thresholds() if th is None else th
    core = {k: v for k, v in th.items() if k not in SCREEN_ONLY_SECTIONS}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:16]
