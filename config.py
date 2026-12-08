"""Configuration loading and small path helpers."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path) if path else REPO / "config" / "config.yaml"
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    for key, rel in cfg["paths"].items():
        p = Path(rel)
        cfg["paths"][key] = p if p.is_absolute() else REPO / p
    Path(cfg["paths"]["processed"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["results"]).mkdir(parents=True, exist_ok=True)
    return cfg


def rng(cfg: dict, offset: int = 0) -> np.random.Generator:
    """Reproducible generator; `offset` gives independent streams per analysis."""
    return np.random.default_rng(cfg["seed"] + offset)


def out(cfg: dict, name: str) -> Path:
    return Path(cfg["paths"]["results"]) / name


def processed(cfg: dict, name: str) -> Path:
    return Path(cfg["paths"]["processed"]) / name
