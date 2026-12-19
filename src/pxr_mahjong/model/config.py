"""Model architectures: the constructor arguments, from a TOML file or a checkpoint's "config"."""
from __future__ import annotations

import tomllib
from pathlib import Path

from pxr_mahjong.paths import REPO, SOURCE, resolve


def load_model_config(path: str | Path) -> dict:
    """A model's constructor arguments from a TOML file (a relative path not found is taken from the repository in a
    source checkout, else from paths.ROOT)."""
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = REPO / p if SOURCE else resolve(p)
    return tomllib.loads(p.read_text())


def run_model_config(model: str | Path | None, saved: dict | None) -> dict:
    """The checkpoint's saved config if any (a given model file must equal it), else the model file's config."""
    if saved is None:
        if not model:
            raise ValueError("a new model needs its architecture file (--model <file>.toml)")
        return load_model_config(model)
    if model and load_model_config(model) != saved:
        raise ValueError(f"--model {model} differs from the checkpoint's config {saved}")
    return saved
