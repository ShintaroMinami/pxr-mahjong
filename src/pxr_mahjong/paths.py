"""Paths of the registered weights and of relative data (from PXR_ROOT, else the repository).

A manifest `X/params/models.json` registers weights stored in `X/models/`: the repository's own (`params/models.json`
and `models/`) and those of its direct subdirectories.  With PXR_MODELS set, every registered file is looked up there
instead."""
from __future__ import annotations

import hashlib
import json
import os
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]                       # src/pxr_mahjong/paths.py
ROOT = Path(os.environ.get("PXR_ROOT") or REPO).expanduser().resolve()    # relative data paths are opened from here
PARAMS = REPO / "params"
OVERRIDE = os.environ.get("PXR_MODELS")                          # one directory holding every registered file
MODELS = Path(OVERRIDE or REPO / "models").expanduser().resolve()
MANIFESTS = (PARAMS / "models.json", *sorted(REPO.glob("*/params/models.json")))     # and the subdirectories' manifests


def models_dir(manifest: Path) -> Path:
    """Where a manifest's weights are stored: PXR_MODELS if set, else the models/ beside its params/."""
    return MODELS if OVERRIDE else manifest.parent.parent / "models"


def resolve(path: str | Path) -> Path:
    """A data path as given if absolute, else under ROOT."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def models() -> dict[str, dict]:
    """The registered models: {name: entry (path under dir, md5, size, ...; dir: models_dir of its manifest)}."""
    out = {}
    for m in MANIFESTS:
        if m.exists():
            for e in json.loads(m.read_text())["models"]:
                if e["name"] in out:
                    raise ValueError(f"{m}: model {e['name']!r} registered twice")
                out[e["name"]] = {**e, "dir": str(models_dir(m))}
    return out


@cache
def _md5(path: Path, size: int, mtime: float) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def model_path(name: str, verify: bool = True) -> Path:
    """The weights file of a registered model, its size and md5 checked if verify."""
    reg = models()
    if name not in reg:
        raise KeyError(f"no registered model {name!r} (registered: {sorted(reg)})")
    e = reg[name]
    path = Path(e["dir"]) / e["path"]
    if not verify:
        return path
    if not path.exists():
        raise FileNotFoundError(f"{path}: registered model {name!r} missing (put it in {e['dir']}, or set PXR_MODELS)")
    st = path.stat()
    got = _md5(path, st.st_size, st.st_mtime)
    if st.st_size != e["size"] or got != e["md5"]:
        raise ValueError(f"{path}: not the registered {name!r} (md5 {got}, size {st.st_size}; the manifest: "
                         f"md5 {e['md5']}, size {e['size']})")
    return path


def checkpoint(ref: str | Path, verify: bool = True) -> Path:
    """A checkpoint to open: a registered model's name (model_path) or a path (resolve)."""
    if isinstance(ref, str) and "/" not in ref and not ref.endswith((".pt", ".pth")):     # a name, not a file
        return model_path(ref, verify)
    return resolve(ref)
