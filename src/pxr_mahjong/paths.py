"""Paths of the registered weights and of relative data.

The package's catalogue `models.json` registers the published weights (its "default" is the one a player takes when
none is given), stored in the cache folder (CACHE:
$XDG_CACHE_HOME/pxr-mahjong/models, else ~/.cache/pxr-mahjong/models) and fetched from their "url" the first time a
missing one is asked for by name.  In a source checkout of the repository the manifests `X/params/models.json` of its
direct subdirectories register more weights, stored in `X/models/`.  With PXR_MODELS set, every registered file is
looked up there instead.  Relative data paths are opened from PXR_ROOT if set, else from the repository in a source
checkout, else from the current directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import urllib.request
from functools import cache
from pathlib import Path

PKG = Path(__file__).resolve().parent                            # the package: src/pxr_mahjong in a checkout
REPO = PKG.parents[1]                                            # the repository, in a source checkout


def _source_checkout() -> bool:
    """Whether the package runs from a source checkout (src/pxr_mahjong of the pxr-mahjong repository)."""
    meta = REPO / "pyproject.toml"
    return PKG.parent.name == "src" and meta.is_file() and 'name = "pxr-mahjong"' in meta.read_text()


SOURCE = _source_checkout()
ROOT = Path(os.environ.get("PXR_ROOT") or (REPO if SOURCE else Path.cwd())).expanduser().resolve()
OVERRIDE = os.environ.get("PXR_MODELS")                          # one directory holding every registered file
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache").expanduser() / "pxr-mahjong" / "models"
MODELS = Path(OVERRIDE or CACHE).expanduser().resolve()
CATALOGUE = PKG / "models.json"                                  # the published weights
MANIFESTS = (CATALOGUE, *(sorted(REPO.glob("*/params/models.json")) if SOURCE else ()))


def models_dir(manifest: Path) -> Path:
    """Where a manifest's weights are stored: PXR_MODELS if set, else the cache for the package's catalogue and the
    models/ beside its params/ for the others."""
    return MODELS if OVERRIDE or manifest == CATALOGUE else manifest.parent.parent / "models"


def resolve(path: str | Path) -> Path:
    """A data path as given if absolute, else under ROOT."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def default_model() -> str:
    """The name of the published weights a player takes when none is given (the catalogue's "default")."""
    return json.loads(CATALOGUE.read_text())["default"]


def models() -> dict[str, dict]:
    """The registered models: {name: entry (path under dir, md5, size, url if published, ...; dir: models_dir of its
    manifest)}."""
    out = {}
    for m in MANIFESTS:
        if m.exists():
            for e in json.loads(m.read_text())["models"]:
                if e["name"] in out:
                    raise ValueError(f"{m}: model {e['name']!r} registered twice")
                out[e["name"]] = {**e, "dir": str(models_dir(m))}
    return out


def _hash(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


@cache
def _md5(path: Path, size: int, mtime: float) -> str:
    return _hash(path)


def download(url: str, path: Path, size: int, md5: str) -> None:
    """Fetch url into path through `<path>.part`, put in place only when its size and md5 are the given ones."""
    part = path.with_name(path.name + ".part")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} to {path}", file=sys.stderr)
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 22)
    got = (part.stat().st_size, _hash(part))
    if got != (size, md5):
        raise ValueError(f"{url}: got size {got[0]}, md5 {got[1]}; the catalogue: size {size}, md5 {md5} (left in "
                         f"{part})")
    os.replace(part, path)


def model_path(name: str, verify: bool = True) -> Path:
    """The weights file of a registered model, its size and md5 checked if verify; a missing file with a url is
    downloaded first."""
    reg = models()
    if name not in reg:
        raise KeyError(f"no registered model {name!r} (registered: {sorted(reg)})")
    e = reg[name]
    path = Path(e["dir"]) / e["path"]
    if not verify:
        return path
    if not path.exists():
        if not e.get("url"):
            raise FileNotFoundError(f"{path}: registered model {name!r} missing (put the file in {e['dir']}, or set "
                                    f"PXR_MODELS to its folder)")
        download(e["url"], path, e["size"], e["md5"])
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
