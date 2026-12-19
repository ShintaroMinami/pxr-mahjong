"""pxr_mahjong.util and pxr_mahjong.paths on fixed inputs: TOML settings with overrides, process caps, data paths and
the model registry's md5 check."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import pytest

from pxr_mahjong import paths
from pxr_mahjong.util import mp
from pxr_mahjong.util.config import args_config, parse_args


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--ledger", action="store_true")
    return ap


def test_config_files(tmp_path) -> None:
    """A TOML file's values, the command line's over them; an unknown key, a value off the choices or a missing
    required one stop."""
    f = tmp_path / "run.toml"
    f.write_text('out = "runs/x"\nworkers = 2\ndevice = "cuda"\nledger = true\n')
    a = parse_args(parser(), ["--config", str(f), "--workers", "8"])
    assert (a.out, a.workers, a.device, a.ledger) == (Path("runs/x"), 8, "cuda", True)
    assert args_config(a) == str(f) and not hasattr(a, "config")
    b = parse_args(parser(), ["--out", "y"])
    assert (b.out, b.workers, b.ledger, args_config(b)) == (Path("y"), 4, False, None) and "config" not in vars(b)
    for i, text in enumerate(("wokers = 2\n", 'device = "tpu"\n')):
        (tmp_path / f"bad{i}.toml").write_text(text)
        with pytest.raises(SystemExit):
            parse_args(parser(), ["--config", str(tmp_path / f"bad{i}.toml"), "--out", "x"])
    with pytest.raises(SystemExit):
        parse_args(parser(), [])


def test_process_caps(monkeypatch, tmp_path) -> None:
    """The CPU quota from cgroup v2 / v1, the Mac's cap, the quota elsewhere, check_procs."""
    (tmp_path / "cpu.max").write_text("2720000 100000\n")
    assert mp.cpu_quota(tmp_path) == pytest.approx(27.2)
    v1 = tmp_path / "v1"
    (v1 / "cpu").mkdir(parents=True)
    (v1 / "cpu" / "cpu.cfs_quota_us").write_text("400000\n")
    (v1 / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    assert mp.cpu_quota(v1) == 4.0
    (tmp_path / "unlimited").mkdir()
    (tmp_path / "unlimited" / "cpu.max").write_text("max 100000\n")
    assert mp.cpu_quota(tmp_path / "unlimited") >= 1
    monkeypatch.setattr(mp, "cpu_quota", lambda: 27.2)
    monkeypatch.setattr(mp.sys, "platform", "linux")
    assert mp.max_procs() == 27
    monkeypatch.setattr(mp.sys, "platform", "darwin")
    assert mp.max_procs() == mp.MAC_MAX_PROCS == 6
    mp.check_procs(6)
    with pytest.raises(SystemExit):
        mp.check_procs(7)
    mp.check_procs(7, cap=9)


def test_resolve_from_pxr_root(monkeypatch, tmp_path) -> None:
    assert paths.resolve("/abs/x") == Path("/abs/x") and paths.resolve("runs/x") == paths.ROOT / "runs/x"
    monkeypatch.setenv("PXR_ROOT", str(tmp_path))
    try:
        p = importlib.reload(paths)
        assert p.ROOT == tmp_path.resolve() and p.resolve("runs/x") == tmp_path.resolve() / "runs/x"
    finally:
        monkeypatch.delenv("PXR_ROOT")
        importlib.reload(paths)


@pytest.fixture
def registry(tmp_path, monkeypatch) -> Path:
    root, man = tmp_path / "models", tmp_path / "params" / "models.json"  # a manifest's files: models/ beside params/
    root.mkdir()
    man.parent.mkdir()
    w = root / "m.pt"
    w.write_bytes(b"weights")
    man.write_text(json.dumps({"models": [{"name": "m", "path": "m.pt", "size": 7,
                                           "md5": hashlib.md5(b"weights").hexdigest()}]}))
    monkeypatch.setattr(paths, "OVERRIDE", None)
    monkeypatch.setattr(paths, "MANIFESTS", (man,))
    return w


def test_names_and_paths(registry, tmp_path, monkeypatch) -> None:
    """A registered name, a relative and an absolute path; an unknown name stops; PXR_MODELS holds every file."""
    assert paths.checkpoint("m") == registry == paths.model_path("m")
    assert paths.checkpoint("runs/x/best.pt") == paths.resolve("runs/x/best.pt")
    assert paths.checkpoint("/abs/x.pt") == Path("/abs/x.pt")
    with pytest.raises(KeyError):
        paths.checkpoint("no_such_model")
    flat = tmp_path / "flat"
    monkeypatch.setattr(paths, "OVERRIDE", str(flat))
    monkeypatch.setattr(paths, "MODELS", flat)
    assert paths.model_path("m", verify=False) == flat / "m.pt"


def test_download_by_url(tmp_path, monkeypatch) -> None:
    """A missing file with a url is fetched (through .part, size and md5 checked); a wrong one is not put in place; the
    package's catalogue keeps its files in the cache folder (or PXR_MODELS)."""
    src, man = tmp_path / "release.pt", tmp_path / "pub" / "params" / "models.json"
    src.write_bytes(b"weights")
    man.parent.mkdir(parents=True)
    entry = {"path": "m.pt", "size": 7, "md5": hashlib.md5(b"weights").hexdigest(), "url": src.as_uri()}
    man.write_text(json.dumps({"models": [{"name": "m", **entry}, {"name": "bad", **entry, "path": "bad.pt",
                                                                   "md5": "0" * 32}]}))
    monkeypatch.setattr(paths, "OVERRIDE", None)
    monkeypatch.setattr(paths, "MANIFESTS", (man,))
    got = paths.model_path("m")
    assert got == tmp_path / "pub" / "models" / "m.pt" and got.read_bytes() == b"weights"
    with pytest.raises(ValueError, match="md5"):
        paths.model_path("bad")
    assert not (tmp_path / "pub" / "models" / "bad.pt").exists()
    assert paths.models_dir(paths.CATALOGUE) == paths.MODELS and paths.CATALOGUE.parent == Path(paths.__file__).parent


def test_a_changed_or_missing_file_stops(registry) -> None:
    registry.write_bytes(b"weightZ")                       # same size, other bytes
    with pytest.raises(ValueError, match="not the registered"):
        paths.checkpoint("m")
    assert paths.checkpoint("m", verify=False) == registry
    registry.rename(registry.with_suffix(".moved"))
    with pytest.raises(FileNotFoundError):
        paths.checkpoint("m")
