"""pxr_mahjong.util and pxr_mahjong.paths: TOML settings with overrides, process caps, log lines, data paths and the
model registry."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
from pathlib import Path

import pytest

from pxr_mahjong import paths
from pxr_mahjong.util import mp, progress
from pxr_mahjong.util.config import args_config, parse_args


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--ledger", action="store_true")
    return ap


def test_file_then_command_line(tmp_path) -> None:
    f = tmp_path / "run.toml"
    f.write_text('out = "runs/x"\nworkers = 2\ndevice = "cuda"\nledger = true\n')
    a = parse_args(parser(), ["--config", str(f), "--workers", "8"])
    assert (a.out, a.workers, a.device, a.ledger) == (Path("runs/x"), 8, "cuda", True)
    assert args_config(a) == str(f) and not hasattr(a, "config")
    b = parse_args(parser(), ["--out", "y"])
    assert (b.out, b.workers, b.ledger, args_config(b)) == (Path("y"), 4, False, None) and "config" not in vars(b)


@pytest.mark.parametrize("text", ["wokers = 2\n", 'device = "tpu"\n'])
def test_bad_files(tmp_path, text) -> None:
    f = tmp_path / "bad.toml"
    f.write_text(text)
    with pytest.raises(SystemExit):                       # an unknown key, a value off the choices
        parse_args(parser(), ["--config", str(f), "--out", "x"])


def test_required_without_file() -> None:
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


def test_log_line(tmp_path, capsys) -> None:
    line = progress.log_line("hello", tmp_path / "run.log")
    progress.log_line("again", tmp_path / "run.log")
    assert re.fullmatch(r"\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\] hello", line)
    rows = (tmp_path / "run.log").read_text().splitlines()
    assert [r.split("] ", 1)[1] for r in rows] == ["hello", "again"]
    assert capsys.readouterr().out.splitlines() == rows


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
    root, man = tmp_path / "models", tmp_path / "models.json"
    root.mkdir()
    w = root / "m.pt"
    w.write_bytes(b"weights")
    man.write_text(json.dumps({"models": [{"name": "m", "path": "m.pt", "size": 7,
                                           "md5": hashlib.md5(b"weights").hexdigest()}]}))
    monkeypatch.setattr(paths, "MODELS", root)
    monkeypatch.setattr(paths, "MANIFESTS", (man,))
    return w


def test_names_and_paths(registry) -> None:
    assert paths.checkpoint("m") == registry == paths.model_path("m")
    assert paths.checkpoint("runs/x/best.pt") == paths.resolve("runs/x/best.pt")
    assert paths.checkpoint("/abs/x.pt") == Path("/abs/x.pt")
    with pytest.raises(KeyError):
        paths.checkpoint("no_such_model")


def test_a_changed_or_missing_file_stops(registry) -> None:
    registry.write_bytes(b"weightZ")                       # same size, other bytes
    with pytest.raises(ValueError, match="not the registered"):
        paths.checkpoint("m")
    assert paths.checkpoint("m", verify=False) == registry
    registry.rename(registry.with_suffix(".moved"))
    with pytest.raises(FileNotFoundError):
        paths.checkpoint("m")


def test_the_manifest() -> None:
    reg = paths.models()
    for e in reg.values():
        assert {"name", "path", "md5", "size"} <= set(e) and re.fullmatch(r"[0-9a-f]{32}", e["md5"])
        if (paths.MODELS / e["path"]).exists():           # the registered file itself, where it is installed
            assert (paths.MODELS / e["path"]).stat().st_size == e["size"]
