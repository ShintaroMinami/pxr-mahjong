"""The public package's import layers (util, paths, game, features, model, play, arena) and its boundary: no other
first-party package is imported or named."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "pxr_mahjong"
BASE = {"paths", "game", "features"}
ALLOWED = {"util": {"util"}, "paths": {"paths"}, "game": {"game"}, "features": BASE, "model": BASE | {"model"},
           "play": BASE | {"model", "play"}, "arena": BASE | {"util", "model", "play", "arena"}}
LEAK = re.compile("|".join(("pxr_mahjong" + "_train", "pxr-mahjong" + "-train", "private" + "/")))


def imports(path: Path) -> list[tuple[int, str]]:
    """(line, module) of every absolute import in the file (lazy ones too)."""
    out = []
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            out.append((n.lineno, n.module))
        elif isinstance(n, ast.Import):
            out += [(n.lineno, a.name) for a in n.names]
    return out


def part(path: Path) -> str:
    rel = path.relative_to(SRC).parts
    return rel[0] if len(rel) > 1 else Path(rel[0]).stem


@pytest.mark.parametrize("name", ALLOWED)
def test_layer_order(name) -> None:
    files = [p for p in sorted(SRC.rglob("*.py")) if p.parent != SRC or p.name != "__init__.py"]
    files = [p for p in files if part(p) == name]
    assert files
    bad = [f"{p.relative_to(SRC)}:{line} {m}" for p in files for line, m in imports(p)
           if m.startswith("pxr_mahjong.") and m.split(".")[1] not in ALLOWED[name]]
    assert not bad, f"{name} imports a later part:\n" + "\n".join(bad)


def test_first_party_imports() -> None:
    bad = [f"{p.relative_to(SRC)}:{line} {m}" for p in sorted(SRC.rglob("*.py")) for line, m in imports(p)
           if m.split(".")[0].startswith("pxr") and m.split(".")[0] not in ("pxr_mahjong", "pxr_rs")]
    assert not bad, "public modules import another first-party package:\n" + "\n".join(bad)


def test_no_private_package_named() -> None:
    files = [p for d in ("src", "tests", "native", "params") for p in sorted((REPO / d).rglob("*"))
             if p.is_file() and p.suffix in (".py", ".rs", ".toml", ".json", ".md") and "target" not in p.parts]
    bad = [f"{p.relative_to(REPO)}:{i}" for p in files for i, line in enumerate(p.read_text().splitlines(), 1)
           if LEAK.search(line)]
    assert not bad, "public files name the private package:\n" + "\n".join(bad)
