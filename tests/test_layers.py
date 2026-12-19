"""The public package's import layers (util, paths, game, features, accel, model, play, arena, api, plugin): every
module's imports of the package against the table of the parts it may import."""
from __future__ import annotations

import ast
from pathlib import Path

import pxr_mahjong

SRC = Path(pxr_mahjong.__file__).resolve().parent         # the package as imported: the source tree, or a wheel's
BASE = {"paths", "game", "features"}
ALLOWED = {"util": {"util"}, "paths": {"paths"}, "game": {"game"}, "features": BASE, "accel": {"accel"},
           "model": BASE | {"accel", "model"}, "play": BASE | {"accel", "model", "play"},
           "arena": BASE | {"util", "accel", "model", "play", "arena"},
           "api": BASE | {"util", "accel", "model", "play", "arena", "api"}, "plugin": {"play", "api", "plugin"}}


def imports(path: Path) -> list[tuple[int, str]]:
    """(line, module) of every absolute import in the file (lazy ones too)."""
    out = []
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            out.append((n.lineno, n.module))
        elif isinstance(n, ast.Import):
            out += [(n.lineno, a.name) for a in n.names]
    return out


def test_layer_order() -> None:
    files = [p for p in sorted(SRC.rglob("*.py")) if p.parent != SRC or p.name != "__init__.py"]
    parts = {p: p.relative_to(SRC).parts[0] if p.parent != SRC else p.stem for p in files}
    assert set(parts.values()) == set(ALLOWED)
    bad = [f"{p.relative_to(SRC)}:{line} {m}" for p in files for line, m in imports(p)
           if m.startswith("pxr_mahjong.") and m.split(".")[1] not in ALLOWED[parts[p]]]
    assert not bad, "imports of a later part:\n" + "\n".join(bad)
