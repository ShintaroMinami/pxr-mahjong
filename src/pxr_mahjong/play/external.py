"""An observation-lane player loaded at run time from "<path.py>:<Class>" (any class with act_batch(decisions)); the
file is loaded by path only when a run names it and is not part of this package."""
from __future__ import annotations

import importlib.util
from pathlib import Path


def load_class(spec: str) -> type:
    """The class of "<path to a .py file>:<Class>", the file loaded as a module of its own."""
    path, sep, name = spec.rpartition(":")
    if not sep or not path.endswith(".py") or not Path(path).is_file():
        raise SystemExit(f"external player {spec!r}: give <path to a .py file>:<Class>")
    mod_spec = importlib.util.spec_from_file_location(f"external_player_{abs(hash(path))}", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    try:
        return getattr(mod, name)
    except AttributeError:
        raise SystemExit(f"external player {spec!r}: {path} has no {name}") from None


class ExternalPlayer:
    """A loaded player's actions, with its describe() and stats() wrapped."""

    lane = "observation"

    def __init__(self, spec: str, name: str = "external") -> None:
        cls = load_class(spec)
        try:
            self.player = cls(name=name)
        except TypeError:
            self.player = cls()
        self.spec, self.name = spec, name

    def describe(self) -> dict:
        """The player's settings for the logs."""
        inner = self.player.describe() if hasattr(self.player, "describe") else {}
        return {"kind": "external", "name": self.name, "spec": self.spec, "player": inner}

    def stats(self) -> dict:
        """The loaded player's counters."""
        inner = self.player.stats() if hasattr(self.player, "stats") else {}
        return {"counters": dict(inner.get("counters", {}))}

    def act_batch(self, decisions: list) -> list:
        """The player's actions, one per decision."""
        return list(self.player.act_batch(decisions))

    def close(self) -> None:
        """Close the loaded player, if it can."""
        if hasattr(self.player, "close"):
            self.player.close()
