"""pxr as a yamawake player: the spec `pxr[:<weights>][:KEY=VALUE...]`, registered through yamawake's entry point group
`yamawake.agents` (pyproject.toml), so any yamawake match can seat it once pxr-mahjong is installed.

    yamawake.build_agent("pxr:<weights>:device=cuda:sample=stochastic")   # a PxrPlayer, as pxr_mahjong.load builds it

KEY is one of play.spec.OPTIONS (load's settings); the caller's options (yamawake's `--opt`, `build_agent(spec,
device=...)`) apply too, the spec's own pairs winning, and the caller's options of other names are left to the others.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pxr_mahjong.play.spec import OPTIONS, parse

if TYPE_CHECKING:
    from pxr_mahjong.play.player import PxrPlayer

__all__ = ["OPTIONS", "agent", "parse", "register"]


def agent(spec: str, **options: Any) -> PxrPlayer:
    """yamawake's factory for `pxr[:<weights>][:KEY=VALUE...]`: the PxrPlayer of pxr_mahjong.load, named by the spec."""
    from pxr_mahjong.api import load
    weights, settings = parse(spec, **options)
    player = load(weights, **settings)
    player.name = spec
    return player


def register() -> None:
    """Register the player spec `pxr` with yamawake (its entry point group `yamawake.agents` calls this)."""
    from yamawake.agents import register_agent
    register_agent("pxr", agent)
