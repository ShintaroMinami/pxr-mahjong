"""play.player.PxrPlayer's incremental feature path equals a fresh one per decision on self-play games."""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from pxr_mahjong.features import decision as I
from pxr_mahjong.features.batch import InputSpec
from pxr_mahjong.play.player import PxrPlayer, _View


def _same(a, b) -> bool:
    """Bitwise equality of nested outputs (arrays: dtype, shape and values; NaN equal to NaN)."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


class _Fresh(_View):
    """A view without the incremental `known`: decision.prepare scans the events itself."""

    def known(self, evs: list, reaction: bool) -> None:
        return None


class _Compare(PxrPlayer):
    """PxrPlayer's feature path without a model: each batch built twice, with the views carried over the game (as in
    play) and with a fresh view per decision and prepare's own scans; random legal actions (seeded)."""

    def __init__(self, spec: InputSpec) -> None:
        import torch
        self.m = SimpleNamespace(spec=spec)
        self.name, self.pending, self.counters, self.stats_ = "cmp", {}, Counter(), Counter()
        self.sample, self.gen, self.fresh = True, torch.Generator().manual_seed(7), False
        self.views, self.kc, self.tick = {}, {}, 0

    def describe(self) -> dict:
        return {"kind": "features-compare", "name": self.name}

    def _view(self, d) -> tuple[list, _View]:
        if not self.fresh:
            return super()._view(d)
        evs = I.events_of(d.kyoku_events)
        v = _Fresh(d.seat, evs[0])
        v.absorb(evs)
        return evs, v

    def _logits(self, todo: list) -> tuple:
        import torch
        self.fresh = False
        new = self._features(todo)
        self.fresh = True
        ref = self._features(todo)
        st = self.stats_
        st["decisions"] += len(todo)
        st["transitions"] += len(new["arr"]["t_dec"])
        st["dp"] += int(np.abs(new["arr"]["dp_hand"]).sum(1).astype(bool).sum())
        st["mismatch"] += int(not (new.keys() == ref.keys() and all(_same(new[k], ref[k]) for k in new)))
        return torch.zeros(len(todo), 121), new["_order"]


@pytest.mark.parametrize("spec", [InputSpec(False), InputSpec(True)], ids=lambda s: f"wp{int(s.wait_points)}")
def test_incremental_features_equal_fresh(spec) -> None:
    """Self-play single kyoku on fixed walls, all four seats the same player (one batch per tick): every batch the
    same through both paths; calls, transitions and DP decisions occur."""
    from pxr_mahjong.arena.stream_match import stream_match
    p = _Compare(spec)
    stream_match([p, p, p, p], walls=3, wall_base=0, split_wall=False, rotate=False, flight=3, group=1, game_mode=0)
    st = p.stats_
    assert st["mismatch"] == 0, st
    assert st["decisions"] > 100 and st["transitions"] > 0 and st["dp"] > 0, st
