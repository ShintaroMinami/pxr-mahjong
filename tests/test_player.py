"""play.player.PxrPlayer: its incremental feature path against a fresh one per decision on self-play games; a player
reused in RiichiEnv's loop against a fresh one."""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np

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


def test_incremental_features_equal_fresh() -> None:
    """Three single-kyoku games on fixed walls, all four seats the same player (one batch per tick), the inputs with
    wait points: every batch the same through both paths, bit for bit.  (The counts only guard against an empty check:
    calls, transitions and DP decisions occur on these walls.)"""
    from pxr_mahjong.arena.stream_match import stream_match
    p = _Compare(InputSpec(True))
    stream_match([p, p, p, p], walls=3, wall_base=0, split_wall=False, rotate=False, flight=3, group=1, game_mode=0)
    st = p.stats_
    assert st["mismatch"] == 0, st
    assert st["decisions"] > 0 and st["transitions"] > 0 and st["dp"] > 0, st


TINY = dict(d=32, heads=2, hand_layers=1, rounds=1, tau=0.01, wait_pts=True, dp_mode="tsumo_unseen",
            reader=dict(d=32, dl=8, dp=32, heads=2, layers=1, cr=False, ffn_h=48))


def test_act_in_riichienv(tmp_path, monkeypatch) -> None:
    """PxrPlayer.act in RiichiEnv's loop, single kyoku: a player that has played a game before plays a game's moves as a
    fresh one does."""
    import torch
    from riichienv import GameRule, RiichiEnv
    from riichienv.agents import RandomAgent
    from pxr_mahjong.model.policy import Policy
    monkeypatch.setenv("PXR_DEVICE", "cpu")
    torch.manual_seed(0)
    m, ckpt = Policy(**TINY), str(tmp_path / "tiny.pt")
    torch.save({"config": m.config, "model": m.state_dict(), "step": 0}, ckpt)

    def play(players: list, seed: int) -> list:
        env = RiichiEnv(game_mode="4p-red-single", rule=GameRule.default_tenhou(), seed=seed)
        obs, moves = env.reset(), []
        while not env.done():
            acts = {i: players[i].act(o) for i, o in obs.items()}
            moves += [(i, str(a)) for i, a in sorted(acts.items())]
            obs = env.step(acts)
        return moves

    p = PxrPlayer("tiny", ckpt=ckpt)
    play([p] + [RandomAgent() for _ in range(3)], 1)
    assert play([p] * 4, 2) == play([PxrPlayer("fresh", ckpt=ckpt)] * 4, 2) and p.counters["nn"] > 0
