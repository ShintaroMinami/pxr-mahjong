"""A small randomly initialized policy through the player: logits on the fixture game and a self-play kyoku."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from helpers import legal_mask_of

from pxr_mahjong.model.layers import NEG
from pxr_mahjong.model.policy import Policy
from pxr_mahjong.play.player import PxrPlayer

TINY = dict(d=32, heads=2, hand_layers=1, rounds=1, tau=0.01, wait_pts=True, dp_mode="tsumo_unseen",
            reader=dict(d=32, dl=8, dp=32, heads=2, layers=1, cr=False, ffn_h=48))


@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory) -> str:
    """A checkpoint of a randomly initialized small policy."""
    torch.manual_seed(0)
    m = Policy(**TINY)
    path = tmp_path_factory.mktemp("ckpt") / "tiny.pt"
    torch.save({"config": m.config, "model": m.state_dict(), "step": 0}, path)
    return str(path)


def test_logits_on_the_fixture_game(tiny_ckpt, fixture_decisions, monkeypatch) -> None:
    from yamawake.context import Decision
    monkeypatch.setenv("PXR_DEVICE", "cpu")
    pl = PxrPlayer("tiny", ckpt=tiny_ckpt)
    n = 0
    for d in fixture_decisions[0]:
        if not (d.known and d.legal.sum() >= 2):
            continue
        dec = Decision(game=0, seat=d.seat, obs=d.obs, kyoku_events=d.lines, drawable_count=d.live,
                       reacting_to=d.lines[-1].get("actor") if d.reaction else None,
                       dora_indicator_types=tuple(int(t) // 4 for t in d.obs.dora_indicators))
        mask = legal_mask_of(d.obs)
        lg, _ = pl._logits([(0, dec, mask)])
        lg = lg[0].float().numpy()
        assert lg.shape == (121,) and np.isfinite(lg[mask]).all() and (lg[~mask] == NEG).all()
        n += 1
    assert n > 20


def test_self_play_kyoku(tiny_ckpt, monkeypatch) -> None:
    from pxr_mahjong.arena.stream_match import stream_match
    monkeypatch.setenv("PXR_DEVICE", "cpu")
    p = PxrPlayer("tiny", ckpt=tiny_ckpt)
    stream_match([p, p, p, p], walls=1, wall_base=0, split_wall=False, rotate=False, flight=1, group=1, game_mode=0)
    assert p.counters["nn"] > 10
