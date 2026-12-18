"""pxr_mahjong.game against fixed references: waits and ron values on hand-made hands, shanten against riichienv's,
the action index of logged moves, and the replay of the fixture game (its legal masks two ways, its calls)."""
from __future__ import annotations

import numpy as np
import pytest
from helpers import legal_mask_of

from pxr_mahjong.game import tiles
from pxr_mahjong.game.actions import (CHI0, DISCARD0, KAN0, PASS_I, PON0, RIICHI0, RON_I, TSUMO_I, env_actions,
                                      index_of)
from pxr_mahjong.game.calls import C_CHI, C_DAIMINKAN, C_PASS, C_PON, Candidate, call_candidates
from pxr_mahjong.game.replay import legal_mask, move_index
from pxr_mahjong.game.rules import Meld, evaluate_ron, hand_status, shanten_i8


def hand(text: str) -> list[tuple[int, bool]]:
    """'23m55p' -> tiles (no reds)."""
    out, digits = [], ""
    for ch in text:
        if ch.isdigit():
            digits += ch
        else:
            out += [tiles.parse_pai(f"{d}{ch}") for d in digits]
            digits = ""
    return out


def test_hand_status_and_ron() -> None:
    shanpon = hand("123m456p789s") + [tiles.parse_pai(p) for p in ("E", "E", "S", "S")]
    assert hand_status(shanpon, []) == (0, [27, 28])
    assert hand_status(hand("1133557799m11p2s"), []) == (0, [19])                 # seven pairs, tanki on 2s
    pons = [Meld("pon", [(k, False)] * 3, 1) for k in (27, 28, 29)]
    assert hand_status([(4, False), (13, False), (13, False), (13, False)], pons) == (0, [4])
    pinfu = hand("23m456p789s234s55p")
    r = evaluate_ron(pinfu, [], 0, True, 27, 27)                                  # riichi pinfu on 1m
    assert r.is_win and r.han == 2 and r.fu == 30
    assert evaluate_ron(pinfu, [], 0, False, 27, 27, [12]).han == 4               # dama pinfu, dora 5p x 3 (4p)
    chi = Meld("chi", [(19, False), (18, False), (20, False)], 0)
    assert not evaluate_ron(hand("23m456p789s55p"), [chi], 0, False, 27, 27).yaku   # no yaku


def test_shanten() -> None:
    """shanten_i8 equals riichienv's on 50 fixed random closed hands; one hand, one sets value or B values."""
    import riichienv as rv
    rng = np.random.default_rng(0)
    H, ref = [], []
    for _ in range(50):
        ids = rng.choice(136, 13, replace=False)
        H.append(np.bincount(ids // 4, minlength=34))
        ref.append(rv.calculate_shanten([int(i) for i in ids]))
    H = np.array(H)
    got = shanten_i8(H, 4)
    assert got.dtype == np.int8 and got.tolist() == ref
    assert np.array_equal(shanten_i8(H, np.full(50, 4)), got) and shanten_i8(H[0], 4).tolist() == ref[:1]
    done = np.bincount(np.array([0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 27, 27, 33, 33]), minlength=34)
    assert shanten_i8(done, 4).tolist() == [-1]


def test_move_index() -> None:
    assert move_index({"type": "dahai", "pai": "5mr", "tsumogiri": True}, False) == DISCARD0 + 34
    assert move_index({"type": "reach", "pai": "E", "tsumogiri": False}, False) == RIICHI0 + 27
    assert move_index({"type": "ankan", "consumed": ["5pr", "5p", "5p", "5p"]}, False) == KAN0 + 13
    assert move_index({"type": "kakan", "pai": "9s", "consumed": ["9s", "9s", "9s"]}, False) == KAN0 + 26
    assert move_index({"type": "chi", "pai": "3m", "consumed": ["4m", "5mr"]}, True) == CHI0 + 2 * 0 + 1
    assert move_index({"type": "chi", "pai": "4m", "consumed": ["3m", "5m"]}, True) == CHI0 + 2 * 1
    assert move_index({"type": "pon", "pai": "5s", "consumed": ["5s", "5sr"]}, True) == PON0 + 1
    assert move_index({"type": "hora"}, True) == RON_I and move_index({"type": "hora"}, False) == TSUMO_I
    m = legal_mask([{"type": "dahai", "pai": "1m", "tsumogiri": False}, {"type": "dahai", "pai": "1m",
                                                                         "tsumogiri": True}, {"type": "none"}], True)
    assert m.sum() == 2 and m[DISCARD0] and m[PASS_I]
    with pytest.raises(ValueError):
        move_index({"type": "nukidora"}, False)


def test_replayed_decisions(fixture_decisions) -> None:
    """The fixture's decisions: the engine's legal moves and the observation's legal actions give the same mask,
    the label is legal and maps back to an action of that index, a reaction's candidates start with pass and hold
    its legal calls; a hidden pass is not known.  (The fixture has calls: the counts only guard against an empty
    check.)"""
    n, calls = 0, 0
    for ds in fixture_decisions.values():
        for d in ds:
            assert d.legal[d.label] and np.array_equal(legal_mask_of(d.obs), d.legal)
            a, then = env_actions(d.obs, d.label)
            if RIICHI0 <= d.label < KAN0:
                assert then == d.label - RIICHI0
            else:
                assert then is None and index_of(a) == d.label
            if d.reaction:
                cs = call_candidates(d.obs)
                assert cs[0] == Candidate(C_PASS)
                codes = {c.code for c in cs}
                for code, sl in ((C_PON, slice(PON0, PON0 + 2)), (C_CHI, slice(CHI0, CHI0 + 6)),
                                 (C_DAIMINKAN, slice(112, 113))):
                    assert (code in codes) == bool(d.legal[sl].any())
                assert all(Candidate.decode(c.encode()) == c for c in cs)
                calls += len(cs) > 1
                assert d.known or d.label == PASS_I
            n += 1
    assert n > 0 and calls > 0
