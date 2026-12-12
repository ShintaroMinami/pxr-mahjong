"""pxr_mahjong.game: tile notation, meld codes, shanten and waits, ron evaluation, action indices, call candidates and
the replay of logged kyokus."""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from helpers import kyoku_events, legal_mask_of

from pxr_mahjong.game import melds, tiles
from pxr_mahjong.game.actions import (CHI0, DISCARD0, KAN0, PASS_I, PON0, RIICHI0, RON_I, TSUMO_I, env_actions,
                                      index_of)
from pxr_mahjong.game.calls import C_CHI, C_DAIMINKAN, C_PASS, C_PON, Candidate, call_candidates
from pxr_mahjong.game.replay import kyoku_decisions, legal_mask, move_index
from pxr_mahjong.game.rules import Meld, evaluate_ron, hand_status, shanten_i8

FIVES, RED_IDS = (4, 13, 22), (16, 52, 88)
NAMES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + list("ESWNPFC")
PAIS = NAMES + ["5mr", "5pr", "5sr"]


def ref_kind_name(k: int, red: bool = False) -> str:
    return "ESWNPFC"[k - 27] if k >= 27 else f"{k % 9 + 1}{'mps'[k // 9]}" + ("r" if red else "")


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


def test_tile_conversions() -> None:
    for i, pai in enumerate(PAIS):
        k, r = (i, False) if i < 34 else (FIVES[i - 34], True)
        assert tiles.parse_pai(pai) == tiles.kind_red(pai) == (k, r)
        assert tiles.slot_of_pai(pai) == i
    assert tiles.kind_red("?") == (-1, False)
    for t in range(136):
        assert tiles.kind_red_of_id(t) == (t // 4, t in RED_IDS)
        assert tiles.slot_of_id(t) == (34 + FIVES.index(t // 4) if t in RED_IDS else t // 4)
    for k, red in itertools.product(range(34), (False, True)):
        assert tiles.kind_name(k, red) == ref_kind_name(k, red)
    assert list(tiles.SLOT_KINDS) == list(range(34)) + list(FIVES)
    ids = [16, 17, 52, 5, 135]
    assert tiles.counts_of_ids(ids).tolist() == np.bincount(np.asarray(ids) // 4, minlength=34).tolist()
    assert tiles.red_flags_of_ids(ids) == [True, True, False]


def test_tile_helpers() -> None:
    assert tiles.red_flags([(4, True), (4, False), (22, False), (27, False)]).tolist() == [True, False, False]
    assert [tiles.dora_kind(k) for k in (8, 0, 30, 33, 31)] == [0, 1, 27, 31, 32]
    assert tiles.seat_wind(1, 2) == 3 and tiles.wind_index("S") == 1
    ids = tiles.IdAllocator().ids([(4, True), (4, False), (4, False), (4, False), (0, False)])
    assert ids[0] == 16 and len(set(ids)) == len(ids) and 16 not in ids[1:4]       # riichienv's red 5m
    with pytest.raises(ValueError):
        tiles.IdAllocator().ids([(4, True), (4, True)])


def test_meld_tables() -> None:
    import riichienv as rv
    for i, name in enumerate(("Chi", "Pon", "Daiminkan", "Ankan", "Kakan")):
        assert int(getattr(rv.MeldType, name)) == i == melds.MELD_CODE[melds.MELD_NAMES[i]]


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
    """shanten_i8 equals riichienv's on random closed hands; one hand, one sets value or B values."""
    import riichienv as rv
    rng = np.random.default_rng(0)
    H, ref = [], []
    for _ in range(200):
        ids = rng.choice(136, 13, replace=False)
        H.append(np.bincount(ids // 4, minlength=34))
        ref.append(rv.calculate_shanten([int(i) for i in ids]))
    H = np.array(H)
    got = shanten_i8(H, 4)
    assert got.dtype == np.int8 and got.tolist() == ref
    assert np.array_equal(shanten_i8(H, np.full(200, 4)), got) and shanten_i8(H[0], 4).tolist() == ref[:1]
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
    its legal calls; a hidden pass is not known."""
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
    assert n > 100 and calls > 5


def test_partial_replay_keeps_the_decisions_before_a_failure(fixture_decisions) -> None:
    """A kyoku whose log turns illegal (a late discard rewritten to a kind the seat does not hold) keeps its
    decisions before the failure (partial), or gives the reason (not partial)."""
    kyo = kyoku_events(0)
    i = max(j for j, e in enumerate(kyo) if e["type"] == "dahai" and not e.get("tsumogiri"))
    s = kyo[i]["actor"]
    held = {e["pai"] for e in kyo[:i] if e.get("actor") == s and e["type"] == "tsumo"} | set(kyo[0]["tehais"][s])
    kyo[i] = dict(kyo[i], pai=next(p for p in ("E", "S", "W", "N", "P", "F", "C", "1m", "9p") if p not in held))
    (ds, err), = kyoku_decisions([kyo], partial=True)
    assert err and len(ds) > 10
    ref = fixture_decisions[0]
    assert [(d.seat, d.label, d.event) for d in ds] == [(d.seat, d.label, d.event) for d in ref[:len(ds)]]
    assert isinstance(kyoku_decisions([kyo])[0], str)
