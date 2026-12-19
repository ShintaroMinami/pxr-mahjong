"""play.seats against play.engine on the same walls: the batch that the seats build from their masked mjai events and
legal actions (the engine's outside lines, as yamawake's observation lane gives them) holds every decision's arrays as
the engine's own batch has them, and the games played through it are the engine's."""
from __future__ import annotations

import json

import numpy as np
import pytest
from test_engine import CALL, DECISION, EVENT, ROOM, _choose, _keys, _plan

from pxr_mahjong.play.engine import Buffers, Engine
from pxr_mahjong.play.seats import Seats

# riichienv's action types by number (the observation's JSON names them)
TYPES = ("Discard", "Chi", "Pon", "Daiminkan", "Ron", "Riichi", "Tsumo", "Pass", "Ankan", "Kakan", "KyushuKyuhai",
         "Kita")


def _decisions(x: dict, keys: list, window: bool) -> dict:
    """Each decision's arrays by its key: its own, its discards after a call, its game row's, and with `window` the
    row's new events (row and slot numbers left out: they depend on the batch)."""
    out = {}
    for m, k in enumerate(keys):
        u, e = x["rb"][m], np.flatnonzero(x["e_row"] == x["rb"][m])
        d = {name: x[name][m].copy() for name in (*DECISION, "game", "n_lines")}
        d |= {name: x[name][x["t_dec"] == m].copy() for name in CALL}
        d |= {name: x[name][u].copy() for name in x if name.startswith("n_") and name != "n_lines"}
        d |= {"ctx": x["ctx"][u].copy()}
        if window:
            d |= {"c_len": x["c_len"][u], "fresh": u in x["c_fresh"]}
            d |= {"e_" + name: x["e_" + name][e].copy() for name in (*EVENT, "pos", "win", "tstep")}
        assert k not in out
        out[k] = d
    return out


def _events(x: dict) -> dict:
    """Each new event's arrays by (game, round wind, kyoku, honba, its number in the kyoku)."""
    u = x["e_row"]
    game = x["game"][np.searchsorted(x["rb"], u)]
    keys = zip(game.tolist(), *x["ctx"][u, :3].T.tolist(), x["e_tstep"].tolist())
    return {k: {name: x["e_" + name][e].copy() for name in (*EVENT, "win")} for e, k in enumerate(keys)}


def _engine(games: list, split_wall: bool) -> tuple[dict, dict, dict]:
    """The engine's own play: every decision's arrays, every public event's, and the finished games' logs and
    scores."""
    eng, buf = Engine(games, flight=len(games), threads=2, split_wall=split_wall), Buffers(ROOM)
    want, events = {}, {}
    while (n := eng.collect(buf)) is not None:
        x = buf.batch(n)
        keys = _keys(x, x["game"])
        new, ev = _decisions(x, keys, True), _events(x)
        assert not new.keys() & want.keys() and not ev.keys() & events.keys()
        want |= new
        events |= ev
        eng.apply(_choose(keys, x))
    return want, events, {f.game: (f.log, f.scores) for f in eng.finished()}


def _legal(obs: dict) -> list[tuple]:
    return [(TYPES.index(a["action_type"]), a["tile"], a["consume_tiles"]) for a in obs["_legal_actions"]]


def _reply(r: dict, k: int) -> str:
    """The mjai form of the decision's legal action k (a discard says whether it is the drawn tile)."""
    a = dict(r["actions"][k])
    if a["type"] == "dahai":
        a["tsumogiri"] = r["obs"]["_legal_actions"][k]["tile"] == r["obs"]["drawn_tile"]
    return json.dumps(a) + "\n"


@pytest.mark.parametrize("split_wall, outside", [(False, 0b1111), (True, 0b1111), (True, 0b0101)])
def test_the_seats_build_the_engines_batch(split_wall: bool, outside: int) -> None:
    """The engine plays two hanchan once by itself and once with the seats of `outside` played through Seats (all four,
    or two of a game as in a 2v2) with the same choices: every decision of the seats has the engine's arrays, and the
    games end with the same logs.

    Normalised: the rows' order and numbers (rb, e_row, t_dec, c_fresh's entries) and the slots' numbers, which depend
    on the batch (a game keeps one slot of its own).  With all four seats the game rows' windows (c_len, fresh, e_*) are
    the engine's too; with two, a game row comes only with their decisions, so its window (the events since its last
    batch) spans the engine's windows of the other seats' decisions as well: then every public event must reach the
    batch once per game and kyoku, in order, with the engine's e_* arrays, and a row's window must end at its decisions'
    last event (rt)."""
    games = _plan(2)
    want, events, done = _engine(games, split_wall)
    eng = Engine(games, flight=len(games), threads=2, split_wall=split_wall, outside=[outside] * len(games))
    ebuf, seats, sbuf = Buffers(ROOM), Seats(slots=4, threads=2), Buffers(ROOM)
    left, slots, ends, n_seats = dict(want), {}, {}, 0
    while (n := eng.collect(ebuf)) is not None:
        asked = [json.loads(line) for line in eng.asked()[1].splitlines()]
        picks = [seats.add(r["game"], r["seat"], r["obs"]["events"], _legal(r["obs"]), r["obs"]["drawn_tile"])
                 for r in asked]
        while (m := seats.collect(sbuf)) is not None:
            x = sbuf.batch(m)
            assert (np.diff(x["rb"]) >= 0).all() and (np.diff(x["e_pos"]) >= 0).all()
            keys = _keys(x, x["game"])
            for k, got in _decisions(x, keys, outside == 0b1111).items():
                ref = {name: v for name, v in left.pop(k).items() if name in got}
                assert got.keys() == ref.keys()
                for name, v in ref.items():
                    np.testing.assert_array_equal(got[name], v, f"{name} {k}")
            for k, got in _events(x).items():
                for name, v in events[k].items():
                    np.testing.assert_array_equal(got[name], v, f"e_{name} {k}")
            for u, m0 in enumerate(np.unique(x["rb"], return_index=True)[1]):
                g, kyoku = int(x["game"][m0]), (int(x["game"][m0]), *x["ctx"][u, :3].tolist())
                t0 = ends.get(kyoku, 0)
                assert x["e_tstep"][x["e_row"] == u].tolist() == list(range(t0, t0 + x["c_len"][u]))
                assert (u in x["c_fresh"]) == (t0 == 0) and (x["rt"][x["rb"] == u] == t0 + x["c_len"][u] - 1).all()
                ends[kyoku] = t0 + int(x["c_len"][u])
                assert slots.setdefault(g, int(x["c_slots"][u])) == x["c_slots"][u]
            n_seats += len(keys)
            for i, k in seats.apply(_choose(keys, x)):
                picks[i] = k
        assert min(picks, default=0) >= 0
        if asked:
            eng.answer("".join(_reply(r, k) for r, k in zip(asked, picks)).encode())
        x = ebuf.batch(n)
        keys = _keys(x, x["game"])
        for k in keys:                                      # the engine's own decisions are those of its own play
            left.pop(k)
        eng.apply(_choose(keys, x))
    assert not left and n_seats > 100 and len(set(slots.values())) == len(games)
    assert {f.game: (f.log, f.scores) for f in eng.finished()} == done


def test_an_index_used_again_by_other_seats() -> None:
    """Two hanchan one after the other under one index (as a loop's slot or RiichiEnv's one game), seats 0 and 2 of the
    first and 1 and 3 of the second played through Seats: the second game starts afresh where one of its seats shows
    its start_game, the other joins it; every decision has the engine's arrays and the games are the engine's own."""
    games = _plan(2)
    want, _, done = _engine(games, False)
    eng = Engine(games, flight=1, outside=[0b0101, 0b1010])
    ebuf, seats, sbuf, left = Buffers(ROOM), Seats(slots=1), Buffers(ROOM), dict(want)
    while (n := eng.collect(ebuf)) is not None:
        asked = [json.loads(line) for line in eng.asked()[1].splitlines()]
        picks = [seats.add(0, r["seat"], r["obs"]["events"], _legal(r["obs"]), r["obs"]["drawn_tile"]) for r in asked]
        while (m := seats.collect(sbuf)) is not None:
            x = sbuf.batch(m)
            keys = _keys(x, np.full(m.rows, asked[0]["game"]))                # (the engine's game, one at a time)
            for k, got in _decisions(x, keys, False).items():
                for name, v in left.pop(k).items():
                    if name in got and name != "game":
                        np.testing.assert_array_equal(got[name], v, f"{name} {k}")
            for i, k in seats.apply(_choose(keys, x)):
                picks[i] = k
        if asked:
            eng.answer("".join(_reply(r, k) for r, k in zip(asked, picks)).encode())
        x = ebuf.batch(n)
        keys = _keys(x, x["game"])
        for k in keys:
            left.pop(k)
        eng.apply(_choose(keys, x))
    assert not left and seats.games == 1 and seats.top == 1
    assert {f.game: (f.log, f.scores) for f in eng.finished()} == done


def test_misuse_stops() -> None:
    """Calls out of turn, a wrong number of actions and illegal indices are errors; an ended game frees its slot; more
    games than slots take more."""
    eng = Engine(_plan(2), flight=2, outside=[15, 15])
    eng.collect(Buffers(ROOM))
    first = [(r["game"], r["seat"], r["obs"]["events"], _legal(r["obs"]), r["obs"]["drawn_tile"])
             for r in map(json.loads, eng.asked()[1].splitlines())]            # each game's first decision
    seats, buf = Seats(slots=1), Buffers(ROOM)
    with pytest.raises(RuntimeError, match="collect"):
        seats.apply(np.zeros(0))
    assert seats.add(*first[0]) == -1
    n = seats.collect(buf)
    with pytest.raises(RuntimeError, match="apply"):
        seats.add(*first[1])
    with pytest.raises(RuntimeError, match="actions for"):
        seats.apply(np.zeros(n.rows + 1))
    k = int(np.flatnonzero(buf.x["legal"][0])[0])
    assert seats.apply([k]) == [(0, 0)] and seats.collect(buf) is None    # (the first discard's slot: the first one)
    assert seats.end(0) and not seats.end(0) and seats.games == 0
    assert seats.add(*first[1]) == -1 and seats.collect(buf) is not None
    with pytest.raises(RuntimeError, match="not legal"):
        seats.apply(np.flatnonzero(buf.x["legal"][0] == 0)[-1:])
    with pytest.raises(RuntimeError, match="earlier error"):
        seats.apply(np.zeros(1))
    s = Seats(slots=1)
    s.add(*first[0])
    s.add(*first[1])
    assert s.games == 2 and s.top == 2
