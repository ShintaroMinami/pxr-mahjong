"""arena.loop: engines on threads of their own with outside seats, against one engine played in turn (CPU), the
reference."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from yamawake.match import match_plan

from pxr_mahjong.arena.loop import Loop
from pxr_mahjong.play.engine import Buffers, Engine, room_for

spec = importlib.util.spec_from_file_location("engine_tests", Path(__file__).parent / "test_engine.py")
spec.loader.exec_module(T := importlib.util.module_from_spec(spec))


class _Opponent:
    """test_engine's outside player (its move: a function of the decision) as an Opponent: a connection each."""

    def __init__(self) -> None:
        self.player = T._Outside()

    def connect(self) -> _Opponent:
        return _Opponent()

    def send(self, n: int, lines: bytes) -> None:
        self.out = self.player.replies(lines)

    def receive(self, n: int) -> bytes:
        return self.out

    def close(self) -> None:
        pass


class _CpuLoop(Loop):
    """The policy: test_engine's choice by the game's number in the plan and the decision."""

    def stage(self, k: int, n) -> tuple:
        return (k, self.bufs[k].batch(n)), None

    def launch(self, t) -> None:
        if not t.n.rows:
            return
        k, x = t.x
        first, step = self.place[k]
        self.acts[k].numpy()[:t.n.rows] = T._choose(T._keys(x, first + step * x["game"]), x)


def _masks(games: list) -> list[int]:
    return [0b1010 if g % 3 else 0 for g in range(len(games))]


def _alone(games: list, reply) -> dict:
    """One engine, its batches one by one: {game: (scores, log)}."""
    masks = _masks(games)
    eng, buf, done = Engine(games, flight=4, split_wall=True, outside=masks), Buffers(room_for(64, 4)), {}
    while (n := eng.collect(buf)) is not None:
        k, lines = eng.asked()
        if k:
            eng.answer(reply(lines))
        x = buf.batch(n)
        eng.apply(T._choose(T._keys(x, x["game"]), x))
        done.update({f.game: (f.scores, f.log) for f in eng.finished()})
    return done | {f.game: (f.scores, f.log) for f in eng.finished()}


def test_loop_as_one_engine() -> None:
    """Six games on two engines of two threads, outside seats answered by an opponent's connections: the logs and
    scores of one engine played batch by batch."""
    games, E = T._plan(6), 2
    masks = _masks(games)
    engs = [Engine(games[k::E], flight=2, threads=2, split_wall=True, outside=masks[k::E]) for k in range(E)]
    loop = _CpuLoop(engs, [Buffers(room_for(64, 2)) for _ in engs], 64, opponent=_Opponent(), logs=True)
    loop.scores = np.zeros((len(games), 4), np.int64)
    turns = list(loop)
    ref = _alone(games, _Opponent().player.replies)
    assert sorted(loop.logs) == sorted(ref) == list(range(len(games)))
    assert all(loop.logs[g] == ref[g][1] and tuple(loop.scores[g]) == tuple(ref[g][0]) for g in ref)
    assert loop.took.over == len(games) and loop.took.asked > 0 and sum(t.n.rows for t in turns) == loop.took.rows


def test_a_few_games_fit_their_batches() -> None:
    """A 1-wall match on three engines (one game each: flight 1) as the duel sizes it (flight_for, room_for): a batch
    takes any one game (three reactions to a discard, a kyoku start's discards after calls), and every game ends."""
    games = match_plan(["a", "b", "a", "b"], walls=1, wall_base=600000).games
    loop = _CpuLoop.of_games(games, policies=object(), engines=3, threads=1)
    loop.run()
    assert loop.took.over == len(games) and (loop.scores.sum(1) == 100000).all()
