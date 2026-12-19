"""play.engine (Rust self-play) against the Python feature code (tests/reference.py) on the same two walls: every array,
the actions, the logs; the player (play.player, through play.seats) against the engine with the same policy: the same
games; seats played from outside; buffers too small, games fed in later and misuse."""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from reference import RefPlayer

from pxr_mahjong.features.batch import InputSpec
from pxr_mahjong.play.engine import Buffers, Engine, Room

BASE, ROOM = 2 * 10 ** 9, Room(64, 64, 600, 1200)
DECISION = ("rows", "eff_after", "react", "react_hv", "react_eff", "glob_pre", "seat5", "own_static", "hand_rel",
            "legal", "dp_rows", "dp_hand", "ro", "rt", "own", "vis", "live", "drawn", "dkind", "melds")
CALL = ("t_rows", "t_eff", "t_row", "t_slot")
EVENT = ("n_b", "nd_a", "decl_a", "riichi_a", "called_a", "after_a", "dora_k", "riichi_b", "rat_b", "write")


def _keys(x: dict, game: np.ndarray) -> list[tuple]:
    """A name per decision: game, round wind, kyoku, honba, event number, live wall, seat."""
    ctx = x["ctx"][x["rb"]]
    columns = (game, ctx[:, 0], ctx[:, 1], ctx[:, 2], x["rt"], x["live"], x["ro"])
    return list(zip(*(np.asarray(a).tolist() for a in columns)))


def _choose(keys: list[tuple], x: dict) -> np.ndarray:
    """A choice that the decision alone determines: random, with discards towards tenpai, wins and riichi more often."""
    out = []
    for m, k in enumerate(keys):
        rows, legal = x["rows"][m], np.flatnonzero(x["legal"][m])
        w = np.ones(121)
        on = rows[:, 0] > 0
        w[:37] = np.where(on & (rows[:, 3] == np.where(on, rows[:, 3], 9).min()), 1 + 1e3 * rows[:, 13] ** 2, 1e-3)
        w[37:74], w[74:110], w[111], w[112:] = 1e4, 1e3, 1e6, 0.7
        out.append(np.random.default_rng(k).choice(legal, p=w[legal] / w[legal].sum()))
    return np.array(out)


class _Recorder(RefPlayer):
    """The reference up to the model's input: the arrays kept, the choice of _choose."""

    def __init__(self) -> None:
        import torch
        self.m = SimpleNamespace(spec=InputSpec(True), rd=SimpleNamespace(dp=1, H=1, dh=1, dl=1))
        self.name, self.device, self.torch, self.seen = "pxr", "cpu", torch, {}
        self.reset()

    def describe(self) -> dict:
        return {"name": self.name}

    def _logits(self, todo: list) -> tuple:
        x = self._features(todo)
        self._carry_cpu(x)
        a = x["arr"]
        keys = _keys(a, np.array([todo[m][1].game for m in x["_order"]]))
        act = _choose(keys, a)
        self.seen.update({k: (a, m, int(act[m])) for m, k in enumerate(keys)})
        return self.torch.nn.functional.one_hot(self.torch.from_numpy(act), 121).double(), x["_order"]


class _Outside:
    """An observation-lane player whose move the decision's content alone determines (a win if it can): played in
    yamawake's loop, or from the engine's outside lines."""

    lane = "observation"

    def __init__(self) -> None:
        self.seen: list[tuple] = []

    def describe(self) -> dict:
        return {"name": "outside"}

    def _pick(self, obs: dict, actions: list[dict]) -> int:
        self.seen.append((obs["player_id"], obs["events"], obs["_legal_actions"], obs["drawn_tile"], actions))
        if any(a["type"] == "hora" for a in actions):
            return next(i for i, a in enumerate(actions) if a["type"] == "hora")
        h = hashlib.blake2b(json.dumps([obs["player_id"], obs["events"], actions]).encode(), digest_size=8)
        return int.from_bytes(h.digest(), "little") % len(actions)

    def act_batch(self, decisions: list) -> list:
        out = []
        for d in decisions:
            actions = [json.loads(a.to_mjai()) for a in d.obs.legal_actions()]
            i = self._pick(json.loads(base64.b64decode(d.obs.serialize_to_base64())), actions)
            out.append(d.obs.select_action_from_mjai(json.dumps(actions[i])))
        return out

    def replies(self, lines: bytes) -> bytes:
        out = []
        for line in lines.decode().splitlines():
            r = json.loads(line)
            out.append(json.dumps(r["actions"][self._pick(r["obs"], r["actions"])]) + "\n")
        return "".join(out).encode()


def _plan(n: int) -> list:
    from yamawake.match import match_plan
    return match_plan([SimpleNamespace(lane="observation")] * 4, n, BASE, rotate=False).games


def _play(games: list, room: Room = ROOM, on_batch=None, kinds: tuple = (Engine, Buffers), **kw) -> tuple[dict, Engine]:
    """Play the engine's games to the end; on_batch(engine, arrays, keys, actions) applies the actions; kinds: the
    engine's class and its buffers'."""
    eng, buf, done = kinds[0](games, **kw), kinds[1](room), {}
    while (n := eng.collect(buf)) is not None:
        x = buf.batch(n)
        keys = _keys(x, x["game"])
        act = _choose(keys, x)
        if on_batch is None:
            eng.apply(act)
        else:
            on_batch(eng, x, keys, act)
        done.update({f.game: f for f in eng.finished()})
    return done | {f.game: f for f in eng.finished()}, eng


@pytest.mark.parametrize("split_wall, outside", [(False, 0), (True, 0b1010)])
def test_the_engine_plays_and_sees_what_the_reference_does(tmp_path, split_wall: bool, outside: int) -> None:
    """The same arrays for every decision as the Python feature code's, the same actions, logs and scores; seats played
    from outside (`outside`) get the observations and legal actions that yamawake's observation lane gives them."""
    from pxr_mahjong.arena.stream_match import stream_match
    from yamawake.match import match_plan
    p, o, eo, n = _Recorder(), _Outside(), _Outside(), 2
    players = [o if outside >> s & 1 else p for s in range(4)]
    r = stream_match(players, walls=n, wall_base=BASE, split_wall=split_wall, rotate=False, flight=n, group=1,
                     record_logs=tmp_path, record_format="mjai")
    plan = match_plan(players, n, BASE, rotate=False)          # (with two players the second game swaps them)
    left = dict(p.seen)

    def check(eng: Engine, x: dict, keys: list, act: np.ndarray) -> None:
        k, lines = eng.asked()
        assert k == lines.count(b"\n") and (not k or outside)
        if k:
            eng.answer(eo.replies(lines))
        assert (x["c_fresh"] < len(x["ctx"])).all() and (x["rb"] < len(x["ctx"])).all()
        for m, k in enumerate(keys):
            a, i, want = left.pop(k)
            assert act[m] == want
            for name in DECISION:
                np.testing.assert_array_equal(x[name][m], a[name][i], f"{name} {k}")
            for name in CALL:
                np.testing.assert_array_equal(x[name][x["t_dec"] == m], a[name][a["t_dec"] == i], f"{name} {k}")
            u, v = x["rb"][m], a["rb"][i]
            for name in ("ctx", *(q for q in a if q.startswith("n_"))):
                np.testing.assert_array_equal(x[name][u], a[name][v], f"{name} {k}")
            e = np.flatnonzero(x["e_row"] == u)
            assert x["e_pos"][e].tolist() == list(range(x["c_len"][u])) and len(e) == a.get("c_len", np.zeros(v + 1))[v]
            if len(e):
                np.testing.assert_array_equal(x["e_win"][e], a["c_win"][v, :len(e)])
                np.testing.assert_array_equal(x["e_tstep"][e], a["c_tstep"][:len(e), v, 0])
                for name in EVENT:
                    np.testing.assert_array_equal(x["e_" + name][e], a["w_" + name][:len(e), v], f"{name} {k}")
        assert (np.diff(x["e_pos"]) >= 0).all()
        eng.apply(act)

    masks = [sum(1 << s for s in range(4) if plan.agents[g.seat_agent[s]] is o) for g in plan.games]
    done, _ = _play(plan.games, on_batch=check, flight=n, threads=2, split_wall=split_wall, outside=masks)
    assert not left
    assert sorted(map(repr, o.seen)) == sorted(map(repr, eo.seen)) and bool(o.seen) == bool(outside)
    for g in range(n):
        log = gzip.open(tmp_path / f"arena-{BASE}-{g:06d}.json.gz", "rt").read().splitlines()
        assert done[g].log[1:] == log[1:] and list(done[g].scores) == r.scores[g].tolist()


TINY = dict(d=32, heads=2, hand_layers=1, rounds=1, tau=0.01, wait_pts=True, dp_mode="tsumo_unseen",
            reader=dict(d=32, dl=8, dp=32, heads=2, layers=1, cr=True, ffn_h=48))


def tiny(path) -> str:
    """A random policy's checkpoint at path, every weight moved off its initial value (many start at 0)."""
    import torch

    from pxr_mahjong.model.policy import Policy
    torch.manual_seed(0)
    m = Policy(**TINY).eval()
    with torch.no_grad():
        for v in m.parameters():
            v.add_(0.03 * torch.randn_like(v))
    torch.save({"config": m.config, "model": m.state_dict(), "step": 0}, path)
    return str(path)


def test_the_player_plays_the_engines_game(tmp_path) -> None:
    """The player in yamawake's loop (two seats of a 2v2 on split walls; a bot on the others) plays a hanchan, the
    engine replays it with the player's choices (the bot's through the engine's outside lines) on a runner of its own:
    every decision of the player's is one of the engine's, with the engine's logits (both on the CPU in float32, the
    same bits here; the choice is the player's, as two actions may tie up to rounding), and the logs and the scores
    are the same."""
    import torch
    from yamawake.match import match_plan

    from pxr_mahjong.arena.stream_match import stream_match
    from pxr_mahjong.model.runner import load_runner
    from pxr_mahjong.play.engine import batch_tensors
    from pxr_mahjong.play.player import PxrPlayer

    class Keep(PxrPlayer):
        """Keeps each row's logits and choice by its key."""

        def _choose(self, n):
            x = self.buf.batch(n)
            lg = self.run(self.run.stage(batch_tensors(self.buf, n), self.mirror))
            chose.update({k: (lg[m], int(lg[m].argmax())) for m, k in enumerate(_keys(x, x["game"]))})
            return lg.argmax(1).numpy()

    ckpt, chose = tiny(tmp_path / "tiny.pt"), {}
    p, o, eo = Keep("pxr", ckpt=ckpt, device="cpu"), _Outside(), _Outside()
    r = stream_match([p, o, p, o], walls=1, wall_base=BASE, rotate=False, flight=1, group=1, record_logs=tmp_path,
                     record_format="mjai")
    assert p.seats.games == 0 and len(chose) > 500                     # (stream_match ends the player's games)
    plan = match_plan([p, o, p, o], 1, BASE, rotate=False)
    run, worst = load_runner(ckpt, 1, ROOM.rows, fallback=True, device="cpu"), 0.0
    eng, buf = Engine(plan.games, flight=1, split_wall=True, outside=[0b1010]), Buffers(ROOM)
    while (c := eng.collect(buf)) is not None:
        if eng.asked()[0]:
            eng.answer(eo.replies(eng.asked()[1]))
        x = buf.batch(c)
        if c.rows:
            with torch.no_grad():
                lg = run(batch_tensors(buf, c))
            got = [chose.pop(k) for k in _keys(x, x["game"])]
            worst = max(worst, max(float((a - b).abs().max()) for (a, _), b in zip(got, lg)))
        eng.apply(np.array([k for _, k in got]) if c.rows else np.zeros(0))
    (f,) = eng.finished()
    log = gzip.open(tmp_path / f"arena-{BASE}-{0:06d}.json.gz", "rt").read().splitlines()
    assert not chose and worst < 1e-4 and f.log[1:] == log[1:] and list(f.scores) == r.scores[0].tolist()


def test_a_small_buffer_only_delays() -> None:
    """Games that do not fit wait for the next batch: the same games in the end."""
    games = _plan(4)
    (a, e), (b, f) = _play(games, flight=4), _play(games, Room(3, 2, 200, 200), flight=3, threads=2)
    assert e.deferred == 0 < f.deferred
    assert {g: x.log for g, x in a.items()} == {g: x.log for g, x in b.items()}


def test_games_can_come_while_others_are_played() -> None:
    games = _plan(4)
    want, _ = _play(games, flight=2)

    def feed(eng: Engine, x: dict, keys: list, act: np.ndarray) -> None:
        if more and not eng.queued:
            eng.feed([more.pop(0)])
        eng.apply(act)

    more = games[1:]
    got, eng = _play(games[:1], on_batch=feed, flight=2)
    assert eng.queued == 0 and {g: x.log for g, x in got.items()} == {g: x.log for g, x in want.items()}


def test_misuse_stops() -> None:
    """Illegal indices, a wrong number of actions, calls out of turn and buffers too small for one game are errors."""
    eng, buf = Engine(_plan(1), flight=1), Buffers(ROOM)
    with pytest.raises(RuntimeError, match="collect"):
        eng.apply(np.zeros(1))
    n = eng.collect(buf)
    with pytest.raises(RuntimeError, match="apply"):
        eng.collect(buf)
    with pytest.raises(RuntimeError, match="actions for"):
        eng.apply(np.zeros(n.rows + 1))
    with pytest.raises(RuntimeError, match="not legal"):
        eng.apply(np.full(n.rows, np.flatnonzero(buf.x["legal"][0] == 0)[0]))
    with pytest.raises(RuntimeError, match="earlier error"):    # (its games are half played)
        eng.apply(np.zeros(n.rows))
    with pytest.raises(RuntimeError, match="alone needs"):
        Engine(_plan(1), flight=1).collect(Buffers(Room(8, 8, 0, 8)))
