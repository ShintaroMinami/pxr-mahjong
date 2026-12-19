"""play.player.PxrPlayer: a player reused in RiichiEnv's loop against a fresh one, its runner grown in the middle of
games, its settings, the player spec of yamawake and arena.match, act_mjai.  (Its moves against the engine's on the
same games: test_engine.)"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from pxr_mahjong.play.player import PxrPlayer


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
    assert play([p] * 4, 2) == play([PxrPlayer("fresh", ckpt=ckpt)] * 4, 2) and p.seats.games == 1   # (game 0)


def test_a_player_recovers_from_an_error(tmp_path, monkeypatch) -> None:
    """A turn that fails (a line that is not mjai) leaves no game behind: the player then plays a game as a fresh one
    does."""
    from riichienv import GameRule, RiichiEnv
    monkeypatch.setenv("PXR_DEVICE", "cpu")
    ckpt = _tiny(tmp_path)

    def play(p: PxrPlayer) -> list:
        env = RiichiEnv(game_mode="4p-red-single", rule=GameRule.default_tenhou(), seed=4)
        obs, moves = env.reset(), []
        while not env.done():
            acts = {i: p.act(o) for i, o in obs.items()}
            moves += [str(a) for _, a in sorted(acts.items())]
            obs = env.step(acts)
        return moves

    p = PxrPlayer("p", ckpt=ckpt)
    obs = RiichiEnv(game_mode="4p-red-single", rule=GameRule.default_tenhou(), seed=4).reset()
    i, o = next(iter(obs.items()))
    with pytest.raises(RuntimeError):
        p._act([(0, i, o, o.new_events() + ["not mjai"])])
    assert play(p) == play(PxrPlayer("fresh", ckpt=ckpt))


def test_the_runner_grows_with_the_games(tmp_path, monkeypatch) -> None:
    """Three single-kyoku games, all four seats one player, sampling: a player whose runner grows twice in the middle of
    the kyokus (its slots doubled, the games' states kept) samples the moves of one that had room from the start."""
    from pxr_mahjong.arena.stream_match import stream_match
    from pxr_mahjong.play import player as P
    monkeypatch.setenv("PXR_DEVICE", "cpu")
    ckpt = _tiny(tmp_path)

    class Grow(PxrPlayer):
        """Grows at its 10th and 20th calls; keeps every move."""

        def _act(self, turns: list) -> list:
            self.calls = getattr(self, "calls", 0) + 1
            if self.calls in (10, 20):
                self._grow()
            out = super()._act(turns)
            self.moves = [*getattr(self, "moves", []), *map(str, out)]
            return out

    def play(p: Grow) -> list:
        stream_match([p] * 4, walls=3, wall_base=0, split_wall=False, rotate=False, flight=3, group=1, game_mode=0)
        return p.moves

    want = play(Grow("a", ckpt=ckpt, sample="stochastic", seed=1))
    monkeypatch.setattr(P, "SLOTS", 3)
    grown = Grow("b", ckpt=ckpt, sample="stochastic", seed=1)
    grown.calls = 30                                                      # no growth: three slots, three games
    assert play(grown) == want and grown.run.f.slots == 3
    grown = Grow("c", ckpt=ckpt, sample="stochastic", seed=1)
    assert play(grown) == want and grown.calls > 20 and grown.run.f.slots == 12


def _tiny(tmp_path) -> str:
    import torch
    from pxr_mahjong.model.policy import Policy
    torch.manual_seed(0)
    m, ckpt = Policy(**TINY), str(tmp_path / "tiny.pt")
    torch.save({"config": m.config, "model": m.state_dict(), "step": 0}, ckpt)
    return ckpt


def _no_gpu(monkeypatch) -> None:
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)


def test_default_device(monkeypatch) -> None:
    """A player given no device takes a CUDA GPU, else MPS, else the CPU with a warning."""
    import torch

    from pxr_mahjong.play.player import default_device
    _no_gpu(monkeypatch)
    with pytest.warns(UserWarning, match="no GPU"):
        assert default_device() == "cpu"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert default_device() == "mps"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert default_device() == "cuda"


def test_published_weights_by_default(tmp_path, monkeypatch) -> None:
    """With no weights named, pxr.load and the spec `pxr[:KEY=VALUE...]` take the catalogue's default."""
    import yamawake

    import pxr_mahjong as pxr
    from pxr_mahjong import paths
    from pxr_mahjong.play.spec import parse
    assert paths.default_model() in paths.models()
    assert parse("pxr") == (None, {})
    assert parse("pxr:sample=stochastic:seed=2") == (None, {"sample": "stochastic", "seed": 2})
    assert parse("pxr:w.pt:seed=2") == ("w.pt", {"seed": 2})
    ckpt = _tiny(tmp_path)
    monkeypatch.setattr(paths, "default_model", lambda: ckpt)
    assert pxr.load(device="cpu").ckpt == ckpt
    p = yamawake.build_agent("pxr:device=cpu")
    assert isinstance(p, PxrPlayer) and p.ckpt == ckpt and p.name == "pxr:device=cpu"


def test_load_settings(tmp_path, monkeypatch) -> None:
    """pxr.load: an argument wins over its environment variable, which is the default of one left None."""
    import pxr_mahjong as pxr
    import torch
    ckpt = _tiny(tmp_path)
    for var in ("PXR_DEVICE", "PXR_THREADS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("PXR_SAMPLE", "stochastic")
    monkeypatch.setenv("PXR_SEED", "5")
    _no_gpu(monkeypatch)
    with pytest.warns(UserWarning, match="no GPU"):
        p = pxr.load(ckpt)
    assert isinstance(p, PxrPlayer) and p.name == "tiny" and p.device == "cpu" and p.run.f.dt == torch.float32
    assert p.sample == "stochastic" and p.gen.initial_seed() == 5
    assert p.run.kernels is None and p.describe()["dtype"] == "float32"
    p = pxr.load(ckpt, device="cpu", sample="deterministic", seed=7)
    assert p.sample == "deterministic" and p.gen.initial_seed() == 7


def test_yamawake_player_spec(tmp_path, monkeypatch) -> None:
    """yamawake's build_agent seats pxr:<weights>[:KEY=VALUE...] through the entry point: the spec's pairs win over the
    caller's options, other options are ignored, an unknown key stops."""
    import yamawake
    monkeypatch.delenv("PXR_SAMPLE", raising=False)
    ckpt = _tiny(tmp_path)
    spec = f"pxr:{ckpt}:sample=stochastic:seed=3"
    p = yamawake.build_agent(spec, device="cpu", seed=9, call="0")
    assert isinstance(p, PxrPlayer) and p.lane == "observation" and p.name == spec
    assert p.device == "cpu" and p.sample == "stochastic" and p.gen.initial_seed() == 3
    with pytest.raises(ValueError, match="KEY=VALUE"):
        yamawake.build_agent(f"pxr:{ckpt}:temperature=2")


def test_match_reads_pxr_specs_as_yamawake(tmp_path, monkeypatch) -> None:
    """arena.match seats pxr:<weights>[:KEY=VALUE...] as the plugin does, under its own label."""
    from pxr_mahjong.arena.match import build_agent, default_label
    monkeypatch.delenv("PXR_SAMPLE", raising=False)
    ckpt = _tiny(tmp_path)
    spec = f"pxr:{ckpt}:sample=stochastic:seed=4:device=cpu"
    assert default_label(spec) == Path(ckpt).name and default_label("suzume:call=0") == "suzume"
    p = build_agent(spec, "A")
    assert isinstance(p, PxrPlayer) and p.name == "A" and p.sample == "stochastic" and p.gen.initial_seed() == 4


def test_act_mjai_in_riichienv(tmp_path, monkeypatch) -> None:
    """act_mjai is act's move in mjai form: on the same observations, a second player's mjai reply selects the same
    action, with the seat as actor and tsumogiri on discards."""
    from riichienv import GameRule, RiichiEnv
    monkeypatch.setenv("PXR_DEVICE", "cpu")
    ckpt = _tiny(tmp_path)
    a, b = PxrPlayer("a", ckpt=ckpt), PxrPlayer("b", ckpt=ckpt)
    env = RiichiEnv(game_mode="4p-red-single", rule=GameRule.default_tenhou(), seed=3)
    obs, kinds = env.reset(), Counter()
    while not env.done():
        acts = {}
        for i, o in obs.items():
            acts[i], m = a.act(o), b.act_mjai(o)
            assert m["actor"] == i and o.select_action_from_mjai(m).encode() == acts[i].encode()
            if m["type"] == "dahai":
                assert m["tsumogiri"] == (acts[i].tile == o.drawn_tile)
            kinds[m["type"]] += 1
        obs = env.step(acts)
    assert kinds["dahai"] > 0
