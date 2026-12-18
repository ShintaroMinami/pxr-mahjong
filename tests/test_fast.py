"""model.fast and model.runner (and the CUDA kernels, where there is a GPU and nvcc) against the policy's logits as the
player computes them, on the batches of three single-kyoku games (on the GPU their first TICKS batches); the fallback to
plain PyTorch.  The runner's CUDA graphs with and without torch.compile: test_compiled."""
from __future__ import annotations

import json
import os
import shutil
import warnings
from pathlib import Path

import pytest
import torch

from pxr_mahjong.accel.build import nvcc
from pxr_mahjong.accel.stage import Mirror
from pxr_mahjong.model import runner as R
from pxr_mahjong.model.fast import FastPolicy, flat_events
from pxr_mahjong.model.layers import NEG
from pxr_mahjong.model.policy import Policy
from pxr_mahjong.model.runner import Runner
from pxr_mahjong.play.player import PxrPlayer

TINY = dict(
    d=32,
    heads=2,
    hand_layers=1,
    rounds=1,
    tau=0.01,
    wait_pts=True,
    dp_mode="tsumo_unseen",
    reader=dict(d=32, dl=8, dp=32, heads=2, layers=1, cr=True, ffn_h=48),
)
# the shapes the kernels are written for
LARGE = dict(
    d=256,
    heads=8,
    hand_layers=2,
    rounds=4,
    tau=0.01,
    wait_pts=True,
    dp_mode="tsumo_unseen",
    reader=dict(d=128, dl=16, dp=96, heads=4, layers=2, cr=True, ffn_h=384),
)
SMALL = dict(
    d=128,
    heads=4,
    hand_layers=2,
    rounds=2,
    tau=0.01,
    wait_pts=True,
    dp_mode="tsumo_unseen",
    reader=dict(d=128, dl=16, dp=96, heads=4, layers=2, cr=False, ffn_h=192),
)
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available() or nvcc() is None, reason="needs a GPU and nvcc")
TICKS = 24                                                    # the batches played on the GPU (river sizes 15 and 31)


class _Enough(Exception):
    """The batches wanted are there: the play stops."""


class _Keep(PxrPlayer):
    """Keeps every batch on the host: the model's inputs (model.fast's form) and its logits; stops after `ticks`."""

    ticks: int | None = None

    def _carry(self, x: dict) -> tuple:
        x_ = flat_events(x) if x["_L"] else x                   # (a batch may be without a new event)
        self.x = {k: v.to("cpu", copy=True) for k, v in x_.items() if torch.is_tensor(v)}
        return super()._carry(x)

    def _logits(self, todo: list) -> tuple:
        out = super()._logits(todo)
        self.got = [*getattr(self, "got", []), (self.x, out[0].to("cpu", copy=True))]
        if self.ticks is not None and len(self.got) >= self.ticks:
            raise _Enough
        return out


_PLAYED: dict[str, tuple[dict, list, Path]] = {}


def _batches(config: dict, path: Path, dev: str = "cpu", ticks: int | None = None) -> tuple[Policy, list]:
    """A random policy with every weight moved off its initial value (many start at 0, so a part left out would go
    unnoticed), its checkpoint
    at `path`, and the batches of three single-kyoku games played by it on `dev` in fp32 (the reference logits; played
    once per config, on the GPU for the kernels' shapes; a fresh copy of the policy each call); ticks: only the first
    batches."""
    from pxr_mahjong.arena.stream_match import stream_match
    key = json.dumps([config, ticks], sort_keys=True)
    if key not in _PLAYED:
        torch.manual_seed(0)
        m = Policy(**config).eval()
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.03 * torch.randn_like(p))
        torch.save({"config": m.config, "model": m.state_dict(), "step": 0}, path)
        old = {k: os.environ.get(k) for k in ("PXR_DEVICE", "PXR_AMP")}
        os.environ.update(PXR_DEVICE=dev, PXR_AMP="fp32")
        try:
            p = _Keep("p", ckpt=str(path))
            p.ticks = ticks
            stream_match([p] * 4, walls=3, wall_base=0, split_wall=False, rotate=False, flight=3, group=1, game_mode=0)
        except _Enough:
            pass
        finally:
            for k, v in old.items():
                os.environ.pop(k, None) if v is None else os.environ.update({k: v})
        _PLAYED[key] = {k: v.clone() for k, v in m.state_dict().items()}, p.got, path
    state, got, first = _PLAYED[key]
    if path != first:
        shutil.copyfile(first, path)
    m = Policy(**config).eval()
    m.load_state_dict(state)
    return m, got


def _compare(run: Runner, got: list, dev: str = "cpu") -> float:
    """The largest difference of the legal actions' logits."""
    worst = 0.0
    with torch.no_grad():
        for x, ref in got:
            lg = run({k: v.to(dev) for k, v in x.items()}).cpu()
            legal = x["legal"].bool()
            assert (lg[~legal] == NEG).all()
            worst = max(worst, float((lg - ref)[legal].abs().max()))
    return worst


def test_fast_policy_on_the_cpu(tmp_path) -> None:
    m, got = _batches(TINY, tmp_path / "tiny.pt")
    run = Runner(FastPolicy(m, torch.float32, slots=8), rows=32, events=256, trans=256, mb=5, emb=7, compiled=False)
    assert _compare(run, got) < 2e-4
    with torch.no_grad():                                         # other parameters through refresh
        for v in m.parameters():
            v.mul_(1.1)
        run.refresh()
        other = _compare(run, got)
        for v in m.parameters():
            v.div_(1.1)
        run.refresh()
    assert _compare(run, got) < 2e-4 < other
    # only some rows wanted: theirs are the same, and the states go on
    run = Runner(FastPolicy(m, torch.float32, slots=8), rows=32, events=256, trans=256, mb=5, emb=7, compiled=False)
    with torch.no_grad():
        for x, ref in got:
            on = torch.arange(0, len(ref), 2)
            assert float((run(x, on) - ref)[on][x["legal"].bool()[on]].abs().max()) < 2e-4


def test_the_player_through_model_fast(tmp_path, monkeypatch) -> None:
    """PXR_FAST=1 plays the same games, the slots' states kept when their number grows."""
    from pxr_mahjong.arena.stream_match import stream_match
    _, got = _batches(TINY, tmp_path / "tiny.pt")
    monkeypatch.setenv("PXR_DEVICE", "cpu")
    monkeypatch.setenv("PXR_FAST", "1")

    class Log(PxrPlayer):
        """Keeps the logits; makes the slots grow in the middle of the kyokus."""

        logits: list = []

        def _logits(self, todo: list) -> tuple:
            if len(self.logits) == 10:
                free, self.free = self.free, []
                self.free = [self._slot(), *self.free, *free]
            out = super()._logits(todo)
            self.logits.append(out[0].clone())
            return got[len(self.logits) - 1][1].clone(), out[1]      # the same moves, where two actions tie

    p = Log("p", ckpt=str(tmp_path / "tiny.pt"))
    stream_match([p] * 4, walls=3, wall_base=0, split_wall=False, rotate=False, flight=3, group=1, game_mode=0)
    assert p.counters["pool_slots"] == 512 and len(p.logits) == len(got)
    assert max(float((a - b)[x["legal"].bool()].abs().max()) for a, (x, b) in zip(p.logits, got)) < 2e-4


WHY = "made up by the test"


def test_fallback_to_plain_pytorch(tmp_path, monkeypatch) -> None:
    """Without the CUDA kernels (the reason made up here) load_runner raises, or with fallback warns once and gives
    runners on plain PyTorch with the player's logits; two of them (other weights) through arena.loop.Policies give each
    row a likeliest action of its own agent's runner."""
    from pxr_mahjong.arena.loop import Policies
    m, got = _batches(TINY, tmp_path / "a.pt")
    with torch.no_grad():
        for v in m.parameters():
            v.mul_(1.1)
    torch.save({"config": m.config, "model": m.state_dict(), "step": 0}, tmp_path / "b.pt")
    monkeypatch.setattr(R, "available", lambda: WHY)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    R._warn_plain.cache_clear()
    with pytest.raises(RuntimeError, match=WHY):
        R.load_runner(tmp_path / "a.pt", 8, 32)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        runs = [R.load_runner(tmp_path / f, 8, 32, int8=True, fallback=True) for f in ("a.pt", "b.pt")]
        alone = [R.load_runner(tmp_path / f, 8, 32, fallback=True) for f in ("a.pt", "b.pt")]
    said = [w for w in said if issubclass(w.category, RuntimeWarning)]
    assert len(said) == 1 and WHY in str(said[0].message)
    assert all(r.kernels is None and not r.native and not r.int8 and r.f.dev.type == "cpu" for r in runs)
    pol = Policies(runs)
    with torch.no_grad():
        for x, ref in got[:8]:
            n, legal = len(ref), x["legal"].bool()
            lg = [r(x) for r in alone]
            assert float((lg[0] - ref)[legal].abs().max()) < 2e-4
            who, out = torch.arange(n) % 2, torch.full((n,), -1, dtype=torch.int32)
            pol.launch(pol.stage(x, Mirror()), who, out)
            mine = torch.where(who[:, None] == 0, lg[0], lg[1])
            assert (mine.gather(1, out.long()[:, None])[:, 0] > mine.max(1).values - 1e-4).all()


def _spread(got: list) -> float:
    return max(float(lg[x["legal"].bool()].std()) for x, lg in got)


@needs_gpu
@pytest.mark.parametrize(("config", "int8"), [(LARGE, False), (SMALL, True)], ids=["large-fp16", "small-int8"])
def test_kernels(tmp_path, int8, config) -> None:
    """The kernels (in two chunks, eager) against the policy, and far from it with other parameters (refresh)."""
    m, got = _batches(config, tmp_path / "model.pt", "cuda", TICKS)
    run = Runner(
        FastPolicy(m.cuda(), torch.float16, slots=8),
        rows=32,
        events=256,
        trans=256,
        mb=6,
        emb=8,
        compiled=False,
        cuda=True,
        chunk=3,                                                  # the blocks in two chunks, as with the default sizes
        int8=int8,
    )
    with torch.no_grad():                                         # other parameters, then these again through refresh
        for v in run.f.m.parameters():
            v.mul_(1.1)
        run.refresh()
        far = _compare(run, got, "cuda")
        for v in run.f.m.parameters():
            v.div_(1.1)
        run.refresh()
    spread, worst = _spread(got), _compare(run, got, "cuda")
    assert worst < (0.5 if int8 else 0.02) * spread and 3 * worst < far, (worst, spread, far)


@needs_gpu
def test_runners_side_by_side(tmp_path) -> None:
    """Three runners in one process, of other micro-batches, each batch staged while the GPU still has pending writes to
    freed memory that the mirrors' new tensors may reuse: each runner's logits are those it gives alone."""
    m, got = _batches(SMALL, tmp_path / "model.pt", "cuda", TICKS)
    got, mbs = got[:8], (6, 4, 6)
    m = m.cuda()

    def make(mb: int) -> Runner:
        f = FastPolicy(m, torch.float16, slots=8)
        return Runner(f, rows=32, events=256, trans=256, mb=mb, emb=8, compiled=False, cuda=True)

    def pinned(x: dict) -> dict:
        return {k: v.pin_memory() for k, v in x.items()}

    def busy(run: Runner, x: dict) -> None:
        """Blocks of the sizes a new mirror of x takes, freed with 0xff still to be written into them after a wait."""
        junk = [
            torch.empty(max(len(v), run.cap[run.axis(k)]), *v.shape[1:], dtype=v.dtype, device="cuda")
            for _ in range(2)
            for k, v in x.items()
        ]
        torch.cuda._sleep(50_000_000)
        for j in junk:
            j.view(torch.uint8).fill_(255)

    with torch.no_grad():
        alone = []
        for mb in mbs:
            run, mirror = make(mb), Mirror()
            alone.append([run(run.stage(pinned(x), mirror)).clone() for x, _ in got])
        runs, mirrors = [make(mb) for mb in mbs], [Mirror() for _ in mbs]
        for i, (x, _) in enumerate(got):
            for run, mirror, own in zip(runs, mirrors, alone):
                x_ = pinned(x)
                busy(run, x_)
                staged = run.stage(x_, mirror)
                torch.cuda.synchronize()
                assert all(torch.equal(staged["gpu"][k].cpu(), v) for k, v in staged["host"].items()), i
                lg, ref = run(staged), own[i]
                # the calls' logits sum with atomics: not the same bits from run to run
                assert torch.equal(lg[:, :113], ref[:, :113]) and float((lg - ref).abs().max()) < 1e-2, i


@needs_gpu
def test_the_kernels_say_what_they_cannot_run(tmp_path) -> None:
    for config, dt, what in ((TINY, torch.float16, "heads"), (SMALL, torch.bfloat16, "fp16")):
        with pytest.raises(ValueError, match=what):
            Runner(FastPolicy(Policy(**config).cuda().eval(), dt, slots=8), compiled=False, cuda=True)
