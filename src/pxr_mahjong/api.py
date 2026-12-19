"""The import API (`import pxr_mahjong as pxr`): a player from weights, a 2v2 between two policies, the registered
names.

    player = pxr.load()                                       # a PxrPlayer of the published weights, on a GPU if any
    pxr.duel("<weights>", "<other weights>", walls=100)       # A's mean rank and points, with their SEs
    pxr.models()                                              # the registered weights' names
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pxr_mahjong.play.player import PxrPlayer


def load(weights: str | Path | None = None, *, device: str | None = None, sample: str | None = None,
         seed: int | None = None, threads: int | None = None) -> PxrPlayer:
    """A player of a policy's weights: on a CUDA GPU on the CUDA kernels where they can be used, else on plain PyTorch
    (float16 on CUDA, float32 on MPS and the CPU).

    Each setting left None takes its environment variable's value (PXR_DEVICE, PXR_SAMPLE, PXR_SEED, PXR_THREADS),
    else its default.

    Args:
        weights: A registered model's name (`models()`; the published weights are downloaded into the cache the first
            time) or a checkpoint's path (None: the published weights, the catalogue's "default").
        device: The torch device ("cuda", "mps", "cpu"; default: a CUDA GPU, else MPS, else the CPU with a warning).
        sample: How each action is chosen: "deterministic" (the one with the highest probability) or "stochastic"
            (drawn by the policy's probabilities).
        seed: The sampling's seed (default 0).
        threads: On the CPU, torch's threads (default: chosen for each batch by its size and the CPUs available).

    Returns:
        A PxrPlayer: `act(obs)` for one riichienv Observation at a time (one player per table), `act_batch(decisions)`
        for a list of yamawake Decisions of any tables.
    """
    from pxr_mahjong.paths import default_model
    from pxr_mahjong.play.player import PxrPlayer
    weights = default_model() if weights is None else weights
    p = Path(weights)
    name = p.stem if p.suffix in (".pt", ".pth") else p.name
    return PxrPlayer(name, ckpt=weights, device=device, sample=sample, seed=seed, threads=threads)


def duel(a: str | Path, b: str | Path, *, walls: int, wall_seed: int | None = None,
         points: Sequence[str] | str = ("pt", "rl"),
         flight: int = 2000, engines: int = 3, threads: int = 3, compile: bool = False) -> dict:
    """A 2v2 between the policies a and b on yamawake's split walls, each wall played from both seatings, each policy
    playing its actions with the highest probability (`python -m pxr_mahjong.arena.duel`): on the GPU's CUDA
    kernels where they can be used, else on plain PyTorch (with a warning).

    Args:
        a: The policy A: a registered model's name or a checkpoint's path.
        b: The policy B, the same.
        walls: The number of walls (two games each).
        wall_seed: Play the walls of this seed (yamawake's seeded walls, as `run_match(wall_seed=...)`) instead of
            yamawake's standard set.
        points: The points tables to average: "pt" (Tenhou's placement points plus 1 per 1,000 points won or lost),
            "rl" (RiichiLab's placement points 100 / 55 / -10 / -145); a sequence or a comma-separated string.
        flight: Games at a time per engine.
        engines: The Rust engines (each on threads of its own).
        threads: Threads per engine.
        compile: torch.compile the code between the kernels (faster play, minutes of compiling at the first start).

    Returns:
        `{"walls", "games", "rank", "rank_se", <table>, <table>_se..., "score", "score_se"}`: A's mean rank (2.5 when
        even), mean points per table and mean score in thousands won (0 when even), each with its standard error over
        the walls.
    """
    from yamawake.match import match_plan

    from pxr_mahjong.arena.duel import EVEN, POINTS, play
    from pxr_mahjong.arena.summary import mean_se, per_wall
    keys = points.split(",") if isinstance(points, str) else list(points)
    if bad := [k for k in keys if k not in POINTS]:
        raise ValueError(f"unknown points tables {bad} (of {', '.join(POINTS)})")
    games = match_plan(["a", "b", "a", "b"], walls=walls, wall_seed=wall_seed).games
    scores = play(a, b, games, flight, engines, threads, inductor=compile)
    out: dict = {"walls": walls, "games": len(games)}
    for k, v in per_wall(games, scores, {k: POINTS[k] for k in keys}).items():
        m, se = mean_se(v / 2)
        out[k], out[f"{k}_se"] = EVEN.get(k, 0.0) + m, se
    return out


def models() -> list[str]:
    """The registered weights' names (in a source checkout of the repository, its own manifests' too).

    Returns:
        The names, sorted; each can be given to `load` and `duel`.
    """
    from pxr_mahjong.paths import models as registered
    return sorted(registered())
