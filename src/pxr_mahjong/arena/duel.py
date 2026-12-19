"""A 2v2 between two policies of this package on batched Rust engines and the GPU (on the CUDA kernels where they can be
used, else on plain PyTorch: model.runner.load_runner): the same split walls from both seatings.  arena.match is the
general one (any agent, logs, rates).

    python -m pxr_mahjong.arena.duel --a <weights> --b <other weights> --walls 5000 --save work/duels/a.npz
    python -m pxr_mahjong.arena.duel --show work/duels/a.npz work/duels/b.npz      # (b less a, wall by wall)

Prints A's mean rank, the mean of each points table in --points (pt: Tenhou's placement points plus 1 per 1,000 points
won or lost; rl: RiichiLab's placement points) and the mean score per game, each with its SE.  rl is the placement
points of RiichiLab (riichi.dev): 100 / 55 / -10 / -145.  The four seats' ranks sum to 10 and their points to 0, so a
side's mean is the even one plus half the difference between the sides, which is what is taken per wall and saved
(summary.per_wall), with every game's final scores (`scores`, `is_a`: A's seats, `wall`).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from yamawake.match import match_plan

from pxr_mahjong.arena.loop import Loop, Policies, flight_for
from pxr_mahjong.arena.summary import RIICHILAB, TENHOU, mean_se, per_wall
from pxr_mahjong.model.runner import load_runner

POINTS = {"pt": TENHOU, "rl": RIICHILAB}
EVEN = {"rank": 2.5}                                    # a side's mean when both are even (0 for the others)


def play(a: str, b: str, games: list, flight: int = 2000, engines: int = 3, threads: int = 3,
         int8: bool = False, inductor: bool = False) -> np.ndarray:
    """The final scores (games, 4) of a match plan's games between the policies a (agent 0) and b, each playing its
    action with the highest probability; flight: games at a time per engine; int8: A's products on INT8 (to measure
    what that costs); inductor: the runners' code between the kernels through torch.compile (model.runner.Runner:
    faster play, but minutes of compiling at the first start)."""
    flight, rows = flight_for(len(games), flight, engines)
    pol = Policies([load_runner(ref, flight * engines, rows, int8=q, fallback=True, inductor=inductor)
                    for ref, q in ((a, int8), (b, False))])
    return Loop.of_games(games, pol, engines=engines, flight=flight, threads=threads).run()


def show(files: list[Path]) -> None:
    """A's own means of each saved match; each later one less the first, wall by wall."""
    Z = [dict(np.load(f)) for f in files]
    for i, (f, z) in enumerate(zip(files, Z)):
        keys = [k for k in ("rank", *POINTS, "score") if k in z]
        means = {k: mean_se(z[k] / 2) for k in keys}
        print(f"{f}: {len(z['rank'])} walls, " + ", ".join(f"{k} {EVEN.get(k, 0.0) + m:+.4f} ± {se:.4f}"
                                                           for k, (m, se) in means.items()))
        if i and len(z["rank"]) == len(Z[0]["rank"]):
            diff = {k: mean_se((z[k] - Z[0][k]) / 2) for k in keys if k in Z[0]}
            print(f"  less {files[0]}: " + ", ".join(f"{k} {m:+.4f} ± {se:.4f}" for k, (m, se) in diff.items()))


def main() -> None:
    """Play a match, or show saved ones."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", help="a registered model's name or a checkpoint's file (to play)")
    ap.add_argument("--b", help="the same, the other side (to play)")
    ap.add_argument("--walls", type=int, default=1000)
    ap.add_argument("--base", type=int, help="the first wall's id in a recorded set (by default the standard set)")
    ap.add_argument("--wall-seed", type=int, help="play the walls of this seed instead (yamawake's seeded walls)")
    ap.add_argument("--flight", type=int, default=2000)
    ap.add_argument("--engines", type=int, default=3)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--int8", action="store_true", help="A on INT8 (to measure what that costs)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the code between the kernels: faster play "
                    "for long matches; the first start compiles for minutes")
    ap.add_argument("--points", default="pt,rl", help=f"the points tables per wall, of {', '.join(POINTS)}")
    ap.add_argument("--save", type=Path, help="an .npz for the differences per wall (not overwritten)")
    ap.add_argument("--show", type=Path, nargs="+", help="saved matches: nothing is played")
    a = ap.parse_args()
    points = {k: POINTS[k] for k in a.points.split(",")}
    if a.show:
        return show(a.show)
    if not (a.a and a.b and a.save):
        ap.error("--a, --b and --save are needed to play")
    if a.save.exists():
        ap.error(f"{a.save} exists")
    if a.base is not None and a.wall_seed is not None:
        ap.error("--base and --wall-seed exclude each other")
    games = match_plan(["a", "b", "a", "b"], walls=a.walls, wall_base=a.base, wall_seed=a.wall_seed).games
    scores = play(a.a, a.b, games, a.flight, a.engines, a.threads, a.int8, a.compile)
    a.save.parent.mkdir(parents=True, exist_ok=True)
    is_a = np.array([g.seat_agent for g in games]) == 0
    wall = np.unique([g.wall for g in games], return_inverse=True)[1]
    np.savez(a.save, **per_wall(games, scores, points), scores=scores, is_a=is_a, wall=wall)
    show([a.save])


if __name__ == "__main__":
    main()
