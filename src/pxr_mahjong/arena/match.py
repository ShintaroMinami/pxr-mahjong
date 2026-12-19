"""A match chunk on yamawake's standard split walls: side A against side B, every wall in all its rotations.

    python -m pxr_mahjong.arena.match --agent pxr:<weights> --opponent suzume --walls 1000 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pxr_mahjong.util.config import args_config, parse_args
from pxr_mahjong.util.progress import log_line

if TYPE_CHECKING:
    import numpy as np

    from pxr_mahjong.arena.stream_match import StreamResult

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS")
OUTPUTS = ("summary.json", "scores.npz", "partial.json")
PER_SLOT = 171                  # approximate decisions per hanchan of an observation-lane slot (for the ETA)
NOTE = "walls: yamawake standard split set"


def add_match_args(ap: argparse.ArgumentParser, launch: bool = False) -> None:
    """Add the match's options; without `launch`, launch's own options are accepted and ignored."""
    ap.add_argument("--agent", required=True,
                    help="side A: pxr[:<weights>][:KEY=VALUE...] (plugin), ext:<path.py>:<Class> or a yamawake spec")
    ap.add_argument("--opponent", default="suzume", help="side B (as --agent)")
    ap.add_argument("--lineup", default="2v2", choices=("2v2", "1v3"))
    ap.add_argument("--walls", type=int, required=True, help="walls of the standard set from --offset")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", nargs=2, default=None, metavar=("A", "B"), help="the agents' labels (no A: / B:)")
    ap.add_argument("--sides", nargs=2, default=["challenger", "baseline"], metavar=("A", "B"),
                    help="the sides' keys in the summary")
    ap.add_argument("--single-kyoku", action="store_true", help="one kyoku per game (East 1)")
    ap.add_argument("--threads", type=int, default=0, help="torch / BLAS / rayon threads (0: their defaults)")
    ap.add_argument("--record-format", default="records", choices=("records", "mjai"),
                    help="the game logs in <out>/logs: yamawake records (one directory of arrays) or gzipped mjai")
    ap.add_argument("--flight", type=int, default=160, help="games in flight")
    ap.add_argument("--group", type=int, default=4, help="games per loop")
    ap.add_argument("--report-every", type=int, default=20, help="running results every N finished games")
    ap.add_argument("--note", default=NOTE, help="a free-text note recorded in summary.json (e.g. the models, walls)")
    if not launch:
        for opt, typ in (("--procs", int), ("--chunk", int), ("--every", float)):
            ap.add_argument(opt, type=typ, default=None, help=argparse.SUPPRESS)


def check_fresh(out: Path) -> None:
    """SystemExit if `out` holds a match's outputs."""
    held = [str(out / f) for f in OUTPUTS if (out / f).exists()]
    if (out / "logs").is_dir() and any((out / "logs").iterdir()):
        held.append(str(out / "logs") + "/")
    if held:
        raise SystemExit(f"{out} holds a run's outputs ({', '.join(held)}): move them away first")


def set_threads(n: int) -> None:
    """Set the native thread counts before numpy, torch and the Rust pools start (0 leaves them)."""
    if n:
        for v in THREAD_VARS:
            os.environ[v] = str(n)


def default_label(spec: str) -> str:
    """An agent's label from its spec: the weights of pxr:, else the spec's kind."""
    kind = spec.partition(":")[0]
    if kind == "pxr":
        from pxr_mahjong.paths import default_model
        from pxr_mahjong.play.spec import parse
        return (parse(spec)[0] or default_model()).rsplit("/", 1)[-1]
    return kind


def build_agent(spec: str, name: str) -> Any:
    """The agent of a spec, labeled `name`."""
    kind, _, arg = spec.partition(":")
    if kind == "pxr":                                   # as yamawake seats it (plugin): pxr[:<weights>][:KEY=VALUE...]
        from pxr_mahjong.paths import default_model
        from pxr_mahjong.play.player import PxrPlayer
        from pxr_mahjong.play.spec import parse
        weights, settings = parse(spec)
        return PxrPlayer(name, ckpt=weights or default_model(), **settings)
    if kind == "ext" and arg:
        from pxr_mahjong.play.external import ExternalPlayer
        return ExternalPlayer(arg, name=name)
    import yamawake
    try:
        agent = yamawake.build_agent(spec)
    except ValueError as e:
        raise SystemExit(f"unknown agent {spec!r} (pxr[:<weights>][:KEY=VALUE...], ext:<path.py>:<Class>, or "
                         f"yamawake's: {e})") from None
    agent.name = name
    return agent


class Progress:
    """Progress hook: games done, decisions, elapsed time and ETA every `every` games or `seconds`."""

    def __init__(self, every: int, per_game: int, log: Callable[[str], None], seconds: float = 120.0) -> None:
        self.every, self.per_game, self.log, self.seconds = every, per_game, log, seconds
        self.last, self.t0 = 0, time.time()
        self.t_last = self.t0

    def __call__(self, done: int, total: int, decisions: int) -> None:
        now = time.time()
        if done >= self.last + self.every or done == total or now - self.t_last >= self.seconds:
            self.last, self.t_last = done, now
            el = now - self.t0
            frac = max(done / total, min(decisions / (self.per_game * total), 0.999))
            eta = el / frac * (1 - frac) if frac > 0 else float("nan")
            self.log(f"[games] {done}/{total}, decisions {decisions:,}, elapsed {el / 60:.1f} min, ETA "
                     f"{eta / 60:.1f} min")


class Running:
    """on_games hook: every `every` finished games, log the running results and write OUT/partial.json."""

    def __init__(self, out: Path, wall0: int, every: int, slots: dict, log: Callable[[str], None]) -> None:
        self.out, self.wall0, self.every, self.slots, self.log = out, wall0, every, slots, log
        self.last = 0

    def __call__(self, r: StreamResult, idx: list[int]) -> None:
        if r.games >= self.last + self.every:
            self.last = r.games
            self.write(r.ranks(), r.done, r.protocol, r.seconds)

    def write(self, ranks: np.ndarray, done: np.ndarray, protocol: dict, seconds: float, final: bool = False) -> None:
        """Write partial.json and log the running line."""
        from pxr_mahjong.arena import summary as S
        p = S.partial(ranks, done, int(protocol["walls"]), int(protocol["rotations"]), self.slots, self.wall0)
        p.update(final=final, elapsed_s=float(seconds))
        tmp = self.out / "partial.json.tmp"                    # atomic: launch reads it while the chunk runs
        tmp.write_text(json.dumps(p))
        os.replace(tmp, self.out / "partial.json")
        self.log(f"[running] {S.running_text(S.running([p]))}, elapsed {seconds / 60:.1f} min")


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_match_args(ap)
    a = parse_args(ap, argv)
    set_threads(a.threads)
    import numpy as np
    from yamawake import lineup
    from yamawake.agents import LANE_OBSERVATION
    from yamawake.driver import HANCHAN
    from yamawake.match import match_plan
    from yamawake.walls import standard_walls

    from pxr_mahjong.arena import summary as S
    from pxr_mahjong.arena.stream_match import stream_match
    out = Path(a.out)
    check_fresh(out)
    out.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        log_line(msg, out / "run.log")
    std = standard_walls()
    if a.offset + a.walls > std["walls"]:
        raise SystemExit(f"the standard set holds {std['walls']} walls")
    wall0 = int(std["wall_base"]) + a.offset
    labels = a.names or [default_label(s) for s in (a.agent, a.opponent)]
    log(f"[load] A {a.agent}, B {a.opponent}; threads {a.threads or 'default'}"
        + (f", config {args_config(a)}" if args_config(a) else ""))
    agents = [build_agent(a.agent, f"A:{labels[0]}"), build_agent(a.opponent, f"B:{labels[1]}")]
    log(f"[load] done: {[ag.describe() for ag in agents]}")
    sides = list(a.sides)
    slots = S.side_slots(a.lineup, sides)
    players = lineup(agents[0], agents[1], a.lineup)
    plan = match_plan(players, walls=a.walls, wall_base=wall0)
    rot, games = plan.rotations, len(plan.games)
    flight = min(a.flight, games)
    per_game = PER_SLOT * sum(getattr(p, "lane", LANE_OBSERVATION) == LANE_OBSERVATION for p in players)
    per_game = max(per_game // (8 if a.single_kyoku else 1), 1)
    log(f"[start] {a.lineup} {sides[0]} {agents[0].name} (slots {slots[sides[0]]}) vs {sides[1]} {agents[1].name} "
        f"(slots {slots[sides[1]]}), standard split walls {a.offset} .. {a.offset + a.walls - 1} (wall ids "
        f"from {wall0}) x {rot} rotations = {games} {'single kyoku' if a.single_kyoku else 'hanchan'}, flight "
        f"{flight}, group {a.group}; out {out}")
    rep = Running(out, wall0, a.report_every, slots, log)
    r = stream_match(players, walls=a.walls, wall_base=wall0, flight=flight, group=a.group,
                     game_mode=0 if a.single_kyoku else HANCHAN, record_logs=out / "logs", on_games=rep,
                     record_format=a.record_format, progress=Progress(10 ** 9, per_game, log))
    rep.write(r.ranks(), r.done, r.protocol, r.seconds, final=True)
    np.savez(out / "scores.npz", scores=r.scores, seat_of_slot=r.seat_of_slot, protocol=json.dumps(r.protocol),
             agents=json.dumps([ag.describe() for ag in agents]))
    n_dec = [b[0] for b in r.batches]
    if n_dec:                                             # none when no agent plays on the observation lane
        log(f"[stream] ticks {len(n_dec)}, decisions per tick mean {np.mean(n_dec):.1f}, median "
            f"{np.median(n_dec):.0f}, p10 {np.percentile(n_dec, 10):.0f}")
    log(f"[match] {r.games} games in {r.seconds:.0f}s")
    log("[write] summary from the scores and the logs")
    scores, sos = np.asarray(r.scores), np.asarray(r.seat_of_slot)
    s = {"sides": sides, "lineup": a.lineup, "protocol": r.protocol, "games": int(r.games),
         "walls": a.walls, "offset": a.offset, "seconds": float(r.seconds),
         "names": {side: ag.name for side, ag in zip(sides, agents)},
         "settings": {side: ag.describe() for side, ag in zip(sides, agents)},
         "note": a.note, "config": args_config(a)}
    s.update(S.match_stats(scores, sos, S.final_pts(scores, r.rule), a.walls, int(r.protocol["rotations"]), slots,
                           wall0, out / "logs"))
    s["time_stats"] = [{"name": n, "decisions": d, "seconds": t, "ms_per_decision": 1e3 * t / max(d, 1)}
                       for n, (d, t) in zip([ag.name for ag in agents] + ["arena"], r.timing)]
    s["stream"] = {"ticks": len(r.batches), "decisions_per_tick": [b[0] for b in r.batches]}
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=float))
    for line in S.report_lines(s):
        log(line)
    log(f"[save] {out / 'summary.json'}")


if __name__ == "__main__":
    main()
