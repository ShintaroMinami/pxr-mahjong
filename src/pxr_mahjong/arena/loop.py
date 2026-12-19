"""Games on the Rust engines with this process's policies on the GPU and, on outside seats, an opponent elsewhere: each
engine prepares its next batch on a thread of its own while the GPU runs the others'.

    pol = Policies.load(["<weights>", "<other weights>"], slots, rows)  # agent i plays by pol.runs[i]
    scores = Loop.of_games(games, pol).run()                            # (games, 4) final scores

    loop = Loop.of_games(games, Policies.load([a], slots, rows), Stub(), outside_agent=1)
    for t in loop:                                                      # every turn, as it is launched
        ...

An engine's turn (`turn`, on its thread): the opponent's replies (`receive`) and the GPU's actions (`wait`) of its
last batch into the engine (`act`), its next batch (`before_collect`, `collect`, `collected`), the outside seats'
decisions to the opponent (`send`) and the batch on its way to the GPU (`stage`).  Then, on the caller's thread,
`launch` queues the policies' work.  Subclasses change these steps.
"""
from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from pxr_mahjong.accel.pinned import pinned
from pxr_mahjong.accel.stage import Mirror
from pxr_mahjong.arena.opponents import Conn, Opponent
from pxr_mahjong.model.runner import ONE_GAME_ROWS, Runner, load_runner
from pxr_mahjong.play.engine import Buffers, Counts, Engine, batch_tensors, room_for


class Policies:
    """Runners of this process, agent i playing by runs[i], each its action with the highest probability."""

    def __init__(self, runs: Sequence[Runner]) -> None:
        self.runs = list(runs)

    @classmethod
    def load(cls, refs: Sequence[str | Path], slots: int, rows: int, **kw) -> Policies:
        """The runners of registered models or checkpoints' files (kw: load_runner's; without fallback=True they must
        run on the CUDA kernels)."""
        return cls([load_runner(ref, slots, rows, **kw) for ref in refs])

    def stage(self, x: dict[str, Tensor], mirror: Mirror) -> dict:
        """A batch on its way to the GPU (on the engine's thread)."""
        return self.runs[0].stage(x, mirror)

    @torch.no_grad()
    def launch(self, staged: dict, who: Tensor | None, out: Tensor, keep: list | None = None) -> None:
        """Queue the highest-probability actions of the batch's rows into `out` (page-locked int32); who: each row's
        agent (with more than one runner; each gives the logits of its own rows only); keep: a list to append the
        logits to."""
        each, best = [], []
        for i, run in enumerate(self.runs):
            lg = run(staged) if len(self.runs) == 1 else run(staged, (who == i).nonzero()[:, 0])
            each.append(lg)
            best.append(lg.argmax(1).int())
        if keep is not None:
            keep.append(each)
        if len(best) > 1:
            w = who.to(best[0].device, non_blocking=True)
            pick = best[-1]
            for i in range(len(best) - 2, -1, -1):
                pick = torch.where(w == i, best[i], pick)
            best = [pick]
        out[:len(best[0])].copy_(best[0], non_blocking=True)

    def warm(self) -> None:
        """Capture every runner's graphs now."""
        for run in self.runs:
            run.warm()

    @property
    def n_graphs(self) -> int:
        return sum(run.n_graphs for run in self.runs)


@dataclass
class Turn:
    """An engine's batch: its counts (None: the engine is done), the staged batch for the policies, each row's agent,
    the outside decisions sent, the GPU's event recorded after its actions, and what the turn made (`collected`'s)."""
    k: int
    n: Counts | None
    x: dict | None = None
    who: Tensor | None = None
    asked: int = 0
    ready: torch.cuda.Event | None = None
    out: Any = None


@dataclass
class Took:
    """Seconds spent by part (engine threads: engine, stage, opponent_wait, gpu_wait; caller: launch) and counts."""
    seconds: dict[str, float] = field(default_factory=lambda: dict.fromkeys(
        ("engine", "stage", "opponent_wait", "gpu_wait", "launch"), 0.0))
    rows: int = 0
    asked: int = 0
    over: int = 0


class Loop:
    """Engines in lockstep with the policies (see the module docstring)."""

    def __init__(self, engines: Sequence[Engine], buffers: Sequence[Buffers], rows: int,
                 policies: Policies | None = None, opponent: Opponent | None = None,
                 agents: Sequence[Tensor] | None = None, games: Sequence[int] | None = None, logs: bool = False,
                 timing: bool = False) -> None:
        """rows: the most decisions of a batch; agents: per engine (games, seats) the agent of each seat (who plays a
        row, with more than one policy); games: per engine the number of its first game and the step to the next (the
        final scores' rows: first + step * the engine's game); logs: keep the finished games' mjai logs; timing: time
        the GPU's work (timing events)."""
        self.engs, self.bufs, self.policies, self.opponent = list(engines), list(buffers), policies, opponent
        E = len(self.engs)
        self.agents, self.place = agents, games or [(k, E) for k in range(E)]
        self.conns: list[Conn] = [opponent.connect() for _ in self.engs] if opponent is not None else []
        self.cuda = torch.cuda.is_available()
        self.acts = [torch.empty(rows, dtype=torch.int32, pin_memory=self.cuda) for _ in self.engs]
        self.mirrors = [Mirror() for _ in self.engs]
        self.keep_logs, self.timing = logs, timing
        self.scores: np.ndarray | None = None
        self.logs: dict[int, list[str]] = {}
        self.took, self.gpu_events = Took(), []
        self.warm = False

    @classmethod
    def of_games(cls, games: Sequence, policies: Policies | None, opponent: Opponent | None = None,
                 outside_agent: int | None = None, engines: int = 3, flight: int = 2000, threads: int = 3,
                 split_wall: bool = True, **kw) -> Loop:
        """A match plan's games, games[k::engines] on engine k (`flight` at a time; see `flight_for`).  Without
        policies the opponent plays every seat; else it plays the seats of agent outside_agent (if any).  kw: Loop's."""
        flight, rows = flight_for(len(games), flight, engines)
        part = [games[k::engines] for k in range(engines)]
        if policies is None:
            outside = [[15] * len(p) for p in part]
        elif outside_agent is None:
            outside = [None] * engines
        else:
            outside = [[sum(1 << s for s in range(4) if g.seat_agent[s] == outside_agent) for g in p] for p in part]
        engs = [Engine(p, flight, threads=threads, split_wall=split_wall, slot0=k * flight, outside=o)
                for k, (p, o) in enumerate(zip(part, outside))]
        bufs = [Buffers(room_for(rows, flight), *([pinned] if torch.cuda.is_available() else [])) for _ in engs]
        agents = [torch.tensor([g.seat_agent for g in p]) for p in part]                    # (games, seats)
        loop = cls(engs, bufs, rows, policies, opponent, agents, **kw)
        loop.scores = np.zeros((len(games), 4), np.int64)
        return loop

    # ----- an engine's turn, on its thread
    def turn(self, k: int, last: Turn | None) -> Turn | None:
        """Engine k from its last batch to the next one (None when it is done and nothing came of the turn)."""
        took = self.took.seconds
        if last is not None and last.n is not None:
            t = time.perf_counter()
            replies = self.receive(k, last)
            t1 = time.perf_counter()
            self.wait(k, last)
            t2 = time.perf_counter()
            took["opponent_wait"] += t1 - t
            took["gpu_wait"] += t2 - t1
            if last.asked:
                self.engs[k].answer(replies)
            self.act(k, last)
            took["engine"] += time.perf_counter() - t2
        t = time.perf_counter()
        self.before_collect(k)
        n = self.engs[k].collect(self.bufs[k])
        out = self.collected(k, n)
        if n is None:
            return Turn(k, None, out=out) if out is not None else None
        asked = self.send(k)
        self.took.rows += n.rows
        self.took.asked += asked
        t1 = time.perf_counter()
        x, who = self.stage(k, n)
        took["stage"] += time.perf_counter() - t1
        took["engine"] += t1 - t
        return Turn(k, n, x, who, asked, out=out)

    def receive(self, k: int, last: Turn) -> bytes | None:
        """The opponent's replies to the last batch's outside decisions."""
        return self.conns[k].receive(last.asked) if last.asked else None

    def wait(self, k: int, last: Turn) -> None:
        """Wait for the GPU's actions of the last batch."""
        if last.ready is not None:
            last.ready.synchronize()

    def act(self, k: int, last: Turn) -> None:
        """The last batch's actions into the engine."""
        self.engs[k].apply(self.acts[k][:last.n.rows].numpy())

    def before_collect(self, k: int) -> None:
        """Hook run before the engine plays on (e.g. to feed it games)."""

    def collected(self, k: int, n: Counts | None) -> Any:
        """The finished games' final scores (and logs); what the turn made (Turn.out)."""
        first, step = self.place[k]
        for f in self.engs[k].finished():
            g = first + step * f.game
            if self.scores is not None:
                self.scores[g] = f.scores
            if self.keep_logs:
                self.logs[g] = f.log
            self.took.over += 1
        return None

    def send(self, k: int) -> int:
        """The outside seats' decisions to the opponent: how many."""
        if not self.conns:
            return 0
        asked, lines = self.engs[k].asked()
        if asked:
            self.conns[k].send(asked, lines)
        return asked

    def stage(self, k: int, n: Counts) -> tuple[Any, Tensor | None]:
        """The batch on its way to the GPU (Turn.x; None without rows), and each row's agent (with more than one
        policy)."""
        if not n.rows:
            return None, None
        raw = batch_tensors(self.bufs[k], n)
        who = None
        if self.agents is not None and len(self.policies.runs) > 1:
            who = self.agents[k][raw["game"].long(), raw["ro"].long()]
            who = who.pin_memory() if self.cuda else who
        return self.policies.stage(raw, self.mirrors[k]), who

    # ----- on the caller's thread
    def launch(self, t: Turn) -> torch.cuda.Event | None:
        """Queue the policies' work of a batch: the event that `wait` waits for (recorded after its actions)."""
        if not t.n.rows:
            return None
        if not self.cuda:
            self.policies.launch(t.x, t.who, self.acts[t.k])
            return None
        s = time.perf_counter()
        if self.timing:
            e0, ready = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
        self.policies.launch(t.x, t.who, self.acts[t.k])
        if self.warm:
            self.warm = False
            w = time.perf_counter()
            self.policies.warm()                  # every graph now (spare slot), not as the rivers grow
            print(f"graphs warmed in {time.perf_counter() - w:.1f} s", flush=True)
        if self.timing:
            ready.record()
            self.gpu_events.append((e0, ready))
        else:
            ready = torch.cuda.Event()
            ready.record()
        self.took.seconds["launch"] += time.perf_counter() - s
        return ready

    def __iter__(self) -> Iterator[Turn]:
        """Every engine's turns as they come (an engine's last one with n None, if it made something).  (The policies'
        work is under torch.no_grad; the caller's code between the turns is not.)"""
        self.stop = False
        with ThreadPoolExecutor(len(self.engs)) as ex:
            fut = {ex.submit(self.turn, k, None): k for k in range(len(self.engs))}
            while fut:
                for f in wait(fut, return_when=FIRST_COMPLETED).done:
                    k = fut.pop(f)
                    t = f.result()
                    if t is None:
                        continue
                    if t.n is not None:
                        if self.stop:
                            if t.asked:
                                self.conns[k].receive(t.asked)    # (so that the connection can answer the stats)
                        else:
                            t.ready = self.launch(t)
                            fut[ex.submit(self.turn, k, t)] = k
                    yield t

    def run(self, secs: float | None = None, every: int = 2000) -> np.ndarray:
        """Play the games: their final scores (games, 4); secs: stop after so many seconds (unfinished games keep zero
        scores); every: say how many games are over every so many."""
        t0, said = time.perf_counter(), 0
        for _ in self:
            if secs is not None and time.perf_counter() - t0 > secs:
                self.stop = True
            if self.took.over - said >= every:
                said = self.took.over
                print(f"{said} of {len(self.scores)} games, {time.perf_counter() - t0:.0f} s", flush=True)
        self.took.seconds["all"] = time.perf_counter() - t0
        return self.scores


def flight_for(games: int, flight: int, engines: int) -> tuple[int, int]:
    """Games at a time per engine (at most what each engine has) and the most decisions of a batch (at least one game's
    most, model.runner.ONE_GAME_ROWS)."""
    flight = min(flight, -(-games // engines))
    return flight, max(flight * 5 // 4, ONE_GAME_ROWS)
