"""yamawake.run_match's games played as a stream: loops of `group` games, at most `flight` in flight, a finished loop
replaced at once; agents that act independently of their batch play exactly run_match's games."""
from __future__ import annotations

import gzip
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import riichienv as rv
from yamawake._core import SelfPlayLoop
from yamawake.agents import IN_LOOP_LANES, LANE_OBSERVATION, LANE_SUZUME
from yamawake.context import SeatTracker, decision_of
from yamawake.driver import HANCHAN, mjai_action_spec
from yamawake.match import match_plan
from yamawake.rules import DEFAULT_RULE, rule_label


@dataclass
class StreamResult:
    """The games of a stream match, in run_match's order."""
    scores: np.ndarray                  # (G, 4) int64 by seat
    seat_of_slot: np.ndarray            # (G, 4) int64
    done: np.ndarray                    # (G,) bool
    protocol: dict
    rule: object = DEFAULT_RULE
    seconds: float = 0.0
    timing: list = field(default_factory=list)     # per agent [decisions, seconds], then the arena's
    batches: list = field(default_factory=list)    # per tick (decisions, decisions per agent)

    @property
    def games(self) -> int:
        """Games finished."""
        return int(self.done.sum())

    def ranks(self) -> np.ndarray:
        """(G, 4) each slot's final rank 1..4 (ties to the lower seat), 0 where not done."""
        order = np.argsort(np.argsort(-self.scores + np.arange(4) * 1e-6, axis=1), axis=1) + 1
        out = np.take_along_axis(order, self.seat_of_slot, 1)
        return np.where(self.done[:, None], out, 0)


def stream_match(players: list, walls: int | None = None, wall_base: int | str | None = None, flight: int = 256,
                 group: int = 4, split_wall: bool = True, game_mode: int = HANCHAN,
                 record_logs: str | Path | None = None,
                 on_games: Callable[[StreamResult, list[int]], None] | None = None,
                 progress: Callable[[int, int, int], None] | None = None, rotate: bool = True,
                 record_format: str = "records") -> StreamResult:
    """Play the match; the arguments are run_match's plus flight, group, the logs' format and two callbacks."""
    if len(players) != 4:
        raise ValueError("a match takes exactly four players")
    if record_format not in ("records", "mjai"):
        raise ValueError(f"record_format is records or mjai, got {record_format!r}")
    plan = match_plan(players, walls, wall_base, rotate=rotate)
    agents, base = plan.agents, plan.protocol["wall_base"]
    seeds, maps, gblobs, sos = ([getattr(g, k) for g in plan.games]
                                for k in ("seed", "seat_agent", "wall_blob", "seat_of_slot"))
    lanes = [getattr(a, "lane", LANE_OBSERVATION) for a in agents]
    for ai, lane in enumerate(lanes):
        if lane != LANE_OBSERVATION and lane not in IN_LOOP_LANES:
            raise ValueError(f"agent {ai} declares an unknown lane {lane!r}")
    G = len(seeds)
    res = StreamResult(np.zeros((G, 4), np.int64), np.array(sos, np.int64), np.zeros(G, bool),
                       {**plan.protocol, "split_wall": split_wall, "game_mode": game_mode,
                        "rule": rule_label(DEFAULT_RULE), "driver": "stream", "flight": flight, "group": group,
                        **({} if rotate else {"rotate": False, "seat_cycle": plan.seat_cycle})},
                       timing=[[0, 0.0] for _ in range(len(agents) + 1)])
    names = [s.describe().get("name", f"slot{j}") for j, s in enumerate(players)]
    has_suzume = any(lane == LANE_SUZUME for lane in lanes)
    out_dir = None if record_logs is None else Path(record_logs)
    writer, pending, traces, written = None, {}, [], 0    # records are added in run_match's order
    if out_dir is not None and record_format == "records":
        from yamawake.records import RecordWriter
        if out_dir.exists() and any(out_dir.iterdir()):
            raise FileExistsError(f"{out_dir} is not empty (records need a new or empty directory)")
        writer = RecordWriter()
    elif out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    active: list[dict] = []
    nxt = 0

    def start() -> None:
        nonlocal nxt
        idx = list(range(nxt, min(nxt + group, G)))
        nxt = idx[-1] + 1
        bots = [[(s, lanes[maps[g][s]], agents[maps[g][s]].config) for s in range(4)
                 if lanes[maps[g][s]] in IN_LOOP_LANES] for g in idx]
        loop = SelfPlayLoop([seeds[g] for g in idx], game_mode, bots, wall_tables=[gblobs[g] for g in idx],
                            split_wall=split_wall)
        tr = {(k, s): SeatTracker(getattr(agents[maps[g][s]], "reducer_factory", None))
              for k, g in enumerate(idx) for s in range(4) if lanes[maps[g][s]] == LANE_OBSERVATION}
        active.append({"loop": loop, "idx": idx, "tr": tr, "lines": {key: [] for key in tr}})

    def flush() -> None:
        """Add the finished games that are next in run_match's order to the records writer."""
        nonlocal written
        while written in pending:
            log_id, log, trace = pending.pop(written)
            writer.add_game([json.loads(x) for x in log], id=log_id)
            traces.append(trace)
            written += 1

    def finish(L: dict) -> None:
        loop, idx = L["loop"], L["idx"]
        res.timing[-1][1] += sum(loop.work_times())
        for g, per_seat in zip(idx, loop.bot_times()):
            for s, (n, sec) in enumerate(per_seat):
                res.timing[maps[g][s]][0] += n
                res.timing[maps[g][s]][1] += sec
                res.timing[-1][1] -= sec
        for k, (g, sc) in enumerate(zip(idx, loop.scores())):
            res.scores[g], res.done[g] = sc, True
            if out_dir is not None:
                log = list(loop.mjai_log(k))
                by_seat = [""] * 4
                for j in range(4):
                    by_seat[sos[g][j]] = names[j]
                log[0] = json.dumps({"type": "start_game", "names": by_seat})
                log_id = f"arena-{base}-{g:06d}"
                trace = loop.suzume_trace(k) if has_suzume else None
                if writer is not None:
                    pending[g] = (log_id, log, [list(t) for t in trace] if trace else [])
                    flush()
                else:
                    with gzip.open(out_dir / f"{log_id}.json.gz", "wt") as f:
                        f.write("\n".join(log) + "\n")
                    if trace:
                        (out_dir / f"{log_id}.suzume.json").write_text(json.dumps([list(t) for t in trace]))
            for a in agents:
                if hasattr(a, "end_game"):
                    a.end_game(g)
        if on_games is not None:
            on_games(res, idx)

    t0 = time.time()
    while nxt < G and len(active) * group < flight:
        start()
    answered = 0
    while active:
        batches, k = [], 0
        while k < len(active):                     # a finished loop is replaced at once
            L = active[k]
            b = L["loop"].collect()
            if b is None:
                finish(L)
                active.pop(k)
                if nxt < G:
                    start()
                continue
            batches.append((L, b))
            k += 1
        if not batches:
            continue
        t_tick = time.perf_counter()
        decisions, owners = [], []
        for L, b in batches:
            for i in range(b["n"]):
                kk, s = b["games"][i], b["seats"][i]
                obs = rv.Observation.deserialize_from_base64(b["obs"][i])
                tr = L["tr"][(kk, s)]
                new = obs.new_events()
                tr.feed(new)
                lines = L["lines"][(kk, s)]          # the raw mjai lines of tr.events (it restarts at start_kyoku)
                lines.extend(new)
                del lines[:len(lines) - len(tr.events)]
                g = L["idx"][kk]
                owner = maps[g][s]
                d = decision_of(g, s, obs, tr, getattr(agents[owner], "annotate", None))
                d.extra["lines"] = lines
                decisions.append(d)
                owners.append(owner)
        specs: list = [None] * len(decisions)
        t_agents, per_agent = 0.0, []
        for ai, agent in enumerate(agents):
            rows = [i for i, o in enumerate(owners) if o == ai]
            per_agent.append(len(rows))
            if not rows:
                continue
            ta = time.perf_counter()
            actions = agent.act_batch([decisions[i] for i in rows])
            dt = time.perf_counter() - ta
            t_agents += dt
            res.timing[ai][0] += len(rows)
            res.timing[ai][1] += dt
            if len(actions) != len(rows):
                raise ValueError(f"agent {ai} returned {len(actions)} actions for {len(rows)} decisions")
            for i, a in zip(rows, actions):
                specs[i] = mjai_action_spec(a)
        pos = 0
        for L, b in batches:
            L["loop"].apply(specs[pos:pos + b["n"]])
            pos += b["n"]
        res.timing[-1][1] += time.perf_counter() - t_tick - t_agents
        res.batches.append((len(decisions), per_agent))
        answered += len(decisions)
        res.seconds = time.time() - t0
        if progress is not None:
            progress(res.games, G, answered)
    res.seconds = time.time() - t0
    if writer is not None:
        writer.save(out_dir, {"source": {"run_match": res.protocol, "agents": [a.describe() for a in players]}})
        if any(traces):
            (out_dir / "suzume_traces.json").write_text(json.dumps(traces))
    return res
