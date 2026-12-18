"""Match statistics: per side (A and B by slot; logged names start "A:" / "B:") mean rank, score, pt and rates, the
per-wall paired differences A - B with SE, running results and the combination of chunks.  Points tables (`Points`:
TENHOU, RIICHILAB) and the per-wall values of a match plan's final scores (`per_wall`)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from yamawake.records import read_games

from pxr_mahjong.game.actions import DAIMINKAN_I, KAN0, N_ACTIONS, RIICHI0
from pxr_mahjong.game.replay import kyoku_decisions

if TYPE_CHECKING:
    from yamawake.rules import UmaRule

LINEUP_SLOTS = {"2v2": ((0, 2), (1, 3)), "1v3": ((0,), (1, 2, 3))}
PAIRED_KEYS = ("rank", "score", "pt", "top", "last")
BY_SIDE_KEYS = ("mean_rank", "mean_score", "mean_pt", "top_rate", "last_rate")
LOG_KEYS = ("kyoku", "win", "tsumo", "ron", "dama_win", "win_pts", "riichi", "deal_in", "calls", "chi_pon",
            "open_kyoku", "riichi_chance", "call_chance")


@dataclass(frozen=True)
class Points:
    """Points a seat earns for one hanchan: place[rank - 1], plus (final score - table mean) / unit when unit is set
    (TENHOU: 1 point per 1,000)."""
    place: tuple[float, float, float, float]
    unit: float | None = None

    def of(self, rank: np.ndarray, scores: np.ndarray, table: np.ndarray) -> np.ndarray:
        """The points of seats of rank 1..4 with these final scores at tables of this mean score (broadcast)."""
        v = np.array(self.place)[rank - 1]
        return v + (scores - table) / self.unit if self.unit else v


TENHOU = Points((90.0, 45.0, 0.0, -135.0), 1000)        # Tenhou's ranking points (houou room, 7 dan) and the score
RIICHILAB = Points((100.0, 55.0, -10.0, -145.0))        # RiichiLab's (riichi.dev) placement points
PLACE_PT = TENHOU.place
CHANCES = {"riichi": slice(RIICHI0, KAN0), "call": slice(DAIMINKAN_I, N_ACTIONS)}    # call: daiminkan, chi, pon


def mean_se(v: np.ndarray) -> tuple[float, float]:
    """(mean, standard error with ddof 1) of v; 0.0 for an empty v, SE 0.0 for a single value."""
    v = np.asarray(v)
    return (float(v.mean()) if len(v) else 0.0, float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0)


def side_slots(lineup: str, sides: list[str]) -> dict[str, tuple[int, ...]]:
    """{side: its slots} of the lineup ("2v2" or "1v3"), side A first."""
    return dict(zip(sides, LINEUP_SLOTS[lineup]))


def final_ranks(scores: np.ndarray) -> np.ndarray:
    """(G, 4) each seat's final rank 1..4 (ties to the lower seat)."""
    return np.argsort(np.argsort(-np.asarray(scores) + np.arange(4) * 1e-6, axis=1), axis=1) + 1


def slot_ranks(scores: np.ndarray, seat_of_slot: np.ndarray) -> np.ndarray:
    """(G, 4) each slot's final rank."""
    return np.take_along_axis(final_ranks(scores), np.asarray(seat_of_slot), 1)


def final_pts(scores: np.ndarray, rule: UmaRule) -> np.ndarray:
    """(G, 4) settled points by seat (uma and oka)."""
    return np.array([rule.final_pt([int(x) for x in row]) for row in np.asarray(scores)])


def per_side(scores: np.ndarray, seat_of_slot: np.ndarray, pts: np.ndarray, walls: int, rotations: int,
             slots: dict[str, tuple[int, ...]], wall0: int) -> dict:
    """Per side the per-wall means of rank, score, pt, top and last, and the totals over the games."""
    scores, sos = np.asarray(scores), np.asarray(seat_of_slot)
    by_slot = {"rank": slot_ranks(scores, sos), "score": np.take_along_axis(scores, sos, 1),
               "pt": np.take_along_axis(np.asarray(pts), sos, 1)}
    out = {"wall_ids": [wall0 + w for w in range(walls)], "per_wall": {}, "by_side": {}}
    for side, sl in slots.items():           # (G, len(sl)) C-ordered: float32 means depend on the order
        rank, sc, pt = (np.stack([by_slot[k][:, j] for j in sl], 1) for k in ("rank", "score", "pt"))

        def wall_mean(v: np.ndarray) -> list[float]:
            return v.mean(1).reshape(walls, rotations).mean(1).tolist()
        out["per_wall"][side] = {"rank": wall_mean(rank), "score": wall_mean(sc), "pt": wall_mean(pt),
                                 "top": wall_mean(rank == 1), "last": wall_mean(rank == 4)}
        out["by_side"][side] = {"mean_rank": float(rank.mean()), "mean_score": float(sc.mean()),
                                "mean_pt": float(pt.mean()), "top_rate": float((rank == 1).mean()),
                                "last_rate": float((rank == 4).mean()),
                                "rank_share": [float((rank == k).mean()) for k in range(1, 5)]}
    return out


def paired(per_wall: dict, sides: list[str]) -> dict:
    """paired_<key> and paired_<key>_se: the mean and SE of the per-wall differences A - B."""
    out = {}
    for key in PAIRED_KEYS:
        d = np.array(per_wall[sides[0]][key]) - np.array(per_wall[sides[1]][key])
        out[f"paired_{key}"], out[f"paired_{key}_se"] = mean_se(d)
    return out


def _add_chances(out: dict, kyos: list[tuple[list, list]]) -> None:
    """Per side the seats' kyokus (events, each seat's side) in which a riichi / a call was possible at least once."""
    for (_, side), ds in zip(kyos, kyoku_decisions([k for k, _ in kyos], threads=None)):
        if isinstance(ds, str):
            out["table"]["unreplayed"] += 1
            continue
        for k, s in CHANCES.items():
            for seat in {d.seat for d in ds if d.legal[s].any()}:
                out[side[seat]][f"{k}_chance"] += 1


def log_stats(log_dir: Path, sides: list[str]) -> dict:
    """Per side the LOG_KEYS counts from the game logs, and the table's kyoku, sanchaho and double rons."""
    kyos: list[tuple[list, list]] = []
    out = {side: dict.fromkeys(LOG_KEYS, 0) for side in sides}
    out["table"] = {"sanchaho": 0, "double_ron": 0, "kyoku": 0, "unreplayed": 0}
    for _, evs in read_games(log_dir):
        side, prev = None, None
        reach, paid, dealt, opened = set(), set(), set(), set()
        if len(kyos) >= 200:                        # in batches: a replayed kyoku holds its observations
            _add_chances(out, kyos)
            kyos.clear()
        for e in evs:
            t = e["type"]
            if t == "start_kyoku":
                kyos.append(([], side))
            if side is not None and t not in ("start_game", "end_game"):
                kyos[-1][0].append(e)
            if t == "start_game":
                side = [sides[0] if n.startswith("A:") else sides[1] for n in e["names"]]
            elif t == "start_kyoku":
                reach, paid, dealt, opened = set(), set(), set(), set()
                out["table"]["kyoku"] += 1
                for s in range(4):
                    out[side[s]]["kyoku"] += 1
            elif t == "reach":
                reach.add(e["actor"])
                out[side[e["actor"]]]["riichi"] += 1
            elif t == "reach_accepted":
                paid.add(e["actor"])
            elif t in ("chi", "pon", "daiminkan", "ankan", "kakan"):
                o = out[side[e["actor"]]]
                o["calls"] += 1
                if t in ("chi", "pon", "daiminkan"):
                    o["chi_pon"] += t != "daiminkan"
                    if e["actor"] not in opened:
                        opened.add(e["actor"])
                        o["open_kyoku"] += 1
            elif t == "ryukyoku" and e.get("reason") == "sanchaho":
                out["table"]["sanchaho"] += 1
            elif t == "hora":
                a, tg = e["actor"], e["target"]
                o = out[side[a]]
                o["win"] += 1
                o["tsumo" if a == tg else "ron"] += 1
                o["dama_win"] += int(a not in reach)
                o["win_pts"] += e["deltas"][a] - 1000 * (a in paid)
                if a != tg and tg not in dealt:
                    dealt.add(tg)
                    out[side[tg]]["deal_in"] += 1
                if prev == "hora":
                    out["table"]["double_ron"] += 1
            prev = t
    _add_chances(out, kyos)
    return out


def rates(logs: dict, sides: list[str]) -> dict:
    """Per side the rates of the log counts per kyoku and per win; riichi_rate and call_rate: the kyokus with a riichi /
    an open hand per kyoku in which the seat could have declared / called at least once (nan without one)."""
    out = {}
    for side in sides:
        c = logs[side]
        k, w = max(c["kyoku"], 1), max(c["win"], 1)
        ch = {x: c[n] / c[f"{x}_chance"] if c[f"{x}_chance"] else math.nan
              for x, n in (("riichi", "riichi"), ("call", "open_kyoku"))}
        out[side] = {"win_rate": c["win"] / k, "deal_in_rate": c["deal_in"] / k, "riichi_rate": ch["riichi"],
                     "call_rate": ch["call"], "dama_win_share": c["dama_win"] / w,
                     "tsumo_share": c["tsumo"] / w, "ron_share": c["ron"] / w, "avg_win_pts": c["win_pts"] / w}
    return out


def match_stats(scores: np.ndarray, seat_of_slot: np.ndarray, pts: np.ndarray, walls: int, rotations: int,
                slots: dict[str, tuple[int, ...]], wall0: int, log_dir: Path) -> dict:
    """A finished match's numbers: per_side, the paired differences, the log counts and their rates."""
    sides = list(slots)
    out = per_side(scores, seat_of_slot, pts, walls, rotations, slots, wall0)
    out.update(paired(out["per_wall"], sides))
    ls = log_stats(log_dir, sides)
    out["table"] = ls.pop("table")
    out["logs"], out["rates"] = ls, rates(ls, sides)
    return out


# -- running results (partial.json) -----------------------------------------------------------------------------
def partial(ranks: np.ndarray, done: np.ndarray, walls: int, rotations: int, slots: dict[str, tuple[int, ...]],
            wall0: int) -> dict:
    """A chunk's running results: per side the rank sum and mean, and the paired rank over finished walls."""
    rk, done = np.asarray(ranks).astype(float), np.asarray(done, bool)
    sides = list(slots)
    side = {s: rk[:, list(sl)].mean(1) for s, sl in slots.items()}
    wdone = done.reshape(walls, rotations).all(1)
    diff = (side[sides[0]] - side[sides[1]]).reshape(walls, rotations).mean(1)[wdone]
    return {"sides": sides, "games_done": int(done.sum()), "games": int(len(done)), "walls_done": int(wdone.sum()),
            "rank_sum": {k: float(v[done].sum()) for k, v in side.items()},
            "mean_rank": {k: float(v[done].mean()) if done.any() else None for k, v in side.items()},
            "paired_rank_per_wall": [float(x) for x in diff],
            "wall_ids_done": [wall0 + int(w) for w in np.flatnonzero(wdone)]}


def running(parts: list[dict]) -> dict | None:
    """Chunks' partial results combined (None before a game has finished)."""
    n = sum(p["games_done"] for p in parts)
    if not n:
        return None
    sides = parts[0]["sides"]
    diff = np.array([x for p in parts for x in p["paired_rank_per_wall"]])
    m, se = mean_se(diff)
    return {"sides": sides, "games_done": n, "games": sum(p["games"] for p in parts),
            "mean_rank": {k: sum(p["rank_sum"][k] for p in parts) / n for k in sides},
            "paired_rank": m if len(diff) else float("nan"), "paired_rank_se": se if len(diff) > 1 else float("nan"),
            "walls_done": len(diff)}


def running_text(r: dict | None) -> str:
    """One line of running results."""
    if r is None:
        return "no game finished yet"
    a, b = r["sides"]
    return (f"{r['games_done']}/{r['games']} games, mean rank {a} {r['mean_rank'][a]:.4f} / {b} "
            f"{r['mean_rank'][b]:.4f}; paired {a} - {b} over {r['walls_done']} walls {r['paired_rank']:+.4f} ± "
            f"{r['paired_rank_se']:.4f}")


# -- chunks -> one summary -----------------------------------------------------------------------------------------
def combine(summaries: list[dict]) -> dict:
    """One summary from chunks' summary.json; ValueError if they overlap in walls or differ in sides or names."""
    S = summaries
    sides = S[0]["sides"]
    for s in S[1:]:
        if s["sides"] != sides or s["names"] != S[0]["names"]:
            raise ValueError(f"chunks of different runs: sides {s['sides']} / {sides}, names {s['names']} / "
                             f"{S[0]['names']}")
    ids = [w for s in S for w in s["wall_ids"]]
    if len(set(ids)) != len(ids):
        raise ValueError("chunks overlap in their walls")
    order = np.argsort(ids, kind="stable")
    g = np.array([s["games"] for s in S], float)
    out = {"sides": sides, "lineup": S[0]["lineup"], "walls": len(ids), "games": int(g.sum()),
           "wall_ids": sorted(ids), "names": S[0]["names"], "settings": S[0]["settings"],
           "note": S[0]["note"], "protocol": {k: v for k, v in S[0]["protocol"].items() if k != "wall_base"},
           "chunk_seconds": [s["seconds"] for s in S], "per_wall": {}, "by_side": {}}
    for side in sides:
        out["per_wall"][side] = {k: np.concatenate([s["per_wall"][side][k] for s in S])[order].tolist()
                                 for k in S[0]["per_wall"][side]}
        b = {k: float(np.average([s["by_side"][side][k] for s in S], weights=g)) for k in BY_SIDE_KEYS}
        b["rank_share"] = np.average([s["by_side"][side]["rank_share"] for s in S], axis=0, weights=g).tolist()
        out["by_side"][side] = b
    out.update(paired(out["per_wall"], sides))
    logs = {side: {k: sum(s["logs"][side].get(k, 0) for s in S) for k in LOG_KEYS} for side in sides}
    out["logs"], out["rates"] = logs, rates(logs, sides)
    out["table"] = {k: sum(s["table"].get(k, 0) for s in S) for k in S[0]["table"]}
    return out


def report_lines(s: dict) -> list[str]:
    """The summary's log lines."""
    a, b = s["sides"]
    lines = []
    for side in s["sides"]:
        x, r = s["by_side"][side], s["rates"][side]
        lines.append(f"[{side} {s['names'][side]}] rank {x['mean_rank']:.4f}, score {x['mean_score']:.0f}, pt "
                     f"{x['mean_pt']:+.3f}, top {x['top_rate']:.4f}, last {x['last_rate']:.4f}, win "
                     f"{r['win_rate']:.4f}, deal-in {r['deal_in_rate']:.4f}, riichi {r['riichi_rate']:.4f}, call "
                     f"{r['call_rate']:.4f}, "
                     f"dama-win share {r['dama_win_share']:.3f}, tsumo share {r['tsumo_share']:.3f}, avg win "
                     f"{r['avg_win_pts']:.0f}")
    lines.append(f"[paired] {a} - {b} over {len(s['wall_ids'])} walls: rank {s['paired_rank']:+.4f} ± "
                 f"{s['paired_rank_se']:.4f}, score {s['paired_score']:+.0f} ± {s['paired_score_se']:.0f}, pt "
                 f"{s['paired_pt']:+.3f} ± {s['paired_pt_se']:.3f}")
    return lines


# -- a match plan's final scores -------------------------------------------------------------------------------------
def wall_mean(wall: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The mean of per-game values v (G,) over each wall's games; wall (G,): the games' walls as 0..W-1."""
    return np.bincount(wall, v) / np.bincount(wall)


def per_wall(games: list, scores: np.ndarray, points: dict[str, Points] | None = None) -> dict[str, np.ndarray]:
    """A's mean less B's per wall (agent 0 is A) of rank, each table's points (by default "pt": TENHOU) and score
    (thousands).  The four seats' ranks sum to 10 and their points to 0 (RIICHILAB: to 0 too), so a side's mean is the
    even one plus half of this."""
    is_a = np.array([g.seat_agent for g in games]) == 0
    rank = final_ranks(scores)
    table = scores.mean(1, keepdims=True)
    won = (scores - table) / 1000
    wall = np.unique([g.wall for g in games], return_inverse=True)[1]
    values = [("rank", rank.astype(float))]
    values += [(k, p.of(rank, scores, table)) for k, p in (points or {"pt": TENHOU}).items()]
    out = {}
    for k, v in (*values, ("score", won)):
        out[k] = wall_mean(wall, np.where(is_a, v, -v).sum(1) / 2)
    return out

