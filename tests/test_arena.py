"""arena: the summary numbers against their formulas on synthetic games and logs and the replay of the fixture game,
chunks combined against all their games at once, and a launch's chunks against one match over the same walls."""
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pxr_mahjong.arena import summary as S

SIDES = ["challenger", "baseline"]
SLOTS = S.side_slots("2v2", SIDES)
NO_CHANCES = dict.fromkeys(("riichi_chance", "call_chance"), 0)


def _games(walls: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(scores by seat, seat_of_slot) of `walls` walls x 2 rotations: distinct scores in a random seat order."""
    rng = np.random.default_rng(seed)
    scores = np.array([rng.permutation([42000, 31000, 18000, 9000]) for _ in range(2 * walls)], np.int64)
    sos = np.array([[(j + r) % 4 for j in range(4)] for _ in range(walls) for r in range(2)], np.int64)
    return scores, sos


def _write_log(path, names: list[str]) -> None:
    """One game: kyoku 1 riichi (seat 0), calls (seat 1 pon + chi, seat 3 ankan), a double ron on seat 2 (seat 0
    with riichi, seat 1 dama); kyoku 2 sanchaho; kyoku 3 a dama tsumo of seat 3."""
    sk = {"type": "start_kyoku", "scores": [25000] * 4}
    evs = [{"type": "start_game", "names": names}, sk, {"type": "reach", "actor": 0},
           {"type": "reach_accepted", "actor": 0}, {"type": "pon", "actor": 1}, {"type": "chi", "actor": 1},
           {"type": "ankan", "actor": 3}, {"type": "hora", "actor": 0, "target": 2, "deltas": [9000, 0, -8000, 0]},
           {"type": "hora", "actor": 1, "target": 2, "deltas": [0, 3900, -3900, 0]}, {"type": "end_kyoku"}, sk,
           {"type": "ryukyoku", "reason": "sanchaho"}, {"type": "end_kyoku"}, sk,
           {"type": "hora", "actor": 3, "target": 3, "deltas": [-1000, -1000, -1000, 3000]}, {"type": "end_kyoku"},
           {"type": "end_game"}]
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        f.write("\n".join(json.dumps(e) for e in evs) + "\n")


def test_per_side_and_paired():
    """Per side the mean rank etc. over its slots' games, per wall the mean over the rotations, the paired difference
    A - B per wall with its SE; the ranks by seat as yamawake's."""
    from yamawake.match import _ranks
    scores, sos = _games(3, 0)
    pts = np.asarray(scores, float) / 1000
    out = S.per_side(scores, sos, pts, 3, 2, SLOTS, 10)
    assert np.array_equal(S.final_ranks(scores), _ranks(scores))
    rank = S.slot_ranks(scores, sos)
    for side, sl in SLOTS.items():
        r = rank[:, list(sl)]
        b = out["by_side"][side]
        assert b["mean_rank"] == pytest.approx(r.mean())
        assert b["top_rate"] == pytest.approx((r == 1).mean()) and b["last_rate"] == pytest.approx((r == 4).mean())
        assert sum(b["rank_share"]) == pytest.approx(1.0)
        assert out["per_wall"][side]["rank"] == pytest.approx(r.mean(1).reshape(3, 2).mean(1).tolist())
    a, b = out["by_side"]["challenger"], out["by_side"]["baseline"]     # ranks 1..4 once per game
    assert a["mean_rank"] + b["mean_rank"] == pytest.approx(5.0)
    assert a["mean_score"] + b["mean_score"] == pytest.approx(50000.0)
    assert out["wall_ids"] == [10, 11, 12]
    p = S.paired(out["per_wall"], SIDES)
    d = np.array(out["per_wall"]["challenger"]["rank"]) - np.array(out["per_wall"]["baseline"]["rank"])
    assert p["paired_rank"] == pytest.approx(d.mean())
    assert p["paired_rank_se"] == pytest.approx(d.std(ddof=1) / math.sqrt(3))
    assert set(p) == {f"paired_{k}{s}" for k in S.PAIRED_KEYS for s in ("", "_se")}
    one = S.per_side(scores[:4], sos[:4], pts[:4], 1, 4, S.side_slots("1v3", SIDES), 0)
    assert one["by_side"]["challenger"]["mean_rank"] + 3 * one["by_side"]["baseline"]["mean_rank"] == \
        pytest.approx(10.0)
    assert S.mean_se(np.array([1.0, 2.0, 4.0, 7.0])) == pytest.approx((3.5, np.std([1, 2, 4, 7], ddof=1) / 2))
    assert S.mean_se(np.array([])) == (0.0, 0.0) and S.mean_se(np.array([2.0])) == (2.0, 0.0)


def test_points_per_wall():
    """per_wall equals a direct per-wall average of each side's values, bit for bit (score ties included)."""
    from yamawake.match import match_plan
    games = match_plan(["a", "b", "a", "b"], walls=7, wall_base=0).games
    rng = np.random.default_rng(3)
    scores = np.array([rng.permutation([41000, 31000, 19000 + 100 * (i % 3), 9000 - 100 * (i % 3)])
                       for i in range(len(games))], np.int64)
    scores[0] = [25000, 25000, 30000, 20000]
    is_a = np.array([g.seat_agent for g in games]) == 0
    rank = S.final_ranks(scores)
    won = (scores - scores.mean(1, keepdims=True)) / 1000
    wall = np.unique([g.wall for g in games], return_inverse=True)[1]
    rl = np.array([100.0, 55.0, -10.0, -145.0])
    want = {}
    for k, v in (("rank", rank.astype(float)), ("pt", np.array(S.PLACE_PT)[rank - 1] + won), ("score", won),
                 ("rl", rl[rank - 1])):
        d = np.where(is_a, v, -v).sum(1) / 2
        want[k] = np.bincount(wall, d) / np.bincount(wall)
    got = S.per_wall(games, scores, {"pt": S.TENHOU, "rl": S.RIICHILAB})
    assert list(got) == ["rank", "pt", "rl", "score"] and all(np.array_equal(got[k], want[k]) for k in want)
    assert all(np.array_equal(S.per_wall(games, scores)[k], want[k]) for k in ("rank", "pt", "score"))
    assert np.array_equal(S.wall_mean(wall, rank[:, 0].astype(float)),
                          np.bincount(wall, rank[:, 0].astype(float)) / np.bincount(wall))


def test_log_stats_and_rates(tmp_path):
    """The log counts by side ("A:" names the first side) and the table's: wins, riichi, deal-ins (once per kyoku),
    calls, open kyoku, a double ron, sanchaho; the rates per kyoku and per win.  The synthetic kyokus do not replay: no
    riichi or call chances."""
    _write_log(tmp_path / "logs" / "g0.json.gz", ["A:t", "B:s", "A:t", "B:s"])
    ls = S.log_stats(tmp_path / "logs", SIDES)
    assert ls["table"] == {"sanchaho": 1, "double_ron": 1, "kyoku": 3, "unreplayed": 3}
    assert ls["challenger"] == {"kyoku": 6, "win": 1, "tsumo": 0, "ron": 1, "dama_win": 0, "win_pts": 8000,
                                "riichi": 1, "deal_in": 1, "calls": 0, "chi_pon": 0, "open_kyoku": 0, **NO_CHANCES}
    assert ls["baseline"] == {"kyoku": 6, "win": 2, "tsumo": 1, "ron": 1, "dama_win": 2, "win_pts": 6900,
                              "riichi": 0, "deal_in": 0, "calls": 3, "chi_pon": 2, "open_kyoku": 1, **NO_CHANCES}
    r = S.rates({k: ls[k] for k in SIDES}, SIDES)
    assert math.isnan(r["baseline"]["call_rate"]) and r["baseline"]["avg_win_pts"] == pytest.approx(3450)
    assert r["challenger"]["deal_in_rate"] == pytest.approx(1 / 6) and r["baseline"]["tsumo_share"] == 0.5


def test_riichi_and_call_rates_per_chance():
    """On real games: the kyokus where a riichi / a call was possible, counted from the replay seat by seat."""
    from yamawake.records import read_games

    from pxr_mahjong.game.replay import kyoku_decisions
    rec = Path(__file__).parent / "fixtures" / "game_rec"
    ls = S.log_stats(rec, SIDES)
    assert ls["table"]["unreplayed"] == 0
    n = dict.fromkeys(("riichi", "call", "declared", "opened"), 0)
    for _, evs in read_games(rec):
        starts = [i for i, e in enumerate(evs) if e["type"] == "start_kyoku"] + [len(evs)]
        for a, b in zip(starts, starts[1:]):
            kyo = [e for e in evs[a:b] if e["type"] != "end_game"]
            ds = kyoku_decisions([kyo])[0]
            for seat in range(4):
                own = [d.legal for d in ds if d.seat == seat]
                could = {"riichi": any(x[37:74].any() for x in own), "call": any(x[112:].any() for x in own)}
                did = {"riichi": any(e["type"] == "reach" and e["actor"] == seat for e in kyo),
                       "call": any(e["type"] in ("chi", "pon", "daiminkan") and e["actor"] == seat for e in kyo)}
                assert all(could[k] or not did[k] for k in did)          # nobody did what was not possible
                for k in did:
                    n[k] += could[k]
                n["declared"], n["opened"] = n["declared"] + did["riichi"], n["opened"] + did["call"]
    for k, m, done in (("riichi", "riichi", "declared"), ("call", "open_kyoku", "opened")):
        assert sum(ls[s][f"{k}_chance"] for s in SIDES) == n[k] > 0
        assert sum(ls[s][m] for s in SIDES) == n[done]
    r = S.rates({k: ls[k] for k in SIDES}, SIDES)
    for s in SIDES:
        if ls[s]["call_chance"]:
            assert 0 <= r[s]["call_rate"] == ls[s]["open_kyoku"] / ls[s]["call_chance"] <= 1


def _chunk(d, walls: int, wall0: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A synthetic chunk folder as match writes it (summary.json and the logs)."""
    scores, sos = _games(walls, seed)
    for g in range(len(scores)):
        _write_log(d / "logs" / f"arena-{wall0}-{g:06d}.json.gz", ["A:t" if (s - g % 2) % 2 == 0 else "B:s"
                                                                     for s in range(4)])
    s = {"sides": SIDES, "lineup": "2v2", "names": {"challenger": "A:t", "baseline": "B:s"}, "settings": {},
         "note": "synthetic", "protocol": {"walls": walls, "rotations": 2, "wall_base": wall0},
         "games": len(scores), "seconds": 1.0}
    s.update(S.match_stats(scores, sos, scores / 1000, walls, 2, SLOTS, wall0, d / "logs"))
    (d / "summary.json").write_text(json.dumps(s))
    return scores, sos


def test_combine_two_chunks(tmp_path):
    """combine over two chunks (the later walls first) equals the numbers of all their games at once: the per-wall
    arrays by wall id, each side's mean rank, the paired differences; the log counts summed.  Overlapping walls and
    an existing summary stop it."""
    from pxr_mahjong.arena.combine import chunk_dirs, combine_dirs
    run = tmp_path / "run"
    sc1, so1 = _chunk(run / "chunk0", 2, 3, 1)
    sc0, so0 = _chunk(run / "chunk1", 3, 0, 0)
    assert [p.name for p in chunk_dirs(run)] == ["chunk0", "chunk1"]
    c = combine_dirs(chunk_dirs(run), run)
    scores, sos = np.concatenate([sc0, sc1]), np.concatenate([so0, so1])
    ref = S.per_side(scores, sos, scores / 1000, 5, 2, SLOTS, 0)
    assert c["wall_ids"] == list(range(5)) and c["walls"] == 5 and c["games"] == 10
    for side in SIDES:
        assert c["per_wall"][side]["rank"] == ref["per_wall"][side]["rank"]
        for k in S.BY_SIDE_KEYS:
            assert c["by_side"][side][k] == pytest.approx(ref["by_side"][side][k])
        assert c["logs"][side]["kyoku"] == 10 * 6
    assert c["paired_rank"] == pytest.approx(S.paired(ref["per_wall"], SIDES)["paired_rank"])
    assert c["table"] == {"sanchaho": 10, "double_ron": 10, "kyoku": 30, "unreplayed": 30}
    assert json.loads((run / "summary.json").read_text())["chunks"] == [str(run / "chunk0"), str(run / "chunk1")]
    with pytest.raises(SystemExit, match="exists"):
        combine_dirs(chunk_dirs(run), run)
    _chunk(tmp_path / "other" / "chunk0", 2, 0, 2)
    with pytest.raises(SystemExit, match="overlap"):
        combine_dirs([run / "chunk1", tmp_path / "other" / "chunk0"], tmp_path / "out")


def _close(a, b) -> bool:
    """Nested dicts and lists of numbers equal, floats to 1e-6 (the pt are summed in float32 in another order)."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    return a == b or (isinstance(a, float) and math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9))


def test_launch_equals_one_match(tmp_path, monkeypatch):
    """launch's two chunks (each `python -m pxr_mahjong.arena.match`, here in this process through a stand-in Popen),
    combined, give the numbers of one match over the same walls: suzume against rulebot, 2 walls x 2 rotations, single
    kyoku."""
    from pxr_mahjong.arena import launch, match

    def popen(cmd, stdout=None, stderr=None):
        assert cmd[:3] == [sys.executable, "-m", "pxr_mahjong.arena.match"]
        match.main(cmd[3:])
        return SimpleNamespace(pid=0, returncode=0, poll=lambda: 0)
    monkeypatch.setattr(launch.subprocess, "Popen", popen)
    base = ["--agent", "suzume", "--opponent", "rulebot", "--walls", "2", "--single-kyoku"]
    launch.main([*base, "--procs", "2", "--out", str(tmp_path / "run")])
    match.main([*base, "--out", str(tmp_path / "one")])
    got, want = (json.loads((tmp_path / d / "summary.json").read_text()) for d in ("run", "one"))
    assert len(got["chunks"]) == 2 and want["games"] == 4
    paired = [f"paired_{k}{s}" for k in S.PAIRED_KEYS for s in ("", "_se")]
    for k in ("games", "wall_ids", "names", "per_wall", "by_side", "logs", "table", *paired):
        assert _close(got[k], want[k]), k
