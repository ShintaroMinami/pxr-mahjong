"""arena: summary numbers on synthetic games and logs, running results, chunk combination, TOML configs, launch's
chunks and options, agent specs, and short matches through the match and launch CLIs."""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pxr_mahjong.arena import summary as S

SIDES = ["challenger", "baseline"]
SLOTS = S.side_slots("2v2", SIDES)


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


def test_log_stats_and_rates(tmp_path):
    """The log counts by side ("A:" names the first side) and the table's: wins, riichi, deal-ins (once per kyoku),
    calls, open kyoku, a double ron, sanchaho; the rates per kyoku and per win."""
    _write_log(tmp_path / "logs" / "g0.json.gz", ["A:t", "B:s", "A:t", "B:s"])
    ls = S.log_stats(tmp_path / "logs", SIDES)
    assert ls["table"] == {"sanchaho": 1, "double_ron": 1, "kyoku": 3}
    assert ls["challenger"] == {"kyoku": 6, "win": 1, "tsumo": 0, "ron": 1, "dama_win": 0, "win_pts": 8000,
                                "riichi": 1, "deal_in": 1, "calls": 0, "chi_pon": 0, "open_kyoku": 0}
    assert ls["baseline"] == {"kyoku": 6, "win": 2, "tsumo": 1, "ron": 1, "dama_win": 2, "win_pts": 6900,
                              "riichi": 0, "deal_in": 0, "calls": 3, "chi_pon": 2, "open_kyoku": 1}
    r = S.rates({k: ls[k] for k in SIDES}, SIDES)
    assert r["baseline"]["call_rate"] == pytest.approx(1 / 6) and r["baseline"]["avg_win_pts"] == pytest.approx(3450)
    assert r["challenger"]["deal_in_rate"] == pytest.approx(1 / 6) and r["baseline"]["tsumo_share"] == 0.5


def test_partial_and_running():
    """The running results: per side the mean rank over the finished games, the paired rank over the walls whose
    rotations have all finished; two chunks' partials combined by their sums."""
    scores, sos = _games(2, 1)
    rk = S.slot_ranks(scores, sos)
    done = np.array([True, True, True, False])
    p = S.partial(rk, done, 2, 2, SLOTS, 0)
    side = rk[:, [0, 2]].mean(1)
    assert p["games_done"] == 3 and p["walls_done"] == 1 and p["wall_ids_done"] == [0]
    assert p["mean_rank"]["challenger"] == pytest.approx(side[:3].mean())
    assert p["paired_rank_per_wall"] == pytest.approx([(side[:2] - rk[:2][:, [1, 3]].mean(1)).mean()])
    q = S.partial(rk, np.ones(4, bool), 2, 2, SLOTS, 2)
    r = S.running([p, q])
    assert r["games_done"] == 7 and r["games"] == 8 and r["walls_done"] == 3
    assert r["mean_rank"]["challenger"] == pytest.approx((side[:3].sum() + side.sum()) / 7)
    assert "mean rank challenger" in S.running_text(r) and S.running_text(None) == "no game finished yet"


def _chunk(d, walls: int, wall0: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A synthetic chunk folder as match writes it (summary.json and the logs)."""
    scores, sos = _games(walls, seed)
    for g in range(len(scores)):
        _write_log(d / "logs" / f"arena-{wall0}-{g:06d}.json.gz", ["A:t" if (s - g % 2) % 2 == 0 else "B:s"
                                                                     for s in range(4)])
    s = {"sides": SIDES, "lineup": "2v2", "names": {"challenger": "A:t", "baseline": "B:s"}, "settings": {},
         "dataset": "synthetic", "protocol": {"walls": walls, "rotations": 2, "wall_base": wall0},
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
    assert c["table"] == {"sanchaho": 10, "double_ron": 10, "kyoku": 30}
    assert json.loads((run / "summary.json").read_text())["chunks"] == [str(run / "chunk0"), str(run / "chunk1")]
    with pytest.raises(SystemExit, match="exists"):
        combine_dirs(chunk_dirs(run), run)
    _chunk(tmp_path / "other" / "chunk0", 2, 0, 2)
    with pytest.raises(SystemExit, match="overlap"):
        combine_dirs([run / "chunk1", tmp_path / "other" / "chunk0"], tmp_path / "out")


def test_config_overrides_and_launch_forwarding(tmp_path):
    """A TOML config read by the match's and the launch's parsers (the command line wins); launch's chunks and the
    options it passes on parse back to the same values."""
    from pxr_mahjong.arena.launch import chunks, forward
    from pxr_mahjong.arena.match import add_match_args
    from pxr_mahjong.util.config import args_config, parse_args
    cfg = tmp_path / "match.toml"
    cfg.write_text('agent = "pxr:my_model"\nopponent = "suzume"\nwalls = 1000\nthreads = 4\nflight = 64\n'
                   'names = ["mine", "suzume"]\n')
    ap = argparse.ArgumentParser()
    add_match_args(ap)
    a = parse_args(ap, ["--config", str(cfg), "--walls", "2", "--out", "x"])
    assert (a.walls, a.out, a.threads, a.flight, a.agent) == (2, "x", 4, 64, "pxr:my_model")
    assert a.names == ["mine", "suzume"] and a.sides == SIDES and args_config(a) == str(cfg)
    lp = argparse.ArgumentParser()
    add_match_args(lp, launch=True)
    lp.add_argument("--procs", type=int, default=1)
    lp.add_argument("--chunk", type=int, default=167)
    lp.add_argument("--every", type=float, default=120.0)
    la = parse_args(lp, ["--config", str(cfg), "--single-kyoku", "--out", "y"])
    assert chunks(la.walls, la.offset, la.procs, la.chunk) == [(o, 167) for o in range(0, 835, 167)] + [(835, 165)]
    assert chunks(1000, 0, 6) == list(zip([0, 167, 334, 501, 668, 834], [167, 167, 167, 167, 166, 166]))
    b = ap.parse_args(["--walls", "1", "--out", "z", *forward(lp, la)])
    for k in ("agent", "opponent", "names", "sides", "threads", "flight", "group", "dataset", "single_kyoku",
              "lineup", "record_format", "report_every"):
        assert getattr(b, k) == getattr(la, k), k
    assert b.single_kyoku


def test_agent_specs(tmp_path):
    """pxr:<model> labels by the model, ext:<path.py>:<Class> loads the file, yamawake's specs build its agents,
    anything else stops."""
    from pxr_mahjong.arena.match import build_agent, default_label
    assert [default_label(s) for s in ("pxr:my_model", "pxr:runs/x/last.pt", "suzume:style=x", "rulebot")] == \
        ["my_model", "last.pt", "suzume", "rulebot"]
    path = tmp_path / "p.py"
    path.write_text("class P:\n    lane = 'observation'\n    def act_batch(self, ds):\n        return []\n")
    ext = build_agent(f"ext:{path}:P", "A:p")
    assert ext.name == "A:p" and ext.describe()["spec"] == f"{path}:P"
    for spec in ("suzume", "rulebot"):
        assert build_agent(spec, f"B:{spec}").name == f"B:{spec}"
    with pytest.raises(SystemExit, match="unknown agent"):
        build_agent("no_such_agent", "B:x")


def _check_match(out, games: int, wall_ids: list[int]) -> dict:
    """A match's summary.json (its games, walls, names; ranks summing to 5) and its logs (each chunk's for a launch)."""
    from yamawake.records import Records
    s = json.loads((out / "summary.json").read_text())
    logs = [out / "logs"] if (out / "logs").exists() else [out / c / "logs" for c in ("chunk0", "chunk1")]
    assert sum(len(Records(d)) for d in logs) == games and s["games"] == games and s["wall_ids"] == wall_ids
    assert s["names"] == {"challenger": "A:suzume", "baseline": "B:rulebot"}
    assert s["by_side"]["challenger"]["mean_rank"] + s["by_side"]["baseline"]["mean_rank"] == pytest.approx(5.0)
    return s


def test_match_cli(tmp_path):
    """The match CLI on 1 wall x 2 rotations, single kyoku, suzume vs rulebot: the outputs; a used OUT is refused."""
    from pxr_mahjong.arena.match import main
    base = ["--agent", "suzume", "--opponent", "rulebot", "--walls", "1", "--offset", "3", "--single-kyoku"]
    out = tmp_path / "m"
    main([*base, "--out", str(out)])
    assert {"scores.npz", "summary.json", "partial.json", "run.log"} <= {p.name for p in out.iterdir()}
    assert json.loads((out / "partial.json").read_text())["final"]
    _check_match(out, 2, [3])
    with pytest.raises(SystemExit, match="away"):
        main([*base, "--out", str(out)])


def test_launch_cli(tmp_path, monkeypatch):
    """launch runs `python -m pxr_mahjong.arena.match` per chunk (here in this process, through a stand-in Popen) and
    combines the chunks."""
    from pxr_mahjong.arena import launch, match
    cmds = []

    def popen(cmd, stdout=None, stderr=None):
        cmds.append(cmd)
        assert cmd[:2] == [sys.executable, "-m"] and importlib.util.find_spec(cmd[2]) is not None
        match.main(cmd[3:])
        return SimpleNamespace(pid=0, returncode=0, poll=lambda: 0)
    monkeypatch.setattr(launch.subprocess, "Popen", popen)
    out = tmp_path / "run"
    launch.main(["--agent", "suzume", "--opponent", "rulebot", "--walls", "2", "--procs", "2", "--single-kyoku",
                 "--out", str(out)])
    assert [c[2] for c in cmds] == ["pxr_mahjong.arena.match"] * 2
    s = _check_match(out, 4, [0, 1])
    assert s["chunks"] == [str(out / "chunk0"), str(out / "chunk1")]
