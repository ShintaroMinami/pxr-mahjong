"""arena.stream_match plays run_match's games (same scores and logs) for any flight and group, in either log format."""
from __future__ import annotations

import json

import numpy as np
import pytest


def _logs(d) -> dict[str, list[dict]]:
    """A log directory's games by id (records or mjai, yamawake.records.read_games)."""
    from yamawake.records import read_games
    return dict(read_games(d))


@pytest.mark.parametrize("flight,group,fmt", [(8, 2, "records"), (3, 1, "records"), (8, 2, "mjai")])
def test_stream_equals_run_match(tmp_path, flight, group, fmt):
    """suzume on the observation lane against the in-loop suzume, single kyoku, 3 walls x 2 rotations: the stream's
    scores, seating and logs equal run_match's; on_games sees each game once; act_batch never exceeds the flight."""
    from yamawake import SuzumeAgent, lineup, run_match
    from yamawake.external import SuzumeObservationAgent
    from yamawake.records import is_records

    from pxr_mahjong.arena.stream_match import stream_match
    b = SuzumeAgent(name="B:suzume")
    ref = run_match(lineup(SuzumeObservationAgent(), b, "2v2"), walls=3, single_kyoku=True,
                    record_logs=tmp_path / "ref")
    seen = []
    res = stream_match(lineup(SuzumeObservationAgent(), b, "2v2"), walls=3, flight=flight, group=group, game_mode=0,
                       record_logs=tmp_path / "s", on_games=lambda r, idx: seen.extend(idx), record_format=fmt)
    assert is_records(tmp_path / "s") == (fmt == "records")
    assert res.done.all() and sorted(seen) == list(range(len(res.done)))
    assert np.array_equal(res.scores, np.asarray(ref.scores))
    assert np.array_equal(res.seat_of_slot, np.asarray(ref.seat_of_slot))
    assert _logs(tmp_path / "s") == _logs(tmp_path / "ref")
    assert max(n for n, _ in res.batches) <= flight
    rk = res.ranks()
    assert rk.shape == (6, 4) and (np.sort(rk, 1) == np.arange(1, 5)).all()
    json.dumps(res.protocol)
