"""accel.plan: a tick's micro-batches, the same for every caller."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from yamawake.match import match_plan

from pxr_mahjong.accel.plan import START, plan
from pxr_mahjong.play.engine import Buffers, Engine, room_for


def _batches(n: int = 6) -> list[dict]:
    games = match_plan([SimpleNamespace(lane="observation")] * 4, 8, 4242, rotate=False).games
    eng, buf, out = Engine(games, flight=8, threads=1), Buffers(room_for(10, 8)), []
    while len(out) < n and (c := eng.collect(buf)) is not None:
        out.append({k: v.copy() for k, v in buf.batch(c).items()})
        eng.apply(out[-1]["legal"].argmax(1))                                # each row's first legal index
    return out


def test_plan_for_all_rows_matches_default_and_for_none_skips_main() -> None:
    river = lambda n: max(8, -(-n // 8) * 8)                                   # noqa: E731
    for x in _batches():
        M = len(x["rb"])
        whole = plan(x, 99, 4, 3, river, 64)
        same = plan(x, 99, 4, 3, river, 64, only=np.arange(M))
        assert [(k, n, v.tolist()) for k, n, v in whole] == [(k, n, v.tolist()) for k, n, v in same]
        none = plan(x, 99, 4, 3, river, 64, only=np.zeros(0, np.int64))
        assert [k for k, *_ in none] == [k for k, *_ in whole if k != "main"]
        mains = np.concatenate([v for k, _, v in whole if k == "main"])
        assert set(mains.tolist()) == set(range(M)) and whole[-1][0] == "tail"
        starts = [v for k, _, v in whole if k == "start"]
        assert all(len(v) == 2 * START for v in starts)
