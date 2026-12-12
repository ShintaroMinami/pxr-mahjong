"""tests/ on sys.path, the fixture game's decisions, and torch's global thread count restored after each test."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
THREADS = torch.get_num_threads()


@pytest.fixture(autouse=True)
def _torch_threads():
    yield
    if torch.get_num_threads() != THREADS:
        torch.set_num_threads(THREADS)


@pytest.fixture(scope="session")
def fixture_decisions() -> dict[int, list]:
    """{kyoku: its replayed decisions (game.replay.Logged)} of the fixture game's kyoku 0 and 1."""
    from helpers import kyoku_events

    from pxr_mahjong.game.replay import kyoku_decisions
    got = kyoku_decisions([kyoku_events(0), kyoku_events(1)], partial=True)
    assert all(err is None for _, err in got)
    return {k: got[k][0] for k in (0, 1)}
