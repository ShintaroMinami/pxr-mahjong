"""Helpers shared by the tests (tests/ is on sys.path, conftest.py): the fixture game and the player's legal mask."""
from __future__ import annotations

from pathlib import Path

import numpy as np

FIXTURES = Path(__file__).parent / "fixtures"
GAME = FIXTURES / "game_rec"           # one hanchan of self-play (11 kyoku), yamawake records


def kyoku_events(k: int) -> list[dict]:
    """The fixture game's kyoku k as mjai events (start_kyoku .. its last event, end_kyoku dropped)."""
    from yamawake.records import Records
    return [e for e in Records(str(GAME)).kyoku_events(k) if e["type"] != "end_kyoku"]


def legal_mask_of(obs) -> np.ndarray:
    """The 121-action legal mask the player builds from an observation (a riichi: its legal discards)."""
    from pxr_mahjong.game.actions import RIICHI0, index_of, riichi_discards_obs
    from pxr_mahjong.game.rules import RIICHI
    mask = np.zeros(121, bool)
    for a in obs.legal_actions():
        if int(a.action_type) == RIICHI:
            mask[[RIICHI0 + t for t in riichi_discards_obs(obs)]] = True
        else:
            mask[index_of(a)] = True
    return mask
