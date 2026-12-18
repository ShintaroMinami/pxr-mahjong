"""pxr_mahjong.features on the fixture game's decisions against their legal masks and SCHEMA."""
from __future__ import annotations

import numpy as np

from pxr_mahjong.features import batch as D
from pxr_mahjong.features import decision as I
from pxr_mahjong.game.actions import PASS_I


def test_schema_hand_and_legal(fixture_decisions) -> None:
    """The fixture's 109 known decisions with 2+ legal actions through prepare and finish_decisions (wait points, the DP
    on the unseen copies): every field has its SCHEMA shape and dtype; 14 / 13 tiles (3n + 2 on the own turn); the
    analytic discards and riichi discards equal the legal mask; a reaction's rows mark its legal calls."""
    ds = [d for k in (0, 1) for d in fixture_decisions[k] if d.known and d.legal.sum() >= 2]
    pre = [I.prepare(d.seat, d.lines, d.obs, d.legal, dp=True) for d in ds]
    rows = [{"riichi_self": any(e["type"] == "reach" and e["actor"] == d.seat for e in d.lines)} for d in ds]
    inds = [[int(t) // 4 for t in d.obs.dora_indicators] for d in ds]
    feats, _, _ = D.finish_decisions(pre, rows, inds, D.InputSpec(True, "tsumo_unseen"))
    reacting = I.GLOBAL_FIELDS.index("reaction")
    assert len(feats) == len(ds) == 109
    for d, f in zip(ds, feats):
        for k, shape, dt in I.FIELDS:
            assert f[k].shape == tuple(shape) and f[k].dtype == dt, k
        assert int(f["hand"].sum()) % 3 == (1 if d.reaction else 2) and bool(f["glob"][reacting]) == d.reaction
        assert np.array_equal(f["legal"], d.legal)
        if d.reaction:
            assert f["target"].sum() == 1 and d.legal[PASS_I]
            assert np.array_equal(f["react"][:, 4] > 0, d.legal[list(I.REACT_ACTIONS)])
        else:
            assert np.array_equal(f["slot_discard"].astype(bool), d.legal[:37])
            assert np.array_equal(f["slot_riichi"].astype(bool), d.legal[37:74])
