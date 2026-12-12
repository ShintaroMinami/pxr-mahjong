"""pxr_mahjong.features on the fixture game: event rows, decision inputs and completed rows, and InputSpec's checks."""
from __future__ import annotations

import numpy as np
import pytest
from helpers import kyoku_events

from pxr_mahjong.features import batch as D
from pxr_mahjong.features import decision as I
from pxr_mahjong.features.events import TYPES, event_row, kyoku_arrays
from pxr_mahjong.game.actions import PASS_I


def test_kyoku_arrays() -> None:
    evs = kyoku_events(0)
    ctx, ev = kyoku_arrays(evs)
    st = evs[0]
    assert ctx.shape == (10,) and ctx[1:5].tolist() == [st["kyoku"], st["honba"], st["kyotaku"], st["oya"]]
    assert ctx[5:9].tolist() == st["scores"]
    public = [e for e in evs if e["type"] in TYPES]
    assert ev.shape == (len(public), 9) and ev.tolist() == [event_row(e) for e in public]
    assert {"dahai", "reach"} <= {e["type"] for e in public} and not any(e["type"] == "tsumo" for e in public)


def test_input_spec() -> None:
    assert (D.InputSpec().row_f, D.InputSpec(False).row_f) == (D.ROW_F + 4, D.ROW_F)
    for mode in ("observed", "other"):
        with pytest.raises(ValueError):
            D.InputSpec(True, mode)


@pytest.fixture(scope="module")
def finished(fixture_decisions):
    """The fixture's known decisions with 2+ legal actions through prepare and finish_decisions (wait points, the
    DP on the unseen copies)."""
    ds = [d for k in (0, 1) for d in fixture_decisions[k] if d.known and d.legal.sum() >= 2]
    pre = [I.prepare(d.seat, d.lines, d.obs, d.legal, dp=True) for d in ds]
    rows = [{"riichi_self": any(e["type"] == "reach" and e["actor"] == d.seat for e in d.lines)} for d in ds]
    inds = [[int(t) // 4 for t in d.obs.dora_indicators] for d in ds]
    spec = D.InputSpec(True, "tsumo_unseen")
    feats, tr, _ = D.finish_decisions(pre, rows, inds, spec)
    return ds, feats, rows, tr, spec


def test_schema_hand_and_legal(finished) -> None:
    """Every field has its SCHEMA shape and dtype; 14 / 13 tiles (3n + 2 on the own turn); the analytic discards and
    riichi discards equal the legal mask; a reaction's rows mark its legal calls."""
    ds, feats, _, _, _ = finished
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


def test_rows_wait_points_and_dp(finished) -> None:
    """The completed rows: shapes for the spec, wait points somewhere non-zero, after-call transitions for the
    calls, the DP's arguments for 1-shanten / dama tenpai and their run_sp columns non-zero."""
    ds, feats, rows, tr, spec = finished
    for f, row in zip(feats, rows):
        assert row["rows"].shape == (37, spec.row_f) and row["rows"].dtype == np.float32
        assert row["own_static"].shape == (34, 19) and row["glob_pre"].shape == (35,) and row["seat5"].shape == (3, 5)
        assert row["hand_rel"].shape == (34, 34, 4) and row["react_eff"].shape == (len(I.REACT_ACTIONS), 34)
        assert row["dp"] is None or int(f["shanten_now"]) <= 1
    assert np.abs(np.stack([r["rows"][..., D.ROW_F:] for r in rows])).sum() > 0
    assert tr and all(D.CALL_ROWS[0] <= r <= D.CALL_ROWS[-1] and rws.shape == (spec.row_f,) for _, r, _, rws, _, _
                      in tr)
    dps = [r["dp"] for r in rows if r["dp"] is not None]
    assert len(dps) >= 5
    dr, dh = D.dp_cols_unseen(dps[0])
    assert dr.shape == (37, 56) and dh.shape == (4,) and dr.dtype == dh.dtype == np.float32 and np.abs(dh).sum() > 0
