"""Logged kyokus replayed decision by decision with yamawake, as 121-index actions and riichienv Observations."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import riichienv as rv

from pxr_mahjong.game.actions import (CHI0, DAIMINKAN_I, DISCARD0, KAN0, KYUSHU_I, N_ACTIONS, PASS_I, PON0, RIICHI0,
                                      RON_I, TSUMO_I)
from pxr_mahjong.game.tiles import kind_red, slot_of_pai


def _red_used(consumed: list[str]) -> int:
    return int(any(kind_red(p)[1] for p in consumed))


def move_index(m: dict, react: bool) -> int:
    """The action index of a yamawake mjai move; react: a reaction (a hora is then a ron)."""
    t = m["type"]
    if t == "dahai":
        return DISCARD0 + slot_of_pai(m["pai"])
    if t == "reach":
        return RIICHI0 + slot_of_pai(m["pai"])
    if t in ("ankan", "kakan"):
        return KAN0 + kind_red(m.get("pai") or m["consumed"][0])[0]
    if t == "chi":
        called = kind_red(m["pai"])[0]
        return CHI0 + 2 * sum(kind_red(p)[0] < called for p in m["consumed"]) + _red_used(m["consumed"])
    if t == "pon":
        return PON0 + _red_used(m["consumed"])
    single = {"daiminkan": DAIMINKAN_I, "none": PASS_I, "ryukyoku": KYUSHU_I, "hora": RON_I if react else TSUMO_I}
    if t in single:
        return single[t]
    raise ValueError(f"no action index for the move {m}")


def legal_mask(moves: list[dict], react: bool) -> np.ndarray:
    """(121,) bool mask of yamawake's legal moves."""
    mask = np.zeros(N_ACTIONS, bool)
    for m in moves:
        mask[move_index(m, react)] = True
    return mask


@dataclass
class Logged:
    """One decision of a logged kyoku as its seat saw it."""
    seat: int
    kind: str                   # "draw", "call" (the discard after a chi / pon) or "react"
    event: int                  # event index of the logged move (own turn) or of the answered one (reaction)
    live: int                   # live tiles left
    lines: list                 # the seat's view: event dicts from start_kyoku (hidden tiles "?")
    legal: np.ndarray           # (121,) bool
    label: int                  # action index of the logged move
    known: bool                 # False: a pass hidden by another seat's call or ron on the same event
    b64: str                    # the serialized Observation
    _obs: object = field(default=None, repr=False)

    @property
    def obs(self) -> rv.Observation:
        """The riichienv Observation, deserialized on first use."""
        if self._obs is None:
            self._obs = rv.Observation.deserialize_from_base64(self.b64)
        return self._obs

    @property
    def reaction(self) -> bool:
        """Whether the decision answers another seat's discard or kan."""
        return self.kind == "react"


def _logged(k: dict) -> list[Logged]:
    out = [Logged(d["seat"], d["kind"], d["event"], d["live"], d["seat_events"],
                  legal_mask(d["legal"], d["kind"] == "react"), move_index(d["move"], d["kind"] == "react"), True,
                  d["obs"]) for d in k["decisions"]]
    i = 0
    while i < len(out):                        # reactions to one event, sorted by seat
        j = i + 1
        if out[i].reaction:
            while j < len(out) and out[j].reaction and out[j].event == out[i].event:
                j += 1
            grp = sorted(out[i:j], key=lambda d: d.seat)
            acted = {d.seat for d in grp if d.label != PASS_I}
            for d in grp:
                d.known = not (d.label == PASS_I and bool(acted - {d.seat}))
            out[i:j] = grp
        i = j
    return out


def kyoku_decisions(kyos: list[list], threads: int | None = 1, partial: bool = False) -> list:
    """Per kyoku (mjai events from start_kyoku) its Logged decisions or failure reason; partial: (decisions, reason)."""
    from yamawake import replay_decisions
    if not kyos:
        return []
    res = replay_decisions(kyos, threads=threads, on_error="partial" if partial else "record")
    if partial:
        return [(_logged(k), k.get("error")) for k in res]
    return [k["error"] if "error" in k else _logged(k) for k in res]
