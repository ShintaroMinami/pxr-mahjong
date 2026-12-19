"""Self-play in Rust: many games in lockstep, their decisions as one batch of the policy's inputs, one action index per
row back.

    plan = match_plan([player] * 4, walls=1000, wall_base=FRESH, rotate=False)      # yamawake.match
    eng = Engine(plan.games, flight=512, threads=2)
    buf = Buffers(room_for(rows=1024, games=512), pinned)                            # accel.pinned
    while (n := eng.collect(buf)) is not None:
        eng.apply(choose(buf.batch(n)))             # the arrays by name -> one action index per decision

`collect` plays every game on to its next decisions and writes them; it works without the GIL on the engine's own
threads, so one engine can prepare in a Python thread while the GPU runs another one's batch.  Moves that need no choice
(one legal action, the discard after a riichi) are played inside.  A game that ends is replaced by the next one at once;
a game whose decisions do not fit into the buffer waits for the next batch, where it comes first (`deferred` counts
this).

Seats may also be played from outside (`outside`): their decisions, the forced ones included, are not in the batch but
in `asked`, one line of JSON each (the seat's riichienv observation, which carries its masked mjai events since its last
decision, and its legal actions in mjai form), and their mjai actions come back through `answer`, as yamawake's
observation lane would play them:

    while (n := eng.collect(buf)) is not None:
        k, lines = eng.asked()                      # k lines of {"game", "slot", "seat", "obs", "actions"}
        eng.answer(reply(lines))                     # k mjai actions, one per line
        eng.apply(choose(buf.batch(n)))             # n.rows may be 0

The arrays (little-endian; M = n.rows decisions, U = n.games game rows, E = n.events public events, T = n.trans discards
after a call; everything beyond is left as it was).  They hold the feature code's values in small types:

    f4  rows (M,37,21)  dp_rows (M,37,56)  dp_hand (M,4)  own_static (M,34,19)  react (M,10,5)  react_hv (M,10,6)
        glob_pre (M,35)  seat5 (M,3,5)                                          features.decision, features.batch
    i1  hand_rel (M,34,34,4)
    u1  eff_after (M,37,34)  react_eff (M,10,34)  legal (M,121): 0 / 1
    i4  rb (M)           the decision's game row (ascending; the decisions of one game's tick follow each other)
    u1  ro (M)           the deciding seat
    i2  rt (M)           the last public event's number in the kyoku
    u1  own, vis (M,34)  live (M)  dkind (M)  melds (M,3)      i1  drawn (M): kind or -1
    i4  game (M)         the game's index in `games`
    i2  n_lines (M)      the mjai log's lines of the kyoku so far (with game, kyoku and ro it names a decision)

    f4  t_rows (T,21)    i4  t_dec (T): the decision    u1  t_row, t_slot (T)  t_eff (T,34)

    i4  ctx (U,10)       features.events.start_ctx
    i4  c_slots (U)      the slot of the row's carried state (`Engine.slots`)
    i4  c_fresh (U)      the first n.fresh entries: the game rows whose kyoku is new (their state starts from ctx)
    i2  c_len (U)        its new events
    u1  n_n (U)  n_ci (U,96,10)  n_riichi (U,4)  n_meld_k (U,4,34)  n_meld_t (U,4,6)  n_meld_f (U,4,5)  n_dora (U,34)
    i1  n_kc, n_taker (U,96)     i2  n_take_step, n_create (U,96)      model.schedule's state after the new events

The events since each game row's last batch, ordered by their position in the row's window, then by the row:

    i4  e_row (E)        the game row
    i4  e_pos (E)        the position (0 .. n.window - 1)
    i2  e_tstep (E)      the event's number in the kyoku
    i1  e_win (E,9)      features.events.event_row (the kyoku's start: type 9)
    u1  e_n_b  e_nd_a  e_decl_a  e_riichi_a  e_called_a  e_after_a  e_dora_k  e_write (E)  e_riichi_b (E,4)
    i1  e_rat_b (E,4)    (with the line above) model.schedule's state before the event
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from pxr_mahjong import pxr_rs
from pxr_mahjong.model.runner import ONE_GAME_ROWS, room_per

HANCHAN = 2                                     # riichienv's game mode


class Room(NamedTuple):
    """What a buffer has room for: decisions, game rows, public events, discards after a call."""
    rows: int
    games: int
    events: int
    trans: int


def room_for(rows: int, games: int) -> Room:
    """A buffer for this many decisions of this many games (and what model.runner.load_runner's runner takes): rows at
    least model.runner.ONE_GAME_ROWS, the room for events and for discards after calls at least one game's most."""
    if rows < ONE_GAME_ROWS:
        raise ValueError(f"rows {rows}: a batch needs room for one game's {ONE_GAME_ROWS} decisions")
    return Room(rows, games, room_per(rows), room_per(rows))


class Counts(NamedTuple):
    """What a batch holds; fresh: new kyoku rows, window: the most new events of a game row."""
    rows: int
    games: int
    events: int
    trans: int
    fresh: int
    window: int


class Finished(NamedTuple):
    """A finished game: its index, final scores by seat and mjai log lines."""
    game: int
    scores: tuple[int, int, int, int]
    log: list[str]


def aligned(n: int) -> np.ndarray:
    """n bytes aligned to 64 (Buffers' default memory)."""
    raw = np.zeros(n + 64, np.uint8)
    at = -raw.ctypes.data % 64
    return raw[at:at + n]


class Buffers:
    """One batch's arrays in one block of memory, reused from batch to batch.

    raw: the block (uint8); x: the arrays in it by name, at their full room.
    """

    # the engine class whose layout the block has (`table(room) -> (bytes, arrays)`)
    _table = staticmethod(pxr_rs.Engine.table)

    def __init__(self, room: Room, alloc: Callable[[int], np.ndarray] = aligned) -> None:
        """alloc(bytes) -> a writable uint8 array aligned to 4 bytes.

        For the GPU: lambda n: torch.empty(n, dtype=torch.uint8, pin_memory=True).numpy().
        """
        self.room, self.alloc = Room(*map(int, room)), alloc
        size, table = self._table(tuple(self.room))
        self.raw = alloc(size)
        self.x = {name: self.raw[at:at + int(np.prod(shape)) * np.dtype(ty).itemsize].view(ty).reshape(shape)
                  for name, ty, at, shape, _ in table}
        self._axis = {name: axis for name, *_, axis in table}

    def batch(self, n: Counts) -> dict[str, np.ndarray]:
        """The arrays cut to a batch's rows (views)."""
        return {k: v[:n.fresh if k == "c_fresh" else n[self._axis[k]]] for k, v in self.x.items()}


def batch_tensors(buf: Buffers, n: Counts) -> dict[str, Tensor]:
    """A batch's arrays as tensors on the same memory."""
    return {k: torch.from_numpy(v) for k, v in buf.batch(n).items()}


class Engine:
    """The games of a match plan (objects with `seed` and `wall_blob`), `flight` at a time, every seat played through
    `apply`."""

    def __init__(self, games: Sequence, flight: int = 256, threads: int = 1, mode: int = HANCHAN,
                 split_wall: bool = False, slot0: int = 0, outside: Sequence[int] | None = None) -> None:
        """slot0: the first slot number (for engines that share one pool of carried states); split_wall: every seat
        draws from a wall of its own; outside: per game the seats played from outside (bit s for seat s: `asked`,
        `answer`)."""
        self._e = pxr_rs.Engine(*self._walls(games), flight, threads, mode, split_wall, slot0,
                                 self._masks(games, outside))
        self.slots = range(slot0, slot0 + flight)

    @staticmethod
    def _walls(games: Sequence) -> tuple[list[int], list[bytes]]:
        return [g.seed for g in games], [g.wall_blob or b"" for g in games]

    @staticmethod
    def _masks(games: Sequence, outside: Sequence[int] | None) -> list[int]:
        if outside is None:
            return []
        if len(outside) != len(games) or any(not 0 <= int(m) < 16 for m in outside):
            raise ValueError("outside: one mask of seats (0..15) per game")
        return [int(m) for m in outside]

    def feed(self, games: Sequence, outside: Sequence[int] | None = None) -> None:
        """More games of the same kind, after those that still wait to be started (`queued`); their indices go on."""
        self._e.feed(*self._walls(games), self._masks(games, outside))

    @property
    def queued(self) -> int:
        """The games that wait to be started."""
        return self._e.queued

    def collect(self, buf: Buffers) -> Counts | None:
        """Play on and write the next batch into buf; None when every game is over.  After an error here or in `apply`
        past its checks the engine stays stopped: its games are half played."""
        r = self._e.collect(buf.raw, buf.room)
        return None if r is None else Counts(*r[0], *r[1:])

    def apply(self, actions: np.ndarray) -> None:
        """Give the batch's rows their action indices (0..120), in their order."""
        self._e.apply(np.ascontiguousarray(np.asarray(actions), np.int32))

    def asked(self) -> tuple[int, bytes]:
        """The last batch's decisions of seats played from outside: how many, and their lines, each
        `{"game", "slot", "seat", "obs", "actions"}` and a newline.  game: the game's index; slot: its slot (the next
        game in it starts with a start_game event); obs: the seat's riichienv observation (as
        `Observation.serialize_to_base64` has it, unencoded: player_id, events since its last decision, _legal_actions,
        scores, ..); actions: its legal
        actions as mjai actions, in the order of _legal_actions.  They must be answered before the next `collect`."""
        return self._e.asked()

    def answer(self, replies: bytes) -> None:
        """One mjai action per line of `asked`, in its order, each matched to a legal action as riichienv's
        `Observation.select_action_from_mjai` matches it (an action that matches none stops the engine)."""
        self._e.answer(replies)

    def finished(self) -> list[Finished]:
        """The games finished since the last call."""
        return [Finished(i, tuple(s), log) for i, s, log in self._e.take_finished()]

    @property
    def in_flight(self) -> int:
        """Games in flight."""
        return self._e.in_flight

    @property
    def deferred(self) -> int:
        """How often a game had to wait for a later batch because the buffer was full."""
        return self._e.deferred
