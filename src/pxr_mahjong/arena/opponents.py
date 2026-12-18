"""Players outside this process for the engine's outside seats (play.engine `asked` / `answer`): an Opponent gives a
connection per engine, which takes a batch of decision lines and gives as many mjai actions back.

    conn = opponent.connect()
    conn.send(n, lines)                        # the engine's `asked` lines: {"game", "slot", "seat", "obs", "actions"}
    replies = conn.receive(n)                  # n mjai actions, one per line
"""
from __future__ import annotations

import json
from typing import Protocol


class Conn(Protocol):
    """One engine's connection."""

    def send(self, n: int, lines: bytes) -> None:
        """The engine's `asked` lines (n of them)."""

    def receive(self, n: int) -> bytes:
        """The replies to the last `send`."""

    def stats(self) -> dict:
        """The other side's counters."""


class Opponent(Protocol):
    """What plays the outside seats: a connection per engine."""

    def connect(self) -> Conn:
        """A connection of its own (its own sessions)."""

    def close(self) -> None:
        """Stop it."""


def first_legal(lines: bytes) -> bytes:
    """The first legal action of each decision line, as reply lines."""
    dec, out = json.JSONDecoder(), []
    for line in lines.splitlines():
        i = line.rindex(b'"actions":[') + 11
        out.append(json.dumps(dec.raw_decode(line[i:].decode())[0]).encode())
    return b"\n".join(out) + b"\n"


class Stub:
    """Plays each outside seat's first legal action immediately.  The games differ from real-opponent games; use it to
    time the rest of the loop, or in tests."""

    def connect(self) -> Stub:
        return Stub()

    def send(self, n: int, lines: bytes) -> None:
        self.out = first_legal(lines)

    def receive(self, n: int) -> bytes:
        return self.out

    def stats(self) -> dict:
        return {}

    def close(self) -> None:
        pass
