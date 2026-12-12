"""play.external: a player class loaded by file path, its actions passed through and describe() / stats() wrapped."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from pxr_mahjong.play.external import ExternalPlayer, load_class

PLAYER = '''
class Recorder:
    def __init__(self, name="x"):
        self.name, self.seen, self.closed = name, [], False

    def act_batch(self, decisions):
        self.seen += [(d.game, d.seat) for d in decisions]
        return [f"move {d.game}" for d in decisions]

    def stats(self):
        return {"counters": {"asked": len(self.seen)}}

    def close(self):
        self.closed = True


class Bare:
    def act_batch(self, decisions):
        return ["pass"] * len(decisions)
'''


def test_pass_through(tmp_path) -> None:
    path = tmp_path / "player.py"
    path.write_text(PLAYER)
    ext = ExternalPlayer(f"{path}:Recorder", name="A:x")
    decs = [SimpleNamespace(game=g, seat=s) for g, s in ((1, 0), (7, 2))]
    assert ext.act_batch(decs) == ["move 1", "move 7"] and ext.player.seen == [(1, 0), (7, 2)]
    assert ext.player.name == "A:x" and ext.lane == "observation"
    assert ext.describe() == {"kind": "external", "name": "A:x", "spec": f"{path}:Recorder", "player": {}}
    assert ext.stats() == {"counters": {"asked": 2}}
    ext.close()
    assert ext.player.closed
    bare = ExternalPlayer(f"{path}:Bare")                    # built without name=
    assert bare.act_batch(decs) == ["pass", "pass"] and bare.stats() == {"counters": {}}
    bare.close()


def test_bad_specs(tmp_path) -> None:
    path = tmp_path / "player.py"
    path.write_text(PLAYER)
    for spec in (str(path), f"{tmp_path / 'none.py'}:Recorder", f"{tmp_path}:Recorder"):
        with pytest.raises(SystemExit, match="give"):
            load_class(spec)
    with pytest.raises(SystemExit, match="has no"):
        load_class(f"{path}:Missing")
