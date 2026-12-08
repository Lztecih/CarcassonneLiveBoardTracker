"""Saving and resuming a game with the chess clock on: the clock sample of a placed tile must survive
save_state -> GameTracker.resume and still be used by _order_steps (--clock placer)."""
import json

from carcassonne.engine import Game
from vision import turn_order
from vision.tracker import GameTracker, TrackerConfig


def _tracker():
    tr = GameTracker(TrackerConfig(players=["blue", "yellow"], cnn=False, clock=frozenset({"placer"})))
    g = Game(["blue", "yellow"])
    g.t = 10.0
    g.place_tile(0, -1, "E", 2, strict=False)
    tr.game = g
    tr.clock_at[(0, -1)] = {"side": "b", "player": "yellow", "ts": 8.0}
    return tr


def test_clock_sample_survives_save_and_resume(tmp_path):
    tr = _tracker()
    assert tr._order_steps()[1][0]["ev"] == [("yellow", turn_order.P_CLOCK)]
    tr.save_state(str(tmp_path))
    assert json.load(open(tmp_path / "state.json"))["clock_at"] == {"0,-1": {"side": "b", "player": "yellow", "ts": 8.0}}

    cfg = TrackerConfig(players=["blue", "yellow"], cnn=False, clock=frozenset({"placer"}))
    tr2 = GameTracker.resume(cfg, str(tmp_path))
    assert tr2.clock_at == {(0, -1): {"side": "b", "player": "yellow", "ts": 8.0}}
    assert tr2._order_steps()[1][0]["ev"] == [("yellow", turn_order.P_CLOCK)]
    # without --clock placer the restored sample is not used
    tr2.cfg.clock = frozenset()
    assert tr2._order_steps()[1][0]["ev"] == []
