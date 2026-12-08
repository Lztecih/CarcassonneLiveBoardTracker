"""The chess clock as an optional signal for the tracker (--clock placer).

No video: the clock reader's switch history is injected directly."""
import numpy as np

from carcassonne.engine import Game
from vision import turn_order
from vision.tracker import GameTracker, TrackerConfig
from vision.tracking.turns import clock_players, clock_side_at


def sw(t, frm, to, short=False, confirmed=True):
    e = {"t": t, "from": frm, "to": to, "confirmed_at": (t + 0.75) if confirmed and not short else None}
    if short:
        e["short"] = True
    return e


HISTORY = [sw(10.0, None, "a"), sw(20.0, "a", "b"), sw(25.0, "b", "a", short=True), sw(25.5, "a", "b", short=True),
           sw(30.0, "b", "a"), sw(40.0, "a", None), sw(50.0, None, "b")]


# ------------------------------------------------------------ clock_side_at
def test_side_at_follows_switches_pause_and_ignores_blips():
    assert clock_side_at(HISTORY, 5.0) is None            # before the first switch
    assert clock_side_at(HISTORY, 10.0) == "a"
    assert clock_side_at(HISTORY, 19.9) == "a"
    assert clock_side_at(HISTORY, 25.2) == "b"             # the short blip to "a" is ignored
    assert clock_side_at(HISTORY, 35.0) == "a"
    assert clock_side_at(HISTORY, 45.0) is None            # paused
    assert clock_side_at(HISTORY, 55.0) == "b"


def test_side_at_ignores_labelled_short_and_unconfirmed():
    ev = [sw(10.0, None, "a"), {"t": 12.0, "from": "a", "to": "b", "confirmed_at": 12.5, "flags": ["short"]},
          sw(14.0, "a", "b", confirmed=False)]
    assert clock_side_at(ev, 15.0) == "a"


def test_tracker_side_at_needs_geometry():
    tr = GameTracker(TrackerConfig(players=["blue", "yellow"], cnn=False))
    assert tr.clock_side_at(30.0) is None                  # no reader
    tr.clock_reader = _Reader(HISTORY, geo=None)
    assert tr.clock_side_at(30.0) is None                  # reader has not found the clock
    tr.clock_reader.geo = object()
    assert tr.clock_side_at(30.0) == "a"


# ------------------------------------------------------------ seats -> displays
def test_seat_mapping():
    assert clock_players(["blue", "yellow"], {"blue": "north", "yellow": "south"}) == ({"a": "blue", "b": "yellow"}, None)
    assert clock_players(["blue", "yellow"], {"blue": "east", "yellow": "west"}) == ({"b": "blue", "a": "yellow"}, None)
    assert clock_players(["blue", "yellow"], {"blue": "north", "yellow": "east"})[0] == {"a": "blue", "b": "yellow"}


def test_seat_mapping_ignored_cases():
    for players, seats in ((["blue", "yellow"], {"blue": "north", "yellow": "west"}),     # both on display a
                           (["blue", "yellow"], {"blue": "north"}),                       # a seat missing
                           (["blue", "yellow", "red"], {"blue": "north", "yellow": "south", "red": "east"}),
                           (["blue", "yellow"], {})):
        m, why = clock_players(players, seats)
        assert m is None and why


def test_clock_off_is_logged_once_and_no_reader_made():
    tr = GameTracker(TrackerConfig(players=["blue", "yellow"], seats={"blue": "north", "yellow": "west"}, cnn=False,
                                   clock=frozenset({"placer"})))
    frame = np.zeros((40, 60, 3), np.uint8)
    for t in (0.0, 0.25, 0.5):
        tr._feed_clock(frame, t)
    assert tr.clock_reader is None
    assert [e["ev"] for e in tr.timeline] == ["clock_off"]


def test_no_clock_no_reader():
    tr = GameTracker(TrackerConfig(players=["blue", "yellow"], seats={"blue": "north", "yellow": "south"}, cnn=False))
    tr.process(np.zeros((40, 60, 3), np.uint8), 0.0)
    assert tr.clock_reader is None and tr.clock_map is None and not tr.timeline


# ------------------------------------------------------------ turn order with clock evidence
def test_clock_evidence_rights_the_order_after_a_missed_tile():
    # true placers b y b y b y b y; the tracker missed the 3rd tile (b), so it sees
    # b y | y b y b y.  Alternation alone keeps going b y b y ... - wrong from the gap on.
    players = ["blue", "yellow"]
    seen = ["blue", "yellow", "yellow", "blue", "yellow", "blue", "yellow"]
    plain = [{"ev": []} for _ in seen]
    plain[0]["ev"] = [("blue", turn_order.P_NEW)]
    alt = turn_order.infer_placers(players, plain, first="blue")
    assert alt == ["blue", "yellow", "blue", "yellow", "blue", "yellow", "blue"]
    with_clock = [{"ev": list(s["ev"]) + [(who, turn_order.P_CLOCK)]} for s, who in zip(plain, seen)]
    assert turn_order.infer_placers(players, with_clock, first="blue") == seen


def test_one_clock_reading_alone_does_not_break_the_alternation():
    players = ["blue", "yellow"]
    steps = [{"ev": [("blue", turn_order.P_NEW)]}, {"ev": []}, {"ev": [("yellow", turn_order.P_CLOCK)]}, {"ev": []}]
    assert turn_order.infer_placers(players, steps, first="blue") == ["blue", "yellow", "blue", "yellow"]


def test_order_steps_carry_clock_evidence_only_with_placer():
    tr = GameTracker(TrackerConfig(players=["blue", "yellow"], cnn=False, clock=frozenset()))
    g = Game(["blue", "yellow"])
    g.t = 10.0
    g.place_tile(0, -1, "E", 2, strict=False)
    tr.game = g
    tr.clock_at[(0, -1)] = {"side": "b", "player": "yellow", "ts": 8.0}
    assert tr._order_steps()[1][0]["ev"] == []
    tr.cfg.clock = frozenset({"placer"})
    assert tr._order_steps()[1][0]["ev"] == [("yellow", turn_order.P_CLOCK)]


# ------------------------------------------------------------ the tracker wired up
class _Reader:
    def __init__(self, events, geo=True):
        self.events, self.geo = list(events), (object() if geo is True else geo)


def _cost_for(ty):
    from vision.classify import CANDS
    cost = np.full(len(CANDS), 500.0, np.float32)
    cost[[k for k, (t_, r) in enumerate(CANDS) if t_ == ty]] = 10.0
    return {"sum": cost, "n": 2, "shift": np.zeros((len(CANDS), 2)), "tpl": np.zeros(len(CANDS), int)}


def _tracker(uses, events):
    tr = GameTracker(TrackerConfig(players=["blue", "yellow"], seats={"blue": "north", "yellow": "south"},
                                   cnn=False, clock=frozenset(uses)))
    tr.clock_reader, tr.clock_map = _Reader(events), {"a": "blue", "b": "yellow"}
    g = Game(["blue", "yellow"])
    tr.game, tr.t = g, 20.0
    return tr


def test_place_samples_the_clock_and_forgets_it_on_retract():
    tr = _tracker({"placer"}, [sw(10.0, None, "b")])                 # yellow's clock runs
    tr.pending[(0, -1)] = dict(_cost_for("E"), t=19.5)
    tr._place((0, -1))
    tile = [e for e in tr.timeline if e["ev"] == "tile"][-1]
    assert tile["clock"] == "yellow" and tr.clock_at[(0, -1)] == {"side": "b", "player": "yellow", "ts": 18.0}
    assert tr.game.board[(0, -1)]["player"] == "yellow"             # the clock outweighs plain alternation on tile 1
    tr._retract((0, -1), why="tried")
    assert (0, -1) not in tr.clock_at


def test_placer_leaves_the_turn_end_to_hands_and_calm():
    tr = _tracker({"placer"}, [sw(10.0, None, "a")])
    tr.pending[(0, -1)] = dict(_cost_for("E"), t=19.5)
    tr._place((0, -1))
    tr.clear_since, tr.calm, tr.t = 0.0, 10, 30.0
    tr._maybe_commit()
    assert [e["why"] for e in tr.timeline if e["ev"] == "commit"] == ["hands clear"]

