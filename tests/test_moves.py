"""Hidden moves (a tile laid where the camera cannot read it) and the turn order around them."""
from carcassonne.engine import Game
from vision import turn_order


def _game_with_hidden():
    g = Game(["yellow", "blue"])
    g.place_tile(0, -1, "E", 2, strict=False)          # turn 1, yellow
    g.end_turn()
    g.hidden_move(1, 0)                                 # turn 2, blue - unreadable
    g.place_tile(-1, 0, "V", 0, strict=False)          # turn 3, yellow
    g.end_turn()
    return g


def test_hidden_move_is_a_turn():
    g = _game_with_hidden()
    assert (1, 0) not in g.board
    assert g.hidden[(1, 0)] == {"turn": 2, "player": "blue"}
    assert g.board[(-1, 0)]["player"] == "yellow" and g.board[(-1, 0)]["turn"] == 3
    assert g.current_player == "blue" and g.turn_no == 4


def test_hidden_move_replays():
    g = _game_with_hidden()
    g2 = Game.from_log(g.players, g.log)
    assert g2.hidden == g.hidden
    assert g2.board[(-1, 0)]["player"] == "yellow"


def test_fill_hidden_goes_into_its_own_turn():
    g = _game_with_hidden()
    g3 = g.fill_hidden(1, 0, "V", 1)
    assert g3.hidden == {}
    assert g3.board[(1, 0)]["player"] == "blue" and g3.board[(1, 0)]["turn"] == 2
    assert g3.board[(-1, 0)]["turn"] == 3                 # the later turns keep their place
    ops = [e["op"] for e in g3.log]
    i = next(k for k, e in enumerate(g3.log) if e["op"] == "tile" and (e["x"], e["y"]) == (1, 0))
    assert ops[i + 1] == "end_turn" and ops[i - 1] == "end_turn"
    assert g3.current_player == "blue"


def test_hidden_step_advances_the_alternation():
    # yellow, [hidden], then a tile with a yellow meeple: with the hidden turn counted the
    # chain explains it without a slip; without it, the meeple would contradict
    players = ["yellow", "blue"]
    with_hidden = [{"ev": [("yellow", turn_order.P_NEW)]}, {"ev": []}, {"ev": [("yellow", turn_order.P_NEW)]}]
    assert turn_order.infer_placers(players, with_hidden, first="yellow") == ["yellow", "blue", "yellow"]
    without = [{"ev": [("yellow", turn_order.P_NEW)]}, {"ev": [("yellow", turn_order.P_NEW)]}]
    assert turn_order.infer_placers(players, without, first="yellow") == ["yellow", "blue"]


def test_slip_needs_two_contradictions():
    players = ["yellow", "blue"]
    one = [{"ev": [("yellow", 0.95)]}, {"ev": []}, {"ev": [("blue", 0.95)]}, {"ev": []}]
    assert turn_order.infer_placers(players, one, first="yellow") == ["yellow", "blue", "yellow", "blue"]
    two = one + [{"ev": [("blue", 0.95)]}]
    out = turn_order.infer_placers(players, two, first="yellow")
    assert out[2] == "blue" and out[4] == "blue"          # one slip explains both contradictions


def test_hidden_move_inserted_at_its_own_turn():
    from vision.tracker import GameTracker, TrackerConfig
    tr = GameTracker(TrackerConfig(players=["yellow", "blue"], cnn=False))
    g = Game(["yellow", "blue"])
    for i, (c, ty, rot, t) in enumerate([((0, -1), "E", 2, 10.0), ((1, 0), "V", 1, 20.0), ((-1, 0), "V", 0, 40.0),
                                         ((0, 1), "E", 0, 50.0)]):
        g.t = t
        g.place_tile(c[0], c[1], ty, rot, strict=False)
        if i < 3:
            g.t = t + 5
            g.end_turn()
    tr.game, tr.t = g, 60.0
    tr._hidden_move((2, 0), t_first=30.0, t_lo=26.0)    # changed after the tile at 20 s, before the one at 40 s
    ops = [(e["op"], e.get("x"), e.get("y")) for e in tr.game.log if e["op"] in ("tile", "hidden")]
    assert ops.index(("hidden", 2, 0)) == ops.index(("tile", 1, 0)) + 1
    assert tr.game.hidden[(2, 0)]["turn"] == 3
    assert tr.game.last_cell == (0, 1) and tr.game.phase == "meeple"     # the open turn stays open


def test_reading_a_hidden_tile_fills_its_turn():
    import numpy as np
    from vision.classify import CANDS
    from vision.tracker import GameTracker, TrackerConfig
    tr = GameTracker(TrackerConfig(players=["yellow", "blue"], cnn=False))
    g = _game_with_hidden()
    g.t = 30.0
    g.place_tile(0, 1, "E", 0, strict=False)          # turn 4, blue, still open
    tr.game, tr.t = g, 40.0
    cost = np.full(len(CANDS), 500.0, np.float32)
    cost[[k for k, (ty, r) in enumerate(CANDS) if ty == "V"]] = 10.0     # it reads as a curve
    tr.pending[(1, 0)] = {"sum": cost, "n": 1, "t": 39.0, "shift": np.zeros((len(CANDS), 2)),
                          "tpl": np.zeros(len(CANDS), int)}
    tr._place((1, 0))
    assert (1, 0) in tr.game.board and tr.game.board[(1, 0)]["turn"] == 2
    assert tr.game.board[(1, 0)]["player"] == "blue" and not tr.game.hidden
    assert tr.game.last_cell == (0, 1) and tr.game.board[(0, 1)]["turn"] == 4     # no new turn
    assert tr.timeline[-1].get("filled") is True


def test_undated_tile_is_a_new_turn_by_default():
    import numpy as np
    from vision.classify import CANDS
    from vision.tracker import GameTracker, TrackerConfig
    tr = GameTracker(TrackerConfig(players=["yellow", "blue"], cnn=False))
    g = _game_with_hidden()
    g.fill_hidden(1, 0, "V", 1)
    tr.game, tr.t = g.fill_hidden(1, 0, "V", 1), 200.0
    tr.verifies = [{"t0": 100.0, "t1": 190.0, "new": 0}]
    cost = np.full(len(CANDS), 500.0, np.float32)
    cost[[k for k, (ty, r) in enumerate(CANDS) if ty == "V"]] = 10.0
    tr.pending[(-1, -1)] = {"sum": cost, "n": 1, "t": 190.5, "shift": np.zeros((len(CANDS), 2)),
                            "tpl": np.zeros(len(CANDS), int)}
    tr._place((-1, -1))
    assert tr.game.last_cell == (-1, -1) and tr.game.board[(-1, -1)]["turn"] == 4
    assert (-1, -1) in tr.unwatched                     # not watched at its turn: no inferred claim


def test_completion_goes_to_a_dropped_meeple_not_to_a_claim():
    # D 803-845 s: blue's thief dropped as "young", blue completes its road, a blue farmer is
    # seen on the new tile later: the road must score through the thief, with no inferred claim
    from vision.tracker import GameTracker, TrackerConfig
    tr = GameTracker(TrackerConfig(players=["yellow", "blue"], cnn=False))
    g = Game(["blue", "yellow"])
    g.t = 10.0
    g.place_tile(1, 0, "A", 1)                         # blue: road ending at a monastery
    g.place_meeple(1, 0, "blue", feature="r1")         # the thief
    g.end_turn()
    g.t = 20.0
    g.place_tile(0, -1, "E", 2, strict=False)          # yellow, elsewhere
    g.end_turn()
    tr.game, tr.t = g, 30.0
    tr.game.t = 30.0
    tr.game.remove_meeple(1, 0, "blue")                # dropped as young (unseen, not gone)
    tr.t = 40.0
    tr.game.t = 40.0
    tr.game.place_tile(-1, 0, "A", 3)                  # blue completes the road
    before = tr.game.scores["blue"]
    tr._end_turn()
    assert not tr.claims                                # no inferred claim on the new tile
    assert tr.game.scores["blue"] - before == 3         # the road scored through the thief
    assert any(e["ev"] == "meeple_back" for e in tr.timeline)


def test_real_meeple_on_a_claimed_tile_keeps_the_points():
    # D 823-846 s: a claim inferred for blue's road, then blue's farmer is seen on the same
    # tile: the farmer is the turn's meeple, the 6 points stay (scored by a meeple not seen)
    from vision.tracker import GameTracker, TrackerConfig
    tr = GameTracker(TrackerConfig(players=["blue", "yellow"], cnn=False))
    g = Game(["blue", "yellow"])
    g.t = 10.0
    g.place_tile(1, 0, "A", 1)
    g.end_turn()                                        # blue, nothing seen
    g.t = 20.0
    g.place_tile(0, -1, "E", 2, strict=False)
    g.end_turn()                                        # yellow
    g.t = 30.0
    g.place_tile(-1, 0, "A", 3)                         # blue completes the road
    tr.game, tr.t = g, 31.0
    tr._end_turn()                                      # instant claim inferred for blue
    assert tr.claims
    pts = tr.game.scores["blue"]
    tr.t = 40.0
    q = {"n": 2, "u": [0.5, 0.5], "v": [0.2, 0.2], "lying": [True, True], "pts": [], "t0": 39.0, "pose": [], "miss": 0}
    tr._place_meeple((-1, 0, "blue"), q)
    assert tr.claims and tr.claims_unseen               # the claim stays, now as an unseen meeple
    assert tr.game.scores["blue"] == pts                # the points stay
    assert sum(1 for m in tr.game.meeples if (m["x"], m["y"], m["player"]) == (-1, 0, "blue")) == 1
    mv = [m for m in tr.moves() if m["cell"] == [-1, 0]][0]
    assert mv["meeple"]["seen"] is True and "scored_by_unseen_meeple" in mv["flags"]


def _tracker_with_road_meeple():
    from vision.tracker import GameTracker, TrackerConfig
    tr = GameTracker(TrackerConfig(players=["blue", "yellow"], cnn=False))
    g = Game(["blue", "yellow"])
    g.t = 10.0
    g.place_tile(1, 0, "A", 1)
    g.place_meeple(1, 0, "blue", feature="r1")
    g.end_turn()
    tr.game, tr.t = g, 20.0
    tr.m_born[(1, 0, "blue")] = (10.0, 1)
    return tr


def test_no_meeple_back_after_positive_absence():
    tr = _tracker_with_road_meeple()
    tr._drop_meeple((1, 0, "blue"), "absent")
    tr.t = 100.0
    assert tr._undo_drop((1, 0, "blue")) is False
    assert not tr.game.meeples


def test_no_meeple_back_when_its_tile_completed_a_feature_since():
    tr = _tracker_with_road_meeple()
    tr._drop_meeple((1, 0, "blue"), "young")
    tr.t = tr.game.t = 30.0
    tr.game.place_tile(0, -1, "E", 2, strict=False)
    tr.game.end_turn()
    tr.t = tr.game.t = 40.0
    tr.game.place_tile(-1, 0, "A", 3)                  # completes the road the meeple stood on
    tr.game.end_turn()
    tr.t = 50.0
    assert tr._undo_drop((1, 0, "blue")) is False


def test_meeple_back_after_young_drop_otherwise():
    tr = _tracker_with_road_meeple()
    tr._drop_meeple((1, 0, "blue"), "young")
    tr.t = 50.0
    assert tr._undo_drop((1, 0, "blue")) is True
    assert any((m["x"], m["y"], m["player"]) == (1, 0, "blue") for m in tr.game.meeples)
