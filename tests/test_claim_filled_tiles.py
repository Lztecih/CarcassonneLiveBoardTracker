"""claim_filled_tiles: a hidden move's tile, read late and filled in at its own turn, may get an
inferred instant claim, decided at that turn like a deferred claim (G (-5,4): blue's W laid at
1189 s and read at 1231 s completes a 2-point road nobody holds; the key has it claimed)."""
import numpy as np

from carcassonne.engine import Game
from vision.classify import CANDS
from vision.tracker import GameTracker, TrackerConfig


def _tracker(**kw):
    """Blue's road from (1,0) is completed by blue's hidden move at (-1,0) (turn 3); yellow's
    turn 4 is open when the hidden tile is read."""
    tr = GameTracker(TrackerConfig(players=["blue", "yellow"], cnn=False, **kw))
    g = Game(["blue", "yellow"])
    g.t = 10.0
    g.place_tile(1, 0, "A", 1)                         # blue: road ending at a monastery
    g.end_turn()
    g.t = 20.0
    g.place_tile(0, -1, "E", 2, strict=False)          # yellow
    g.end_turn()
    g.t = 30.0
    g.hidden_move(-1, 0)                               # blue, out of sight
    g.t = 40.0
    g.place_tile(0, 1, "B", 0, strict=False)           # yellow, a monastery, still open
    tr.game, tr.t = g, 60.0
    cost = np.full(len(CANDS), 500.0, np.float32)
    cost[CANDS.index(("A", 3))] = 10.0                 # it reads as the monastery that closes the road
    tr.pending[(-1, 0)] = {"sum": cost, "n": 1, "t": 59.0, "shift": np.zeros((len(CANDS), 2)),
                           "tpl": np.zeros(len(CANDS), int)}
    tr._place((-1, 0))
    assert tr.timeline[-1].get("filled") is True and tr.game.board[(-1, 0)]["player"] == "blue"
    return tr


def test_off_a_filled_tile_gets_no_claim():
    tr = _tracker()
    assert (-1, 0) in tr.unwatched and not tr.deferred
    tr._game_over("test")
    assert not tr.claims


def test_on_the_claim_is_decided_at_its_own_turn():
    tr = _tracker(claim_filled_tiles=True)
    assert (-1, 0) not in tr.unwatched and tr.deferred == [{"cell": (-1, 0), "t": 60.0}]
    before = tr.game.scores["blue"]
    tr.t = 70.0
    tr._apply_claim((-1, 0))
    assert tr.claims == {(-1, 0, "r1")}
    assert tr.game.scores["blue"] - before == 3        # the road, scored in turn 3
    log = tr.game.log
    tile = next(i for i, e in enumerate(log) if e["op"] == "tile" and (e["x"], e["y"]) == (-1, 0))
    claim = next(i for i, e in enumerate(log) if e["op"] == "meeple" and (e["x"], e["y"]) == (-1, 0))
    end = next(i for i in range(tile + 1, len(log)) if log[i]["op"] == "end_turn")
    assert tile < claim < end                           # in its own turn, not the open one
    assert tr.game.last_cell == (0, 1) and tr.game.phase == "meeple"


def test_on_a_meeple_of_its_placer_seen_on_it_rules_the_claim_out():
    tr = _tracker(claim_filled_tiles=True)
    tr.t = 65.0
    q = {"n": 2, "u": [0.5, 0.5], "v": [0.8, 0.8], "lying": [True, True], "pts": [], "t0": 64.0, "pose": [], "miss": 0}
    tr._place_meeple((-1, 0, "blue"), q)               # blue's farmer, found on it before the claim is decided
    tr.t = 70.0
    tr._apply_claim((-1, 0))
    assert not tr.claims


def test_on_the_game_ending_first_still_decides_it():
    tr = _tracker(claim_filled_tiles=True)
    tr._game_over("test")
    assert tr.claims == {(-1, 0, "r1")} and not tr.deferred
