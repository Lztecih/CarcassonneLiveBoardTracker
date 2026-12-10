"""reorder_keeps_claims: re-deciding who laid the tiles drops an inferred claim only on a tile
whose placer changed (H 1281.75 s: an order change elsewhere dropped yellow's road claim on
(1,-1) because of a field sighting there that had been taken off as young long before)."""
from carcassonne.engine import Game
from vision.tracker import GameTracker, TrackerConfig


def _tracker(claim_by="yellow", tile_by="yellow", **kw):
    """Yellow completes a road at (-1,0) (turn 3): an inferred claim, and a yellow field sighting
    put into that turn and taken off again later."""
    tr = GameTracker(TrackerConfig(players=["yellow", "blue"], cnn=False, **kw))
    g = Game(["yellow", "blue"])
    g.t = 10.0
    g.place_tile(1, 0, "A", 1, player="yellow")        # road ending at a monastery
    g.end_turn()
    g.t = 20.0
    g.place_tile(0, -1, "E", 2, player="blue", strict=False)
    g.end_turn()
    g.t = 30.0
    g.place_tile(-1, 0, "A", 3, player=tile_by, strict=False)        # completes the road
    g.place_meeple(-1, 0, claim_by, feature="r1", strict=False)      # the inferred claim
    g.place_meeple(-1, 0, "yellow", feature="f1", strict=False)      # the field sighting
    g.end_turn()
    g.t = 40.0
    g.place_tile(0, 1, "E", 0, player="blue", strict=False)
    g.end_turn()
    tr.game, tr.t = g, 50.0
    tr.claims = {(-1, 0, "r1")}
    tr.first_guess = "yellow"
    return tr


def _road_claim(tr):
    return [e for e in tr.game.log if e["op"] == "meeple" and (e["x"], e["y"], e.get("feature")) == (-1, 0, "r1")]


def _last_order(tr):
    return [e for e in tr.timeline if e["ev"] == "order"][-1]


def _flip_last_tile(tr):
    tr.place_ev = {(1, 0): [("yellow", 0.95)], (0, -1): [("blue", 0.95)], (-1, 0): [("yellow", 0.95)],
                   (0, 1): [("yellow", 0.999)]}            # strong evidence: the last tile was yellow's
    tr._reorder()


def test_off_an_order_change_elsewhere_drops_the_claim():
    tr = _tracker()
    road = tr.game.scores["yellow"]
    _flip_last_tile(tr)
    assert _last_order(tr)["changed"] == [[0, 1]]      # only the last tile changed hands
    assert _last_order(tr)["dropped_claims"] == [[-1, 0, "r1"]]
    assert not _road_claim(tr) and not tr.claims
    assert tr.game.scores["yellow"] < road             # the road's points are gone


def test_on_the_claim_stays_when_its_placer_did_not_change():
    tr = _tracker(reorder_keeps_claims=True)
    road = tr.game.scores["yellow"]
    _flip_last_tile(tr)
    assert _last_order(tr)["changed"] == [[0, 1]] and _last_order(tr)["dropped_claims"] == []
    assert _road_claim(tr) and tr.claims == {(-1, 0, "r1")}
    assert tr.game.scores["yellow"] == road


def test_on_the_claim_goes_when_its_tile_passes_to_a_placer_with_a_meeple_there():
    tr = _tracker(claim_by="blue", tile_by="blue", reorder_keeps_claims=True)    # held to be blue's
    tr.place_ev = {(1, 0): [("yellow", 0.95)], (0, -1): [("blue", 0.95)], (0, 1): [("blue", 0.95)]}
    tr._reorder()                                      # the alternation gives it back to yellow
    assert [-1, 0] in _last_order(tr)["changed"]
    assert _last_order(tr)["dropped_claims"] == [[-1, 0, "r1"]]
    assert not _road_claim(tr)
