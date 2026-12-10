"""rejudge_claims: a tile re-labelled after its turn was closed has the inferred instant claims of
the turns it touches decided again (I (4,4): yellow's tile read B0 at 1677.5 s and corrected to E0
at 1877.5 s closes a 4-point city nobody held; the key has it claimed at once).  The labels may
flip back and forth: the claims must end as the final labels make them."""
import numpy as np

from carcassonne.engine import Game
from vision.classify import CANDS
from vision.tracker import GameTracker, TrackerConfig


def _tracker(cells: dict, **kw):
    """Blue and yellow lay the tiles in `cells` ({cell: (type, rot)}, in turn order, blue first);
    every turn is closed and inferred claims are made as the tracker makes them.  Blue then has
    an open turn at (1,0)."""
    tr = GameTracker(TrackerConfig(players=["blue", "yellow"], cnn=False, **kw))
    tr.game, tr.t = Game(["blue", "yellow"]), 0.0
    for i, (c, (t_, r_)) in enumerate(cells.items()):
        tr.t = tr.game.t = 10.0 * (i + 1)
        tr.game.place_tile(c[0], c[1], t_, r_, strict=False)
        tr._end_turn()
    tr.t = tr.game.t = 10.0 * (len(cells) + 1)
    tr.game.place_tile(1, 0, "A", 1, strict=False)    # blue, still open
    tr.t = 100.0
    return tr


def _correct(tr, cell, t_, r_):
    """Make the board's joint decoding re-label `cell` to (t_, r_) (TileMixin._resolve)."""
    tr.cost, tr.info = {}, {}
    for g, tile in tr.game.board.items():
        if g == (0, 0):
            continue
        want = (t_, r_) if g == cell else (tile["type"], tile["rot"])
        cost = np.full(len(CANDS), 900.0, np.float32)
        cost[CANDS.index(want)] = 10.0
        tr.cost[g], tr.info[g] = cost, {"cand": int(np.argmin(cost))}
    tr.corr_hist, tr.corr_frozen = {}, {}
    tr._resolve()
    tr.t += 5.0
    assert tr.game.board[cell]["type"] == t_


def _claims(tr):
    return sorted((e["x"], e["y"], e["player"], e["feature"]) for e in tr.game.log
                  if e["op"] == "meeple" and (e["x"], e["y"], e.get("feature")) in tr.claims)


def test_off_a_correction_after_the_turn_adds_no_claim():
    tr = _tracker({(5, 5): ("E", 0), (0, -1): ("B", 0)})
    _correct(tr, (0, -1), "E", 2)                       # its city now closes the start tile's
    assert not tr.claims and tr.game.scores["yellow"] == 0


def test_on_a_claim_the_corrected_board_makes_due_is_added_at_its_turn():
    tr = _tracker({(5, 5): ("E", 0), (0, -1): ("B", 0)}, rejudge_claims=True)
    _correct(tr, (0, -1), "E", 2)
    assert _claims(tr) == [(0, -1, "yellow", "c1")]
    assert tr.game.scores["yellow"] == 4               # two city tiles, scored in turn 2
    log = tr.game.log
    tile = next(i for i, e in enumerate(log) if e["op"] == "tile" and (e["x"], e["y"]) == (0, -1))
    claim = next(i for i, e in enumerate(log) if e["op"] == "meeple" and (e["x"], e["y"]) == (0, -1))
    end = next(i for i in range(tile + 1, len(log)) if log[i]["op"] == "end_turn")
    assert tile < claim < end                           # in its own turn, not the open one
    assert tr.game.last_cell == (1, 0) and tr.game.phase == "meeple"
    assert [e for e in tr.timeline if e["ev"] == "claim"][-1]["rejudged"] is True


def test_on_labels_flipping_back_and_forth_end_with_the_claims_of_the_last():
    tr = _tracker({(5, 5): ("E", 0), (0, -1): ("G", 0)}, rejudge_claims=True)
    assert not tr.claims                                # the city runs on north: open
    _correct(tr, (0, -1), "E", 2)
    assert _claims(tr) == [(0, -1, "yellow", "c1")]
    _correct(tr, (0, -1), "G", 0)
    assert not tr.claims and not _claims(tr) and tr.game.scores["yellow"] == 0
    _correct(tr, (0, -1), "E", 2)
    assert _claims(tr) == [(0, -1, "yellow", "c1")] and tr.game.scores["yellow"] == 4


def test_on_a_claim_on_the_tile_no_longer_completed_is_taken_back():
    tr = _tracker({(5, 5): ("E", 0), (0, -1): ("E", 2)}, rejudge_claims=True)
    assert _claims(tr) == [(0, -1, "yellow", "c1")] and tr.game.scores["yellow"] == 4
    _correct(tr, (0, -1), "G", 0)                       # the city runs on north: open
    assert not tr.claims and not _claims(tr) and tr.game.scores["yellow"] == 0
    assert [e for e in tr.timeline if e["ev"] == "claim_withdrawn"]


def test_on_a_claim_of_a_later_turn_is_taken_back_when_an_earlier_tile_opens_its_city():
    # blue's G0 at (0,-1) runs the start tile's city north; yellow's E2 at (0,-2) closes it (6)
    tr = _tracker({(0, -1): ("G", 0), (0, -2): ("E", 2)}, rejudge_claims=True)
    assert _claims(tr) == [(0, -2, "yellow", "c1")] and tr.game.scores["yellow"] == 6
    _correct(tr, (0, -1), "Q", 3)                       # the city also runs west: open
    assert not tr.claims and tr.game.scores["yellow"] == 0


def test_on_a_claim_untouched_by_the_correction_stands():
    tr = _tracker({(0, -1): ("E", 2), (5, 5): ("B", 0)}, rejudge_claims=True)
    assert _claims(tr) == [(0, -1, "blue", "c1")]
    _correct(tr, (5, 5), "E", 0)                        # far away: nothing of turn 1 reaches it
    assert _claims(tr) == [(0, -1, "blue", "c1")] and tr.game.scores["blue"] == 4
