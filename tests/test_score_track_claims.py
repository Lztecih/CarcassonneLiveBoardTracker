"""score_track, while the game runs: an assumed claim is checked against the players' own score
track.  A claim the players never booked is taken back; one booked late is kept, or restored.
(Game B, 1809 s: a 4-point city assumed for the tile at (1,9), credited to blue and 70 s later to
yellow when the order of play was re-decided; neither marker ever moved for it.)  The reader is
replaced by the stand-in of test_score_track_base."""
from vision.tracker import GameTracker, TrackerConfig
from vision.tracking.turns import TRACK_ABSORB, TRACK_PATIENCE, TRACK_QUIET, TRACK_SETTLE

from test_score_track_base import PRE, _tracker, _watch

CITY = (0, -1, "c1")                                    # tile L closes the start tile's city: 4 points


def _claimed(**shown):
    """A game watched from its start; the first tile closes a city nobody holds and the tracker
    assumes its player (yellow) claimed it.  The track shows `shown`."""
    tr = _tracker({}, yellow=0, blue=0)
    _watch(tr, TRACK_SETTLE + 2)                                                # 0-0 on the track and in the scores
    tr.game.place_tile(0, -1, "L", 2, strict=False)
    tr._end_turn()
    assert tr.game.scores == {"yellow": 4, "blue": 0} and tr.claims == {CITY}
    tr.track_reader.points = dict(shown)
    return tr


def _withdrawn(tr):
    return [e for e in tr.timeline if e["ev"] == "claim_withdrawn"]


def test_a_claim_the_players_booked_stands():
    tr = _claimed(yellow=4, blue=0)
    _watch(tr, 3 * TRACK_PATIENCE)
    assert tr.claims == {CITY} and tr.game.scores == {"yellow": 4, "blue": 0} and not _withdrawn(tr)


def test_a_claim_nobody_booked_is_taken_back_after_the_wait_and_not_before():
    tr = _claimed(yellow=0, blue=0)
    _watch(tr, TRACK_PATIENCE - 2)
    assert tr.claims == {CITY} and tr.game.scores["yellow"] == 4                # a marker may still follow
    _watch(tr, 4)
    assert not tr.claims and tr.game.scores == {"yellow": 0, "blue": 0}
    ev = _withdrawn(tr)
    assert len(ev) == 1 and (ev[0]["x"], ev[0]["y"], ev[0]["player"], ev[0]["points"]) == (0, -1, "yellow", 4)
    assert ev[0]["why"] == "not booked on the score track"
    assert tr.moves()[0]["meeple"] is None and "claim_not_booked" in tr.moves()[0]["flags"]
    assert (0, -1) in tr.track_denied


def test_a_marker_moved_a_minute_late_changes_nothing():
    tr = _claimed(yellow=0, blue=0)
    _watch(tr, 63)                                                              # the latest marker seen in nine games
    tr.track_reader.points = {"yellow": 4, "blue": 0}
    _watch(tr, 3 * TRACK_PATIENCE)
    assert tr.claims == {CITY} and tr.game.scores["yellow"] == 4 and not _withdrawn(tr)


def test_the_wait_follows_the_claim_when_it_is_credited_to_the_other_player():
    tr = _claimed(yellow=0, blue=0)
    _watch(tr, TRACK_PATIENCE - 30)
    moved = [dict(e, player="blue") if e["op"] in ("tile", "meeple") and (e.get("x"), e.get("y")) == (0, -1) else dict(e)
             for e in tr.game.log]                                              # the order of play re-decided: blue laid it
    tr._replay(moved)
    assert tr.game.scores == {"yellow": 0, "blue": 4}
    _watch(tr, 34)                                                              # not another whole wait
    assert not tr.claims and tr.game.scores == {"yellow": 0, "blue": 0}
    assert _withdrawn(tr)[0]["player"] == "blue"


def test_a_claim_taken_back_is_restored_when_the_marker_moves_after_all():
    tr = _claimed(yellow=0, blue=0)
    _watch(tr, TRACK_PATIENCE + 2)
    assert not tr.claims
    tr.track_reader.points = {"yellow": 4, "blue": 0}
    _watch(tr, TRACK_PATIENCE - 2)
    assert not tr.claims                                                        # as patient the other way
    _watch(tr, TRACK_SETTLE + 4)
    assert tr.claims == {CITY} and tr.game.scores == {"yellow": 4, "blue": 0} and not tr.track_denied
    assert tr.moves()[0]["meeple"]["feature_type"] == "city" and tr.moves()[0]["meeple"]["seen"] is False


def test_a_turn_the_track_denied_gets_no_claim_when_claims_are_judged_again():
    tr = _claimed(yellow=0, blue=0)
    _watch(tr, TRACK_PATIENCE + 2)
    tr._rejudge_claims({(0, -1)}, [dict(e) for e in tr.game.log])
    assert not tr.claims and tr.game.scores["yellow"] == 0


def test_the_track_is_compared_modulo_one_lap():
    tr = _tracker({}, yellow=48, blue=0)
    tr.game.carry_scores({"yellow": 48, "blue": 0})
    _watch(tr, TRACK_SETTLE + 2)
    tr.game.place_tile(0, -1, "L", 2, strict=False)
    tr._end_turn()
    assert tr.game.scores["yellow"] == 52
    tr.track_reader.points = {"yellow": 2, "blue": 0}                           # on square 2, read standing: 52 all the same
    _watch(tr, 3 * TRACK_PATIENCE)
    assert tr.claims == {CITY} and not _withdrawn(tr)


def test_a_difference_nothing_explains_is_accepted_and_the_check_goes_on():
    tr = _tracker({}, yellow=0, blue=0)
    _watch(tr, TRACK_SETTLE + 2)
    tr.track_reader.points = {"yellow": 0, "blue": 3}                           # 3 points the tracker knows nothing of
    _watch(tr, TRACK_ABSORB - 5)
    assert not tr.track_off
    _watch(tr, TRACK_SETTLE + 6)
    assert tr.track_off == {"yellow": 0, "blue": 3}
    assert [e["gap"] for e in tr.timeline if e["ev"] == "track_differs"] == [{"yellow": 0, "blue": 3}]
    tr.game.place_tile(0, -1, "L", 2, strict=False)                             # yellow's assumed claim, never booked
    tr._end_turn()
    _watch(tr, TRACK_PATIENCE + 2)
    assert not tr.claims and tr.game.scores == {"yellow": 0, "blue": 0}


def test_an_accepted_difference_is_dropped_when_the_scores_catch_up():
    tr = _tracker({}, yellow=0, blue=0)
    _watch(tr, TRACK_SETTLE + 2)
    tr.track_reader.points = {"yellow": 0, "blue": 3}
    _watch(tr, TRACK_ABSORB + TRACK_SETTLE + 2)
    assert tr.track_off["blue"] == 3
    tr.game.carry_scores({"yellow": 0, "blue": 3})                              # the tracker banks them late
    _watch(tr, TRACK_QUIET + 2)
    assert tr.track_off == {}


def test_a_claim_the_track_itself_gave_is_never_taken_back():
    tr = _tracker(PRE, yellow=4, blue=0)                                        # joined in progress: move 1's claim from the track
    _watch(tr, TRACK_SETTLE + 2)
    assert tr.score_base == {"yellow": 4, "blue": 0} and tr.claims
    tr.track_reader.points = {"yellow": 0, "blue": 0}                           # the marker is knocked back
    _watch(tr, 3 * TRACK_PATIENCE)
    assert tr.claims and tr.game.scores["yellow"] == 4 and not _withdrawn(tr)


def test_nothing_is_checked_once_the_game_is_over():
    tr = _claimed(yellow=0, blue=0)
    tr.game.final_scoring()
    _watch(tr, 3 * TRACK_PATIENCE)
    assert tr.claims == {CITY} and not _withdrawn(tr)


def test_what_the_track_denied_survives_save_and_resume(tmp_path):
    tr = _claimed(yellow=0, blue=0)
    _watch(tr, TRACK_PATIENCE + 2)
    tr.save_state(str(tmp_path))
    back = GameTracker.resume(TrackerConfig(players=["yellow", "blue"], cnn=False), str(tmp_path))
    assert back.track_denied == {(0, -1): {"feature": "c1", "player": "yellow", "points": 4}}
    assert back.game.scores == {"yellow": 0, "blue": 0} and not back.claims
