"""score_track: a game joined in progress starts from what the players' own score track shows
(game J: the picture came three moves in; the track stood at yellow 4, blue 0 - the city yellow
had closed and claimed on the first move).  The reader itself is vision.scoretrack; here it is
replaced by a stand-in, and only what the tracker does with its readings is tested."""
from carcassonne.engine import Game
from vision.tracker import GameTracker, TrackerConfig
from vision.tracking.turns import TRACK_QUIET, TRACK_SETTLE, explain_base

# game J's first tiles: L closes the start tile's city (4 points); the fourth is laid in view
PRE = {(0, -1): ("L", 2), (0, 1): ("R", 2), (1, 1): ("N", 3)}


class Track:
    """Stand-in for vision.scoretrack.ScoreTrack: shows what it is told to."""

    def __init__(self, **points):
        self.points = points

    def read(self, frame):
        return {c: None if p is None else {"square": p % 50, "lying": p >= 50} for c, p in self.points.items()}


def _tracker(pre: dict, **shown):
    tr = GameTracker(TrackerConfig(players=["yellow", "blue"], cnn=False, score_track=(0, 0, 1, 1)))
    tr.game, tr.t = Game(["yellow", "blue"]), 42.5
    for c, (t_, r_) in pre.items():                     # as _bootstrap lays what is already on the table
        tr.game.place_tile(c[0], c[1], t_, r_, strict=False)
    tr.pre_join = tr.unwatched = set(pre)
    if pre:
        tr._end_turn()                                  # the last of them is closed like any turn
    tr.track_reader = Track(**shown)
    return tr


def _watch(tr, seconds: float):
    for _ in range(int(seconds)):
        tr.t += 1.0
        tr.game.t = tr.t
        tr._feed_track(None, tr.t)


def test_explain_base_takes_the_one_choice_that_pays_everybody_exactly():
    city = ((0, -1), "c1", 4, "yellow")
    assert explain_base({"yellow": 4, "blue": 0}, [city]) == [city]
    assert explain_base({"yellow": 0, "blue": 0}, [city]) == []                  # nobody claimed it
    assert explain_base({"yellow": 6, "blue": 0}, [city]) is None               # the board does not explain 6
    assert explain_base({"yellow": 4, "blue": 0}, [city, ((1, 0), "c1", 4, "yellow")]) is None   # either of two
    assert explain_base({"yellow": 0, "blue": 4}, [city]) is None               # paid to somebody who did not lay it


def test_points_the_board_explains_become_a_claim_in_the_unwatched_turn():
    tr = _tracker(PRE, yellow=4, blue=0)
    _watch(tr, TRACK_SETTLE + 2)
    assert tr.score_base == {"yellow": 4, "blue": 0}
    assert tr.game.scores == {"yellow": 4, "blue": 0}
    assert not any(e["op"] == "carry" for e in tr.game.log)
    first = tr.moves()[0]
    assert first["cell"] == [0, -1] and first["meeple"] == {"colour": "yellow", "feature_type": "city",
                                                           "feature_id": first["meeple"]["feature_id"], "seen": False}
    assert first["points"] == {"yellow": 4} and "before_camera" in first["flags"]
    ev = [e for e in tr.timeline if e["ev"] == "score_base"]
    assert len(ev) == 1 and ev[0]["claims"][0]["points"] == 4 and not any(ev[0]["carried"].values())
    st = tr.state()
    assert st["meta"]["score_base"] == {"yellow": 4, "blue": 0}
    assert any("score track" in i["text"] for i in st["insights"] if i["kind"] == "camera")


def test_points_the_board_does_not_explain_are_carried_in_and_survive_a_replay():
    tr = _tracker(PRE, yellow=7, blue=3)
    _watch(tr, TRACK_SETTLE + 2)
    assert tr.score_base == {"yellow": 7, "blue": 3} and tr.game.scores == {"yellow": 7, "blue": 3}
    assert tr.moves()[0]["meeple"] is None
    tr._replay([dict(e) for e in tr.game.log])
    assert tr.game.scores == {"yellow": 7, "blue": 3}
    _watch(tr, 30)                                                              # taken once only
    assert tr.game.scores == {"yellow": 7, "blue": 3} and len([e for e in tr.timeline if e["ev"] == "score_base"]) == 1


def test_the_end_of_the_game_names_a_winner_again():
    tr = _tracker(PRE, yellow=4, blue=0)
    _watch(tr, TRACK_SETTLE + 2)
    tr.game.final_scoring()
    assert any("wins" in e["text"] for e in tr.state()["events"] if e["kind"] == "final")


def test_a_marker_must_settle_and_an_unreadable_frame_changes_nothing():
    tr = _tracker(PRE, yellow=4, blue=0)
    _watch(tr, TRACK_SETTLE - 1)
    assert tr.score_base is None                                                # not settled yet
    tr.track_reader.points = {"yellow": 9, "blue": 0}                           # a hand moves the marker past 9 ...
    _watch(tr, 1)
    tr.track_reader.points = {"yellow": None, "blue": None}                     # ... and covers the track
    _watch(tr, 6)
    assert tr.score_base is None
    tr.track_reader.points = {"yellow": 4, "blue": 0}
    _watch(tr, TRACK_SETTLE + 2)
    assert tr.score_base == {"yellow": 4, "blue": 0}


def test_what_the_tracker_banked_itself_is_not_counted_twice():
    tr = _tracker(PRE, yellow=4, blue=0)
    tr.t = tr.game.t = 46.25
    tr._feed_track(None, tr.t)                                                  # the scores as the track logic first sees them
    tr.game.place_tile(0, -2, "S", 0, strict=False)                             # blue, laid in view: closes a 2-point road ...
    tr.game.place_meeple(0, -2, "blue", feature="r1", strict=False)             # ... and claims it
    tr._end_turn()
    assert tr.game.scores == {"yellow": 0, "blue": 2}
    _watch(tr, TRACK_SETTLE + 2)
    assert tr.score_base is None                                # the track shows blue 0, less than was banked: wait
    tr.track_reader.points = {"yellow": 4, "blue": 2}                           # the marker follows
    _watch(tr, TRACK_SETTLE)
    assert tr.score_base is None                                # banked a moment ago: not quiet yet
    _watch(tr, TRACK_QUIET)
    assert tr.score_base == {"yellow": 4, "blue": 0} and tr.game.scores == {"yellow": 4, "blue": 2}


def test_a_game_watched_from_its_start_takes_nothing_from_the_track():
    tr = _tracker({}, yellow=4, blue=0)
    _watch(tr, 30)
    assert tr.score_base is None and tr.game.scores == {"yellow": 0, "blue": 0}
    assert [e["points"] for e in tr.timeline if e["ev"] == "track"] == [4, 0]   # the readings are still recorded


def test_a_lying_marker_counts_fifty_more():
    tr = _tracker(PRE, yellow=55, blue=29)
    _watch(tr, TRACK_SETTLE + 2)
    assert tr.score_base == {"yellow": 55, "blue": 29} and tr.game.scores == {"yellow": 55, "blue": 29}


def test_the_base_survives_save_and_resume(tmp_path):
    tr = _tracker(PRE, yellow=7, blue=3)
    _watch(tr, TRACK_SETTLE + 2)
    tr.save_state(str(tmp_path))
    back = GameTracker.resume(TrackerConfig(players=["yellow", "blue"], cnn=False), str(tmp_path))
    assert back.score_base == {"yellow": 7, "blue": 3} and back.game.scores == {"yellow": 7, "blue": 3}
