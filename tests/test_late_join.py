"""A game joined in progress (game J: the picture came to the table three moves in).  The tiles
already down are moves nobody watched: they are flagged in the move list, and the state says how
many there were, so that a score is shown as points since then and never as a total."""
from carcassonne.engine import Game
from vision.tracker import GameTracker, TrackerConfig

# game J's first tiles: three already on the table at 42.5 s, the fourth laid in view
PRE = {(0, -1): ("L", 2), (0, 1): ("R", 2), (1, 1): ("N", 3)}
SEEN = ((0, -2), ("S", 0))


def _tracker(pre: dict):
    tr = GameTracker(TrackerConfig(players=["yellow", "blue"], cnn=False))
    tr.game, tr.t = Game(["yellow", "blue"]), 42.5
    for c, (t_, r_) in pre.items():                     # as _bootstrap lays what is already on the table
        tr.game.place_tile(c[0], c[1], t_, r_, strict=False)
    tr.pre_join = tr.unwatched = set(pre)
    if pre:
        tr._end_turn()                                  # the last of them is closed like any turn
    c, (t_, r_) = SEEN
    tr.t = tr.game.t = 46.25
    tr.game.place_tile(c[0], c[1], t_, r_, strict=False)
    tr._end_turn()
    return tr


def test_moves_laid_before_the_camera_are_flagged_and_get_no_assumed_claim():
    tr = _tracker(PRE)
    assert tr.game.scores["yellow"] == 0 and not any((x, y) in PRE for x, y, _ in tr.claims)   # L closed a city nobody watched
    flagged = {tuple(m["cell"]): "before_camera" in m["flags"] for m in tr.moves()}
    assert flagged == {(0, -1): True, (0, 1): True, (1, 1): True, (0, -2): False}


def test_state_says_how_many_moves_were_not_watched():
    tr = _tracker(PRE)
    st = tr.state()
    assert tr.joined_after == 3 and st["meta"]["joined_after"] == 3
    camera = [i["text"] for i in st["insights"] if i["kind"] == "camera"]
    assert any("joined after 3 moves" in s and "from move 4" in s for s in camera)


def test_the_end_of_a_game_joined_late_names_no_winner():
    tr = _tracker(PRE)
    tr.game.scores["yellow"] = 9
    tr.game.final_scoring()
    final = [e for e in tr.state()["events"] if e["kind"] == "final"]
    assert final and all("wins" not in e["text"] and "since move 4" in e["text"] and e["player"] is None for e in final)
    whole = _tracker({})
    whole.game.scores["yellow"] = 9
    whole.game.final_scoring()
    assert any("wins" in e["text"] for e in whole.state()["events"] if e["kind"] == "final")


def test_a_game_watched_from_the_start_tile_has_totals():
    tr = _tracker({})
    st = tr.state()
    assert tr.joined_after == 0 and st["meta"]["joined_after"] == 0
    assert not any("before_camera" in m["flags"] for m in tr.moves())
    assert not any("joined after" in i["text"] for i in st["insights"] if i["kind"] == "camera")


def test_a_tile_taken_off_the_board_again_is_not_counted():
    tr = _tracker(PRE)
    tr.pre_join.add((5, 5))                             # read at the join, then found to be no tile
    assert tr.joined_after == 3


def test_the_late_join_survives_save_and_resume(tmp_path):
    tr = _tracker(PRE)
    tr.save_state(str(tmp_path))
    back = GameTracker.resume(TrackerConfig(players=["yellow", "blue"], cnn=False), str(tmp_path))
    assert back.pre_join == set(PRE) and back.joined_after == 3
