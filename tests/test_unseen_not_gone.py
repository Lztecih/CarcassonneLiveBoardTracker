"""unseen_not_gone: a meeple is neither seen nor missing where the picture does not show all of
its spot, is seen while a blob of its colour too small for a figure lies there, and is never put on
a feature completed well before it was first seen.  B 1896-1917 s: yellow's knight on the seam of
(1,14) and (0,14), at the picture's bottom edge, was put on the road its tile had completed at
1873 s and taken off with it.  E 996-1020 s: yellow's farmer, seen at 0.024 of a tile for a
minute, was struck off as gone."""
from types import SimpleNamespace

import numpy as np

from carcassonne.engine import Game
from vision.tracker import GameTracker, TrackerConfig


def _tracker(uv, **kw):
    """Yellow's knight on (0,1) at uv; (-1,1) lies west of it; blue and yellow lay two more tiles."""
    tr = GameTracker(TrackerConfig(players=["yellow", "blue"], cnn=False, **kw))
    tr.game, tr.t = Game(["yellow", "blue"]), 0.0
    g = tr.game
    g.place_tile(0, 1, "U", 1, strict=False)
    g.place_meeple(0, 1, "yellow", feature="f2", strict=False)
    g.end_turn()
    g.place_tile(-1, 1, "E", 1, strict=False)
    g.end_turn()
    g.place_tile(5, 5, "E", 0, strict=False)
    g.end_turn()
    tr.m_uv[(0, 1, "yellow")] = uv
    return tr


KEY = (0, 1, "yellow")


def test_a_spot_the_picture_does_not_show_all_of():
    tr = _tracker((0.05, 0.5))
    assert tr._spot_hidden(KEY, {(-1, 1)})                    # reaches over onto a tile set aside
    assert not tr._spot_hidden(KEY, set())
    assert not tr._spot_hidden(KEY, {(1, 1), (0, 0)})         # the far side, the tile above: not where it stands
    tr.m_uv[KEY] = (0.5, 0.5)
    assert not tr._spot_hidden(KEY, {(-1, 1)})
    shown = np.ones((32, 32), bool)
    shown[20:] = False                                        # the lower part past the picture's edge
    tr._shown = {(0, 1): shown}
    assert not tr._spot_hidden(KEY, set())
    tr.m_uv[KEY] = (0.5, 0.85)
    assert tr._spot_hidden(KEY, set())


def test_a_faint_blob_where_it_stood():
    tr = _tracker((0.41, 0.95))
    tr.det = SimpleNamespace(faint=[((0, 1), "yellow", 0.45, 0.9)])
    assert tr._faint_at(KEY)
    tr.det.faint = [((0, 2), "yellow", 0.40, 0.02)]           # across the seam, the same spot of the board
    assert tr._faint_at(KEY)
    for faint in ([((0, 1), "blue", 0.45, 0.9)], [((0, 1), "yellow", 0.4, 0.3)], [((0, 3), "yellow", 0.4, 0.95)], []):
        tr.det.faint = faint
        assert not tr._faint_at(KEY)


def _run(uv, faint, hidden_tile, on):
    """Many looks at a board where every tile shows its own art and no figure is found."""
    tr = _tracker(uv, unseen_not_gone=on)
    tr.lat = SimpleNamespace(pitch=60.0, size=(800, 800))
    tr.clf = SimpleNamespace(crop=lambda *a: np.zeros((4, 4, 3), np.uint8),
                             residual=lambda *a, **k: np.zeros((8, 8), np.float32))
    tr._readable = lambda lat, g: True
    tr._blocked = lambda lat, g, grow=0.3: g == hidden_tile
    tr._tile_fit = lambda crop, inf, fresh: (np.zeros(2, int), None)
    tr._log_unseen = lambda *a: None
    tr.det = SimpleNamespace(detect=lambda *a: [], near=[], faint=faint, pose=lambda *a: None, table_lab=None)
    calls = []
    tr._reattach = lambda key, miss: calls.append(key) or True
    tr.pending = None
    for _ in range(3 * tr.cfg.absent_reads + 2 * tr.cfg.meeple_miss_reads):
        tr.t += 0.25
        tr.info = {c: {"cand": 0, "shift": np.zeros(2), "tpl": None} for c in tr.game.board if c != (0, 0)}
        tr._meeples(np.zeros((8, 8, 3), np.uint8), tr.lat, dict.fromkeys(tr.info))
    return set(calls)                                         # (the stand-in leaves the meeple: it is asked again)


def test_on_a_figure_on_the_seam_of_a_tile_set_aside_is_never_missing():
    assert _run((0.05, 0.5), [], (-1, 1), True) == set()
    assert _run((0.05, 0.5), [], (-1, 1), False) == {KEY}
    assert _run((0.5, 0.5), [], (-1, 1), True) == {KEY}       # in the middle of its tile: seen bare, it is gone


def test_on_a_faint_figure_is_never_gone():
    faint = [((0, 1), "yellow", 0.4, 0.5)]
    assert _run((0.41, 0.5), faint, None, True) == set()
    assert _run((0.41, 0.5), faint, None, False) == {KEY}


def _closed_road(first_seen, **kw):
    """Blue lays (1,0); yellow lays (-1,0) at 20 s, closing the road through the start tile, and puts a
    monk on it.  The monk is missed from 40 s."""
    tr = GameTracker(TrackerConfig(players=["yellow", "blue"], cnn=False, **kw))
    tr.game, tr.t = Game(["yellow", "blue"]), 40.0
    g = tr.game
    g.t = 10.0
    g.place_tile(1, 0, "A", 1, strict=False)
    g.end_turn()
    g.t = 20.0
    g.place_tile(-1, 0, "A", 3, strict=False)
    g.place_meeple(-1, 0, "yellow", feature="m1", strict=False)
    if first_seen is not None:
        tr.m_first[(-1, 0, "yellow")] = first_seen
    tr._replay = lambda log: setattr(tr, "replayed", log)
    return tr, {"n": 20, "turn": 2, "t": 40.0}


def test_a_figure_first_seen_well_after_a_completion_was_not_on_it():
    tr, miss = _closed_road(None, unseen_not_gone=True)
    assert tr._reattach((-1, 0, "yellow"), miss)                           # seen from the start: the monk was the thief
    tr, miss = _closed_road(25.0, unseen_not_gone=True)
    assert tr._reattach((-1, 0, "yellow"), miss)                           # first seen just after: still may be
    tr, miss = _closed_road(36.0, unseen_not_gone=True)
    assert not tr._reattach((-1, 0, "yellow"), miss)                       # first seen 16 s after: it came later
    tr, miss = _closed_road(36.0)
    assert tr._reattach((-1, 0, "yellow"), miss)


def test_the_look_at_tiles_set_aside_keeps_the_faint_blobs_of_the_real_one():
    tr = _tracker((0.05, 0.5))
    real = [((0, 1), "yellow", 0.05, 0.5)]

    def detect(*a):                                           # the logging pass finds its own blobs
        tr.det.near, tr.det.faint = ["x"], [((-1, 1), "blue", 0.5, 0.5)]
        return []
    tr.det = SimpleNamespace(near=[], faint=list(real), detect=detect)
    tr._log_unseen(None, None, {(-1, 1): ((0.0, 0.0), None)})
    assert tr.det.faint == real and tr.det.near == []
