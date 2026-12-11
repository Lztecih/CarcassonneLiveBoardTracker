"""seam_figure_stays: a meeple not found on its own tile, but whose colour shows on the neighbouring
tile at the same spot of the board, is one figure lying across the seam - it has not left the
table.  J 1444 s: a yellow farmer lying across (-4,-4)/(-4,-3), booked to the lower tile for a
while, was taken for the thief of a road its tile finished 31 s before (MeepleMixin._reattach),
and yellow's instant claim on that road was withdrawn."""
from types import SimpleNamespace

import numpy as np

from carcassonne.engine import Game
from vision.tracker import GameTracker, TrackerConfig


def _blob(cell, colour, u, v):
    return SimpleNamespace(cell=cell, colour=colour, u=u, v=v, lying=True, hue=30.0, pts=None, area=0.06,
                           centre=None)


def _tracker(**kw):
    """Yellow's farmer on (0,1), near its lower edge; blue then yellow lay two more tiles."""
    tr = GameTracker(TrackerConfig(players=["yellow", "blue"], cnn=False, **kw))
    tr.game, tr.t = Game(["yellow", "blue"]), 0.0
    g = tr.game
    g.place_tile(0, 1, "U", 1, strict=False)
    g.place_meeple(0, 1, "yellow", feature="f2", strict=False)
    g.end_turn()
    g.place_tile(0, 2, "E", 1, strict=False)
    g.end_turn()
    g.place_tile(5, 5, "E", 0, strict=False)
    g.end_turn()
    tr.m_uv[(0, 1, "yellow")] = (0.41, 0.95)
    return tr


def test_a_blob_just_across_the_seam_is_the_same_figure():
    tr = _tracker(seam_figure_stays=True)
    key = (0, 1, "yellow")
    tr.last_meeples = [((0, 2), _blob((0, 2), "yellow", 0.38, 0.04))]
    assert tr._across_seam(key)
    tr.last_meeples = [((0, 2), _blob((0, 2), "yellow", 0.50, 0.60))]      # same tile, far side
    assert not tr._across_seam(key)
    tr.last_meeples = [((0, 2), _blob((0, 2), "blue", 0.38, 0.04))]        # another colour
    assert not tr._across_seam(key)
    tr.last_meeples = [((0, 3), _blob((0, 3), "yellow", 0.38, 0.04))]      # not a neighbour
    assert not tr._across_seam(key)
    tr.game.place_meeple(0, 2, "yellow", feature="f1", strict=False)       # a figure of its own there
    tr.last_meeples = [((0, 2), _blob((0, 2), "yellow", 0.38, 0.04))]
    assert not tr._across_seam(key)


def _look(tr, n):
    """n looks at the board; every tile shows its own art (what the detector finds is set on tr.det)."""
    for _ in range(n):
        tr.t += 0.25
        tr.info = {c: {"cand": 0, "shift": np.zeros(2), "tpl": None} for c in tr.game.board if c != (0, 0)}
        tr._meeples(np.zeros((8, 8, 3), np.uint8), tr.lat, dict.fromkeys(tr.info))


def _run(on):
    tr = _tracker(seam_figure_stays=on)
    tr.lat = SimpleNamespace(pitch=60.0, size=(800, 800))
    tr.clf = SimpleNamespace(crop=lambda *a: np.zeros((4, 4, 3), np.uint8),
                             residual=lambda *a, **k: np.zeros((8, 8), np.float32))
    tr._readable = lambda lat, g: True
    tr._blocked = lambda *a, **k: False
    tr._tile_fit = lambda crop, inf, fresh: (np.zeros(2, int), None)
    tr._log_unseen = lambda *a: None
    blob = _blob((0, 2), "yellow", 0.38, 0.04)
    tr.det = SimpleNamespace(detect=lambda *a: [blob], near=[], pose=lambda *a: None, table_lab=None)
    calls = []
    tr._reattach = lambda key, miss: calls.append(key) or True
    tr.pending = None
    _look(tr, 3 * tr.cfg.absent_reads + 2 * tr.cfg.meeple_miss_reads)
    return tr, calls


def test_on_the_figure_across_the_seam_is_never_missing():
    tr, calls = _run(True)
    assert calls == []
    assert any((m["x"], m["y"], m["player"]) == (0, 1, "yellow") for m in tr.game.meeples)
    assert not any((m["x"], m["y"]) == (0, 2) for m in tr.game.meeples)    # nor a second figure below


def test_off_the_figure_is_taken_for_one_that_left():
    _, calls = _run(False)
    assert calls and calls[0] == (0, 1, "yellow")
