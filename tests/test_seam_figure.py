"""seam_figure_stays: a meeple not found on its own tile, but whose colour shows on the neighbouring
tile at the same spot of the board, is one figure lying across the seam - it has not left the
table.  J 1444 s: a yellow farmer lying across (-4,-4)/(-4,-3), booked to the lower tile for a
while, was taken for the thief of a road its tile finished 31 s before (MeepleMixin._reattach),
and yellow's instant claim on that road was withdrawn."""
from types import SimpleNamespace

import numpy as np

from carcassonne.engine import Game
from vision.meeples import Meeple, TileBox
from vision.tracker import GameTracker, TrackerConfig
from vision.tracking.meeples import SEAM_IN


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


# --- seam_figure_new: a new figure just across the newest tile's seam is on the newest tile ---

def _newest(**kw):
    """Yellow lays (0,1); blue lays (0,2), the newest tile, and has not put a figure yet."""
    tr = GameTracker(TrackerConfig(players=["yellow", "blue"], cnn=False, seam_figure_new=True, **kw))
    tr.game, tr.t = Game(["yellow", "blue"]), 5.0
    g = tr.game
    g.place_tile(0, 1, "U", 1, strict=False)
    g.end_turn()
    g.place_tile(0, 2, "E", 1, strict=False)
    tr._recent_set = tr._recent()
    return tr


def _figure(cell, colour, u, v, pts=None):
    return Meeple(cell=cell, colour=colour, u=u, v=v, lying=False, area=0.06, box=(0, 0, 1, 1), pts=pts)


def test_a_new_figure_just_across_the_newest_tiles_seam_goes_to_the_newest_tile():
    tr = _newest()
    pts = np.array([[0.40, 0.93], [0.45, 0.99]], np.float32)
    m = tr._onto_newest(_figure((0, 1), "blue", 0.42, 0.96, pts), (0, 2), set())
    assert m.cell == (0, 2) and abs(m.u - 0.42) < 1e-6 and m.v == SEAM_IN
    assert np.allclose(m.pts, [[0.40, -0.07], [0.45, -0.01]], atol=1e-6)   # the footprint, in the newest tile's frame


def test_figures_that_stay_where_they_were_read():
    tr = _newest()
    far = _figure((0, 1), "blue", 0.42, 0.5)                              # the middle of the older tile
    assert tr._onto_newest(far, (0, 2), set()) is far
    diag = _figure((1, 1), "blue", 0.1, 0.97)                             # not a side neighbour
    assert tr._onto_newest(diag, (0, 2), set()) is diag
    near = _figure((0, 1), "blue", 0.42, 0.96)
    assert tr._onto_newest(near, (0, 2), {(0, 2, "blue")}) is near       # blue already has one there
    assert tr._onto_newest(near, (0, 2), {(0, 1, "blue")}) is near       # it is an engine meeple
    tr.m_born[(0, 1, "blue")] = (1.0, 1)                                   # known before
    assert tr._onto_newest(near, (0, 2), set()) is near
    tr = _newest()
    tr.m_pending[(0, 1, "blue")] = {"t0": -40.0}                           # seen there well before the tile came
    assert tr._onto_newest(near, (0, 2), set()) is near
    tr.m_pending[(0, 1, "blue")] = {"t0": -10.0}                           # ... or only just before: it moves
    assert tr._onto_newest(near, (0, 2), set()).cell == (0, 2)


def test_each_players_newest_tile_while_it_is_recent():
    tr = _newest()
    assert tr._newest_of() == {"yellow": (0, 1), "blue": (0, 2)}
    tr._recent_set = {(0, 2)}                                              # yellow's tile no longer recent
    assert tr._newest_of() == {"blue": (0, 2)}


def test_the_tile_frame_turns_round():
    tr = _newest()
    tr.lat = SimpleNamespace(pitch=60.0)
    tr._tile_box = lambda g: TileBox(dx=3.0, dy=-2.0, angle=4.0)
    bx, by = tr._board_tiles((0, 2), 0.3, 0.8)
    u, v = tr._tile_uv((0, 2), bx, by)
    assert abs(u - 0.3) < 1e-9 and abs(v - 0.8) < 1e-9


def test_the_newest_tiles_own_frame_decides_how_far_out_the_figure_is():
    tr = _newest()
    tr.lat = SimpleNamespace(pitch=60.0)
    boxes = {(0, 2): TileBox(dx=0.0, dy=-15.0, angle=0.0)}               # the newest tile lies a quarter tile high
    tr._tile_box = lambda g: boxes.get(g)
    m = tr._onto_newest(_figure((0, 1), "blue", 0.5, 0.6), (0, 2), set())  # 0.4 off its lattice square,
    assert m.cell == (0, 2) and m.v == SEAM_IN                             # 0.15 off the tile
