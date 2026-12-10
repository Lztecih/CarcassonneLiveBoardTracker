"""meeple_det_box geometry that needs no video: a tile's frame given by a box (centre and turn),
(u, v) and the footprint in that frame, and the `differs` gate pasted turned with the tile."""
import cv2
import numpy as np

from vision.grid import Lattice
from vision.meeples import DEFAULT_LAB, MeepleDetector, TileBox, from_tile, paste, paste_turned, tile_frame, tile_square, to_tile
from vision.tracker import TrackerConfig
from vision.tracking.meeples import MeepleMixin

P = 60


def _lat(w, h):
    return Lattice(angle=0.0, pitch=float(P), ox=0.0, oy=0.0, M=np.eye(2, 3, dtype=np.float32), size=(w, h))


def _board(w, h):
    bgr = np.zeros((h, w, 3), np.uint8)
    bgr[...] = (90, 150, 120)                              # a dull green tile face
    return bgr


def _blue_disc(bgr, x, y, r):
    lab = np.uint8([[DEFAULT_LAB["blue"]]])
    col = tuple(int(c) for c in cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0])
    cv2.circle(bgr, (int(round(x)), int(round(y))), r, col, -1)


def _point(frame, u, v):
    return from_tile(u, v, frame, P)


def test_unturned_box_is_the_old_frame():
    lat = _lat(4 * P, 4 * P)
    a = tile_frame(lat, (1, 2), (3.0, -2.0))
    b = tile_frame(lat, (1, 2), TileBox(3.0, -2.0, 0.0))
    assert np.allclose(a, b) and np.allclose(a, (P + 3.0 + P / 2, 2 * P - 2.0 + P / 2, 1.0, 0.0))
    u, v = to_tile(np.array([P + 3.0 + 15.0]), np.array([2 * P - 2.0 + 45.0]), a, P)
    assert np.allclose([u[0], v[0]], [15.0 / P, 45.0 / P])  # (x - corner) / pitch, as before


def test_turned_frame_uv():
    lat = _lat(4 * P, 4 * P)
    fr = tile_frame(lat, (1, 1), TileBox(4.0, 2.0, 10.0))
    for u, v in ((0.5, 0.5), (0.8, 0.25), (0.1, 0.9)):
        x, y = _point(fr, u, v)
        uu, vv = to_tile(x, y, fr, P)
        assert abs(uu - u) < 1e-9 and abs(vv - v) < 1e-9
    # the tile's x-axis points 10 degrees below the board's x-axis (y down)
    x, y = _point(fr, 1.0, 0.5)
    assert abs(np.degrees(np.arctan2(y - fr[1], x - fr[0])) - 10.0) < 1e-9


def test_tile_square_is_the_tile_corners():
    fr = tile_frame(_lat(300, 300), (1, 1), TileBox(4.0, 2.0, 10.0))
    want = [_point(fr, u, v) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]
    assert np.allclose(tile_square(fr, P / 2), want)


def test_paste_turned_unturned_matches_paste():
    src = (np.arange(36).reshape(6, 6) % 3 == 0).astype(np.uint8)
    a = np.full((12, 14), 7, np.uint8)
    b = a.copy()
    paste(a, src, 4, 3)
    paste_turned(b, src, 4 + 3.0, 3 + 3.0, 1.0, 0.0, 1.0)
    assert (a == b).all()


def test_paste_turned_writes_only_the_turned_square():
    dst = np.full((80, 80), 7, np.uint8)
    paste_turned(dst, np.ones((40, 40), np.uint8), 40.0, 40.0, np.cos(np.radians(30)), np.sin(np.radians(30)), 1.0)
    assert dst[40, 40] == 1 and dst[0, 0] == 7 and dst[79, 79] == 7
    # along the centre row the turned square reaches 20 / cos 30 = 23.1 px out, past the upright
    # square's side (20); the upright square's corner lies outside the turned one
    assert dst[40, 40 + 22] == 1 and dst[40, 40 + 25] == 7 and dst[40 - 19, 40 - 19] == 7
    assert abs(int((dst == 1).sum()) - 1600) < 60


def test_detector_measures_in_the_turned_frame():
    lat = _lat(3 * P, 3 * P)
    off = TileBox(5.0, -3.0, 8.0)
    fr = tile_frame(lat, (1, 1), off)
    bgr = _board(3 * P, 3 * P)
    _blue_disc(bgr, *_point(fr, 0.75, 0.3), 9)
    m = MeepleDetector(["blue"], meeple_fixes=True).detect(bgr, lat, {(1, 1): off})
    assert len(m) == 1 and m[0].cell == (1, 1)
    assert abs(m[0].u - 0.75) < 0.02 and abs(m[0].v - 0.3) < 0.02
    pu, pv = np.median(m[0].pts, axis=0)
    assert abs(pu - 0.75) < 0.02 and abs(pv - 0.3) < 0.02
    # the same figure measured on the upright lattice cell lands elsewhere
    m0 = MeepleDetector(["blue"], meeple_fixes=True).detect(bgr, lat, {(1, 1): (0.0, 0.0)})
    assert len(m0) == 1 and np.hypot(m0[0].u - 0.75, m0[0].v - 0.3) > 0.05


def test_turned_gate_follows_the_tile():
    """The `differs` gate is cut in the tile's frame: pasted turned, it must still cover the figure
    where the tile's frame says it stands (gate True there: found; False: the tile's own art)."""
    lat = _lat(3 * P, 3 * P)
    off = TileBox(6.0, 4.0, -12.0)
    fr = tile_frame(lat, (1, 1), off)
    bgr = _board(3 * P, 3 * P)
    _blue_disc(bgr, *_point(fr, 0.85, 0.82), 8)            # near a corner of the turned tile
    d = np.zeros((32, 32), bool)
    d[int(0.70 * 32):int(0.97 * 32), int(0.70 * 32):int(0.97 * 32)] = True   # differs from the art there
    det = MeepleDetector(["blue"], meeple_fixes=True)
    assert len(det.detect(bgr, lat, {(1, 1): off}, {(1, 1): d})) == 1
    assert det.detect(bgr, lat, {(1, 1): off}, {(1, 1): ~d}) == []


def test_owner_by_the_turned_frame():
    """A figure beyond the upright cell's corner but inside the turned tile belongs to it."""
    lat = _lat(4 * P, 4 * P)
    off = TileBox(0.0, 0.0, 20.0)
    fr = tile_frame(lat, (1, 1), off)
    x, y = _point(fr, 0.5, -0.1)                           # just past the turned tile's top side
    assert MeepleDetector._owner(x, y, lat, {(1, 1): off}) == (1, 1)
    x, y = _point(fr, 0.5, -0.3)                           # well past it: on no tile
    assert MeepleDetector._owner(x, y, lat, {(1, 1): off}) is None


class _Pose(MeepleMixin):
    """Just enough of a tracker for _pose_of."""
    def __init__(self, on, table=(64.0, 155.0, 74.0)):
        self.cfg = TrackerConfig(players=["blue", "yellow"], meeple_det_box=on)
        self.det = MeepleDetector(["blue", "yellow"])
        self.table_lab = None if table is None else np.array(table, np.float32)


def test_a_table_coloured_figure_cannot_be_read_lying():
    lying, standing = [-0.05, -0.07, -0.03], [-0.18, -0.2, -0.17]
    tr = _Pose(True)                                       # a blue cloth
    assert tr._pose_of(lying, "blue") is None              # blue on blue: "lying" is not taken
    assert tr._pose_of(standing, "blue") is False          # "standing" still is
    assert tr._pose_of(lying, "yellow") is True            # another colour reads as before
    assert _Pose(False)._pose_of(lying, "blue") is True    # option off: as before
    assert _Pose(True, table=None)._pose_of(lying, "blue") is True      # table colour not learned yet
    assert _Pose(True, table=(120.0, 128.0, 128.0))._pose_of(lying, "blue") is True   # a grey cloth
