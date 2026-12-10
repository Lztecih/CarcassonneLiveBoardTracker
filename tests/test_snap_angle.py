"""det_snap's turn: the tile detector gives a tile's x-axis in radians in the camera frame;
Lattice.board_turn turns it into degrees in the board frame, the angle TileClassifier.crop_at
cuts the tile upright at, and TileMixin._snap tries that turn besides the lattice's own."""
from types import SimpleNamespace

import cv2
import numpy as np

from vision.classify import TileClassifier
from vision.grid import Lattice
from vision.tracking.tiles import TileMixin

P = 60.0
W = H = 400
THETA = -2.74                                              # G's lattice turn (deg)


def _lat():
    M = cv2.getRotationMatrix2D((W / 2, H / 2), THETA, 1.0)
    return Lattice(angle=THETA, pitch=P, ox=20.0, oy=20.0, M=M, size=(W, H))


def _pattern():
    """An upright tile face no quarter turn maps onto itself."""
    n = int(P)
    pat = np.full((n, n, 3), (40, 160, 90), np.uint8)
    pat[: n // 2] = (30, 30, 200)                          # top half red
    pat[n // 2:, : n // 3] = (200, 60, 30)                 # bottom-left strip blue
    return pat


def _board_with_tile(cx, cy, beta):
    """Board frame with the tile centred at (cx, cy), its x-axis turned beta degrees (y down)."""
    a = np.radians(beta)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    A = np.hstack([R, (np.array([cx, cy]) - R @ np.array([P / 2, P / 2]))[:, None]])
    return cv2.warpAffine(_pattern(), A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(120, 120, 120))


def _seen(lat, cx, cy, beta):
    """What the detector reports: the tile's camera centre and its x-axis angle there (rad)."""
    a = np.radians(beta)
    c0, c1 = lat.to_camera(np.array([[cx, cy], [cx + 10 * np.cos(a), cy + 10 * np.sin(a)]]))
    return c0, float(np.arctan2(c1[1] - c0[1], c1[0] - c0[0]))


CLF = SimpleNamespace(cnn=None)                            # all crop_at needs of a TileClassifier


def _crop(board, cx, cy, ang):
    return TileClassifier.crop_at(CLF, board, cx, cy, P, ang)


def _err(crop, ref):
    return float(np.abs(crop - ref).mean())


def test_board_turn_gives_the_tiles_turn_in_degrees():
    lat = _lat()
    for beta in (-2.4, 10.0, -12.0, 0.0):
        cam, rad = _seen(lat, 212.0, 185.0, beta)
        bx, by, turn = lat.board_turn(cam[0], cam[1], rad)
        assert abs(bx - 212.0) < 0.05 and abs(by - 185.0) < 0.05
        assert abs(turn - beta) < 0.05
        # a quarter turn of the detector's axis is the same tile: folded to -45..45
        assert abs(lat.board_turn(cam[0], cam[1], rad + np.pi / 2)[2] - beta) < 0.05


def test_crop_at_that_turn_is_upright():
    lat = _lat()
    ref = _crop(_board_with_tile(200.0, 200.0, 0.0), 200.0, 200.0, 0.0)
    for beta in (10.0, -12.0):
        board = _board_with_tile(200.0, 200.0, beta)
        cam, rad = _seen(lat, 200.0, 200.0, beta)
        bx, by, turn = lat.board_turn(cam[0], cam[1], rad)
        right = _err(_crop(board, float(bx), float(by), turn), ref)
        assert right < 0.4 * _err(_crop(board, float(bx), float(by), 0.0), ref)
        assert right < 0.4 * _err(_crop(board, float(bx), float(by), -turn), ref)


class _Det:
    def __init__(self, cam, rad):
        self.hit = {"cam": (float(cam[0]), float(cam[1])), "angle": rad, "dist": 0.2 * P}

    def tile_at(self, *a, **k):
        return self.hit


class _Clf:
    """Cost of a crop: how far it is from the upright tile (one candidate); records the turns."""
    def __init__(self, ref):
        self.ref, self.turns = ref, []

    def crop_at(self, board, cx, cy, p, ang):
        self.turns.append(ang)
        return _crop(board, cx, cy, ang)

    def costs(self, crop):
        return np.array([_err(crop, self.ref)], np.float32), (0, 0)


class _Snap(TileMixin):
    def __init__(self, lat, det, clf):
        self.t, self.timeline, self.snap_cache, self.snap_logged = 10.0, [], {}, {}
        self._frame, self._lat, self.__det, self.clf = None, lat, det, clf

    def _cam_point(self, g):
        x, y = self._lat.cell_xy(*g)
        return tuple(self._lat.to_camera(np.array([[x + P / 2, y + P / 2]]))[0])

    def _det_box(self, lat, g):
        return None

    def _detector(self):
        return self.__det


def test_snap_reads_the_tile_at_its_own_turn():
    lat, beta = _lat(), 10.0
    x, y = lat.cell_xy(2, 3)
    cx, cy = x + P / 2 + 6.0, y + P / 2                    # pushed 6 px off its cell, turned 10 deg
    board = _board_with_tile(cx, cy, beta)
    ref = _crop(_board_with_tile(200.0, 200.0, 0.0), 200.0, 200.0, 0.0)
    clf = _Clf(ref)
    tr = _Snap(lat, _Det(*_seen(lat, cx, cy, beta)), clf)
    lattice_cost = np.array([1e9], np.float32)
    c, sh = tr._snap(board, lat, (2, 3), lattice_cost, (0, 0))
    assert sorted(round(a, 1) for a in clf.turns) == [0.0, beta]
    assert abs(float(c[0]) - _err(_crop(board, cx, cy, beta), ref)) < 0.5
    assert float(c[0]) < 0.4 * _err(_crop(board, cx, cy, 0.0), ref)
    assert tr.timeline and tr.timeline[-1]["ev"] == "snap"
    # the shift is kept relative to the lattice cell: 6 px is 6 * S / P template px
    assert abs(sh[0] - 6.0 * 32 / P) < 0.1 and abs(sh[1]) < 0.1
