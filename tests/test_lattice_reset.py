"""meeple_det_box keeps the tile detector's readings in the camera frame: a small board's refit
(RelocateMixin._small_refit) that only turns the lattice keeps them and the box handed out
follows the new lattice; a refit that finds the board slid drops them (MeepleMixin._board_moved)."""
import cv2
import numpy as np

from carcassonne.engine import Game
from vision.grid import Lattice
from vision.meeples import tile_frame
from vision.tracker import GameTracker, TrackerConfig

P = 60.0
TILE = (500.0, 400.0)                                      # camera centre of the start tile
TURN = np.radians(-3.0)                                    # its x-axis in the camera (rad)


def _lattice(angle, centre):
    """A lattice turned `angle` deg whose cell (0, 0) is centred on camera point `centre`."""
    M = cv2.getRotationMatrix2D((640.0, 360.0), angle, 1.0)
    b = cv2.transform(np.array([[centre]], np.float32), M).reshape(2)
    return Lattice(angle=angle, pitch=P, ox=float(b[0]) - P / 2, oy=float(b[1]) - P / 2, M=M, size=(1280, 720))


def _tracker():
    tr = GameTracker(TrackerConfig(players=["blue", "yellow"], cnn=False, meeple_det_box=True))
    tr.game = Game(["blue", "yellow"])
    tr.info[(0, 0)] = {"cand": 0, "shift": np.zeros(2), "tpl": 0}
    tr.angle = tr.ref_angle = -0.8
    tr.pitch = tr.ref_pitch = P
    tr.origin_cam = np.array(TILE)
    tr.lat = tr._lattice((720, 1280))
    r = np.array([TILE[0], TILE[1], TURN])
    tr.dbox[(0, 0)] = [tuple(r)] * 3
    tr.dbox_med[(0, 0)] = r
    tr.dbox_first[(0, 0)] = 5.0
    tr.m_frames[(0, 0)] = r
    return tr


def _refit(tr, angle, centre):
    lat = _lattice(angle, centre)
    tr._stateless_fit = lambda frame, pitch: (1, 1, 1, 1, 1, (0, 0), lat, {(0, 0): (0, 0, 0)})
    tr._small_refit(np.zeros((720, 1280, 3), np.uint8))


def _box_in_camera(tr):
    """Centre and x-axis direction (deg) in the camera of the box handed out for the start tile."""
    lat = tr.lat
    cx, cy, c, s = tile_frame(lat, (0, 0), tr._tile_box((0, 0)))
    a, b = lat.to_camera(np.array([[cx, cy], [cx + 10 * c, cy + 10 * s]]))
    return a, float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))


def test_box_handed_out_is_where_the_detector_saw_the_tile():
    centre, ang = _box_in_camera(_tracker())
    assert np.allclose(centre, TILE, atol=0.05) and abs(ang - np.degrees(TURN)) < 0.05


def test_refit_that_only_turns_the_lattice_keeps_the_readings():
    tr = _tracker()
    before = tr._tile_box((0, 0))
    _refit(tr, -5.0, TILE)                                 # G 237 s: -0.8 -> -5.0 deg, the tile where it was
    assert tr.timeline[-1]["ev"] == "refit" and tr.timeline[-1]["turned"] and not tr.timeline[-1]["moved"]
    assert tr.dbox and (0, 0) in tr.dbox_med and tr.dbox_first and (0, 0) in tr.m_frames
    after = tr._tile_box((0, 0))
    # the board-frame turn follows the lattice: camera turn minus lattice turn
    assert abs(before.angle - (-3.0 + 0.8)) < 0.05 and abs(after.angle - (-3.0 + 5.0)) < 0.05
    centre, ang = _box_in_camera(tr)                       # ... and still lands on the tile in the picture
    assert np.allclose(centre, TILE, atol=0.05) and abs(ang - np.degrees(TURN)) < 0.05


def test_refit_that_finds_the_board_slid_drops_them():
    tr = _tracker()
    _refit(tr, -0.8, (TILE[0] + 0.5 * P, TILE[1]))        # half a tile across the picture
    assert tr.timeline[-1]["ev"] == "refit" and tr.timeline[-1]["moved"]
    assert not tr.dbox and not tr.dbox_med and not tr.dbox_first and not tr.m_frames
    assert tr._tile_box((0, 0)) is None


def test_relocation_drops_them():
    tr = _tracker()
    tr._board_moved()                                      # what both relocation paths and _resync call
    assert not tr.dbox and not tr.dbox_med and not tr.dbox_first and not tr.m_frames
