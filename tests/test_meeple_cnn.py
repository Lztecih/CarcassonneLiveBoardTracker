"""The meeple pose CNN option: off by default, crops and pooling behave."""
import numpy as np

from vision.meeple_cnn import SIDE, board_patch
from vision.tracker import TrackerConfig
from vision.tracking.meeples import MeepleMixin


def test_off_by_default():
    assert TrackerConfig(players=["blue", "yellow"]).meeple_cnn is False


def test_board_patch_is_centred_and_one_tile_wide():
    board = np.zeros((300, 300, 3), np.uint8)
    board[140:160, 140:160] = 255                     # a 20 px square at (150, 150); pitch 60 px
    p = board_patch(board, 150.0, 150.0, 60.0)
    assert p.shape == (SIDE, SIDE, 3)
    ys, xs = np.nonzero(p[..., 0] > 128)
    assert abs(xs.mean() - SIDE / 2) < 1.0 and abs(ys.mean() - SIDE / 2) < 1.0
    assert 14 <= xs.max() - xs.min() + 1 <= 18      # 20 px of a 60 px tile -> 16 px of 48


class _T(MeepleMixin):
    def __init__(self, on):
        self.cfg = TrackerConfig(players=["blue", "yellow"], meeple_cnn=on)


def test_pooling_uses_cnn_thresholds_only_when_on():
    on, off = _T(True), _T(False)
    assert on._pose_of([0.9, 0.8, None], "yellow") is True
    assert on._pose_of([0.1, 0.2], "yellow") is False
    assert on._pose_of([0.5, 0.5], "yellow") is None
    assert on._pose_of([-0.2, -0.18], "blue") is False  # blue is not read by the CNN by default: silhouette scale
    assert off._pose_of([-0.03, -0.05], "yellow") is True   # silhouette scores, as before
    assert off._pose_of([-0.2, -0.18], "yellow") is False
