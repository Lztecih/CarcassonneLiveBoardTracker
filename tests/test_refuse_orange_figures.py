"""refuse_orange_figures pieces that need no video: the hue the detector measures on a blob, the
rule that calls a yellow blob an orange disc, and a candidate held back from the engine."""
from types import SimpleNamespace

import cv2
import numpy as np

from vision.grid import Lattice
from vision.meeples import DEFAULT_LAB, Meeple, MeepleDetector, lab_hue
from vision.tracker import TrackerConfig
from vision.tracking.meeples import ORANGE_REDDER, MeepleMixin, orange_disc

P = 60


def _lat():
    return Lattice(angle=0.0, pitch=float(P), ox=0.0, oy=0.0, M=np.eye(2, 3, dtype=np.float32), size=(3 * P, 3 * P))


def _board_with_disc(hue):
    """A dull green tile face with a flat disc of the given OpenCV hue on the middle tile."""
    bgr = np.zeros((3 * P, 3 * P, 3), np.uint8)
    bgr[...] = (90, 150, 120)
    col = cv2.cvtColor(np.uint8([[[hue, 230, 250]]]), cv2.COLOR_HSV2BGR)[0, 0]
    cv2.circle(bgr, (int(1.5 * P), int(1.5 * P)), 12, tuple(int(c) for c in col), -1)
    return bgr


def _found(hue):
    return MeepleDetector(["yellow"]).detect(_board_with_disc(hue), _lat(), {(1, 1): (0.0, 0.0)})


def test_detector_reports_the_blob_hue():
    for hue in (21, 30):
        found = _found(hue)
        assert len(found) == 1 and found[0].colour == "yellow"
        assert abs(found[0].hue - hue) <= 1.0


def test_orange_disc_rule():
    y = lab_hue(DEFAULT_LAB["yellow"])                      # 31: a disc is a blob of median hue under 25
    assert y - ORANGE_REDDER == 25.0
    assert orange_disc("yellow", [21.0, 21.0, None], y)
    assert orange_disc("yellow", [24.9], y) and not orange_disc("yellow", [25.0], y)
    assert not orange_disc("yellow", [28.0, 30.0], y)
    assert not orange_disc("yellow", [21.0, 30.0, 31.0], y)  # the median of the looks decides
    assert not orange_disc("yellow", [None], y)             # no hue: no evidence against it
    assert not orange_disc("blue", [10.0], y)               # only yellow's colour test takes in the disc


class _Looks(MeepleMixin):
    """Just enough of a tracker for MeepleMixin._meeples with a detector that returns given figures."""
    def __init__(self, on, figures):
        self.cfg = TrackerConfig(players=["blue", "yellow"], refuse_orange_figures=on)
        self.det = SimpleNamespace(detect=lambda *a: figures, near=[], table_lab=None, lab=DEFAULT_LAB)
        self.game = SimpleNamespace(board={(1, 1): {}}, meeples=[], last_cell=(1, 1), final=None,
                                    phase="meeple", turn_no=3)
        self.info, self.table_lab, self.final_watch, self.seen_colours = {}, None, None, None
        self.m_pending, self.m_uv, self.m_born, self.m_seen, self.m_areas = {}, {}, {}, {}, {}
        self.m_stats, self.m_missing, self.m_dropped, self.near_blobs = {}, {}, set(), {}
        self.pending, self.m_frames, self.timeline, self.placed = {}, {}, [], []
        self.t = 100.0

    def _recent(self):
        return {(1, 1)}

    def _pose_look(self, board, m):
        return None

    def _place_meeple(self, key, q):
        self.placed.append(key)


def _figure(hue):
    return Meeple((1, 1), "yellow", 0.5, 0.5, False, 0.1, (80, 80, 20, 20), hue=hue)


def _run(on, hue, looks=3):
    tr = _Looks(on, [_figure(hue)])
    for _ in range(looks):
        tr._meeples(None, _lat(), {})
        tr.t += 0.25
    return tr


def test_an_orange_disc_is_held_back_and_said_once():
    tr = _run(True, 21.0)
    assert tr.placed == []
    assert (1, 1, "yellow") in tr.m_pending                 # still a candidate
    drops = [e for e in tr.timeline if e["ev"] == "meeple_drop"]
    assert [(e["x"], e["y"], e["player"], e["why"]) for e in drops] == [(1, 1, "yellow", "orange disc")]


def test_a_yellow_figure_is_placed_as_before():
    assert _run(True, 30.0).placed == [(1, 1, "yellow")]
    assert _run(False, 21.0).placed == [(1, 1, "yellow")]     # option off: the disc is placed, as before
