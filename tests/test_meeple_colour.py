"""Blue meeple colour test: a shaded figure must come out whole (games G and H, see
vision/meeples.py TOLERANCE).  Synthetic board: one grass tile, one blue figure whose lit
top is brighter and bluer than its shaded rim, with the Lab values measured on G and H."""
import cv2
import numpy as np

from vision.grid import Lattice
from vision.meeples import MeepleDetector

P = 63                                                     # tile pitch in board px (G: 61-64)


def _board(figure=True):
    W = H = 3 * P
    lab = np.zeros((H, W, 3), np.float32)
    lab[...] = (62, 152, 77)                               # table cloth (G / H)
    lab[P:2 * P, P:2 * P] = (159, 100, 174)                # grass print (median of G's print pixels)
    if figure:
        yy, xx = np.mgrid[0:H, 0:W]
        cx, cy, ax, ay = 1.45 * P, 1.5 * P, 0.17 * P, 0.12 * P   # a standing figure's top: a bar
        r = np.sqrt(((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2)
        fig = r <= 1.0
        lit = np.clip(2.5 * (1.0 - r), 0, 1)               # a flat lit top, a thin shaded rim
        # shaded rim (65, 134, 104) -> lit top (108, 132, 91): G's figure pixels that the
        # old test lost had the median (100-110, 131-134, 91)
        lab[fig, 0] = (65 + 43 * lit)[fig]
        lab[fig, 1] = (134 - 2 * lit)[fig]
        lab[fig, 2] = (104 - 13 * lit)[fig]
    bgr = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    lat = Lattice(angle=0.0, pitch=float(P), ox=0.0, oy=0.0, M=np.eye(2, 3, dtype=np.float32), size=(W, H))
    return bgr, lat


def test_shaded_blue_figure_is_found_whole():
    bgr, lat = _board()
    det = MeepleDetector(["blue", "yellow"])
    found = [m for m in det.detect(bgr, lat, {(1, 1): (0.0, 0.0)}) if m.colour == "blue"]
    assert len(found) == 1
    m = found[0]
    assert m.cell == (1, 1)
    # the drawn figure covers pi * 0.17 * 0.12 = 0.064 of a tile; most of it must be kept
    assert 0.05 <= m.area <= 0.08
    assert abs(m.u - 0.45) < 0.05 and abs(m.v - 0.5) < 0.05


def test_no_blue_on_plain_print_and_cloth():
    bgr, lat = _board(figure=False)
    det = MeepleDetector(["blue", "yellow"])
    assert det.detect(bgr, lat, {(1, 1): (0.0, 0.0)}) == []


# ---- re-deciding a new meeple's feature (tracker._refine_meeple, meeple_pose_settle)
class _Det:
    def __init__(self, scores):
        self.scores = list(scores)

    def pose(self, board, m):
        return self.scores.pop(0)


class _M:
    colour = "blue"                                        # a real Meeple always has one
    pts = np.zeros((4, 2), np.float32) + 0.5


def _tracker(scores, decided):
    """A tracker cut down to what _refine_meeple needs; `decided` records the decision."""
    from vision.tracker import GameTracker, TrackerConfig
    tr = GameTracker.__new__(GameTracker)
    tr.cfg = TrackerConfig(players=["blue", "yellow"])
    tr.det = _Det(scores)
    tr.lat = None
    tr.timeline = []
    tr.m_frames = {}
    tr._cam_point = lambda *a: [0.0, 0.0]

    class _G:                                              # the decision itself is past the point under test
        @property
        def meeples(self):
            decided.append(tr.m_foot[key]["lying"])
            return []
    tr.game = _G()
    key = (-3, 0, "blue")
    tr.m_foot = {key: {"pts": _M.pts, "u": 0.2, "v": 0.45, "lying": None, "t": 330.5, "first": 330.25,
                       "hist": [], "n": 0, "poses": [], "late": []}}
    return tr, key


def _look(tr, key, t):
    tr.t = t
    tr._refine_meeple(key, _M(), None)


def test_unsettled_pose_looks_only_delay_the_decision():
    # G #8: lying-like looks while it is put down (first 3 s), then clearly standing
    decided = []
    tr, key = _tracker([-0.08] * 12 + [-0.17] * 12, decided)
    for k in range(12):                                    # 4 looks a second, all within 3 s of first sight
        _look(tr, key, 330.25 + 0.25 * k)
    assert decided == []                                   # 12 looks in, but none settled: wait
    _look(tr, key, 333.25)
    _look(tr, key, 333.5)
    assert decided == [False]                              # decided on the settled looks: standing
    assert tr.timeline[-1]["ev"] == "pose" and tr.timeline[-1]["n"] == 2


def test_no_settled_pose_keeps_the_usual_footprint_decision():
    # C 233-237 s: no look gives a readable pose - decide at the usual time, pose unknown,
    # exactly as without the settling rule (the provisional reading is not overturned later)
    decided = []
    tr, key = _tracker([None] * 24, decided)
    for k in range(12):
        _look(tr, key, 233.75 + 0.25 * k)
    assert decided == [None]
    assert tr.timeline[-1]["n"] == 0
    _look(tr, key, 236.75)                                 # decided once: later looks change nothing
    assert decided == [None] and tr.m_foot[key]["done"]


def test_no_settled_pose_after_waiting_falls_back_to_footprint_only():
    decided = []
    tr, key = _tracker([-0.08] * 12 + [None] * 12, decided)
    for k in range(24):
        _look(tr, key, 330.25 + 0.25 * k)
    assert decided == [None]                               # early (discarded) looks never decide
