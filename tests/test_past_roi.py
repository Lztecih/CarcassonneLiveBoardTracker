"""read_past_roi pieces that need no video: the cost gate, the cell geometry helpers, the
tile-colour fill and the "read beyond the play area" predicate."""
from types import SimpleNamespace

import cv2
import numpy as np

from vision.classify import CANDS
from vision.grid import Lattice
from vision.tracking.board import (BoardMixin, PastRoi, cell_points, cell_quad, clipped, ring_thumb, tile_fill,
                                   within)
from vision.tracking.common import changed_share, grey_thumb
from vision.tracking.tiles import past_match_ok

P = 60.0                                                   # tile pitch in camera px
LAT = Lattice(angle=0.0, pitch=P, ox=0.0, oy=0.0, M=np.eye(2, 3, dtype=np.float32), size=(600, 400), score=1.0)


def _cost(best_k, best, others=900.0):
    c = np.full(len(CANDS), others, np.float32)
    c[best_k] = best
    return c


def test_cost_gate():
    legal = np.zeros(len(CANDS), bool)
    legal[[3, 7]] = True
    assert past_match_ok(_cost(3, 200.0), legal, 450.0)
    assert not past_match_ok(_cost(3, 500.0), legal, 450.0)        # legal but not confident
    c = _cost(3, 300.0)
    c[5] = 265.0                                                   # an illegal tile matches better
    assert not past_match_ok(c, legal, 450.0)
    assert not past_match_ok(_cost(3, 100.0), np.zeros(len(CANDS), bool), 450.0)


def test_cell_geometry():
    q = cell_quad(LAT, (2, 1))
    assert np.allclose(q, [[120, 60], [180, 60], [180, 120], [120, 120]])
    assert within(q, (120, 60, 180, 120), 0.0)
    assert not within(q, (121, 60, 180, 120), 0.0)
    assert within(q, (121, 60, 180, 120), 2.0)
    pts = cell_points(LAT, (2, 1), np.linspace(0.0, 1.0, 3))
    assert pts.dtype.kind == "i" and len(pts) == 9 and pts.tolist()[0] == [120, 60] and pts.tolist()[-1] == [180, 120]
    far = clipped(cell_points(LAT, (12, -3), np.linspace(0.0, 1.0, 3)), (400, 600))
    assert far[:, 0].max() == 599 and far[:, 1].min() == 0


def test_tile_fill_and_thumbs():
    frame = np.zeros((400, 600, 3), np.uint8)
    frame[:] = (90, 120, 60)                                       # cloth
    frame[60:120, 120:180] = cv2.cvtColor(np.uint8([[[30, 200, 180]]]), cv2.COLOR_HSV2BGR)[0, 0]   # tile-coloured cell
    is_table = np.ones((400, 600), np.uint8)
    is_table[60:120, 120:180] = 0
    assert tile_fill(frame, is_table, LAT, (2, 1)) == 1.0
    assert tile_fill(frame, is_table, LAT, (4, 1)) == 0.0
    a = ring_thumb(frame, cell_quad(LAT, (2, 1)), P)
    assert a is not None and a.ndim == 2
    assert ring_thumb(frame, cell_quad(LAT, (11, 7)), P) is None   # off the picture: nothing to compare
    b = ring_thumb(np.full_like(frame, 255), cell_quad(LAT, (2, 1)), P)
    assert changed_share(a, a) == 0.0 and changed_share(a, b) == 1.0
    assert grey_thumb(frame).shape == (100, 150)


class _Board(BoardMixin):
    def __init__(self, roi):
        self.cfg = SimpleNamespace(roi=roi)
        self.past = PastRoi()


def test_beyond_the_play_area():
    b = _Board(roi=(0, 0, 300, 400))
    b.past.readable = {(5, 1), (2, 1)}
    b.past.ext = (0, 0, 360, 400)
    assert b._beyond(LAT, (5, 1))                                  # reaches past x = 300
    assert not b._beyond(LAT, (2, 1))                              # inside after all (lattice refit)
    assert not b._beyond(LAT, (6, 1))                              # not read on this look
    assert b._readable(LAT, (5, 1)) and b._readable(LAT, (2, 1)) and not b._readable(LAT, (6, 1))
    assert b._det_box(LAT, (5, 1)) == (0, 0, 360, 400) and b._det_box(LAT, (2, 1)) == (0, 0, 300, 400)


def test_past_state_is_per_tracker():
    a, b = PastRoi(), PastRoi()
    a.cloth_seen[(1, 1)] = 3.0
    a.opened.add((1, 1))
    assert b.cloth_seen == {} and b.opened == set()
