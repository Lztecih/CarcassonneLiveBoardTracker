"""cut_outside (with meeple_det_box): for a figure colour the table cloth itself passes for (blue on the
blue cloth), a blob most of whose pixels lie outside the tile it is put on is seam or cloth between
tiles, not a figure (I 1420 s, cell (-4,5): a blue blob of 0.036-0.040 of a tile, 80-86 % of it outside
the tile, in the seam to the tile above and past the tile's corner).  Yellow figures do stand on seams
(C (2,4) 1447 s: a knight half over the tile above) and are never cut."""
import cv2
import numpy as np

from vision.grid import Lattice
from vision.meeples import DEFAULT_LAB, MeepleDetector

P = 60
CELLS = {(1, 1): (0.0, 0.0), (1, 0): (0.0, 0.0), (2, 1): (0.0, 0.0)}
CLOTH = np.array((70.0, 130.0, 95.0), np.float32)          # a blue table cloth (Lab)


def _board(rects, colour="blue"):
    lab = np.zeros((4 * P, 4 * P, 3), np.uint8)
    lab[...] = (150, 128, 128)                             # grey tiles: neither colour
    for x0, y0, x1, y1 in rects:
        lab[int(y0 * P):int(y1 * P), int(x0 * P):int(x1 * P)] = DEFAULT_LAB[colour]
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _lat():
    return Lattice(angle=0.0, pitch=float(P), ox=0.0, oy=0.0, M=np.eye(2, 3, dtype=np.float32), size=(4 * P, 4 * P))


def _det(cloth=CLOTH, **kw):
    det = MeepleDetector(["blue", "yellow"], **kw)
    det.table_lab = cloth
    return det


# an L round the top-right corner of (1,1): along the bottom of (1,0), down the left of (2,1), and the
# corner of (1,1) itself - its centre is on (1,1), two thirds of its pixels are not
SEAM = [(1.7, 0.9, 2.0, 1.0), (2.0, 1.0, 2.1, 1.3), (1.85, 1.0, 2.0, 1.15)]


def test_off_the_seam_passes_as_a_figure():
    found = _det().detect(_board(SEAM), _lat(), CELLS)
    assert [(m.cell, m.colour) for m in found] == [((1, 1), "blue")]


def test_on_the_seam_is_cut_and_noted():
    det = _det(cut_outside=True)
    assert det.detect(_board(SEAM), _lat(), CELLS) == []
    assert len(det.cut) == 1 and det.cut[0][:2] == ((1, 1), "blue") and det.cut[0][5] > 0.6


def test_on_a_cloth_unlike_blue_nothing_is_cut():
    det = _det(cloth=np.array((150.0, 128.0, 128.0), np.float32), cut_outside=True)
    assert [m.cell for m in det.detect(_board(SEAM), _lat(), CELLS)] == [(1, 1)] and not det.cut


def test_on_a_yellow_figure_on_a_seam_stays():
    det = _det(cut_outside=True)
    found = det.detect(_board(SEAM, "yellow"), _lat(), CELLS)
    assert [(m.cell, m.colour) for m in found] == [((1, 1), "yellow")] and not det.cut


def test_on_a_figure_on_its_tile_or_leaning_over_its_edge_stays():
    det = _det(cut_outside=True)
    inside = det.detect(_board([(1.3, 1.3, 1.6, 1.55)]), _lat(), CELLS)
    assert [(m.cell, round(m.u, 2)) for m in inside] == [((1, 1), 0.44)]
    leaning = det.detect(_board([(1.75, 1.4, 2.08, 1.65)]), _lat(), CELLS)   # a quarter of it over the edge
    assert [m.cell for m in leaning] == [(1, 1)] and not det.cut
