"""meeple_fixes pieces that need no video: the arm test on the visible part of a tile, and the
second chance for a side-lit yellow figure (a strip of proper yellow beside a washed-out face)."""
import cv2
import numpy as np

from vision.grid import Lattice
from vision.meeples import SHADE_MIN_AREA, MeepleDetector, paste, shaded_mask
from vision.tracking.meeples import unlike_art

P = 60


def test_paste_clips_to_the_destination():
    dst = np.zeros((5, 6), np.uint8)
    src = np.arange(1, 10, dtype=np.uint8).reshape(3, 3)
    paste(dst, src, 4, 3)                                  # hangs over the right and bottom edges
    assert dst[3:, 4:].tolist() == [[1, 2], [4, 5]] and dst.sum() == 12
    dst[:] = 0
    paste(dst, src, -1, -2)                                # over the left and top edges
    assert dst[:1, :2].tolist() == [[8, 9]] and dst.sum() == 17
    dst[:] = 0
    paste(dst, src, 1, 1)                                  # wholly inside: a plain copy
    assert (dst[1:4, 1:4] == src).all()
    paste(dst, src, 10, 10)                                # wholly outside: nothing
    assert dst.sum() == src.sum()


def test_detector_gates_a_tile_cut_by_the_picture_edge():
    """A tile hanging out of the bottom of the picture: its `differs` gate used to be skipped,
    so print (here: yellow art the gate marks as the tile's own) passed as a figure."""
    hsv = np.zeros((int(1.7 * P), 3 * P, 3), np.uint8)
    hsv[...] = (115, 190, 120)
    hsv[P:, P:2 * P] = (42, 125, 190)                      # the tile, its bottom 30 % out of the picture
    hsv[int(1.2 * P):int(1.6 * P), int(1.3 * P):int(1.7 * P)] = (28, 200, 235)   # yellow print on it
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    lat = Lattice(angle=0.0, pitch=float(P), ox=0.0, oy=0.0, M=np.eye(2, 3, dtype=np.float32), size=(3 * P, int(1.7 * P)))
    cells, differs = {(1, 1): (0.0, 0.0)}, {(1, 1): np.zeros((32, 32), bool)}   # all of it is the tile's art
    assert len(MeepleDetector(["yellow"]).detect(bgr, lat, cells, differs)) == 1
    assert MeepleDetector(["yellow"], meeple_fixes=True).detect(bgr, lat, cells, differs) == []


def test_unlike_art_whole_tile():
    res = np.zeros((32, 32), np.float32)
    res[:, :12] = 50.0                                     # 37.5 % strongly unlike: not an arm
    assert not unlike_art(res, None, 0.4)
    res[:, :14] = 50.0                                     # 43.8 %
    assert unlike_art(res, None, 0.4)


def test_unlike_art_judges_the_visible_part_only():
    res = np.zeros((32, 32), np.float32)
    res[20:] = 60.0                                        # the bottom 12 rows lie under a banner
    seen = np.ones((32, 32), bool)
    seen[20:] = False
    assert unlike_art(res, None, 0.3)                      # whole face: the banner looks like an arm
    assert not unlike_art(res, seen, 0.3)                  # visible part: the tile's own art
    res[:10, :25] = 60.0                                   # something over the visible part as well
    assert unlike_art(res, seen, 0.3)
    assert unlike_art(res, np.zeros((32, 32), bool), 0.3)  # nothing shows: hidden


def _hsv_board(figure=True):
    """3 x 3 tiles of cloth with one grass tile in the middle; on it a figure lit from the side:
    a strip of proper yellow (hue 28, S 200, V 235) beside a washed-out face (hue 34, S 125, V 255)."""
    hsv = np.zeros((3 * P, 3 * P, 3), np.uint8)
    hsv[...] = (115, 190, 120)                             # blue cloth
    hsv[P:2 * P, P:2 * P] = (42, 125, 190)                 # grass
    if figure:
        y0, y1 = int(1.35 * P), int(1.62 * P)
        hsv[y0:y1, int(1.33 * P):int(1.48 * P)] = (28, 200, 235)
        hsv[y0:y1, int(1.48 * P):int(1.55 * P)] = (34, 125, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _lat():
    return Lattice(angle=0.0, pitch=float(P), ox=0.0, oy=0.0, M=np.eye(2, 3, dtype=np.float32), size=(3 * P, 3 * P))


def test_shaded_mask_takes_in_the_pale_face_only_next_to_the_core():
    bgr = _hsv_board()
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    det = MeepleDetector(["yellow"])
    strict = det._mask(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32), "yellow", hsv)
    grown = shaded_mask(strict, hsv, L, P)
    assert strict.sum() / P ** 2 < 0.05                    # the strict test alone: too small for yellow
    assert grown.sum() > 1.3 * strict.sum()                # the pale face joins it
    assert not grown[P:2 * P, P:2 * P][:, :int(0.3 * P)].any()   # grass is never taken in
    lone = np.zeros_like(strict)                           # no core: the pale face alone is not yellow
    assert shaded_mask(lone, hsv, L, P).sum() == 0


def test_detector_second_chance():
    cells = {(1, 1): (0.0, 0.0)}
    plain = MeepleDetector(["yellow"]).detect(_hsv_board(), _lat(), cells)
    assert plain == []
    found = MeepleDetector(["yellow"], meeple_fixes=True).detect(_hsv_board(), _lat(), cells)
    assert len(found) == 1 and found[0].cell == (1, 1) and found[0].area >= SHADE_MIN_AREA
    assert MeepleDetector(["yellow"], meeple_fixes=True).detect(_hsv_board(figure=False), _lat(), cells) == []
