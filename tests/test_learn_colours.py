"""learn_colours pieces that need no video: blobs no player's colour explains (MeepleDetector.unexplained),
and the learner that turns steady blobs on a player's newest tiles into that player's colour."""
import cv2
import numpy as np

from vision.figure_colour import AGREE, PER_TILE, STEADY, WINDOW, ColourLearner, figure_like, lab_dist, rare
from vision.grid import Lattice
from vision.meeples import DEFAULT_LAB, TOLERANCE, MeepleDetector

P = 60
RED = (110.0, 175.0, 155.0)                                # a red figure, off the built-in red (120,185,160) a little
AMBER = (143.0, 127.0, 186.0)                              # game K's yellow figures


def _bgr(lab):
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[lab]]), cv2.COLOR_LAB2BGR)[0, 0])


def _board(figure_lab, at=(20, 22)):
    """One dull green tile at cell (1, 1) of a 3 x 3 board, a figure-sized block of `figure_lab` on it."""
    bgr = np.zeros((3 * P, 3 * P, 3), np.uint8)
    bgr[...] = (90, 150, 120)
    x, y = at
    cv2.rectangle(bgr, (P + x, P + y), (P + x + 18, P + y + 16), _bgr(figure_lab), -1)
    return bgr


LAT = Lattice(angle=0.0, pitch=float(P), ox=0.0, oy=0.0, M=np.eye(2, 3, dtype=np.float32), size=(3 * P, 3 * P))


def _differs(at=(20, 22)):
    """Cell (1, 1)'s `differs` (32 x 32): the block unlike the art."""
    full = np.zeros((P, P), np.float32)
    x, y = at
    full[max(y, 0):y + 17, max(x, 0):x + 19] = 1.0
    return {(1, 1): cv2.resize(full, (32, 32), interpolation=cv2.INTER_AREA) > 0.5}


def _unexplained(det, bgr, at=(20, 22), explain=None):
    """det.unexplained on cell (1, 1), the block marked as unlike the art."""
    return det.unexplained(bgr, LAT, {(1, 1): (0.0, 0.0)}, _differs(at), explain)


def test_a_blob_no_colour_explains_is_measured():
    got = _unexplained(MeepleDetector(["yellow", "blue"]), _board(AMBER))
    assert len(got) == 1
    cell, u, v, area, lab = got[0]
    assert cell == (1, 1) and 0.4 < u < 0.6 and 0.4 < v < 0.6 and 0.06 < area < 0.13
    assert lab_dist(lab, AMBER) < 3


def test_a_blob_a_colour_explains_is_not():
    assert _unexplained(MeepleDetector(["yellow", "blue"]), _board(DEFAULT_LAB["yellow"])) == []
    assert _unexplained(MeepleDetector(["yellow", "blue"], lab={"yellow": AMBER}), _board(AMBER)) == []


def test_a_blob_at_the_tiles_edge_is_not_a_sample():
    assert _unexplained(MeepleDetector(["yellow", "blue"]), _board(AMBER, at=(-8, 22)), at=(-8, 22)) == []   # on the seam


def _looks(learner, player, cell, lab, pattern, at=(0.5, 0.5)):
    for seen in pattern:
        learner.look(player, cell, [(*at, 0.07, lab)] if seen else [])


def _labs(lr, player, cell):
    return [lab for _, _, lab in lr.samples.get(player, {}).get(cell, [])]


def test_a_steady_blob_is_a_sample_a_flickering_one_is_not():
    lr = ColourLearner()
    _looks(lr, "red", (0, 1), RED, [True, False, False] * (WINDOW // 3))      # a third of the looks
    assert _labs(lr, "red", (0, 1)) == []
    _looks(lr, "red", (0, 2), RED, [True] * STEADY)
    assert len(_labs(lr, "red", (0, 2))) == 1 and lab_dist(_labs(lr, "red", (0, 2))[0], RED) < 1e-6
    _looks(lr, "red", (0, 2), RED, [True] * STEADY)                          # the same spot: one sample
    assert len(_labs(lr, "red", (0, 2))) == 1


def test_a_tile_keeps_samples_of_several_spots():
    lr = ColourLearner()
    for k in range(PER_TILE + 2):
        lr.look("red", (0, 1), [(0.2, 0.2, 0.07, (120.0, 116.0, 154.0)), (0.6, 0.6, 0.07, RED)][: 1 + (k >= 3)])
    for _ in range(STEADY):
        lr.look("red", (0, 1), [(0.2, 0.2, 0.07, (120.0, 116.0, 154.0)), (0.6, 0.6, 0.07, RED)])
    assert len(_labs(lr, "red", (0, 1))) == 2                               # print at a corner does not block the figure


def test_two_tiles_that_agree_teach_the_colour():
    lr = ColourLearner()
    current = {"red": np.float32(DEFAULT_LAB["red"]), "blue": np.float32(DEFAULT_LAB["blue"])}
    far_red = (100.0, 165.0, 150.0)                       # beyond the built-in red's tolerance
    assert lab_dist(far_red, DEFAULT_LAB["red"]) > TOLERANCE["red"]
    _looks(lr, "red", (0, 1), far_red, [True] * STEADY)
    assert lr.learn("red", current, TOLERANCE) is None                     # one tile is not enough
    _looks(lr, "red", (0, 3), np.add(far_red, (4.0, 2.0, -2.0)), [True] * STEADY)
    lab = lr.learn("red", current, TOLERANCE)
    assert lab is not None and lab_dist(lab, far_red) < 5 and "red" in lr.learned
    lr.samples["red"][(0, 5)] = [(0.5, 0.5, np.float64(far_red))]
    assert lr.learn("red", current, TOLERANCE) is None                     # learned once


def test_one_tile_is_not_two():
    lr = ColourLearner()
    _looks(lr, "red", (0, 1), RED, [True] * STEADY, at=(0.3, 0.3))
    _looks(lr, "red", (0, 1), RED, [True] * STEADY, at=(0.7, 0.7))
    assert len(_labs(lr, "red", (0, 1))) == 2 and lr.learn("red", {}, TOLERANCE) is None


def test_what_is_not_learned():
    current = {"red": np.float32(DEFAULT_LAB["red"]), "blue": np.float32(DEFAULT_LAB["blue"])}
    for a, b in [(RED, (140.0, 160.0, 140.0)),                                  # two tiles that disagree
                 (DEFAULT_LAB["blue"], DEFAULT_LAB["blue"]),                    # another player's colour
                 ((170.0, 132.0, 140.0), (170.0, 132.0, 140.0))]:              # beige: print, not a figure
        lr = ColourLearner()
        _looks(lr, "red", (0, 1), a, [True] * STEADY)
        _looks(lr, "red", (0, 3), b, [True] * STEADY)
        assert lr.learn("red", current, TOLERANCE) is None
    assert lab_dist(RED, (140.0, 160.0, 140.0)) >= AGREE
    assert not figure_like((170.0, 132.0, 140.0)) and figure_like(AMBER) and figure_like((40.0, 128.0, 128.0))


def test_a_colour_on_many_tiles_is_print_not_figures():
    own = {(0, 1), (0, 2)}
    board = {(0, k): 0.0 for k in range(12)} | {(0, 1): 0.08, (0, 2): 0.07}
    assert rare(board, own)
    assert rare(board | {(0, 5): 0.06, (0, 7): 0.05}, own)                 # two more figures, not yet seen
    assert not rare(board | {(0, k): 0.3 for k in range(3, 12)}, own)       # grass: on every tile
    assert not rare({(0, 1): 0.1, (0, 2): 0.1, (0, 3): 0.2, (0, 4): 0.2, (0, 5): 0.2}, own)


def test_a_rare_check_that_fails_stops_the_learning():
    lr = ColourLearner()
    current = {"blue": np.float32(DEFAULT_LAB["blue"])}
    _looks(lr, "red", (0, 1), RED, [True] * STEADY)
    _looks(lr, "red", (0, 3), RED, [True] * STEADY)
    assert lr.learn("red", current, TOLERANCE, share=lambda lab: {(0, k): 0.3 for k in range(10)}) is None
    assert lr.learn("red", current, TOLERANCE, share=lambda lab: {(0, k): 0.0 for k in range(10)}) is not None


def test_the_share_of_a_tile_in_a_colour():
    det = MeepleDetector(["yellow", "blue"])
    s = det.share(_board(AMBER), LAT, {(1, 1): (0.0, 0.0), (0, 1): (0.0, 0.0)}, AMBER, TOLERANCE["yellow"])
    assert abs(s[(1, 1)] - 19 * 17 / P ** 2) < 0.01 and s[(0, 1)] == 0.0


def test_only_the_colours_that_work_explain_a_blob():
    lemon = _board(DEFAULT_LAB["yellow"])
    det = MeepleDetector(["yellow", "blue"])
    assert _unexplained(det, lemon) == []
    got = _unexplained(det, lemon, explain=["blue"])                         # yellow finds none of its figures
    assert [c for c, *_ in got] == [(1, 1)]


def test_a_figure_on_a_seam_is_one_sample_not_two():
    lr = ColourLearner()
    _looks(lr, "red", (0, 1), RED, [True] * STEADY)
    _looks(lr, "red", (1, 1), RED, [True] * STEADY)                        # the tile beside it
    assert lr.learn("red", {}, TOLERANCE) is None
    _looks(lr, "red", (3, 1), RED, [True] * STEADY)
    assert lr.learn("red", {}, TOLERANCE) is not None


def test_a_colour_on_another_players_tiles_is_print():
    olive = (113.0, 115.0, 158.0)                                         # K: shaded grass, on both players' tiles
    lr = ColourLearner()
    _looks(lr, "red", (0, 2), olive, [True] * STEADY)
    _looks(lr, "red", (3, 2), np.add(olive, (6.0, -1.0, 1.0)), [True] * STEADY)
    _looks(lr, "blue", (0, -1), (121.0, 111.0, 168.0), [True] * STEADY)
    assert lr.learn("red", {}, TOLERANCE) is None
    lr.samples["blue"] = {}
    assert lr.learn("red", {}, TOLERANCE) is not None
