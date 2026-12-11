"""Synthetic tests for vision.scoretrack: a drawn score card (green border, the 50 squares
of the calibrated table painted tan, every fifth dark brown) on white paper and blue
cloth, with blue and yellow markers standing (a bar) or lying (the meeple outline),
turned, shifted and scaled."""
import cv2
import numpy as np
import pytest

from vision import scoretrack as S
from vision.meeples import MEEPLE_OUTLINE

CW, CH = 240, int(round(240 * S.ASPECT))          # card in frame pixels (J: 241 x 345)
FW, FH = 760, 640                                  # frame
ROI = (100, 60, 660, 600)


def _bgr(hsv):
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0])


TAN, DARK, GRASS = _bgr((28, 80, 192)), _bgr((20, 100, 135)), _bgr((40, 130, 150))
YELLOW = _bgr((27, 210, 235))
BLUE = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[84, 129, 104]]]), cv2.COLOR_LAB2BGR)[0, 0])
PAPER, CLOTH, SKIN = (238, 240, 240), (150, 70, 30), (130, 160, 215)


def _card() -> np.ndarray:
    img = np.zeros((CH, CW, 3), np.uint8)
    img[:] = GRASS
    v, u = np.mgrid[0:CH, 0:CW]
    uv = np.stack([(u + 0.5) / CW, (v + 0.5) / CH], -1).reshape(-1, 2)
    d = ((S._metric(uv)[:, None] - S._metric(S._UV)[None]) ** 2).sum(-1)
    sq = S._SQ[np.argmin(d, 1)].reshape(CH, CW)
    track = (uv[:, 0] > 0.04).reshape(CH, CW) & (uv[:, 0] < 0.96).reshape(CH, CW) \
        & (uv[:, 1] > 0.03).reshape(CH, CW) & (uv[:, 1] < 0.97).reshape(CH, CW)
    img[track & (sq % 5 != 0)] = TAN
    img[track & (sq % 5 == 0)] = DARK
    return img


CARD = _card()


def _marker(img, colour, u, v, lying=False, turn=0.0):
    cx, cy = u * CW, v * CH
    if lying:
        poly = MEEPLE_OUTLINE * 26.0
    else:
        poly = np.array([(-11, -6.5), (11, -6.5), (11, 6.5), (-11, 6.5)], np.float32)
    c, s = np.cos(turn), np.sin(turn)
    p = poly @ np.array([[c, s], [-s, c]], np.float32) + (cx, cy)
    cv2.fillPoly(img, [np.round(p).astype(np.int32)], BLUE if colour == "blue" else YELLOW, cv2.LINE_AA)


def square_uv(n, du=0.0, dv=0.0):
    u, v = S.TRACK[n]
    return float(u + du), float(v + dv)


def frame(markers=(), quarter=0, angle=0.0, centre=(380, 330), scale=1.0, cover=None):
    """markers: (colour, square or (u, v), lying).  quarter: card turned by k quarter turns."""
    card = CARD.copy()
    for colour, where, lying in markers:
        u, v = square_uv(where) if isinstance(where, (int, np.integer)) else where
        _marker(card, colour, u, v, lying)
    card = np.ascontiguousarray(np.rot90(card, quarter))
    f = np.zeros((FH, FW, 3), np.uint8)
    f[:] = PAPER
    f[:, :90] = CLOTH
    f[560:, :] = CLOTH
    h, w = card.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[:, 2] += np.array(centre) - (w / 2, h / 2)
    warped = cv2.warpAffine(card, M, (FW, FH), flags=cv2.INTER_LINEAR)
    inside = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (FW, FH), flags=cv2.INTER_LINEAR)
    a = (inside.astype(np.float32) / 255.0)[..., None]
    f = (f * (1 - a) + warped * a).astype(np.uint8)
    if cover is not None:
        cv2.ellipse(f, cover, (160, 210), 20, 0, 360, SKIN, -1)
    return f


def read(img, track=None, n=3):
    track = track or S.ScoreTrack(ROI, ["blue", "yellow"])
    r = None
    for _ in range(n):                  # the pose is read from the third look at a spot on
        r = track.read(img)
    return r


@pytest.mark.parametrize("yb", [(4, 2), (18, 8), (36, 25), (49, 41), (12, 31), (0, 45), (27, 14)])
def test_squares(yb):
    y, b = yb
    r = read(frame([("yellow", y, False), ("blue", b, False)], angle=4.0, centre=(372, 336)))
    assert r == {"yellow": {"square": y, "lying": False}, "blue": {"square": b, "lying": False}}


@pytest.mark.parametrize("quarter", [0, 1, 2, 3])
def test_four_orientations(quarter):
    r = read(frame([("yellow", 7, False), ("blue", 33, False)], quarter=quarter, angle=-3.0))
    assert r["yellow"] == {"square": 7, "lying": False}
    assert r["blue"] == {"square": 33, "lying": False}


def test_turned_scaled_shifted():
    r = read(frame([("yellow", 20, False), ("blue", 46, False)], angle=9.0, scale=0.85, centre=(330, 300)))
    assert r["yellow"]["square"] == 20 and r["blue"]["square"] == 46


def test_both_on_one_square():
    r = read(frame([("yellow", (0.86, 0.12), False), ("blue", (0.74, 0.10), False)]))
    assert r["yellow"]["square"] == 0 and r["blue"]["square"] == 0
    u, v = S.TRACK[3]
    r = read(frame([("yellow", (u + 0.045, v), False), ("blue", (u - 0.045, v), False)]))
    assert r["yellow"]["square"] == 3 and r["blue"]["square"] == 3


def test_lying_and_standing():
    r = read(frame([("yellow", 12, True), ("blue", 29, False)]))
    assert r["yellow"] == {"square": 12, "lying": True}
    assert r["blue"] == {"square": 29, "lying": False}
    r = read(frame([("yellow", 5, False), ("blue", 5 + 1, True)], quarter=2))
    assert r["yellow"] == {"square": 5, "lying": False}
    assert r["blue"] == {"square": 6, "lying": True}


def test_just_moved_is_not_read_yet():
    t = S.ScoreTrack(ROI, ["blue", "yellow"])
    img = frame([("yellow", 9, False), ("blue", 40, False)])
    assert t.read(img)["yellow"] is None            # first look at the spot: the pose is not judged yet
    assert read(img, t, n=2)["yellow"] == {"square": 9, "lying": False}


def test_covered_card_and_missing_marker():
    r = read(frame([("yellow", 9, False), ("blue", 40, False)], cover=(380, 330)))
    assert r == {"blue": None, "yellow": None}
    r = read(frame([("yellow", 9, False)]))
    assert r["blue"] is None and r["yellow"]["square"] == 9


def test_between_squares_is_not_read():
    (u2, v2), (u3, v3) = S.TRACK[2], S.TRACK[3]
    r = read(frame([("yellow", ((u2 + u3) / 2, (v2 + v3) / 2), False), ("blue", 44, False)]))
    assert r["yellow"] is None and r["blue"]["square"] == 44


def test_card_cut_by_the_box_is_not_found():
    t = S.ScoreTrack((300, 60, 660, 600), ["blue", "yellow"])     # left edge through the card
    assert read(frame([("yellow", 9, False)]), t) == {"blue": None, "yellow": None}
    assert not t.board_found()


def test_follows_a_moved_card():
    t = S.ScoreTrack(ROI, ["blue", "yellow"])
    assert read(frame([("yellow", 16, False), ("blue", 1, False)]), t)["yellow"]["square"] == 16
    r = read(frame([("yellow", 16, False), ("blue", 1, False)], centre=(420, 350), angle=5.0), t)
    assert r["yellow"]["square"] == 16 and r["blue"]["square"] == 1


def test_no_card():
    f = np.zeros((FH, FW, 3), np.uint8)
    f[:] = PAPER
    assert read(f) == {"blue": None, "yellow": None}
