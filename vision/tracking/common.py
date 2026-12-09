"""Constants and small helpers shared by the tracker's parts."""
import cv2
import numpy as np

from ..classify import CAND_INDEX

NEIGH = ((0, -1), (1, 0), (0, 1), (-1, 0))
SEAT_DIR = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}
D_CANDS = [CAND_INDEX[("D", r)] for r in range(4)]
CLOCK_SIDE = {"north": "a", "west": "a", "south": "b", "east": "b"}   # display a = top / left (vision.clock)
MOTION_GREY = 14                                   # grey-level change of a thumbnail pixel that counts as movement


def grey_thumb(bgr: np.ndarray) -> np.ndarray:
    """1/4-scale blurred grey picture: what movement is judged on (sensor noise and
    compression blocks average out)."""
    small = cv2.cvtColor(cv2.resize(bgr, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(small, (5, 5), 0)


def changed_px(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pixels of two grey_thumb pictures that differ by more than MOTION_GREY."""
    return cv2.absdiff(a, b) > MOTION_GREY


def changed_share(a: np.ndarray, b: np.ndarray) -> float:
    """Share of the pixels of two grey_thumb pictures that changed."""
    return float(changed_px(a, b).mean())
