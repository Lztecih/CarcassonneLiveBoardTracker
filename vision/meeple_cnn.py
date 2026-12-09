"""A small CNN that reads a meeple's pose (standing / lying) from a crop round its blob.

The classical detector (vision/meeples.py) still finds the figures; this only replaces the
silhouette test (`MeepleDetector.pose`) when `TrackerConfig.meeple_cnn` is on.  Input: the
board-frame patch centred on the blob's centroid, one tile wide, resized to SIDE x SIDE
(then the central CROP x CROP is fed to the net).  Output: P(lying).

Trained by vision/train_meeple_cnn.py on figures of the keyed games other than G, H and I
(labels: the key's pose, or its feature type through the table's convention lying =
farmer); G and H are the validation games.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models/meeple_cnn.pt"
SIDE = 48            # one tile -> SIDE px
CROP = 40            # central part fed to the net (0.83 tile)


def build_net():
    import torch.nn as nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
    return nn.Sequential(blk(3, 16), nn.MaxPool2d(2), blk(16, 32), nn.MaxPool2d(2), blk(32, 48),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(48, 2))


def board_patch(board_bgr: np.ndarray, cx: float, cy: float, pitch: float) -> np.ndarray:
    """SIDE x SIDE patch of the board image centred on (cx, cy), one tile wide."""
    s = SIDE / pitch
    M = np.array([[s, 0.0, SIDE / 2 - s * cx], [0.0, s, SIDE / 2 - s * cy]], np.float32)
    return cv2.warpAffine(board_bgr, M, (SIDE, SIDE), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)


def to_tensor_batch(patches: np.ndarray):
    """(n, SIDE, SIDE, 3) uint8 BGR -> normalised (n, 3, CROP, CROP) float tensor (central crop)."""
    import torch
    o = (SIDE - CROP) // 2
    x = patches[:, o:o + CROP, o:o + CROP, ::-1].astype(np.float32) / 255.0
    x = (x - 0.5) / 0.25
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


class MeeplePoseCNN:
    def __init__(self, path: str | Path | None = None):
        import torch
        self.torch = torch
        torch.set_num_threads(1)
        self.net = build_net()
        self.net.load_state_dict(torch.load(str(path or MODEL_PATH), map_location="cpu", weights_only=True))
        self.net.eval()

    def p_lying(self, patches: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            lo = self.net(to_tensor_batch(np.asarray(patches)))
            return self.torch.softmax(lo, 1)[:, 1].numpy()

    def read(self, board_bgr: np.ndarray, cx: float, cy: float, pitch: float) -> float:
        """P(lying) of the figure whose blob is centred on (cx, cy) in the board image."""
        return float(self.p_lying(board_patch(board_bgr, cx, cy, pitch)[None])[0])
