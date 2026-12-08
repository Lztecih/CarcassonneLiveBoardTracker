"""Small CNN that maps a 64x64 BGR tile patch to the 79 (type, rotation) candidates.

Kept deliberately small (a strided stem and three conv blocks, ~0.3 M parameters) so it runs on a laptop
CPU in about a millisecond per tile.  Imports torch: everything else in vision/ only
imports this module behind a try/except, so the system still runs without torch.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLASSES = 79                     # len(vision.classify.CANDS): distinct (type, rotation) pairs
P = 64


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class TileNet(nn.Module):
    """stem (stride 2) -> three conv blocks with pooling -> 2x2 average pool -> linear.

    The stride-2 stem keeps CPU cost low (~50 M multiply-adds per patch); the 2x2
    final pooling (not global) keeps coarse layout, which rotation needs.
    """

    def __init__(self, width: int = 24, n_classes: int = N_CLASSES):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            nn.Conv2d(3, w, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),   # 32x32
            _block(w, w), nn.MaxPool2d(2),                                                                  # 16x16
            _block(w, 2 * w), nn.MaxPool2d(2),                                                              # 8x8
            _block(2 * w, 4 * w))                                                                           # 8x8
        self.pool = nn.AdaptiveAvgPool2d(2)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(4 * w * 4, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)))


def to_tensor(patches_bgr: np.ndarray) -> torch.Tensor:
    """(N, 64, 64, 3) uint8 BGR -> (N, 3, 64, 64) float in [-1, 1]."""
    x = torch.from_numpy(np.ascontiguousarray(patches_bgr)).float().permute(0, 3, 1, 2)
    return x / 127.5 - 1.0


class CnnScorer:
    """Loaded model for inference: patch(es) -> negative log-probability per candidate."""

    def __init__(self, path: str | Path, threads: int = 2):
        path = Path(path)
        blob = torch.load(path, map_location="cpu", weights_only=False)
        self.meta = blob.get("meta", {})
        side = path.with_suffix(".json")
        if side.exists():
            self.meta = {**self.meta, **json.loads(side.read_text())}
        self.net = TileNet(width=self.meta.get("width", 24))
        self.net.load_state_dict(blob["state_dict"])
        self.net.eval()
        self.weight = float(self.meta.get("fusion_weight", 10.0))
        self.cap = float(self.meta.get("fusion_cap", 15.0))
        if threads:
            torch.set_num_threads(threads)

    @torch.no_grad()
    def nll(self, patches_bgr: np.ndarray) -> np.ndarray:
        single = patches_bgr.ndim == 3
        x = to_tensor(patches_bgr[None] if single else patches_bgr)
        out = -F.log_softmax(self.net(x), dim=1).numpy().astype(np.float32)
        return out[0] if single else out

    def fusion_term(self, patch_bgr: np.ndarray) -> np.ndarray:
        """What gets added to the template classifier's cost vector."""
        return self.weight * np.minimum(self.nll(patch_bgr), self.cap)
