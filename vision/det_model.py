"""Small CenterNet-style tile detector (plain PyTorch).

Input: the play area at HALF camera resolution (a tile is ~30 px), RGB scaled to [-1, 1].
Output at stride 4 (a tile is ~7.5 output cells, so neighbouring centres are 7-8 cells apart):

    heat   1 ch   tile-centre heatmap (logit)
    off    2 ch   sub-cell offset of the centre, in output cells, 0..1
    ang    2 ch   cos 4θ, sin 4θ  (θ = direction of the tile's x edge in the image; 90° periodic)
    size   1 ch   log(tile side / 32 input px)

Backbone: four strided stages (stride 2, 4, 8, 16) and a two-step top-down path back to
stride 4 with lateral 1x1 connections (a tiny FPN).  The stride-16 stage sees ~150 input
px, i.e. a tile with its neighbours, which is the context needed to tell a tile from a hand.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STRIDE = 4
SIZE_REF = 32.0


def cbr(cin: int, cout: int, stride: int = 1, dil: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=dil, dilation=dil, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class TileDet(nn.Module):
    def __init__(self, w: int = 24):
        super().__init__()
        c1, c2, c3, c4 = w, 2 * w, 4 * w, 6 * w
        self.s1 = nn.Sequential(cbr(3, c1, 2), cbr(c1, c1))                       # /2
        self.s2 = nn.Sequential(cbr(c1, c2, 2), cbr(c2, c2))                      # /4
        self.s3 = nn.Sequential(cbr(c2, c3, 2), cbr(c3, c3), cbr(c3, c3))         # /8
        self.s4 = nn.Sequential(cbr(c3, c4, 2), cbr(c4, c4), cbr(c4, c4, dil=2))  # /16
        f = 64
        self.l4, self.l3, self.l2 = nn.Conv2d(c4, f, 1), nn.Conv2d(c3, f, 1), nn.Conv2d(c2, f, 1)
        self.m3, self.m2 = cbr(f, f), cbr(f, f)

        def head(n: int) -> nn.Sequential:
            return nn.Sequential(cbr(f, f), nn.Conv2d(f, n, 1))
        self.heat, self.off, self.ang, self.size = head(1), head(2), head(2), head(1)
        self.heat[-1].bias.data.fill_(-2.2)                                       # prior p ~ 0.1

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x2 = self.s2(self.s1(x))
        x3 = self.s3(x2)
        x4 = self.s4(x3)
        p = self.l4(x4)
        p = self.m3(self.l3(x3) + F.interpolate(p, size=x3.shape[-2:], mode="nearest"))
        p = self.m2(self.l2(x2) + F.interpolate(p, size=x2.shape[-2:], mode="nearest"))
        return {"heat": self.heat(p), "off": torch.sigmoid(self.off(p)), "ang": self.ang(p), "size": self.size(p)}


def to_input(img_bgr: np.ndarray) -> torch.Tensor:
    """(H, W, 3) or (N, H, W, 3) uint8 BGR -> (N, 3, H, W) float RGB in [-1, 1]."""
    a = img_bgr[None] if img_bgr.ndim == 3 else img_bgr
    x = torch.from_numpy(np.ascontiguousarray(a[..., ::-1])).float().permute(0, 3, 1, 2)
    return (x / 127.5 - 1.0).contiguous()


@torch.no_grad()
def decode(out: dict[str, torch.Tensor], thresh: float = 0.3, k: int = 300) -> list[list[dict]]:
    """Network output -> per image a list of detections {x, y, angle, size, score} in INPUT pixels."""
    heat = torch.sigmoid(out["heat"])
    peak = (heat == F.max_pool2d(heat, 7, 1, 3)) & (heat > thresh)       # 7x7: neighbouring tiles are ~7.5 cells apart
    res = []
    for b in range(heat.shape[0]):
        vs, us = torch.nonzero(peak[b, 0], as_tuple=True)
        sc = heat[b, 0, vs, us]
        if len(sc) > k:
            top = torch.topk(sc, k).indices
            vs, us, sc = vs[top], us[top], sc[top]
        off = out["off"][b, :, vs, us]
        ang = out["ang"][b, :, vs, us]
        size = out["size"][b, 0, vs, us]
        xs = ((us.float() + off[0]) * STRIDE).cpu().numpy()
        ys = ((vs.float() + off[1]) * STRIDE).cpu().numpy()
        th = (torch.atan2(ang[1], ang[0]) / 4).cpu().numpy()
        sz = (torch.exp(size) * SIZE_REF).cpu().numpy()
        sc = sc.cpu().numpy()
        res.append([{"x": float(xs[i]), "y": float(ys[i]), "angle": float(th[i]), "size": float(sz[i]),
                     "score": float(sc[i])} for i in range(len(sc))])
    return res


def n_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


class Detector:
    """Loaded detector for inference on whole play-area images."""

    def __init__(self, path, device: str | None = None):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        self.meta = blob.get("meta", {})
        self.net = TileDet(self.meta.get("width", 24))
        self.net.load_state_dict(blob["state_dict"])
        self.net.eval()
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.net.to(self.device)

    @torch.no_grad()
    def detect_half(self, half_bgr: np.ndarray, thresh: float = 0.3) -> list[dict]:
        """Detections on a half-resolution play-area image (coordinates in that image)."""
        H, W = half_bgr.shape[:2]
        ph, pw = (-H) % 16, (-W) % 16
        img = cv2_pad(half_bgr, ph, pw)
        out = self.net(to_input(img).to(self.device))
        dets = decode(out, thresh)[0]
        return [d for d in dets if d["x"] < W and d["y"] < H]

    def detect(self, roi_bgr: np.ndarray, thresh: float = 0.3) -> list[dict]:
        """Detections on a full-resolution play-area crop, coordinates in that crop."""
        import cv2
        half = cv2.resize(roi_bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        dets = self.detect_half(half, thresh)
        for d in dets:
            d["x"] = 2 * d["x"]
            d["y"] = 2 * d["y"]
            d["size"] *= 2
        return dets


def cv2_pad(img: np.ndarray, ph: int, pw: int) -> np.ndarray:
    if ph == 0 and pw == 0:
        return img
    return np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="edge")
