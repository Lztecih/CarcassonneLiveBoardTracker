"""Read the four edges of a tile directly: city, road or field?

Template matching alone is weak on roads: a road is a 3-pixel pale line and loses to
grass texture.  But edge types are what the rules care about, and they are easy to
read if you look in the right place: a strip just inside each side of the tile.

Colour is reduced to one number per pixel, `t`: how far the pixel has moved from
"field green" toward "city brown" in the (a*, b*) chroma plane (0 = field, 1 = city).
Pale roads land in between.  Pixels far off that line (meeples, table cloth, red
roofs) are treated as missing rather than as evidence.

For one side, with x running along the edge:
    field  -> t is low everywhere
    road   -> t has a narrow bump at the middle, low on both flanks
    city   -> t is high across the whole edge
"""
from __future__ import annotations

import numpy as np

S = 32
DEPTH = (1, 6)            # rows of the strip, counted inward from the tile edge


class ColourModel:
    """Field and city chroma for the current footage, estimated from the board itself."""

    def __init__(self, field_ab=(97.0, 182.0), city_ab=(132.0, 140.0)):
        self.set(field_ab, city_ab)

    field_L = 170.0

    def set(self, field_ab, city_ab) -> None:
        self.field = np.asarray(field_ab, np.float32)
        self.city = np.asarray(city_ab, np.float32)
        axis = self.city - self.field
        self.len = float(np.linalg.norm(axis)) + 1e-6
        self.axis = axis / self.len

    def fit(self, crops: list[np.ndarray], margin: int = 5) -> None:
        """Learn field / city chroma from tile crops.

        `margin` pixels are trimmed from every side first: crops are cut with a border
        for alignment, and early in a game that border is mostly table cloth, which
        must not leak into the estimate.
        """
        inner = [c[margin:-margin, margin:-margin] if c.shape[0] > 2 * margin + 8 else c for c in crops]
        lab = np.concatenate([c.reshape(-1, 3) for c in inner])
        lab = lab[:: max(1, len(lab) // 60000)]
        ab = lab[:, 1:]
        a = ab[:, 0]
        # Field is the greenest big mass: take the lower-a mode.
        lo = np.percentile(a, 30)
        field = np.median(ab[a <= lo + 4], axis=0)
        d = ab - field
        # city = redder and less yellow than grass - but not as far as a blue or grey
        # table cloth, meeples or shadows would be
        far = (d[:, 0] > 22) & (d[:, 0] < 60) & (d[:, 1] < -15) & (d[:, 1] > -60)
        if far.sum() > 200:
            city = np.median(ab[far], axis=0)
        else:
            city = field + np.array([35.0, -32.0])
        self.set(field, city)
        near_field = np.abs(ab - field).sum(axis=1) < 12
        if near_field.sum() > 100:
            self.field_L = float(np.median(lab[near_field, 0]))

    def shield_score(self, win_lab: np.ndarray) -> float:
        """How strongly an SxS tile window shows a shield (coat of arms) somewhere.

        On camera a shield is the only thing on a tile that is both very bright and
        bluish-white: brighter than a road, and far less yellow than walls or grass.
        > ~0.45 means "shield present".
        """
        L, b = win_lab[1:-1, 1:-1, 0], win_lab[1:-1, 1:-1, 2]
        bright = (L - (self.field_L + 35.0)) / 25.0
        bluish = ((self.city[1] - 7.0) - b) / 8.0
        score = np.minimum(bright, bluish).astype(np.float32)
        k = np.ones((3, 3), np.float32) / 9.0
        # 3x3 mean without importing cv2 here
        pad = np.pad(score, 1, mode="edge")
        sm = sum(pad[i:i + score.shape[0], j:j + score.shape[1]] * k[i, j] for i in range(3) for j in range(3))
        return float(np.maximum(sm, np.minimum(score, 1.2) * 0.75).max())

    def t(self, lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(t, valid) for a Lab image; t=0 field, t=1 city."""
        d = lab[..., 1:] - self.field
        along = (d * self.axis).sum(axis=-1)
        perp = np.abs(d[..., 0] * self.axis[1] - d[..., 1] * self.axis[0])
        t = along / self.len
        valid = (perp < 17) & (t > -0.3) & (t < 1.45)
        return t.astype(np.float32), valid


def side_strips(arr: np.ndarray) -> list[np.ndarray]:
    """The inward strip of each side (N, E, S, W), each shaped (depth, S), edge-parallel along axis 1."""
    return [np.rot90(arr, k)[DEPTH[0]:DEPTH[1]] for k in range(4)]


def side_features(t: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per side: [centre, peak, flank_lo, coverage] from an SxS t-map.

    centre   mean t over the middle half of the edge            (high -> city)
    peak     height of a NARROW bump near the middle: the bump top minus the higher
             of the two shoulders 4-7 px either side            (high -> road)
    flank_lo the lower of the two flank levels                  (high -> city)
    """
    out = np.zeros((4, 4), np.float32)
    for s, (ts, vs) in enumerate(zip(side_strips(t), side_strips(valid))):
        w = vs.astype(np.float32)
        n = w.sum(axis=0)
        g = np.where(n > 0, (ts * w).sum(axis=0) / np.maximum(n, 1), np.nan)   # profile along the edge
        ok = ~np.isnan(g)
        if ok.sum() < 12 or ok[10:22].sum() < 5:
            continue
        gf = np.where(ok, g, np.nanmedian(g))
        sm = np.convolve(gf, np.ones(3) / 3, mode="same")
        p = 11 + int(np.argmax(sm[11:21]))
        left = float(sm[max(p - 8, 0):p - 3].min())
        right = float(sm[p + 4:min(p + 9, S)].min())
        peak = float(sm[p]) - max(left, right)
        centre = float(np.nanmean(g[8:24]))
        fl, fr = g[2:9], g[23:30]
        fl = float(np.nanmedian(fl)) if (~np.isnan(fl)).sum() >= 3 else centre
        fr = float(np.nanmedian(fr)) if (~np.isnan(fr)).sum() >= 3 else centre
        out[s] = (centre, peak, min(fl, fr), ok.mean())
    return out


def edge_costs(feat: np.ndarray) -> np.ndarray:
    """(4 sides, 3 types [C, R, F]) cost table from side features.  0 = perfectly typical."""
    centre, peak, flank, cov = feat[:, 0], feat[:, 1], feat[:, 2], feat[:, 3]
    city = (np.maximum(0.8 - centre, 0) / 0.2) ** 2 + (np.maximum(0.45 - flank, 0) / 0.25) ** 2
    road = (np.maximum(0.3 - peak, 0) / 0.1) ** 2 + (np.maximum(flank - 0.15, 0) / 0.15) ** 2 \
        + (np.maximum(centre - 0.55, 0) / 0.15) ** 2
    field = (np.maximum(peak - 0.1, 0) / 0.1) ** 2 + (np.maximum(centre - 0.3, 0) / 0.15) ** 2
    cost = np.minimum(np.stack([city, road, field], axis=1), 16.0)
    cost[cov < 0.4] = 0.0                      # mostly hidden (meeple / hand): no evidence
    return cost.astype(np.float32)
