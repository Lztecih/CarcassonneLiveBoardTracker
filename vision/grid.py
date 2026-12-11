"""Find the tile lattice in a top-down frame.

Tiles never overlap and always sit on a square lattice, so the outline of everything
that is "not table" has edges at multiples of one pitch along two perpendicular
directions.  We estimate, in order:

  1. the table colour (dominant colour in the frame) -> "not table" mask
  2. the lattice angle  (the rotation that makes mask boundaries pile up on few columns/rows)
  3. the pitch          (period of those boundary positions, via a Fourier/Rayleigh score)
  4. the phase          (where the lattice lines sit)

Everything downstream works in the *board frame*: the camera frame rotated so the
lattice is axis-aligned.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Lattice:
    angle: float          # degrees the camera frame is rotated by to become the board frame
    pitch: float          # tile size in board-frame pixels
    ox: float             # x of one vertical lattice line (board frame)
    oy: float             # y of one horizontal lattice line
    M: np.ndarray         # 2x3 affine camera -> board frame
    size: tuple[int, int]  # (w, h) of the board frame
    score: float = 0.0    # 0..1 how well boundaries agree with the lattice

    def cell_xy(self, i: int, j: int) -> tuple[float, float]:
        """Top-left corner of lattice cell (i, j) in board-frame pixels."""
        return self.ox + i * self.pitch, self.oy + j * self.pitch

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        return int(np.floor((x - self.ox) / self.pitch)), int(np.floor((y - self.oy) / self.pitch))

    def to_camera(self, pts: np.ndarray) -> np.ndarray:
        """Board-frame points (N,2) -> camera-frame points."""
        Minv = cv2.invertAffineTransform(self.M)
        pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.transform(pts, Minv).reshape(-1, 2)

    def warp(self, frame: np.ndarray, interp=cv2.INTER_LINEAR) -> np.ndarray:
        return cv2.warpAffine(frame, self.M, self.size, flags=interp, borderMode=cv2.BORDER_REPLICATE)

    def board_turn(self, x: float, y: float, angle: float) -> tuple:
        """A tile seen by the tile detector at camera point (x, y), its x-axis at `angle`
        (radians, camera frame) -> (bx, by, turn): its centre in the board frame and its turn
        there in degrees, folded to -45..45 - the angle TileClassifier.crop_at cuts it upright at."""
        h = self.pitch / 2
        c = np.array([[[x, y], [x + np.cos(angle) * h, y + np.sin(angle) * h]]], np.float32)
        b = cv2.transform(c, self.M).reshape(2, 2)
        turn = float(np.degrees(np.arctan2(b[1, 1] - b[0, 1], b[1, 0] - b[0, 0])))
        return b[0, 0], b[0, 1], (turn + 45.0) % 90.0 - 45.0


TABLE_NEAR = 18.0                                   # colour distance (OpenCV 8-bit Lab) under which a pixel is table
W_LIGHT = 0.35                                      # weight of lightness in it: shading on the cloth is still table
# A pale table (game K: white, Lab 193,125,128; the broadcast's cloth is dark blue, 63,153,76).
#  - A hand's shadow takes it down to L 100-140, far more than W_LIGHT allows, and the shadow was
#    taken for a thing lying on the table: 5-18 % of K's bare table, in blobs that reach the border
#    like an arm, so tiles laid under them were not seen for minutes.  A shadow may take the table
#    down by SHADOW_SHARE of its own lightness (bare table still called a thing: 2-8 %).  On a
#    table darker than L 109 that is less than W_LIGHT already allows, and nothing changes.
#  - A table with no colour of its own has none where it is lit: unshadowed, 99 % of K's bare
#    table lies within 8 of its chroma, while a pale city tile under glare lies 9-19 away at
#    nearly the table's lightness and was called table (K turn 53: 64 % of its face, over the
#    35 % at which a cell is refused as bare).  So the chroma allowed where the table is lit is
#    CHROMA_SHARE of the table's own chroma, at least CHROMA_FLOOR, and it opens to TABLE_NEAR
#    with the depth of shadow (SHADOW_FROM..SHADOW_FULL darker), where K's shadows turn bluish
#    by up to 12-17.  On a cloth with chroma over 45 (the broadcast's: 58) nothing changes.
SHADOW_SHARE = 0.47
CHROMA_SHARE = 0.4
CHROMA_FLOOR = 8.0
SHADOW_FROM, SHADOW_FULL = 10.0, 60.0


def table_like(lab: np.ndarray, colour: np.ndarray) -> np.ndarray:
    """Which pixels of an OpenCV 8-bit Lab image (float32, h x w x 3) could be the table of this
    colour, lit or shaded?  Bool, h x w."""
    c = np.asarray(colour, np.float32)
    w_dark = min(W_LIGHT, TABLE_NEAR / max(SHADOW_SHARE * float(c[0]), 1e-6))
    lit = float(np.clip(CHROMA_SHARE * np.hypot(c[1] - 128.0, c[2] - 128.0), CHROMA_FLOOR, TABLE_NEAR))
    d = lab - c
    if w_dark >= W_LIGHT and lit >= TABLE_NEAR:      # a dark, coloured cloth: one distance for all
        return ((d * np.array([W_LIGHT, 1.0, 1.0], np.float32)) ** 2).sum(axis=2) < TABLE_NEAR ** 2
    dl = d[..., 0]
    shade = np.clip((-dl - SHADOW_FROM) / (SHADOW_FULL - SHADOW_FROM), 0.0, 1.0)
    allowed = lit + (TABLE_NEAR - lit) * shade      # chroma distance allowed at this depth of shadow
    light = dl * np.where(dl < 0, w_dark, W_LIGHT)
    return light ** 2 + (d[..., 1] ** 2 + d[..., 2] ** 2) * (TABLE_NEAR / allowed) ** 2 < TABLE_NEAR ** 2


def table_mask(frame_bgr: np.ndarray, roi: tuple[int, int, int, int] | None = None,
               colour: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (is_table uint8 mask, table colour in Lab).

    The table is taken to be the dominant colour inside the region of interest
    (pass `colour` from an earlier call to skip that estimate).  Lightness is
    down-weighted so shadows on the cloth still count as table (table_like).  Only
    the region of interest is computed; everything outside it is reported as table.
    """
    H, W = frame_bgr.shape[:2]
    x0, y0, x1, y1 = roi or (0, 0, W, H)
    sub = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    w = np.array([0.35, 1.0, 1.0], np.float32)
    if colour is None:
        samp = sub[::4, ::4].reshape(-1, 3)
        q = (samp // np.array([32, 8, 8], np.float32)).astype(np.int32)
        keys = q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2]
        vals, counts = np.unique(keys, return_counts=True)
        c0 = np.median(samp[keys == vals[np.argmax(counts)]], axis=0)
        for _ in range(2):
            near = np.sqrt((((samp - c0) * w) ** 2).sum(axis=1)) < 16
            if near.sum() > 100:
                c0 = np.median(samp[near], axis=0)
    else:
        c0 = np.asarray(colour, np.float32)
    mask = np.ones((H, W), np.uint8)
    mask[y0:y1, x0:x1] = table_like(sub, c0)
    return mask, c0


def tile_colour_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Pixels that look like tile face: field green or city orange/brown.

    Used to keep hands, sleeves, score boards and tile backs out of the lattice fit.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (h > 28) & (h < 60) & (s > 80) & (v > 70)
    return green.astype(np.uint8)


def _boundary_profiles(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = mask.astype(np.int16)
    bx = np.abs(np.diff(m, axis=1)).sum(axis=0).astype(np.float64)
    by = np.abs(np.diff(m, axis=0)).sum(axis=1).astype(np.float64)
    return bx, by


def _rotate(mask: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = mask.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST), M


def _period(bx: np.ndarray, by: np.ndarray, pmin: float, pmax: float) -> tuple[float, float, float, float]:
    """Best lattice period for two boundary histograms -> (pitch, ox, oy, score)."""
    xs, ys = np.arange(len(bx)), np.arange(len(by))
    tot = bx.sum() + by.sum() + 1e-9
    ps = np.arange(pmin, pmax, 0.25)
    fx = np.abs((bx[None, :] * np.exp(2j * np.pi * xs[None, :] / ps[:, None])).sum(axis=1))
    fy = np.abs((by[None, :] * np.exp(2j * np.pi * ys[None, :] / ps[:, None])).sum(axis=1))
    r = (fx + fy) / tot
    # Sub-harmonics (pitch/2, pitch/3 ...) score just as high as the true pitch,
    # super-harmonics do not: take the LARGEST period that is close to the best.
    good = np.where(r >= 0.82 * r.max())[0]
    k = good[-1]
    # climb to the local maximum around k
    while k + 1 < len(r) and r[k + 1] > r[k]:
        k += 1
    while k > 0 and r[k - 1] > r[k]:
        k -= 1
    p = ps[k]
    ox = (np.angle((bx * np.exp(2j * np.pi * xs / p)).sum()) / (2 * np.pi) * p) % p
    oy = (np.angle((by * np.exp(2j * np.pi * ys / p)).sum()) / (2 * np.pi) * p) % p
    return float(p), float(ox), float(oy), float(r[k])


def fit_lattice(frame_bgr: np.ndarray, roi: tuple[int, int, int, int] | None = None,
                pitch_range: tuple[float, float] = (24, 200),
                angle_range: float = 20.0, prior: Lattice | None = None,
                mask: np.ndarray | None = None, tight: bool = False) -> Lattice | None:
    """Estimate the tile lattice.

    prior  a previous fit; narrows the search (and narrows it a lot with tight=True)
    mask   optional ready-made "this is tile" mask (full frame, 0/1).  The tracker
           passes the outline of everything lying on the table as an island, which
           gives exact tile edges; without it, field-green pixels are used.
    """
    h, w = frame_bgr.shape[:2]
    if mask is None:
        is_table, _ = table_mask(frame_bgr, roi)
        tile = ((1 - is_table) & tile_colour_mask(frame_bgr)).astype(np.uint8)
        if roi is not None:
            keep = np.zeros_like(tile)
            keep[roi[1]:roi[3], roi[0]:roi[2]] = 1
            tile &= keep
    else:
        tile = (mask > 0).astype(np.uint8)
    # Close small holes (roads, city specks, meeples) so only tile outlines remain.
    tile = cv2.morphologyEx(tile, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    tile = cv2.morphologyEx(tile, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if tile.sum() < 400:
        return None

    ys, xs = np.nonzero(tile)
    pad = 12
    small = np.ascontiguousarray(tile[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad])

    def sharpness(a: float) -> float:
        # how sharply boundaries pile up does not depend on where we rotate about,
        # so search on the mask's bounding box and rotate the full frame only once
        rot, _ = _rotate(small, a)
        bx, by = _boundary_profiles(rot)
        return float((bx ** 2).sum() + (by ** 2).sum())

    if prior is not None and tight:
        centre, span, step = prior.angle, 0.4, 0.2
    elif prior is not None:
        centre, span, step = prior.angle, 1.5, 0.25
    else:
        centre, span, step = 0.0, angle_range, 1.0
    angles = np.arange(centre - span, centre + span + 1e-6, step)
    best = max(angles, key=sharpness)
    for step in (0.25, 0.05):
        fine = np.arange(best - 4 * step, best + 4 * step + 1e-6, step)
        best = max(fine, key=sharpness)

    rot, M = _rotate(tile, best)
    bx, by = _boundary_profiles(rot)
    if prior is not None and tight:
        pmin, pmax = prior.pitch * 0.988, prior.pitch * 1.012
    elif prior is not None:
        pmin, pmax = prior.pitch * 0.94, prior.pitch * 1.06
    else:
        pmin, pmax = pitch_range
    p, ox, oy, score = _period(bx, by, pmin, pmax)
    return Lattice(angle=float(best), pitch=p, ox=ox, oy=oy, M=M, size=(w, h), score=score)


def tile_coloured(hsv: np.ndarray, is_table: np.ndarray) -> np.ndarray:
    """Pixels (OpenCV HSV, with their 0/1 table_mask values) that look like a tile face.

    Tile face = field green or city orange/brown; never table colour.  Pale pixels are
    deliberately NOT counted: roads and walls are pale, but so are face-down tile backs.
    """
    hh, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (is_table == 0) & (hh > 5) & (hh < 60) & (s > 60) & (v > 70)


def occupancy(lat: Lattice, frame_bgr: np.ndarray, roi: tuple[int, int, int, int] | None = None,
              min_fill: float = 0.5, is_table: np.ndarray | None = None) -> dict[tuple[int, int], float]:
    """Lattice cells that hold something tile-coloured -> fill fraction (0..1)."""
    if is_table is None:
        is_table, _ = table_mask(frame_bgr, roi)
    tileish = tile_coloured(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV), is_table)
    m = tileish.astype(np.uint8)
    if roi is not None:
        keep = np.zeros_like(m)
        keep[roi[1]:roi[3], roi[0]:roi[2]] = 1
        m &= keep
    mw = lat.warp(m * 255, cv2.INTER_NEAREST) > 127
    integral = cv2.integral(mw.astype(np.uint8))
    H, W = mw.shape
    out = {}
    p = lat.pitch
    i0, j0 = lat.cell_of(0, 0)
    i1, j1 = lat.cell_of(W - 1, H - 1)
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            x, y = lat.cell_xy(i, j)
            xa, ya = int(round(x + 0.15 * p)), int(round(y + 0.15 * p))
            xb, yb = int(round(x + 0.85 * p)), int(round(y + 0.85 * p))
            if xa < 0 or ya < 0 or xb >= W or yb >= H:
                continue
            area = (xb - xa) * (yb - ya)
            fill = (integral[yb, xb] - integral[ya, xb] - integral[yb, xa] + integral[ya, xa]) / area
            if fill >= min_fill:
                out[(i, j)] = float(fill)
    return out


def components(cells: set[tuple[int, int]]) -> list[set[tuple[int, int]]]:
    """4-connected groups of cells, largest first."""
    left, out = set(cells), []
    while left:
        seed = left.pop()
        comp, stack = {seed}, [seed]
        while stack:
            i, j = stack.pop()
            for n in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if n in left:
                    left.remove(n)
                    comp.add(n)
                    stack.append(n)
        out.append(comp)
    return sorted(out, key=len, reverse=True)
