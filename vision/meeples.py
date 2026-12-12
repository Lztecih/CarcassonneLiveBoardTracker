"""Find meeples on the board and say where on their tile they stand.

A meeple is a solid blob of one player colour sitting on a tile.  Detection is done
on the whole board at camera resolution (a meeple may straddle two tiles), then each
blob is attached to the tile under its centre and expressed as (u, v) inside that
tile so the rules engine can decide which feature it claims.

Seen from above, a STANDING meeple is a compact rounded bar (its top), while a meeple
LYING DOWN shows the full figure: a squarer outline with gaps between arms and legs.
Most groups lay farmers down, so the pose is a strong hint for "this one is on the
field".  `lying` (from the blob's aspect ratio) is the old crude reading; `pose()`
reads the silhouette properly: the figure is segmented again at 3x the board
resolution and compared, at every rotation, with a meeple outline (head, arms, legs)
and with a bar.  It returns a score (> 0 more like a lying figure) for the caller to
pool over several looks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np

from .grid import Lattice, table_like

# Rough camera-space colours (OpenCV 8-bit Lab) for the six standard meeple colours.  They were
# measured on one broadcast; another camera, or another copy of the game, shows other colours
# (game K: yellow figures at 143,127,186 - darker and more amber).  A footage's own colour is
# given to MeepleDetector as `lab` (tracker: figure_lab, --figure-colour; `python -m vision.meeples`
# prints it from a frame).
DEFAULT_LAB = {
    "yellow": (200.0, 110.0, 194.0),
    "blue": (84.0, 129.0, 104.0),
    "red": (120.0, 185.0, 160.0),
    "green": (95.0, 95.0, 150.0),
    "black": (40.0, 128.0, 128.0),
    "pink": (175.0, 172.0, 122.0),
}
# max chroma distance for a pixel to count as that colour, and weight of lightness
# Blue, measured on games G and H (29 000 pixels of the key's blue figures, taken as the
# blue-hue pixels that differ from the tile's print and are not table cloth): the prototype
# sits at the figure's median colour (G 84,133,100 / H 84,131,101), but shading spreads the
# figure along L 40..129 and b* 86..118 (5th..95th percentile).  At 14 the test kept only
# 54 % (G) / 69 % (H) of the figure - the lit top, brighter and bluer than the prototype,
# was lost (of the lost pixels 55-60 % brighter, 55-67 % bluer; chroma alone puts 55-68 %
# of them out) - the mask became a broken ring, opening shattered it and the blob came out
# at 0.015-0.03 of a tile, under the 0.035 minimum.  At 20 it keeps 85 % / 92 %, blobs come
# out at 0.055-0.099 (yellow figures: 0.067-0.077), and it accepts 0.11 % / 0.04 % of the
# pixels that match the tile print (0.05 % / 0.02 % at 14), which the `differs` gate drops.
TOLERANCE = {"yellow": 10.0, "blue": 20.0, "red": 18.0, "green": 12.0, "black": 14.0, "pink": 16.0}
W_L = 0.12
# Shaded yellow (MeepleDetector._shaded, with meeple_fixes).  The washed-out face of a yellow figure lit
# from the side (G (5,1), 1800-1865 s) measures hue 32-38, S 125-165, L 200-240; grass round
# figures (crops of games a-h, ring 2-5 px out from the strict blob) has hue median 34-36 but
# is darker: the pale test below passes 0.0-0.6 % of those ring pixels.  Only pale pixels
# within SHADE_GROW of the strict core are taken in.
SHADE_HUE = (25.0, 38.0)
SHADE_S = 100.0
SHADE_L = 200.0
SHADE_GROW = 0.07                                  # tile widths (4 px at 60 px a tile)
SHADE_MIN_CORE = 0.015                             # strict-yellow pixels the grown blob must hold (tile areas)
SHADE_MIN_AREA = 0.05                              # the grown blob: yellow's usual minimum
# A figure stands on its tile.  The colour mask is taken on the tile squares grown by 4 % (a figure
# may lean over an edge), and that rim holds what lies between tiles: the dark seam, the cloth past a
# tile's rounded corner.  For a figure of the cloth's own colour (blue on the blue cloth, see
# cloth_coloured) those pass the colour test.  I 1420 s, cell (-4,5): a blue "figure" of 0.036-0.040 of
# a tile, L 53-59, with 80-86 % of its pixels outside the tile, in the seam to the tile above and the
# cloth past the corner beside it; no figure there.  Measured on C and I: of 44 000 looks of held blue
# figures, 99 % have at most 19 % of their pixels outside their tile, and the 18 over half (all in I)
# were seam blobs too (L 52-62, area 0.036-0.050); the 144 looks of unheld blue blobs over half outside
# measure L 53-73, area 0.035-0.060.  A yellow figure does stand on a seam: C (2,4) 1447 s, a knight
# with 44-54 % outside - yellow is not the cloth's colour and is never cut.
OUTSIDE_MAX = 0.5                                  # (cut_outside) share of a blob's pixels outside its tile


def lab_hue(lab) -> float:
    """OpenCV hue (0-180) of a colour given in OpenCV 8-bit Lab."""
    px = np.clip(np.array([[lab]], np.float32), 0, 255).astype(np.uint8)
    return float(cv2.cvtColor(cv2.cvtColor(px, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2HSV)[0, 0, 0])


def paste(dst: np.ndarray, src: np.ndarray, a: int, b: int) -> None:
    """dst[b:, a:] = src, for the part of src that falls inside dst."""
    h, w = src.shape[:2]
    xa, ya, xb, yb = max(a, 0), max(b, 0), min(a + w, dst.shape[1]), min(b + h, dst.shape[0])
    if xa < xb and ya < yb:
        dst[ya:yb, xa:xb] = src[ya - b:yb - b, xa - a:xb - a]


class TileBox(NamedTuple):
    """Where the tile detector found a tile (meeple_det_box): its centre off the centre of
    its lattice cell (board px) and its turn in the board frame (degrees)."""
    dx: float
    dy: float
    angle: float


def tile_frame(lat: Lattice, cell: tuple[int, int], off: tuple) -> tuple[float, float, float, float]:
    """Centre (board px) and turn (cos, sin of the tile's x-axis in the board frame) of the
    tile at `cell` placed by `off`: a TileBox, or (dx, dy) = the lattice cell shifted, not turned."""
    tx, ty = lat.cell_xy(*cell)
    h = lat.pitch / 2
    if not isinstance(off, TileBox):
        return tx + off[0] + h, ty + off[1] + h, 1.0, 0.0
    a = np.radians(off.angle)
    return tx + off.dx + h, ty + off.dy + h, float(np.cos(a)), float(np.sin(a))


def to_tile(x, y, frame: tuple, p: float):
    """Board point(s) -> (u, v) in the tile given by frame (cx, cy, cos, sin): u along its x-axis,
    v along its y-axis, (0.5, 0.5) at its centre, one unit per tile."""
    cx, cy, c, s = frame
    X, Y = x - cx, y - cy
    return (X * c + Y * s) / p + 0.5, (-X * s + Y * c) / p + 0.5


def from_tile(u, v, frame: tuple, p: float):
    """(u, v) in the tile given by frame -> board point(s): the inverse of to_tile."""
    cx, cy, c, s = frame
    return cx + ((u - 0.5) * c - (v - 0.5) * s) * p, cy + ((u - 0.5) * s + (v - 0.5) * c) * p


def tile_square(frame: tuple, half: float) -> np.ndarray:
    """Corners (4 x 2) of the square of half-side `half`, centred and turned as frame (cx, cy, cos, sin)."""
    cx, cy, c, s = frame
    return np.array([[-half, -half], [half, -half], [half, half], [-half, half]]) @ np.array([[c, s], [-s, c]]) + (cx, cy)


def paste_turned(dst: np.ndarray, src: np.ndarray, cx: float, cy: float, c: float, s: float, scale: float) -> None:
    """dst = src turned by (c, s) and scaled, centred on (cx, cy) of dst; only the pixels the turned
    square covers are written (src pixel centres at index + 0.5)."""
    h, w = src.shape[:2]
    A = np.array([[c * scale, -s * scale, 0.0], [s * scale, c * scale, 0.0]], np.float64)
    A[:, 2] = np.array([cx, cy]) - A[:, :2] @ np.array([w / 2.0, h / 2.0])
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float64) @ A.T
    xa, ya = int(np.floor(corners[:, 0].min())), int(np.floor(corners[:, 1].min()))
    xb, yb = int(np.ceil(corners[:, 0].max())), int(np.ceil(corners[:, 1].max()))
    xa, ya, xb, yb = max(xa, 0), max(ya, 0), min(xb, dst.shape[1]), min(yb, dst.shape[0])
    if xa >= xb or ya >= yb:
        return
    B = A.copy()
    B[:, 2] -= (xa, ya)
    # dst pixel centre (x + 0.5) <- src pixel centre: shift by half a pixel on both sides
    B[:, 2] += B[:, :2] @ np.array([0.5, 0.5]) - 0.5
    size = (xb - xa, yb - ya)
    out = cv2.warpAffine(src.astype(np.uint8), B, size, flags=cv2.INTER_NEAREST, borderValue=0)
    valid = cv2.warpAffine(np.ones((h, w), np.uint8), B, size, flags=cv2.INTER_NEAREST, borderValue=0) > 0
    sub = dst[ya:yb, xa:xb]
    sub[valid] = out[valid]


def _clean(mask: np.ndarray, gate: np.ndarray | None) -> np.ndarray:
    """A colour mask gated by `differs` (None: no gate), opened and closed (specks, pinholes)."""
    if gate is not None:
        mask = mask & gate
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def shaded_mask(strict: np.ndarray, hsv: np.ndarray, L: np.ndarray, pitch: float) -> np.ndarray:
    """The strict yellow mask plus the pale (washed-out) yellow pixels within SHADE_GROW of it."""
    h, s_ = hsv[..., 0], hsv[..., 1]
    pale = (h > SHADE_HUE[0]) & (h < SHADE_HUE[1]) & (s_ > SHADE_S) & (L > SHADE_L)
    r = max(1, int(round(SHADE_GROW * pitch)))
    near = cv2.dilate(strict, np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    return strict | (pale & near).astype(np.uint8)


@dataclass
class Meeple:
    cell: tuple[int, int]     # lattice cell
    colour: str
    u: float                  # position inside the tile, 0..1 rightwards
    v: float                  # 0..1 downwards
    lying: bool
    area: float               # blob area as a fraction of one tile
    box: tuple[float, float, float, float]   # x, y, w, h in board-frame pixels
    pts: np.ndarray | None = None             # the blob's pixels as (u, v) in its tile (the footprint)
    pbox: tuple | None = None                 # board-frame patch round the figure, for pose()
    keep: np.ndarray | None = None            # board / not-table pixels of that patch
    inside: np.ndarray | None = None          # board pixels of that patch (tile cells, slightly grown)
    centre: tuple[float, float] | None = None # the blob's centroid in board-frame pixels (pose CNN crop)
    hue: float | None = None                  # median OpenCV hue (0-180) of the blob's pixels


# A meeple's outline seen from straight above when it lies on its back (unit box, y
# down): head, two arms, two legs.  A standing one shows its top: a bar.
MEEPLE_OUTLINE = np.array([(0.40, 0.02), (0.60, 0.02), (0.67, 0.12), (0.64, 0.26), (0.93, 0.34), (1.0, 0.45),
                           (0.94, 0.53), (0.70, 0.52), (0.88, 0.98), (0.58, 0.98), (0.50, 0.80), (0.42, 0.98),
                           (0.12, 0.98), (0.30, 0.52), (0.06, 0.53), (0.0, 0.45), (0.07, 0.34), (0.36, 0.26),
                           (0.33, 0.12)], np.float32)
MEEPLE_OUTLINE -= MEEPLE_OUTLINE.mean(0)
BARS = [np.array([(-0.5, -a / 2), (0.5, -a / 2), (0.5, a / 2), (-0.5, a / 2)], np.float32) for a in (1.3, 1.7)]
POSE_UP = 3
_ROT_STAR = np.radians(np.arange(0, 360, 12))
_ROT_BAR = np.radians(np.arange(0, 180, 9))


def _best_iou(mask: np.ndarray, poly: np.ndarray, angles: np.ndarray) -> float:
    """Best overlap (IoU) of `mask` with `poly`, scaled to the same area and centred on it, over rotations."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return 0.0
    cx, cy = xs.mean(), ys.mean()
    s = np.sqrt(len(xs) / max(cv2.contourArea(poly), 1e-6))
    canvas = np.zeros_like(mask)
    best = 0.0
    m_area = float(len(xs))
    for th in angles:
        c, sn = np.cos(th), np.sin(th)
        q = poly @ np.array([[c, sn], [-sn, c]], np.float32) * s + np.array([cx, cy], np.float32)
        canvas[:] = 0
        cv2.fillPoly(canvas, [np.round(q).astype(np.int32)], 1)
        inter = float(np.count_nonzero(canvas & mask))
        best = max(best, inter / max(m_area + float(np.count_nonzero(canvas)) - inter, 1.0))
    return best


class MeepleDetector:
    def __init__(self, colours: list[str], lab: dict[str, tuple] | None = None, meeple_fixes: bool = False,
                 cut_outside: bool = False):
        self.colours = list(colours)
        self.meeple_fixes = meeple_fixes                  # tracker option: shaded yellow (_shaded), edge-cut gate
        self.cut_outside = cut_outside                    # tracker option (meeple_det_box): see OUTSIDE_MAX
        self.cut: list = []                               # last detect(): blobs refused for lying outside their tile
        self.cut_colours: set = set()                     # last detect(): colours judged that way (the cloth's own)
        self.lab = {c: np.array((lab or {}).get(c, DEFAULT_LAB[c]), np.float32) for c in self.colours}
        self.given = {c for c in self.colours if c in (lab or {})}   # colours measured on this footage
        self.table_lab: np.ndarray | None = None          # table colour (set by the tracker) - never part of a meeple
        self.near: list = []                              # last detect(): blobs refused only for being a little small
        self.faint: list = []                             # last detect(): (cell, colour, u, v) of blobs of a colour too
                                                          # small to be a figure (0.02 tile up to the minimum)

    def cloth_coloured(self, colour: str, table_lab: np.ndarray | None) -> bool:
        """Does the table cloth look at least as much like this meeple colour as the meeple
        itself, by the score its outline is cut with?  (A blue figure on a blue cloth does.)
        Where such a figure meets the table its outline is the cloth's."""
        own = self.lab.get(colour)
        if own is None or table_lab is None:
            return False
        lab = np.clip(np.array([[table_lab, own]], np.float32), 0, 255).astype(np.uint8)
        sc = self._figure_score(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), colour)
        return bool(sc[0, 0] >= sc[0, 1])

    def _figure_score(self, big_bgr: np.ndarray, colour: str) -> np.ndarray:
        """How much each pixel looks like the meeple colour (higher = more), for outlining."""
        lab = cv2.cvtColor(big_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        if colour == "yellow":
            # the detection mask for yellow is deliberately generous; for the outline use
            # a tight score: saturated, bright and of the meeple's own hue (grass is greener,
            # ochre walls darker)
            hsv = cv2.cvtColor(big_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
            return np.minimum(hsv[..., 1] - 120, hsv[..., 2] - 150) - 6 * np.abs(hsv[..., 0] - 27)
        if colour == "blue":
            return 128.0 - lab[..., 2]                     # blueness; the (blue) table cloth is masked out by `keep`
        p = self.lab[colour]
        return -np.sqrt(W_L * (lab[..., 0] - p[0]) ** 2 + (lab[..., 1] - p[1]) ** 2 + (lab[..., 2] - p[2]) ** 2)

    def silhouette(self, board_bgr: np.ndarray, m: Meeple) -> np.ndarray | None:
        """Outline of the figure, segmented again at POSE_UP x resolution."""
        if m.pbox is None:
            return None
        x0, y0, x1, y1 = m.pbox
        patch = board_bgr[y0:y1, x0:x1]
        if patch.size == 0:
            return None
        big = cv2.resize(patch, None, fx=POSE_UP, fy=POSE_UP, interpolation=cv2.INTER_CUBIC)
        sc = cv2.GaussianBlur(self._figure_score(big, m.colour), (0, 0), POSE_UP * 0.5)
        h, w = sc.shape
        bx, by, bw, bh = m.box
        # a small square at the blob's centre is surely figure; the patch's lower quartile surely not
        cx, cy = int((bx + bw / 2 - x0) * POSE_UP), int((by + bh / 2 - y0) * POSE_UP)
        r = max(2 * POSE_UP, int(min(bw, bh) * POSE_UP / 4))
        core = np.zeros((h, w), bool)
        core[max(cy - r, 0):cy + r, max(cx - r, 0):cx + r] = True
        if not core.any():
            return None
        hi, lo = np.percentile(sc[core], 75), np.percentile(sc, 25)
        mask = (sc > (hi + lo) / 2).astype(np.uint8)
        if m.keep is not None:
            mask &= cv2.resize(m.keep.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        n, lbl, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n < 2:
            return None
        ids, cnt = np.unique(lbl[core & (lbl > 0)], return_counts=True)
        if len(ids) == 0:
            return None
        k = int(ids[np.argmax(cnt)])
        fig = (lbl == k).astype(np.uint8)
        cs, _ = cv2.findContours(fig, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        fig[:] = 0
        cv2.drawContours(fig, cs, -1, 1, -1)                # holes (stripes, shading) filled
        if m.inside is not None:
            # A figure hanging over the board's edge (or next to a tile hidden right now)
            # is cut off where the board ends: its outline is then the cut, not the
            # meeple - no reading.  (Only the board outline counts here: the table colour
            # is too close to a blue meeple's shaded rim to judge by.)
            inside = cv2.resize(m.inside.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            ring = cv2.dilate(fig, np.ones((2 * POSE_UP + 1, 2 * POSE_UP + 1), np.uint8)) & (1 - fig)
            if ring.sum() and float((ring & (1 - inside)).sum()) / float(ring.sum()) > 0.2:
                return None
        return fig

    def pose(self, board_bgr: np.ndarray, m: Meeple) -> float | None:
        """Lying score of one look: best overlap with the lying-meeple outline minus best
        overlap with a bar.  Measured on the test game: standing figures -0.13 .. -0.23,
        lying ones -0.10 .. 0.0 (yellow lying >= -0.05).  None if no usable outline."""
        fig = self.silhouette(board_bgr, m)
        if fig is None or fig.sum() < 60:
            return None
        star = _best_iou(fig, MEEPLE_OUTLINE, _ROT_STAR)
        bar = max(_best_iou(fig, b, _ROT_BAR) for b in BARS)
        return float(star - bar)

    def _mask(self, lab_img: np.ndarray, colour: str, hsv_img: np.ndarray | None = None) -> np.ndarray:
        if colour == "yellow" and hsv_img is not None and colour not in self.given:
            # Yellow sits close to grass green in Lab once the camera blurs it, but its
            # hue is clearly lower and it is brighter: separate on hue instead.  These bounds
            # are the broadcast's (its figures: L 190-200); a colour given for the footage is
            # tested by its distance to that colour, below, like every other colour.
            h, s_, L = hsv_img[..., 0], hsv_img[..., 1], lab_img[..., 0]
            # measured on footage: meeple S 170-200, L 190-200; farmhouse / wall
            # decorations in the same hue sit well below both
            return ((h > 19) & (h < 34.5) & (s_ > 145) & (L > 165)).astype(np.uint8)
        p = self.lab[colour]
        d2 = W_L * (lab_img[..., 0] - p[0]) ** 2 + (lab_img[..., 1] - p[1]) ** 2 + (lab_img[..., 2] - p[2]) ** 2
        return (d2 < TOLERANCE[colour] ** 2).astype(np.uint8)

    def _prepare(self, board_bgr: np.ndarray, lat: Lattice, cells: dict, differs: dict | None):
        """The part of the board the cells cover, as Lab and HSV, with the `differs` gate, the
        (slightly grown) tile cells and the pixels that are on a tile and not table, plus its
        offset in the board frame: (lab, hsv, gate, on_board, keep_all, x0, y0)."""
        p = lat.pitch
        ii = [c[0] for c in cells]
        jj = [c[1] for c in cells]
        x0, y0 = lat.cell_xy(min(ii), min(jj))
        x1, y1 = lat.cell_xy(max(ii) + 1, max(jj) + 1)
        H, W = board_bgr.shape[:2]
        m = int(0.2 * p)
        x0, y0, x1, y1 = max(int(x0) - m, 0), max(int(y0) - m, 0), min(int(x1) + m, W), min(int(y1) + m, H)
        lab = cv2.cvtColor(board_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(board_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV).astype(np.float32)
        gate = None
        if differs:
            gate = np.ones(lab.shape[:2], np.uint8)
            for (i, j), d in differs.items():
                if (i, j) not in cells:
                    continue
                off = cells[(i, j)]
                side = int(round(p))
                if isinstance(off, TileBox):              # a turned tile: its gate turned with it
                    fx, fy, c_, s_ = tile_frame(lat, (i, j), off)
                    big = cv2.dilate(cv2.resize(d.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST),
                                     np.ones((3, 3), np.uint8))
                    r_ = 0.5 * p * (abs(c_) + abs(s_))
                    inside = fx - r_ - x0 >= 0 and fy - r_ - y0 >= 0 and fx + r_ - x0 <= gate.shape[1] \
                        and fy + r_ - y0 <= gate.shape[0]
                    if inside or self.meeple_fixes:
                        paste_turned(gate, big, fx - x0, fy - y0, c_, s_, p / side)
                    continue
                dx, dy = off
                cx, cy = lat.cell_xy(i, j)
                a, b = int(round(cx + dx - x0)), int(round(cy + dy - y0))
                inside = a >= 0 and b >= 0 and a + side <= gate.shape[1] and b + side <= gate.shape[0]
                if not inside and not self.meeple_fixes:
                    continue
                big = cv2.dilate(cv2.resize(d.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST),
                                 np.ones((3, 3), np.uint8))
                # (meeple_fixes) a tile cut by the edge of the picture is gated on the part that shows
                paste(gate, big, a, b)

        # only pixels on (slightly grown) tile cells can be meeples - keeps table cloth,
        # score markers and sleeves out
        on_board = np.zeros(lab.shape[:2], np.uint8)
        for (i, j), off in cells.items():
            g = int(0.04 * p)
            if isinstance(off, TileBox):                  # the turned square, grown alike
                fx, fy, c_, s_ = tile_frame(lat, (i, j), off)
                sq = tile_square((fx - x0, fy - y0, c_, s_), p / 2 + g)
                cv2.fillConvexPoly(on_board, np.round(sq).astype(np.int32), 1)
                continue
            dx, dy = off
            cx, cy = lat.cell_xy(i, j)
            a, b = int(round(cx + dx - x0)), int(round(cy + dy - y0))
            on_board[max(b - g, 0):b + int(p) + g, max(a - g, 0):a + int(p) + g] = 1

        keep_all = on_board.astype(bool)
        if self.table_lab is not None:
            keep_all &= ~table_like(lab, self.table_lab)
        return lab, hsv, gate, on_board, keep_all, x0, y0

    def detect(self, board_bgr: np.ndarray, lat: Lattice, cells: dict[tuple[int, int], tuple[float, float]],
               differs: dict[tuple[int, int], np.ndarray] | None = None) -> list[Meeple]:
        """cells: lattice cell -> (dx, dy) fine offset of that tile in board pixels (0,0 if unknown),
        or a TileBox: the tile where the tile detector found it (meeple_det_box, see tile_frame).

        differs: optional per-cell boolean image (any size, covering exactly the tile)
        marking where the camera does NOT look like the tile's own artwork.  A meeple
        is by definition something that is not part of the print, so this removes
        look-alike art (monastery walls for yellow, shields for blue, roofs for red).
        """
        self.near, self.faint, self.cut = [], [], []
        if not cells:
            return []
        p = lat.pitch
        lab, hsv, gate, on_board, keep_all, x0, y0 = self._prepare(board_bgr, lat, cells, differs)
        out: list[Meeple] = []
        tile_area = p * p
        frame = (lat, cells, x0, y0, keep_all, on_board, hsv)
        # (cut_outside) only a colour the cloth itself passes for has its blobs judged by where they lie
        self.cut_colours = {c for c in self.colours if self.cut_outside and self.cloth_coloured(c, self.table_lab)}
        for colour in self.colours:
            raw = self._mask(lab, colour, hsv) & on_board
            mask = _clean(raw, gate)
            n, lbl, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
            kept = len(out)
            for k in range(1, n):
                area = st[k, cv2.CC_STAT_AREA] / tile_area
                if 0.02 <= area < (0.05 if colour == "yellow" else 0.035):   # too small to be a figure
                    bw_, bh_ = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
                    if max(bw_, bh_) <= 0.62 * p and min(bw_, bh_) >= 0.12 * p:
                        cx_, cy_ = cen[k][0] + x0, cen[k][1] + y0
                        c_ = self._owner(cx_, cy_, lat, cells)
                        if c_ is not None:
                            if area < 0.035:              # statistics only: how many blobs a lower minimum would admit
                                self.near.append((c_, colour, float(area)))
                            self.faint.append((c_, colour, *self._spot(cx_, cy_, lat, cells[c_], c_)))
                if not 0.035 <= area <= 0.30:            # a meeple covers roughly 5-15 % of a tile
                    continue
                if colour == "yellow" and area < 0.05:    # the yellow mask is generous; small blobs are print
                    continue
                m = self._figure(lbl, st, cen, k, colour, area, frame)
                if m is not None:
                    out.append(m)
            if colour == "yellow" and self.meeple_fixes:
                out += self._shaded(raw, hsv, lab[..., 0], gate, mask, out[kept:], frame)
        return out

    def unexplained(self, board_bgr: np.ndarray, lat: Lattice, cells: dict, differs: dict | None = None,
                    explain=None) -> list:
        """(learn_colours) Blobs of figure size and shape on these tiles that differ from the art,
        are not table, touch no figure-sized blob of a colour in `explain` (default: every player's;
        nor its fringe: the rest of a figure that colour explains; specks of a colour explain
        nothing) and lie well inside their tile:
        [(cell, u, v, area, Lab)], the Lab the median of the blob's core, of its more coloured half
        when it is coloured (the lit side, not the shading or the shadow it throws)."""
        if not cells:
            return []
        p = lat.pitch
        lab, hsv, gate, on_board, keep_all, x0, y0 = self._prepare(board_bgr, lat, cells, differs)
        known = np.zeros(lab.shape[:2], np.uint8)
        for colour in self.colours if explain is None else explain:
            n, lbl, st, _ = cv2.connectedComponentsWithStats(_clean(self._mask(lab, colour, hsv) & on_board, gate),
                                                             connectivity=8)
            small = 0.05 if colour == "yellow" else 0.035      # as detect's minimum
            big = np.flatnonzero(st[:, cv2.CC_STAT_AREA] >= small * p * p)
            known |= np.isin(lbl, big[big > 0]).astype(np.uint8)
        r = max(1, int(round(0.08 * p)))
        near_known = cv2.dilate(known, np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
        mask = _clean((keep_all & ~known.astype(bool)).astype(np.uint8), gate)
        n, lbl, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = []
        for k in range(1, n):
            area = st[k, cv2.CC_STAT_AREA] / (p * p)
            bw, bh = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
            if not 0.035 <= area <= 0.2 or max(bw, bh) > 0.62 * p or min(bw, bh) < 0.16 * p:
                continue
            blob = lbl == k
            if (blob & near_known).any():
                continue
            cx, cy = cen[k][0] + x0, cen[k][1] + y0
            c = self._owner(cx, cy, lat, cells)
            if c is None:
                continue
            u, v = self._spot(cx, cy, lat, cells[c], c)
            if not (0.1 <= u <= 0.9 and 0.1 <= v <= 0.9):
                continue                                  # at a seam or an edge: an arm, a misfit, another tile
            px = lab[cv2.erode(blob.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)]
            if len(px) < 20:
                continue
            chroma = np.hypot(px[:, 1] - 128.0, px[:, 2] - 128.0)
            if np.median(chroma) >= 12.0:
                px = px[chroma >= np.median(chroma)]
            out.append((c, u, v, float(area), np.median(px, axis=0)))
        return out

    def set_colour(self, colour: str, lab) -> None:
        """Test `colour` by its distance to `lab` from now on, as a colour given for the footage."""
        self.lab[colour] = np.asarray(lab, np.float32)
        self.given.add(colour)

    def share(self, board_bgr: np.ndarray, lat: Lattice, cells: dict, lab, tolerance: float) -> dict:
        """(learn_colours) Per tile: the share of its square within `tolerance` of colour `lab`
        (the colour test's distance, art or not)."""
        if not cells:
            return {}
        img, _, _, on_board, _, x0, y0 = self._prepare(board_bgr, lat, cells, None)
        p = np.asarray(lab, np.float32)
        d2 = W_L * (img[..., 0] - p[0]) ** 2 + (img[..., 1] - p[1]) ** 2 + (img[..., 2] - p[2]) ** 2
        hit = (d2 < tolerance ** 2) & on_board.astype(bool)
        out = {}
        for (i, j) in cells:
            x, y = lat.cell_xy(i, j)
            xa, ya = max(int(x) - x0, 0), max(int(y) - y0, 0)
            xb, yb = int(x + lat.pitch) - x0, int(y + lat.pitch) - y0
            sq = hit[ya:yb, xa:xb]
            if sq.size:
                out[(i, j)] = float(sq.mean())
        return out

    def _figure(self, lbl: np.ndarray, st: np.ndarray, cen: np.ndarray, k: int, colour: str, area: float,
                frame: tuple) -> Meeple | None:
        """Component k of a colour mask (board frame, offset x0, y0) as a meeple on its tile,
        or None if it is not shaped like one or lies on no tile looked at."""
        lat, cells, x0, y0, keep_all, on_board, hsv = frame
        p = lat.pitch
        bx, by, bw, bh = (st[k, c] for c in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        # thinnest side: every key meeple of G and H (645 looks, both colours) measures
        # >= 0.196 of a tile; the cloth gap under a tile laid slightly apart (H 1753 s,
        # (-6,0): a 28 x 8 px strip, 0.13 of a tile, area 0.037) passes the blue colour
        # test since its tolerance is 20, so the line sits between the two at 0.16 (was 0.12)
        if max(bw, bh) > 0.62 * p or min(bw, bh) < 0.16 * p:
            return None
        pts = cv2.findNonZero((lbl[by:by + bh, bx:bx + bw] == k).astype(np.uint8))
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        long_, short = max(rw, rh, 1.0), max(min(rw, rh), 1.0)
        aspect = long_ / short
        extent = st[k, cv2.CC_STAT_AREA] / (long_ * short)
        # standing = an elongated bar (the meeple's top); lying = the whole figure,
        # about as wide as it is tall
        lying = bool(aspect < 1.4)
        cx, cy = cen[k][0] + x0, cen[k][1] + y0
        cell = self._owner(cx, cy, lat, cells)
        if cell is None:
            return None
        ys, xs = np.nonzero(lbl[by:by + bh, bx:bx + bw] == k)
        if isinstance(cells[cell], TileBox):              # in the turned tile's own frame
            fr = tile_frame(lat, cell, cells[cell])
            u, v = to_tile(cx, cy, fr, p)
            u, v = float(np.clip(u, 0.0, 1.0)), float(np.clip(v, 0.0, 1.0))
            pu, pv = to_tile(xs + bx + x0, ys + by + y0, fr, p)
            pts_uv = np.stack([pu, pv], 1).astype(np.float32)
        else:
            dx, dy = cells[cell]
            tx, ty = lat.cell_xy(*cell)
            u = float(np.clip((cx - tx - dx) / p, 0.0, 1.0))
            v = float(np.clip((cy - ty - dy) / p, 0.0, 1.0))
            pts_uv = np.stack([(xs + bx + x0 - tx - dx) / p, (ys + by + y0 - ty - dy) / p], 1).astype(np.float32)
        if colour in self.cut_colours:
            outside = float(np.mean((pts_uv < 0.0).any(axis=1) | (pts_uv > 1.0).any(axis=1)))
            if outside > OUTSIDE_MAX:                     # mostly seam or cloth beside the tile, not a figure on it
                self.cut.append((cell, colour, float(area), round(u, 3), round(v, 3), round(outside, 3)))
                return None
        mg = int(0.12 * p)
        pa, pb = max(bx - mg, 0), max(by - mg, 0)
        pc, pd = min(bx + bw + mg, lbl.shape[1]), min(by + bh + mg, lbl.shape[0])
        m = Meeple(cell, colour, u, v, lying, float(area), (bx + x0, by + y0, bw, bh), pts_uv,
                   (pa + x0, pb + y0, pc + x0, pd + y0), keep_all[pb:pd, pa:pc].copy(),
                   on_board[pb:pd, pa:pc].astype(bool))
        m.aspect, m.extent = float(aspect), float(extent)          # debugging aids
        m.centre = (float(cx), float(cy))                          # blob centroid, board frame
        m.hue = float(np.median(hsv[ys + by, xs + bx, 0]))
        return m

    def _shaded(self, raw: np.ndarray, hsv: np.ndarray, L: np.ndarray, gate: np.ndarray | None,
                strict: np.ndarray, found: list, frame: tuple) -> list:
        """Second chance for yellow (meeple_fixes): a figure lit from one side shows one face
        washed out (pale) and the other in shadow, so the strict test keeps only a strip of it,
        too small to pass (G (5,1), 1800-1865 s: 0.020-0.049 of a tile).  Pale yellow next to a
        core of proper yellow is taken in (shaded_mask), and the grown blob judged as usual."""
        lat, cells, x0, y0, keep_all, on_board, _ = frame
        p = lat.pitch
        tile_area = p * p
        grown = _clean(shaded_mask(raw, hsv, L, p) & on_board, gate)
        n, lbl, st, cen = cv2.connectedComponentsWithStats(grown, connectivity=8)
        done = np.zeros(lbl.shape, bool)                    # figures the strict test found already
        for m in found:
            bx, by, bw, bh = m.box
            done[by - y0:by - y0 + bh, bx - x0:bx - x0 + bw] = True
        out = []
        for k in range(1, n):
            comp = lbl == k
            area = st[k, cv2.CC_STAT_AREA] / tile_area
            core = np.count_nonzero(strict[comp]) / tile_area
            if not (SHADE_MIN_AREA <= area <= 0.30 and core >= SHADE_MIN_CORE) or (done & comp & (strict > 0)).any():
                continue
            m = self._figure(lbl, st, cen, k, "yellow", area, frame)
            if m is not None:
                out.append(m)
        return out

    @staticmethod
    def _spot(cx: float, cy: float, lat: Lattice, off, cell: tuple) -> tuple[float, float]:
        """Board-frame point (cx, cy) as (u, v) of tile `cell`, measured where it lies (`off`: a
        TileBox or a (dx, dy) offset, as in detect's cells); not clipped to the tile."""
        if isinstance(off, TileBox):
            return tuple(float(x) for x in to_tile(cx, cy, tile_frame(lat, cell, off), lat.pitch))
        tx, ty = lat.cell_xy(*cell)
        return float((cx - tx - off[0]) / lat.pitch), float((cy - ty - off[1]) / lat.pitch)

    @staticmethod
    def _owner(cx: float, cy: float, lat: Lattice, cells) -> tuple[int, int] | None:
        best, bd = None, 1e9
        i0, j0 = lat.cell_of(cx, cy)
        for i in (i0 - 1, i0, i0 + 1):
            for j in (j0 - 1, j0, j0 + 1):
                if (i, j) not in cells:
                    continue
                if isinstance(cells[(i, j)], TileBox):    # measured in the turned tile's frame
                    u, v = to_tile(cx, cy, tile_frame(lat, (i, j), cells[(i, j)]), lat.pitch)
                    d = max(abs(u - 0.5), abs(v - 0.5))
                else:
                    dx, dy = cells[(i, j)]
                    tx, ty = lat.cell_xy(i, j)
                    # distance from the blob centre to the tile centre, in tiles (Chebyshev)
                    d = max(abs(cx - (tx + dx + lat.pitch / 2)), abs(cy - (ty + dy + lat.pitch / 2))) / lat.pitch
                if d < bd:
                    best, bd = (i, j), d
        return best if bd <= 0.62 else None


def patch_lab(frame_bgr: np.ndarray, x: int, y: int, r: int = 4) -> tuple[float, float, float]:
    """Median colour (OpenCV 8-bit Lab) of the square of half-side r round camera pixel (x, y)."""
    lab = cv2.cvtColor(frame_bgr[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1], cv2.COLOR_BGR2LAB)
    return tuple(float(v) for v in np.median(lab.reshape(-1, 3), axis=0))


def main() -> None:
    """Print a figure's colour in a frame, as --figure-colour takes it:
        python -m vision.meeples VIDEO --at 70 --xy 866,641"""
    import argparse
    ap = argparse.ArgumentParser(description="the colour of a figure in a frame, for run_video --figure-colour")
    ap.add_argument("video")
    ap.add_argument("--at", type=float, required=True, help="time in the video, seconds")
    ap.add_argument("--xy", required=True, help="a camera pixel on the figure: X,Y")
    ap.add_argument("--r", type=int, default=4, help="half-side of the square measured (pixels)")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_MSEC, a.at * 1000)
    ok, frame = cap.read()
    if not ok:
        ap.error(f"no frame at {a.at} s")
    x, y = (int(v) for v in a.xy.split(","))
    print(",".join(f"{v:.0f}" for v in patch_lab(frame, x, y, a.r)))


if __name__ == "__main__":
    main()
