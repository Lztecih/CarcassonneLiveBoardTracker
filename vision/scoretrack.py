"""Read the players' marker meeples on the printed score track beside the playing area.

Classical image processing only (colour thresholds, connected components, a homography);
no learned model, no digit OCR.

The scoreboard is the printed Carcassonne score track of the tournament footage (the
base game's card with the river printed in one corner and castle walls between the
lanes): a portrait card, about 1.43 times as long as it is wide, with the 50 squares
0..49 running in a snake of four lanes, every fifth square (0, 5, 10 ... 45) printed dark
brown and the others tan, inside a green border.  Each player has one marker meeple on
it.  A marker LYING down (the full meeple outline seen from above) means 50 more points
at the tables this was checked on; a standing marker looks from above like a small bar.

How a frame is read
1. **The board** (`find_board`): inside the operator's rough box (`roi`, like the
   clock's `--clock-roi`) the printed card is the biggest blob of earth/grass colours
   (OpenCV hue 10-50, some saturation), which the white paper and the blue cloth around
   it are not; if something earth-coloured touches it, wider openings cut it loose
   (`OPEN_SIZES`).  Its minimum-area rectangle gives four corners; a rectangle touching
   the box's edge is a card cut by the box and is refused.  Which of the four quarter
   turns the card lies in is decided by the print: for each assignment of the corners
   the 10 dark squares of `TRACK` must come out darker than the 40 tan ones
   (`ORIENT_MIN` grey levels, `ORIENT_MARGIN` better than the next assignment), and the
   card's sides must have the calibrated proportions (`ASPECT`).  Every read first makes
   a cheap check (dark squares still darker than tan ones under the held geometry); if
   it fails the card is found again (a bumped card or a moved camera is followed, a hand
   over the card gives no reading).  Every `RECHECK_EVERY` reads it is found again
   anyway, to follow small nudges the check does not see; if that fails while the held
   card still checks out, the held one is kept.
2. **The markers**: the card is warped to a fixed upright image; the marker colours
   are found with the same colour tests as the figures on the board
   (`vision.meeples.MeepleDetector._mask`).  Only blobs of marker size count
   (`MARKER_AREA`, a share of the card: the printed blue towers are 4 times smaller); a
   colour with no such blob, or with two, is unread.
3. **The square**: every pixel of the blob votes for the square whose calibrated point
   is nearest (distances in card widths).  The marker is on the winning square if it
   holds `VOTE_MIN` of the votes and the blob centre is within `R_MAX` of that point;
   else it stands between squares (or off the track) and is unread.
4. **Lying or standing**: the blob is compared at every rotation with the lying-meeple
   outline and with a bar (`vision.meeples._best_iou`), as `MeepleDetector.pose` does
   for figures on tiles, and its length over width is taken.  Both are pooled (medians)
   over the reads that saw the marker at the same spot (`POOL_*`): a marker that has
   just moved is unread for two reads, and one that is clearly neither lying nor
   standing (`LYING_*`, `STAND_*`) is unread.

`read()` answers `{colour: {"square": 0..49, "lying": bool} | None}`; None means "not
readable in this frame", never a guess.

The calibration table (`TRACK`, `EXTRA`)
Points are in the card's own unit frame: u from the left edge to the right edge of the
short side, v from the top to the bottom of the long side, with the card turned so that
square 0 (the big dark corner square) is top right and the river printed in the bottom
left.  They were taken on test game J (1920x1080): the card was warped to an upright
image, the lanes' brightness profiles gave the dark squares and the thin lines between
squares, enlarged crops gave the corners and turns, and the drawn points were checked
on the crops and against where the markers stood at quiet moments.  Big or bent squares
get extra points in `EXTRA` so that the nearest-point split follows their outline.
For another print: warp an empty card upright (0 at the top right), mark each square's
centre as a share of the card's width and height, add extra points for long squares,
set `ASPECT` to the card's length over its width, and check that the dark squares are
still the multiples of 5 (the orientation test relies on it).
"""
from __future__ import annotations

import cv2
import numpy as np

from .meeples import BARS, MEEPLE_OUTLINE, MeepleDetector, _ROT_BAR, _ROT_STAR, _best_iou

# square n -> (u, v) on the upright card (see the module docstring)
TRACK = np.array([
    (0.80, 0.11), (0.82, 0.254), (0.82, 0.34), (0.82, 0.437), (0.82, 0.527),        # 0-4  right lane, down
    (0.82, 0.61), (0.82, 0.70), (0.83, 0.79), (0.81, 0.90), (0.67, 0.92),           # 5-9  ... corner
    (0.54, 0.91), (0.415, 0.92), (0.31, 0.92), (0.22, 0.92), (0.14, 0.86),          # 10-14 bottom, leftwards
    (0.11, 0.77), (0.10, 0.694), (0.10, 0.617), (0.10, 0.541), (0.10, 0.465),       # 15-19 left lane, up
    (0.10, 0.39), (0.10, 0.32), (0.10, 0.24), (0.10, 0.163), (0.10, 0.086),         # 20-24
    (0.20, 0.07), (0.31, 0.07), (0.31, 0.16), (0.32, 0.233), (0.32, 0.30),          # 25 top turn, 26-29 down
    (0.32, 0.366), (0.33, 0.43), (0.33, 0.50), (0.33, 0.574), (0.33, 0.64),         # 30-34
    (0.31, 0.715), (0.36, 0.78), (0.45, 0.77), (0.53, 0.755), (0.54, 0.667),         # 35 bottom turn, 36-39
    (0.53, 0.613), (0.52, 0.553), (0.52, 0.487), (0.52, 0.42), (0.52, 0.353),       # 40-44 middle lane, up
    (0.52, 0.28), (0.52, 0.206), (0.52, 0.133), (0.52, 0.067), (0.635, 0.09),       # 45-49
], np.float32)
# more points of big or bent squares: (square, u, v)
EXTRA = [(0, 0.70, 0.07), (0, 0.89, 0.06), (0, 0.89, 0.18), (8, 0.88, 0.87), (8, 0.76, 0.94),
         (10, 0.54, 0.96), (14, 0.13, 0.93), (15, 0.04, 0.77), (15, 0.18, 0.77), (35, 0.38, 0.685)]
ASPECT = 1.43                     # card length / width (J: 345 x 241 px)
DARK = np.arange(0, 50, 5)

# board finding
BOARD_HUE = (10, 50)              # earth and grass print; paper is unsaturated, cloth blue
BOARD_S, BOARD_V = 35, 60
MIN_FILL = 0.80                   # blob / its rectangle (J: 0.91-0.92)
ASPECT_TOL = 0.08                 # |log(measured / ASPECT)| allowed (J: within 0.01)
EDGE_GAP = 2                      # px: a card touching the roi's edge is cut, not read
OPEN_SIZES = (5, 15, 25)          # px openings tried in turn on the card mask
MIN_SHARE = 0.10                  # the card covers at least this share of the roi
ORIENT_MIN = 20.0                 # tan minus dark grey (J: about 45-50)
ORIENT_MARGIN = 12.0              # best orientation over the next one
CHECK_MIN = 15.0                  # the per-read check under the held geometry
RECHECK_EVERY = 40                # reads between full re-finds (10 s at 4 frames/s)

# markers
RW, RH = 360, int(round(360 * ASPECT))   # upright card image
EDGE = 0.025                      # card margin (border, cloth seen past the edge) left out
MARKER_AREA = (0.0018, 0.0090)    # blob area / card area (J: 0.0033-0.0051, printed towers < 0.0009)
VOTE_MIN = 0.60
R_MAX = 0.09                      # card widths (lane pitch about 0.11)
# Lying or standing, from the pose score (lying-outline IoU minus bar IoU) and the blob's
# length over width, each the median over the last POOL_N reads of the marker at the same
# spot.  Measured on J (1.5 upright px per frame px), 1st-99th percentile of those medians:
# standing pose -0.23..-0.11, length/width 1.12..2.06 (squat on some squares); lying (yellow
# on squares 3, 5, 9, 12 only) pose -0.14..-0.02, 1.01..1.19.  In between it is not read:
# of all frames (moves included) 0.3 % of standing and 4 % of lying come out wrong, 0.5 % /
# 7 % unread.  Single reads without pooling overlap much more (lying pose down to -0.15).
LYING_POSE, LYING_ASP = -0.11, 1.22       # lying if pose above AND length/width below
STAND_POSE, STAND_ASP = -0.12, 1.35       # standing if pose below OR length/width above
POOL_N = 12                               # reads pooled (medians) while the marker stays put
POOL_MIN = 3                              # a marker seen at a new spot is read from its third read there on
POOL_MOVE = 0.012                         # card widths: a marker further than this from the pool's spot moved


def _points():
    sq = list(range(50)) + [e[0] for e in EXTRA]
    uv = np.vstack([TRACK, np.array([e[1:] for e in EXTRA], np.float32)])
    return np.array(sq), uv


_SQ, _UV = _points()


def _metric(uv: np.ndarray) -> np.ndarray:
    """unit-frame points -> card widths (u stays, v times ASPECT)."""
    return np.asarray(uv, np.float32) * np.array([1.0, ASPECT], np.float32)


def _clip(roi, shape):
    h, w = shape[:2]
    if roi is None:
        return 0, 0, w, h
    x0, y0, x1, y1 = [int(round(v)) for v in roi]
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def _grey_at(grey: np.ndarray, pts: np.ndarray, r: int = 2) -> np.ndarray:
    """median grey of a (2r+1)^2 patch at each point (frame pixels); NaN outside."""
    h, w = grey.shape
    out = np.full(len(pts), np.nan, np.float32)
    for i, (x, y) in enumerate(pts):
        xi, yi = int(round(x)), int(round(y))
        if r <= xi < w - r and r <= yi < h - r:
            out[i] = float(np.median(grey[yi - r:yi + r + 1, xi - r:xi + r + 1]))
    return out


def _contrast(grey: np.ndarray, Hm: np.ndarray) -> float:
    """median grey of the tan squares minus that of the dark ones, under unit->frame homography Hm."""
    p = cv2.perspectiveTransform(TRACK.reshape(-1, 1, 2), Hm).reshape(-1, 2)
    g = _grey_at(grey, p)
    dark = np.isin(np.arange(50), DARK)
    if np.isnan(g).any():
        return -1e9
    return float(np.median(g[~dark]) - np.median(g[dark]))


def _card_box(m: np.ndarray):
    """corners (boxPoints, mask pixels) of the biggest blob of the mask if it looks like the card."""
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < MIN_SHARE * m.shape[0] * m.shape[1]:
        return None
    rect = cv2.minAreaRect(c)
    rw, rh = rect[1]
    if rw * rh <= 0 or area / (rw * rh) < MIN_FILL:
        return None
    if abs(np.log(max(rw, rh) / min(rw, rh) / ASPECT)) > ASPECT_TOL:
        return None
    box = cv2.boxPoints(rect)
    ch, cw = m.shape
    if (box[:, 0].min() < EDGE_GAP or box[:, 1].min() < EDGE_GAP or box[:, 0].max() > cw - 1 - EDGE_GAP
            or box[:, 1].max() > ch - 1 - EDGE_GAP):
        return None                                   # cut by the box (or merged with what lies past it)
    return box


def find_board(frame: np.ndarray, roi=None):
    """(unit->frame homography 3x3, contrast) of the score card inside roi, or None."""
    x0, y0, x1, y1 = _clip(roi, frame.shape)
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((h >= BOARD_HUE[0]) & (h <= BOARD_HUE[1]) & (s > BOARD_S) & (v > BOARD_V)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    for k in OPEN_SIZES:          # a wider opening cuts the card loose from earth-coloured things touching it
        box = _card_box(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8)))
        if box is not None:
            break
    else:
        return None
    box = box + np.array([x0, y0], np.float32)
    # boxPoints run round the rectangle; try each corner as the card's top left
    a, b = box[1] - box[0], box[2] - box[1]
    if a[0] * b[1] - a[1] * b[0] < 0:                        # make the order clockwise on screen (y down)
        box = box[::-1].copy()
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    cands = []
    for k in range(4):
        q = np.roll(box, -k, axis=0).astype(np.float32)
        wide, tall = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
        if abs(np.log(tall / max(wide, 1e-6) / ASPECT)) > ASPECT_TOL:
            continue
        Hm = cv2.getPerspectiveTransform(unit, q)
        cands.append((_contrast(grey, Hm), k, Hm))
    if not cands:
        return None
    cands.sort(key=lambda c_: -c_[0])
    best = cands[0]
    nxt = cands[1][0] if len(cands) > 1 else -1e9
    if best[0] < ORIENT_MIN or best[0] - nxt < ORIENT_MARGIN:
        return None
    return best[2], best[0]


class ScoreTrack:
    """Frame-by-frame reader of the score markers.  `read(frame)` ->
    {colour: {"square": n, "lying": bool} | None}."""

    def __init__(self, roi: tuple[int, int, int, int], colours: list[str], lab: dict | None = None):
        self.roi = roi
        self.colours = list(colours)
        self._md = MeepleDetector(self.colours, lab=lab)   # lab: the figures' colours on this footage, if given
        self.set_colour = self._md.set_colour              # a colour learned later (TrackerConfig.learn_colours)
        self.H: np.ndarray | None = None          # unit -> frame
        self._since = 0
        self._hist: dict = {}                      # colour -> recent (u, v, pose, length/width) at one spot
        self.last: dict = {}                      # last read's details per colour (for callers / debugging)
        U, V = np.meshgrid((np.arange(RW) + 0.5) / RW, (np.arange(RH) + 0.5) / RH)
        uv = np.stack([U, V], -1).reshape(-1, 2)
        d = ((_metric(uv)[:, None, :] - _metric(_UV)[None, :, :]) ** 2).sum(-1)
        self._near = _SQ[np.argmin(d, axis=1)].reshape(RH, RW)          # square of every upright pixel
        e = int(round(EDGE * RW))
        self._inside = np.zeros((RH, RW), np.uint8)
        self._inside[e:RH - e, e:RW - e] = 1

    def _locate(self, frame) -> bool:
        r = find_board(frame, self.roi)
        self._since = 0
        if r is None:
            self.H = None
            return False
        self.H = r[0]
        return True

    def board_found(self) -> bool:
        return self.H is not None

    def read(self, frame: np.ndarray) -> dict:
        out = {c: None for c in self.colours}
        self.last = {}
        self._since += 1
        if self.H is None:
            if not self._locate(frame):
                return out
        elif not self._holds(frame):                   # moved, or covered
            if not self._locate(frame):
                return out
        elif self._since >= RECHECK_EVERY:             # now and then: nudged a little?
            held = self.H
            if not self._locate(frame):
                self.H = held                          # not found afresh (something touching it), the held card still checks out
                self._since = 0
        # upright card
        S = np.array([[1.0 / RW, 0, 0.5 / RW], [0, 1.0 / RH, 0.5 / RH], [0, 0, 1]])   # upright pixel -> unit
        up = cv2.warpPerspective(frame, self.H @ S, (RW, RH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV).astype(np.float32)
        for c in self.colours:
            out[c] = self._marker(self._md._mask(lab, c, hsv) & self._inside, c)
        return out

    def _holds(self, frame) -> bool:
        """cheap check: under the held geometry the dark squares are still darker than the tan ones."""
        x0, y0, x1, y1 = _clip(self.roi, frame.shape)
        T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
        grey = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        return _contrast(grey, T @ self.H) >= CHECK_MIN

    def _marker(self, mask: np.ndarray, colour: str):
        n, lbl, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
        lo, hi = MARKER_AREA[0] * RW * RH, MARKER_AREA[1] * RW * RH
        big = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= lo]
        info = {"blobs": [int(st[k, cv2.CC_STAT_AREA]) for k in big]}
        self.last[colour] = info
        if len(big) != 1:
            info["why"] = "no marker" if not big else "two blobs"
            return None
        k = big[0]
        if st[k, cv2.CC_STAT_AREA] > hi:
            info["why"] = "too big"
            return None
        blob = lbl == k
        votes = np.bincount(self._near[blob], minlength=50)
        sq = int(np.argmax(votes))
        share = votes[sq] / max(blob.sum(), 1)
        cu, cv_ = cen[k][0] / RW, cen[k][1] / RH
        pts = _metric(_UV[_SQ == sq])
        dist = float(np.min(np.linalg.norm(pts - _metric([[cu, cv_]]), axis=1)))
        info.update(square=sq, share=round(float(share), 2), dist=round(dist, 3), uv=(round(cu, 3), round(cv_, 3)))
        if share < VOTE_MIN or dist > R_MAX:
            info["why"] = "between squares"
            return None
        x, y, w, h = (int(st[k, c_]) for c_ in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        p = max(w, h) // 2 + 2
        fig = np.zeros((h + 2 * p, w + 2 * p), np.uint8)
        fig[p:p + h, p:p + w] = blob[y:y + h, x:x + w]
        cs, _ = cv2.findContours(fig, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(fig, cs, -1, 1, -1)
        star = _best_iou(fig, MEEPLE_OUTLINE, _ROT_STAR)
        bar = max(_best_iou(fig, b, _ROT_BAR) for b in BARS)
        (_, _), (a1, a2), _ = cv2.minAreaRect(max(cs, key=cv2.contourArea))
        here = np.array([cu, cv_, star - bar, max(a1, a2) / max(min(a1, a2), 1.0)], np.float32)
        # pool the pose over the reads that saw the marker at this same spot
        h_ = self._hist.get(colour)
        if h_ is None or np.linalg.norm(_metric(here[:2]) - _metric(np.median(h_, axis=0)[:2])) > POOL_MOVE:
            h_ = np.empty((0, 4), np.float32)
        h_ = np.vstack([h_, here])[-POOL_N:]
        self._hist[colour] = h_
        pose, asp = (float(x) for x in np.median(h_[:, 2:], axis=0))
        info.update(pose=round(float(here[2]), 3), asp=round(float(here[3]), 2), pooled=len(h_),
                    pose_med=round(pose, 3), asp_med=round(asp, 2))
        if len(h_) < POOL_MIN:
            info["why"] = "just moved"
            return None
        if pose > LYING_POSE and asp < LYING_ASP:
            return {"square": sq, "lying": True}
        if pose < STAND_POSE or asp > STAND_ASP:
            return {"square": sq, "lying": False}
        info["why"] = "pose unsure"
        return None
