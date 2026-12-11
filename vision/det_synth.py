"""Synthetic training boards for the tile detector: exact labels, no download.

    python -u -m vision.det_synth --n 1500            # -> data/det/synth/ (same layout as a real game)
    python -u -m vision.det_synth --n 3000 --wide --out synth2 --seed 50000   # -> data/det/synth2/ (wider tables, see render)

Boards: random legal games from the rules engine (carcassonne.engine.Game, the placement
and meeple heuristics of carcassonne.simulate, which drives the demo server's --mode sim),
stopped after 2..72 tiles.  Rendering, at the footage's scale (tile 56-65 camera px):
  - tile art: the c3 edition the classical templates use (vision.templates.load_edition),
    which is the edition the footage shows;
  - cloth: the real blue cloth colour or a random non-green, non-brown colour, with
    low-frequency shading and fine grain;
  - board rotation +-5 deg, slight perspective, every tile jittered ~1.5 px and ~0.8 deg,
    thin dark seams and soft shadows;
  - on 35 % of boards a part (the rows below or the columns right of a cut) is pushed out
    of line by up to half a tile (as on game B);
  - meeples in player colours on some tiles; face-down tile stacks (pink, grey, dark grey)
    and single face-down tiles, a score track, a box, a broadcast inset (all background), and
    0-3 drawn tiles lying face up beside the board;
  - skin-coloured arms/hands over parts of the board on 45 % of boards.
--wide (synth2) adds what game K showed the v2 detector had never seen (it found 34 of its 71
tiles): the 2014 c2 art, white / grey / black / wood tables, soft grey hand shadows and the
softness of a low-bitrate stream (see `render`).
Labels: every face-up tile (board and drawn tiles) with centre, angle, size, type, rot.
Hands are IGNORE regions (the same policy as for real frames: the stored "cloth" mask is
0 under hands), and tiles whose centre is under a hand are dropped from the labels.
Face-down stacks, meeples off the board and the cloth are background.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time

import cv2
import numpy as np

from carcassonne import tiles as T
from carcassonne.engine import Game
from carcassonne.simulate import _choose_meeple, _placement_score

from .det_common import DET_DIR
from .det_train import add_occluders
from .templates import load_edition, rotate
from .jsonio import save_json

OUT = DET_DIR / "synth"
BLUE_CLOTH = (150, 75, 25)            # BGR, the real tournament cloth (approx.)
MEEPLE_COLOURS = {"blue": (200, 90, 20), "yellow": (30, 210, 240), "red": (40, 40, 210), "green": (60, 160, 40),
                  "black": (35, 35, 35)}


def random_board(rng: random.Random, n_tiles: int):
    players = rng.sample(list(MEEPLE_COLOURS), 2)
    g = Game(players, start_rot=rng.randrange(4))
    bag = []
    for t in T.TYPES:
        bag += [t] * (T.COUNTS[t] - (1 if t == T.START else 0))
    rng.shuffle(bag)
    meeples = []
    while bag and len(g.board) < n_tiles:
        tt = bag.pop()
        me = g.current_player
        g.set_aside(tt)
        opts = g.legal_placements(tt)
        if not opts:
            g.discard(tt)
            continue
        if rng.random() < 0.5:
            x, y, rot = rng.choice(opts)
        else:
            x, y, rot = max(opts, key=lambda o: _placement_score(g, me, o[0], o[1], tt, o[2], rng))
        g.place_tile(x, y, tt, rot)
        fid = _choose_meeple(g, me, x, y, rng, len(bag))
        if fid is not None:
            u, v = T.primary_anchor(tt, rot, fid)
            g.place_meeple(x, y, me, uv=(u, v))
            meeples.append((x, y, u, v, me))
        g.end_turn()
    return g, meeples, bag


def table_colour(rng: np.random.Generator, kind: str) -> np.ndarray:
    """BGR base colour of the table: "blue" (the tournament cloth), "colour" (any but field green /
    city brown) or "neutral" (white, pale or mid grey, black, light wood; game K's white table is
    Lab ~193,125,128, i.e. BGR ~190)."""
    if kind == "blue":
        return np.array(BLUE_CLOTH, float) * rng.uniform(0.8, 1.2, 3)
    if kind == "colour":
        while True:
            hsv = np.uint8([[[rng.integers(0, 180), rng.integers(30, 220), rng.integers(50, 220)]]])
            if not (20 <= hsv[0, 0, 0] <= 75) and not (5 <= hsv[0, 0, 0] <= 22 and hsv[0, 0, 1] > 80):
                break
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(float)
    u = rng.random()
    if u < 0.45:                                       # white / pale
        v = rng.uniform(170, 245)
    elif u < 0.7:                                      # grey
        v = rng.uniform(90, 170)
    elif u < 0.85:                                     # black / dark
        v = rng.uniform(15, 90)
    else:                                              # light wood (low saturation)
        hsv = np.uint8([[[rng.integers(8, 20), rng.integers(30, 90), rng.integers(140, 215)]]])
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(float)
    return v + rng.uniform(-6, 6, 3)                   # a slight warm / cool cast


def cloth(rng: np.random.Generator, H: int, W: int, kind: str | None = None) -> np.ndarray:
    if kind is None:
        kind = "blue" if rng.random() < 0.5 else "colour"
    base = table_colour(rng, kind)
    low = cv2.resize(rng.normal(0, 1, (H // 64 + 2, W // 64 + 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    img = base[None, None] * (1 + 0.08 * low[..., None]) + rng.normal(0, rng.uniform(2, 6), (H, W, 1))
    yy, xx = np.mgrid[0:H, 0:W]
    vig = 1 - 0.15 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 4 * rng.random()
    return np.clip(img * vig[..., None], 0, 255).astype(np.uint8)


def paste(img: np.ndarray, art: np.ndarray, cx: float, cy: float, ang: float, size: float, shadow: float = 0.0):
    """Paste a square image centred at (cx, cy) turned by ang (rad, image coords) at side `size` (in place)."""
    h, w = art.shape[:2]
    H, W = img.shape[:2]
    r = int(size * 0.8) + 6
    x0, y0 = max(int(cx) - r, 0), max(int(cy) - r, 0)
    x1, y1 = min(int(cx) + r, W), min(int(cy) + r, H)
    if x1 <= x0 or y1 <= y0:
        return
    sub = img[y0:y1, x0:x1]
    c, s = math.cos(ang), math.sin(ang)
    k = size / w
    A = np.array([[k * c, -k * s, 0], [k * s, k * c, 0]], np.float64)
    A[:, 2] = np.array([cx - x0, cy - y0]) - A[:, :2] @ np.array([w / 2, h / 2])
    sh, sw = sub.shape[:2]
    if shadow:
        m = cv2.warpAffine(np.ones((h, w), np.float32), A, (sw, sh))
        m = cv2.GaussianBlur(np.roll(m, (int(size * 0.05), int(size * 0.04)), (0, 1)), (0, 0), size * 0.06)
        sub[:] = (sub * (1 - shadow * m[..., None])).astype(np.uint8)
    warped = cv2.warpAffine(art, A, (sw, sh), flags=cv2.INTER_AREA)
    mask = cv2.warpAffine(np.ones((h, w), np.float32), A, (sw, sh), flags=cv2.INTER_LINEAR)[..., None]
    sub[:] = (sub * (1 - mask) + warped * mask).astype(np.uint8)


def tile_face(art: np.ndarray, rng: np.random.Generator, bevel: float = 0.55) -> np.ndarray:
    a = art.astype(np.float32)
    a = a * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12)
    b = max(2, int(0.035 * a.shape[0]))                     # dark bevel / seam
    a[:b] *= bevel; a[-b:] *= bevel; a[:, :b] *= bevel; a[:, -b:] *= bevel
    return np.clip(a, 0, 255).astype(np.uint8)


def exposure(art: dict, gain: float, sat: float) -> dict:
    """All tile faces of a board darker and greyer, as a camera exposed for a white table shows them:
    game K's field green is HSV V ~124, S ~160 against V ~155, S ~155 on the old footage and
    V 155-180, S 190-215 on plain synthetic faces."""
    out = {}
    for t, a in art.items():
        hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= sat
        hsv[..., 2] *= gain
        out[t] = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out


def tile_back(n: int, rng: np.random.Generator) -> np.ndarray:
    """Face-down tile: pink (training footage), grey (other print runs) or dark grey."""
    kind = rng.integers(3)
    if kind == 0:
        col = np.array([rng.uniform(120, 170), rng.uniform(130, 175), rng.uniform(190, 235)])
    elif kind == 1:
        col = np.full(3, rng.uniform(120, 200)) + rng.uniform(-8, 8, 3)
    else:
        col = np.full(3, rng.uniform(50, 110)) + rng.uniform(-6, 6, 3)
    a = np.zeros((n, n, 3), np.float32) + col
    cv2.ellipse(a, (n // 2, n // 2), (n // 4, n // 5), rng.uniform(0, 180), 0, 300, (col * 0.7).tolist(), 3)
    a[:3] *= 0.7; a[-3:] *= 0.7; a[:, :3] *= 0.7; a[:, -3:] *= 0.7
    return np.clip(a + rng.normal(0, 6, a.shape), 0, 255).astype(np.uint8)


def clutter(img: np.ndarray, p: float, rng: np.random.Generator, avoid: list) -> None:
    """Off-board objects, all background: single face-down tiles, a score track, a box, a broadcast inset."""
    H, W = img.shape[:2]

    def free(c, r):
        return all(math.hypot(c[0] - a[0], c[1] - a[1]) > r + 1.2 * p for a in avoid)
    for _ in range(int(rng.integers(0, 4))):                               # single backs
        c = rng.uniform(0, 1, 2) * [W, H]
        if free(c, p):
            paste(img, tile_back(110, rng), c[0], c[1], rng.uniform(-math.pi, math.pi), p, shadow=0.3)
    if rng.random() < 0.3:                                                 # score track: cream strip of squares
        L, w = int(rng.uniform(4, 9) * p), int(rng.uniform(0.6, 1.0) * p)
        track = np.full((w, L, 3), (rng.uniform(170, 220), rng.uniform(200, 235), rng.uniform(210, 245)), np.uint8)
        for k in range(0, L, max(8, w // 2)):
            cv2.rectangle(track, (k, 2), (k + max(8, w // 2) - 3, w - 3), (90, 110, 140), 1)
            cv2.putText(track, str(k // max(8, w // 2)), (k + 3, w // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (40, 40, 40), 1)
        c = rng.uniform(0, 1, 2) * [W, H]
        if free(c, L / 2):
            sq = np.zeros((L, L, 3), np.uint8)
            sq[(L - w) // 2:(L - w) // 2 + w] = track
            m = np.zeros((L, L), np.uint8); m[(L - w) // 2:(L - w) // 2 + w] = 1
            _paste_masked(img, sq, m, c, rng.uniform(-math.pi, math.pi))
    if rng.random() < 0.25:                                                # a box / lid
        a, b = int(rng.uniform(2, 4) * p), int(rng.uniform(1.5, 3) * p)
        col = (rng.uniform(20, 120), rng.uniform(20, 80), rng.uniform(60, 200))
        box = np.clip(np.full((b, a, 3), col, np.float32) + rng.normal(0, 10, (b, a, 3)), 0, 255).astype(np.uint8)
        cv2.putText(box, "CARCA", (5, b // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 230, 230), 2)
        cv2.rectangle(box, (2, 2), (a - 3, b - 3), (20, 20, 20), 3)
        c = rng.uniform(0, 1, 2) * [W, H]
        if free(c, max(a, b) / 2):
            L = int(math.hypot(a, b)) + 2
            sq = np.zeros((L, L, 3), np.uint8); m = np.zeros((L, L), np.uint8)
            y0, x0 = (L - b) // 2, (L - a) // 2
            sq[y0:y0 + b, x0:x0 + a] = box; m[y0:y0 + b, x0:x0 + a] = 1
            _paste_masked(img, sq, m, c, rng.uniform(-math.pi, math.pi))
    if rng.random() < 0.2:                                                 # broadcast picture-in-picture (axis-aligned, in a corner)
        a, b = int(W * rng.uniform(0.15, 0.3)), int(H * rng.uniform(0.1, 0.2))
        low = cv2.resize(rng.uniform(0, 255, (6, 8, 3)).astype(np.uint8), (a, b), interpolation=cv2.INTER_CUBIC)
        low = np.clip(low.astype(np.float32) + rng.normal(0, 25, low.shape), 0, 255).astype(np.uint8)
        y0 = 0 if rng.random() < 0.5 else H - b
        x0 = 0 if rng.random() < 0.5 else W - a
        img[y0:y0 + b, x0:x0 + a] = low


def _paste_masked(img, sq, m, c, ang):
    H, W = img.shape[:2]
    L = sq.shape[0]
    A = cv2.getRotationMatrix2D((L / 2, L / 2), math.degrees(ang), 1.0)
    A[:, 2] += np.array([c[0] - L / 2, c[1] - L / 2])
    w = cv2.warpAffine(sq, A, (W, H))
    mm = cv2.warpAffine(m.astype(np.float32), A, (W, H))[..., None]
    img[:] = (img * (1 - mm) + w * mm).astype(np.uint8)


def shade_blobs(img: np.ndarray, p: float, rng: np.random.Generator) -> None:
    """1-3 soft grey shadows (of hands and arms above the table) over table and tiles alike (in place).
    On game K's white table they reach L 120 from L 193, i.e. down to ~0.6 of the light."""
    H, W = img.shape[:2]
    m = np.zeros((H, W), np.float32)
    for _ in range(int(rng.integers(1, 4))):
        c = (int(rng.uniform(0, W)), int(rng.uniform(0, H)))
        ax = (int(rng.uniform(1, 4) * p), int(rng.uniform(0.5, 2) * p))
        cv2.ellipse(m, c, ax, rng.uniform(0, 180), 0, 360, float(rng.uniform(0.15, 0.42)), -1)
    m = cv2.GaussianBlur(m, (0, 0), rng.uniform(0.3, 1.0) * p)
    img[:] = np.clip(img * (1 - m[..., None]), 0, 255).astype(np.uint8)


def arm_shadow(img: np.ndarray, occ: np.ndarray, p: float, rng: np.random.Generator) -> None:
    """The shadow an arm drawn by add_occluders throws beside itself (not on itself)."""
    dx, dy = (rng.uniform(-0.6, 0.6, 2) * p).astype(int)
    m = np.roll(cv2.GaussianBlur(occ.astype(np.float32), (0, 0), rng.uniform(0.15, 0.5) * p), (dy, dx), (0, 1))
    m *= rng.uniform(0.2, 0.4) * (occ == 0)
    img[:] = np.clip(img * (1 - m[..., None]), 0, 255).astype(np.uint8)


def soften(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A low-bitrate stream (game K): detail lost to down-and-up scaling, smeared colour, blockier JPEG."""
    H, W = img.shape[:2]
    f = rng.uniform(0.45, 0.8)
    img = cv2.resize(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_LINEAR)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.5))
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycc[..., 1:] = cv2.GaussianBlur(ycc[..., 1:], (0, 0), rng.uniform(1.5, 3.5))
    img = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    img = np.clip(img + rng.normal(0, rng.uniform(1, 4), img.shape), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(15, 45))])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def meeple_img(colour, n: int) -> np.ndarray:
    img = np.zeros((n, n, 4), np.uint8)
    s = n / 20
    pts = np.array([[10, 1], [13, 4], [12, 7], [19, 9], [18, 12], [13, 11], [16, 19], [11, 19], [10, 15], [9, 19],
                    [4, 19], [7, 11], [2, 12], [1, 9], [8, 7], [7, 4]], float) * s
    cv2.fillPoly(img, [pts.astype(np.int32)], (*colour, 255))
    cv2.polylines(img, [pts.astype(np.int32)], True, (20, 20, 20, 255), 1)
    return img


def render(seed: int, edition: str | None = None, origin_shift=(0.0, 0.0), push_mode=None, clean: bool = False,
           wide: bool = False, table: str | None = None, soft: bool | None = None, shadows: bool | None = None
           ) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """One synthetic frame -> (image, ignore mask, labels).

    edition, table, soft, shadows   None = drawn: without `wide` the v1/v2 boards (c3 art, blue or
                  coloured cloth, the normal camera softness, no shadows); with `wide` (synth2) c2 or
                  c3 art half and half, table blue 30 % / colour 25 % / neutral 45 %, a low-bitrate
                  picture on 45 % and hand shadows on 40 % of boards; tile faces darker and greyer
                  (`exposure`) on 60 % and fainter seams
    origin_shift  move the whole board by this many tiles (x, y) -- for tests of `locate`
    push_mode     None = random (35 % of boards); "none"; or (axis, fraction of the rows/columns, tiles)
                  to push the rows (axis 0: a horizontal shift of the lower rows) out of line
    clean         no hands, no drawn tiles beside the board (tests)
    """
    rng = np.random.default_rng(seed)
    prng = random.Random(seed)
    n_tiles = int(rng.choice([rng.integers(2, 15), rng.integers(15, 45), rng.integers(45, 73)]))
    g, meeples, bag = random_board(prng, n_tiles)
    H, W = int(rng.integers(850, 1011)), int(rng.integers(760, 1151))
    if wide:
        wrng = np.random.default_rng((seed, 7))         # own stream for the choices `wide` adds
        edition = edition or ("c2" if wrng.random() < 0.5 else "c3")
        u = wrng.random()
        table = table or ("blue" if u < 0.3 else "colour" if u < 0.55 else "neutral")
        soft = bool(wrng.random() < 0.45) if soft is None else soft
        shadows = bool(wrng.random() < 0.4) if shadows is None else shadows
    edition = edition or "c3"
    img = cloth(rng, H, W, table)
    ignore = np.zeros((H, W), np.uint8)
    p = float(rng.uniform(56, 65))
    phi = math.radians(rng.uniform(-5, 5))
    art = load_edition(edition, 110)
    bevel = 0.55
    if wide:
        if wrng.random() < 0.6:
            art = exposure(art, wrng.uniform(0.65, 1.0), wrng.uniform(0.65, 1.0))
        bevel = wrng.uniform(0.55, 0.9)                 # game K's seams are faint
    cells = list(g.board)
    xs, ys = [c[0] for c in cells], [c[1] for c in cells]
    mx, my = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    origin = np.array([W / 2, H / 2]) + rng.uniform(-0.15, 0.15, 2) * [W, H]
    R = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    origin = origin + R @ (np.asarray(origin_shift, float) * p)
    push = None
    if isinstance(push_mode, tuple):
        axis, frac, amt = push_mode
        vals = sorted({c[1 - axis] for c in cells})
        amount = np.zeros(2)
        amount[axis] = amt * p
        push = (axis, vals[int(frac * (len(vals) - 1))], amount)
    elif push_mode is None and rng.random() < 0.35 and len(cells) > 6:
        axis = int(rng.integers(2))
        vals = sorted({c[1 - axis] for c in cells})
        if len(vals) > 2:
            cut = vals[int(rng.integers(1, len(vals)))]
            amount = np.zeros(2)
            amount[axis] = rng.uniform(-0.5, 0.5) * p
            amount[1 - axis] = rng.uniform(0, 0.12) * p
            push = (axis, cut, amount)
    # face-down stacks (background) first, to the side
    for _ in range(int(rng.integers(0, 3))):
        sx, sy = rng.uniform(0.05, 0.95) * W, rng.uniform(0.05, 0.95) * H
        for k in range(int(rng.integers(2, 8))):
            paste(img, tile_back(110, rng), sx + rng.normal(0, 3), sy + k * p * rng.uniform(0.95, 1.1),
                  rng.normal(0, math.radians(4)), p, shadow=0.3)
    if not clean:
        bx = [origin + R @ np.array([(x - mx) * p, (y - my) * p]) for (x, y) in cells]
        clutter(img, p, rng, bx)
    labels = []
    for (x, y), t in g.board.items():
        off = (R @ np.array([(x - mx) * p, (y - my) * p]))
        c = origin + off + rng.normal(0, 1.5, 2)
        if push is not None and (x, y)[1 - push[0]] >= push[1]:
            c = c + R @ push[2]
        ang = phi + math.radians(rng.normal(0, 0.8))
        paste(img, tile_face(rotate(art[t["type"]], t["rot"]), rng, bevel), c[0], c[1], ang, p - 1, shadow=0.35)
        labels.append({"x": c[0], "y": c[1], "angle": ang, "size": p, "type": t["type"], "rot": int(t["rot"]),
                       "cell": [x, y], "on_board": True})
    # drawn tiles beside the board: face up, any angle (they are tiles, so they are labelled)
    left = list(bag)
    for _ in range(int(rng.integers(0, 4)) if left and not clean else 0):
        tt = prng.choice(left)
        for _try in range(20):
            c = np.array([rng.uniform(0.05, 0.95) * W, rng.uniform(0.05, 0.95) * H])
            if all(math.hypot(c[0] - l["x"], c[1] - l["y"]) > 1.6 * p for l in labels):
                ang = rng.uniform(-math.pi, math.pi)
                r = int(rng.integers(4))
                paste(img, tile_face(rotate(art[tt], r), rng, bevel), c[0], c[1], ang, p - 1, shadow=0.35)
                labels.append({"x": c[0], "y": c[1], "angle": ang, "size": p, "type": tt, "rot": r, "cell": None, "on_board": False})
                break
    # meeples
    by_cell = {tuple(l["cell"]): l for l in labels if l["cell"] is not None}
    for (x, y, u, v, who) in meeples:
        if rng.random() < 0.3:
            continue
        l = by_cell[(x, y)]
        ca, sa = math.cos(l["angle"]), math.sin(l["angle"])
        dx, dy = (u - 0.5) * p, (v - 0.5) * p
        mxp, myp = l["x"] + ca * dx - sa * dy, l["y"] + sa * dx + ca * dy
        mi = meeple_img(MEEPLE_COLOURS[who], 40)
        n = p * rng.uniform(0.32, 0.42)
        k = n / 40
        a = rng.uniform(0, 2 * math.pi)
        A = np.array([[k * math.cos(a), -k * math.sin(a), 0], [k * math.sin(a), k * math.cos(a), 0]])
        A[:, 2] = np.array([mxp, myp]) - A[:, :2] @ np.array([20, 20])
        bx0, by0 = max(int(mxp) - 40, 0), max(int(myp) - 40, 0)
        sub = img[by0:int(myp) + 40, bx0:int(mxp) + 40]
        if sub.size == 0:
            continue
        A[:, 2] -= [bx0, by0]
        wm = cv2.warpAffine(mi, A, (sub.shape[1], sub.shape[0]), flags=cv2.INTER_LINEAR)
        al = wm[..., 3:4].astype(np.float32) / 255
        sub[:] = (sub * (1 - al) + wm[..., :3] * al).astype(np.uint8)
    if shadows:
        shade_blobs(img, p, rng)
    # hands / arms over the board (ignore regions)
    if rng.random() < 0.45 and not clean:
        occ = add_occluders(img, rng, scale=2.0)
        ignore |= cv2.dilate(occ, np.ones((9, 9), np.uint8))
        if shadows:
            arm_shadow(img, occ, p, rng)
    # slight perspective
    d = rng.uniform(-0.015, 0.015, (4, 2)) * [W, H]
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    Mp = cv2.getPerspectiveTransform(src, (src + d).astype(np.float32))
    img = cv2.warpPerspective(img, Mp, (W, H), borderMode=cv2.BORDER_REFLECT)
    ignore = cv2.warpPerspective(ignore, Mp, (W, H), flags=cv2.INTER_NEAREST)
    for l in labels:
        pts = cv2.perspectiveTransform(np.float32([[[l["x"], l["y"]], [l["x"] + math.cos(l["angle"]), l["y"] + math.sin(l["angle"])]]]), Mp)[0]
        l["x"], l["y"] = float(pts[0, 0]), float(pts[0, 1])
        l["angle"] = float(math.atan2(pts[1, 1] - pts[0, 1], pts[1, 0] - pts[0, 0]))
    # camera softness: blur, noise, JPEG (or a low-bitrate stream)
    if soft:
        img = soften(img, rng)
    else:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.2))
        img = np.clip(img + rng.normal(0, rng.uniform(1, 4), img.shape), 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 90))])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    labels = [l for l in labels if 0 <= l["x"] < W and 0 <= l["y"] < H and not ignore[int(l["y"]), int(l["x"])]]
    return img, ignore, labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--wide", action="store_true", help="both editions, neutral tables, shadows, low-bitrate boards")
    ap.add_argument("--out", default="synth", help="folder under data/det/ (a name starting with 'synth')")
    a = ap.parse_args()
    assert a.out.startswith("synth")
    OUT = DET_DIR / a.out
    cv2.setNumThreads(2)
    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    (OUT / "cloth").mkdir(parents=True, exist_ok=True)
    recs = []
    t0 = time.time()
    for k in range(a.n):
        img, ign, labels = render(a.seed + k, wide=a.wide)
        name = f"{k:05d}"
        cv2.imwrite(str(OUT / "frames" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cl = np.where(ign > 0, 0, 255).astype(np.uint8)
        cl = cv2.resize(cl, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(OUT / "cloth" / f"{name}.png"), cl)
        recs.append({"t": float(k), "frame": f"frames/{name}.jpg", "cloth": f"cloth/{name}.png", "tiles": labels,
                     "ignore_tiles": float(ign.sum() / labels[0]["size"] ** 2) if labels else 0.0})
        if k % 100 == 0:
            print(f"{k}/{a.n} ({time.time() - t0:.0f}s)", flush=True)
            if k < 400:
                from .det_dataset import draw_overlay
                rr = {**recs[-1], "n_read": len(labels)}
                cv2.imwrite(str(OUT / f"overlay_{name}.jpg"), draw_overlay(img, rr, cl), [cv2.IMWRITE_JPEG_QUALITY, 85])
    summary = {"game": a.out, "wide": a.wide, "frames": len(recs), "labelled_tiles": int(sum(len(r["tiles"]) for r in recs)),
               "frames_with_ignore": float(np.mean([r["ignore_tiles"] > 0.25 for r in recs])), "wall_s": time.time() - t0}
    save_json({"summary": summary, "frames": recs}, OUT / "labels.json", indent=0, default=float)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
