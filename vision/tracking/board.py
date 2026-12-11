"""Finding the board and keeping it: the lattice, the table colour, the play-area edge, hands over the board."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from carcassonne.engine import Game

from ..classify import CANDS, PAD, S
from ..grid import Lattice, components, fit_lattice, occupancy, table_mask, tile_coloured
from ..solve import solve_board
from .common import D_CANDS, NEIGH, changed_share, grey_thumb

# read_past_roi (BoardMixin._past_roi)
CLOTH_SAMPLES = np.linspace(0.1, 0.9, 7)          # 7 x 7 points over a cell for the bare-cloth test
CLOTH_SHARE = 0.9                                 # this share of them on table colour = bare cloth all over
THUMB_RING = 0.15                                 # stillness is judged on the cell and a ring this wide (as _still)
THUMB_MIN_PX = 8                                  # a sliver at the picture edge is too small to compare
OPENED_SHARE = 0.4                                # thumbnail this much changed between two still looks: laid / moved
FILL_SAMPLES = np.linspace(0.15, 0.85, 5)         # the middle of the cell, the box grid.occupancy fills
FILL_SHARE = 0.5                                  # tile-coloured share for an occupied cell (grid.occupancy min_fill)
# read_partial (BoardMixin._past_roi): a cell beyond the play area read from its visible part
STATIC_RANGE = 10                                 # grey levels: a pixel that never left this range since the first
                                                  # look never changed - a broadcast graphic (or untouched cloth); it
                                                  # cannot show a tile laid since (graphics: range 0-3)
HIDDEN_GROW = 2                                   # px: hidden pixels grown by this, for the soft edge of a graphic
VIS_SAMPLES = np.linspace(0.05, 0.95, 10)         # 10 x 10 points over a cell for its visible share
WHOLE_SHARE = 0.97                                # visible share from which a cell counts as wholly visible
PARTIAL_REACH = 1.0                               # a partly visible cell may reach this many tile widths further
                                                  # than read_past_roi (its hidden part lies out of the picture)
PARTIAL_RINGS = 2                                 # cells this many steps from the board are watched for bare cloth


@dataclass
class PastRoi:
    """What read_past_roi keeps about cells beside the board beyond the play area."""
    readable: set = field(default_factory=set)        # cells readable on this look (reset every look)
    ext: tuple | None = None                          # the play area grown by read_past_roi (camera px)
    is_table: np.ndarray | None = None                # table mask over ext (the play-area one reports all outside as table)
    cloth_seen: dict = field(default_factory=dict)    # cell -> last look showing it all bare cloth
    prev: dict = field(default_factory=dict)          # cell -> its grey_thumb on the last look
    still: dict = field(default_factory=dict)         # ... and on the last still look
    opened: set = field(default_factory=set)          # cells seen to change between two still looks
    logged: dict = field(default_factory=dict)        # cell -> (time, verdict) of its last past_roi timeline entry
    # read_partial
    lo: np.ndarray | None = None                      # per camera pixel: lowest grey value on any look so far
    hi: np.ndarray | None = None                      # ... and highest
    vis: np.ndarray | None = None                     # camera mask, this look: 1 = pixel has changed (shows the table side)
    partial: dict = field(default_factory=dict)       # cell -> visible share, cells read from their visible part on this look
    part_read: set = field(default_factory=set)       # cells whose tile was placed from a partial read


def cell_quad(lat: Lattice, g: tuple) -> np.ndarray:
    """Camera pixels of the four corners of cell g."""
    p = lat.pitch
    x, y = lat.cell_xy(*g)
    return lat.to_camera(np.array([[x, y], [x + p, y], [x + p, y + p], [x, y + p]]))


def within(q: np.ndarray, box: tuple, e: float) -> bool:
    """Do the points q lie inside box (x0, y0, x1, y1), give or take e pixels?"""
    x0, y0, x1, y1 = box
    return bool(q[:, 0].min() >= x0 - e and q[:, 1].min() >= y0 - e and q[:, 0].max() <= x1 + e and q[:, 1].max() <= y1 + e)


def cell_points(lat: Lattice, g: tuple, u: np.ndarray) -> np.ndarray:
    """Camera pixels (int, not clipped) of the grid u x u of points on cell g (u in tile widths)."""
    p = lat.pitch
    x, y = lat.cell_xy(*g)
    return np.round(lat.to_camera(np.array([[x + a * p, y + b * p] for a in u for b in u]))).astype(int)


def clipped(q: np.ndarray, shape: tuple) -> np.ndarray:
    """Points q moved onto the nearest pixel of a picture of this shape."""
    H, W = shape[:2]
    q[:, 0] = np.clip(q[:, 0], 0, W - 1)
    q[:, 1] = np.clip(q[:, 1], 0, H - 1)
    return q


def seen_points(lat: Lattice, g: tuple, u: np.ndarray, shape: tuple, vis: np.ndarray | None = None) -> np.ndarray:
    """The grid u x u of points on cell g to judge it by.  Without a visible mask: all of
    them, moved onto the picture (clipped).  With one (read_partial): only those inside the
    picture where vis is set - the hidden part says nothing about the cell."""
    q = cell_points(lat, g, u)
    if vis is None:
        return clipped(q, shape)
    H, W = shape[:2]
    q = q[(q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)]
    return q[vis[q[:, 1], q[:, 0]] > 0]


def visible_share(vis: np.ndarray, lat: Lattice, g: tuple) -> float:
    """Share of cell g that the picture shows: inside it and not under a static graphic."""
    return len(seen_points(lat, g, VIS_SAMPLES, vis.shape, vis)) / VIS_SAMPLES.size ** 2


def changed_mask(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """1 where a pixel's grey value has moved by STATIC_RANGE or more since the first look;
    the never-changed rest (graphics) grown by HIDDEN_GROW px, so their soft edges are out."""
    moved = ((hi.astype(np.int16) - lo) >= STATIC_RANGE).astype(np.uint8)
    return cv2.erode(moved, np.ones((2 * HIDDEN_GROW + 1,) * 2, np.uint8))


def visible_mask(changed: np.ndarray, is_table: np.ndarray, box: tuple) -> np.ndarray:
    """Camera pixels that show the table side: inside box, and changed since the first look
    or cloth-coloured now.  Hidden is what never changed and is not cloth - a broadcast
    graphic (untouched cloth stays visible, so a cell can be seen bare before its tile)."""
    x0, y0, x1, y1 = box
    vis = np.zeros_like(changed)
    vis[y0:y1, x0:x1] = changed[y0:y1, x0:x1] | (is_table[y0:y1, x0:x1] > 0)
    return vis


def tile_fill(frame: np.ndarray, is_table: np.ndarray, lat: Lattice, g: tuple, vis: np.ndarray | None = None) -> float:
    """Tile-coloured share of the middle of cell g (the rule of grid.occupancy, on samples;
    given vis, on its visible samples only)."""
    q = seen_points(lat, g, FILL_SAMPLES, is_table.shape, vis)
    if not len(q):
        return 0.0
    hsv = cv2.cvtColor(frame[q[:, 1], q[:, 0]][None], cv2.COLOR_BGR2HSV)[0]
    return float(tile_coloured(hsv, is_table[q[:, 1], q[:, 0]]).mean())


def ring_thumb(frame: np.ndarray, q: np.ndarray, p: float) -> np.ndarray | None:
    """grey_thumb of the cell with corners q and a thin ring round it (None: too small)."""
    H, W = frame.shape[:2]
    r = THUMB_RING * p
    xa, ya = int(max(q[:, 0].min() - r, 0)), int(max(q[:, 1].min() - r, 0))
    xb, yb = int(min(q[:, 0].max() + r, W)), int(min(q[:, 1].max() + r, H))
    if xb - xa < THUMB_MIN_PX or yb - ya < THUMB_MIN_PX:
        return None
    return grey_thumb(frame[ya:yb, xa:xb])


class BoardMixin:
    """Part of vision.tracker.GameTracker: works on its state (self.game, self.lat, ...)."""

    def _lattice(self, shape: tuple) -> Lattice:
        h, w = shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), self.angle, 1.0)
        o = cv2.transform(self.origin_cam.reshape(1, 1, 2).astype(np.float32), M).reshape(2)
        return Lattice(angle=self.angle, pitch=self.pitch, ox=float(o[0]) - self.pitch / 2, oy=float(o[1]) - self.pitch / 2,
                       M=M, size=(w, h), score=1.0)

    def _recalibrate(self, board: np.ndarray, lat: Lattice) -> None:
        """Re-locate known tiles and let them correct the lattice origin and pitch.

        Each known tile reports how far it sits from where the lattice says it should
        be.  A common offset means the layout was bumped; an offset that grows with
        distance from the origin means the pitch is slightly off.
        """
        self.check = {"good": 0, "bad": 0, "strong": 0}
        cells = [g for g in self.info if g in self.game.board and not self._blocked(lat, g) and self._inside(lat, g)]
        if not cells:
            return
        if len(cells) > 14:                                # a spread sample is enough
            cells.sort(key=lambda g: (g[0] + 3 * g[1]))
            cells = cells[:: max(1, len(cells) // 14)]
        recent = self._recent()
        rows = []
        px = lat.pitch / S
        for g in cells:
            crop = self.clf.crop(board, lat, *g)
            if crop is None:
                continue
            dx, dy, cost, tpl = self.clf.align(crop, self.info[g]["cand"])
            if cost > 0.9 * self.cfg.not_tile_cost or max(abs(dx), abs(dy)) >= PAD:
                # Not where it was.  An older tile does not leave the board: either
                # something that is not a tile lies over it (graphics, a sleeve), or the
                # board itself has moved and another tile / bare table is there now.
                if g not in recent and self._displaced(lat, crop, g):
                    self.check["bad"] += 1
                    if g not in self.empty_ok and self._table_share(lat, g) > 0.7:
                        self.check["strong"] += 1          # bare table where an older tile lay: impossible in play
                continue                                   # hidden or hopeless: no vote
            self.reverify.discard(g)
            self.empty_ok.discard(g)
            if g not in recent:
                self.check["good"] += 1
            rows.append((g[0], g[1], dx * px, dy * px))
            self.info[g]["shift"] = np.array([dx, dy], np.float64)
            self.info[g]["tpl"] = tpl
        if not rows:
            return
        r = np.array(rows)
        off = np.array([np.median(r[:, 2]), np.median(r[:, 3])])
        scale = rot = 0.0
        if len(rows) >= 4 and max(np.ptp(r[:, 0]), np.ptp(r[:, 1])) >= 2:
            # shift_x ~ ox + scale * X - rot * Y ;  shift_y ~ oy + scale * Y + rot * X
            X, Y = r[:, 0] * lat.pitch, r[:, 1] * lat.pitch
            one, zero = np.ones(len(r)), np.zeros(len(r))
            both = min(np.ptp(r[:, 0]), np.ptp(r[:, 1])) >= 2 and len(rows) >= 6
            cols_x = [one, zero, X] + ([-Y] if both else [])
            cols_y = [zero, one, Y] + ([X] if both else [])
            A = np.concatenate([np.stack(cols_x, 1), np.stack(cols_y, 1)])
            b = np.concatenate([r[:, 2], r[:, 3]])
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            off, scale = sol[:2], float(np.clip(sol[2], -0.02, 0.02))
            if both:
                rot = float(np.clip(sol[3], -0.01, 0.01))
        # Individual tiles are always a little off; move the lattice only for a
        # displacement they share, and gently.
        if np.hypot(*off) > 1.0:
            step = 0.5 * off
            cam = lat.to_camera(np.array([[lat.ox + lat.pitch / 2 + step[0], lat.oy + lat.pitch / 2 + step[1]]]))[0]
            self.origin_cam = cam.astype(np.float64)
            for g in self.info:                            # shifts are stored relative to the lattice
                self.info[g]["shift"] = self.info[g]["shift"] - step / px
        # The camera does not turn or zoom during play: a few tiles must never be able to
        # rotate or rescale the lattice.  Stay near what tile identities last verified.
        if scale:
            self.pitch *= 1.0 + 0.5 * scale
        if rot:
            self.angle += 0.5 * float(np.degrees(rot))
        if self.ref_pitch:
            self.pitch = float(np.clip(self.pitch, self.ref_pitch * (1 - self.cfg.max_pitch_drift),
                                       self.ref_pitch * (1 + self.cfg.max_pitch_drift)))
        if self.ref_angle is not None:
            self.angle = float(np.clip(self.angle, self.ref_angle - self.cfg.max_angle_drift,
                                       self.ref_angle + self.cfg.max_angle_drift))
        if len(rows) >= 8 and self.check["bad"] == 0:
            # many tiles, all in place by their own artwork: that verifies the lattice too
            self.ref_angle, self.ref_pitch = self.angle, self.pitch

    def _inside(self, lat: Lattice, g: tuple, tol: float = 0.04) -> bool:
        """Does cell g lie wholly inside the play area (and the picture)?"""
        w, h = lat.size
        x0, y0, x1, y1 = self.cfg.roi or (0, 0, w, h)
        return within(cell_quad(lat, g), (max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)), tol * lat.pitch)

    def _readable(self, lat: Lattice, g: tuple) -> bool:
        """Inside the play area, or (read_past_roi) a cell beyond it found readable on this look."""
        return self._inside(lat, g) or g in self.past.readable

    def _beyond(self, lat: Lattice, g: tuple) -> bool:
        """A cell read beyond the play area on this look (read_past_roi).  Asked again of the
        lattice in hand: the lattice is refit after _past_roi (_recalibrate), and a cell on
        the border may then lie inside."""
        return g in self.past.readable and not self._inside(lat, g)

    def _det_box(self, lat: Lattice, g: tuple):
        """Where the trained detector may look for the tile of cell g: the play area, or the
        grown one for a cell read beyond it (read_past_roi)."""
        return self.past.ext if self._beyond(lat, g) else self.cfg.roi

    def _past_roi(self, frame: np.ndarray, lat: Lattice) -> dict:
        """read_past_roi: cells beside the board that reach beyond the play area, but lie
        wholly in the picture within cfg.read_past_roi tile widths of it.

        Such a cell is readable on this look (-> past.readable) if it was once seen as bare
        cloth all over, or seen to change between two still looks (so it is not under
        broadcast graphics or a score board lying there for good), and has not changed since
        the last look (nothing moving over it).  Returns those of them that hold something
        tile-coloured (fill share, as grid.occupancy), to be added to the occupancy of this look.

        read_partial: a cell only partly shown - reaching out of the picture, or partly under
        a broadcast graphic (pixels that never changed, see changed_mask) - is judged on its
        visible part alone and noted in past.partial, if at least cfg.read_partial of it shows.
        """
        cfg, game, past = self.cfg, self.game, self.past
        past.readable, past.partial = set(), {}
        if not cfg.read_past_roi or game is None or self.table_lab is None:
            return {}
        past.ext = self._grown_roi(lat)
        partial = bool(cfg.read_partial)
        changed = self._update_changed(frame) if partial else None
        reach = cfg.read_past_roi + PARTIAL_REACH if partial else cfg.read_past_roi
        # (read_partial: one ring further, so a cell is seen bare before its tile even when it
        #  is laid against a tile that can itself only be read later - G (-2,6) beside (-3,6))
        cells = self._past_cells(lat, self._grown_roi(lat, reach, clip=not partial), rings=PARTIAL_RINGS if partial else 1)
        if not cells:
            past.prev = {}
            return {}
        box = self._grown_roi(lat, reach)                  # the table mask must cover partly visible cells too
        past.is_table = is_t = table_mask(frame, box, colour=self.table_lab)[0]
        vis = past.vis = visible_mask(changed, is_t, box) if partial else None
        out, prev = {}, {}
        for c, q in cells:
            whole = within(q, past.ext, 0.04 * lat.pitch)
            cvis = None
            if vis is not None:
                share = visible_share(vis, lat, c)
                if cfg.read_partial <= share < WHOLE_SHARE:
                    past.partial[c], cvis = share, vis     # judged on its visible part
                elif not whole:
                    continue                               # too little of it shows, or wholly visible but too far out
            pts = seen_points(lat, c, CLOTH_SAMPLES, is_t.shape, cvis)
            if len(pts) and is_t[pts[:, 1], pts[:, 0]].mean() >= CLOTH_SHARE:
                past.cloth_seen[c] = self.t                # bare cloth all over: no graphics, no board, no stack
            small = ring_thumb(frame, q, lat.pitch)
            if small is None:
                continue
            prev[c] = small
            if not self._past_still(c, small) or (c not in game.board and c not in past.cloth_seen and c not in past.opened):
                continue
            past.readable.add(c)
            fill = tile_fill(frame, is_t, lat, c, cvis)
            if fill >= FILL_SHARE:
                out[c] = fill
        past.prev = prev
        return out

    def _update_changed(self, frame: np.ndarray) -> np.ndarray:
        """read_partial: fold this look into the per-pixel grey range since the first look and
        return the mask of pixels that have changed (changed_mask).  A graphic laid over the
        picture never changes; cloth under a tile laid since did."""
        past = self.past
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if past.lo is None or past.lo.shape != grey.shape:
            past.lo, past.hi = grey.copy(), grey.copy()
        else:
            np.minimum(past.lo, grey, out=past.lo)
            np.maximum(past.hi, grey, out=past.hi)
        return changed_mask(past.lo, past.hi)

    def _grown_roi(self, lat: Lattice, widths: float | None = None, clip: bool = True) -> tuple:
        """The play area grown by `widths` (default cfg.read_past_roi) tile widths, within the
        picture unless clip is False."""
        w, h = lat.size
        rx0, ry0, rx1, ry1 = self.cfg.roi or (0, 0, w, h)
        m = (self.cfg.read_past_roi if widths is None else widths) * lat.pitch
        if not clip:
            return int(rx0 - m), int(ry0 - m), int(rx1 + m), int(ry1 + m)
        return int(max(rx0 - m, 0)), int(max(ry0 - m, 0)), int(min(rx1 + m, w)), int(min(ry1 + m, h))

    def _past_cells(self, lat: Lattice, ext: tuple, rings: int = 1) -> list:
        """(cell, corner quad) of the known tiles and the empty cells up to `rings` steps from
        the board (or a hidden move) that lie inside ext but not inside the play area."""
        game = self.game
        grown, cand = set(game.board) | set(game.hidden), set(game.board)
        for _ in range(rings):
            near = {(g[0] + dx, g[1] + dy) for g in grown for dx, dy in NEIGH}
            cand |= near - set(game.board)
            grown |= near
        cells = []
        for c in cand:
            q = cell_quad(lat, c)
            if within(q, ext, 0.04 * lat.pitch) and not self._inside(lat, c):
                cells.append((c, q))
        return cells

    def _past_still(self, c: tuple, small: np.ndarray) -> bool:
        """Has cell c (its ring_thumb `small`) not changed since the last look?  On a still
        look, also note whether it changed since the last still one (-> past.opened):
        something was laid or moved there (H (-8,2): the score board lay over it until it
        was pushed aside and the tile laid).  Graphics never change like that."""
        past = self.past
        before = past.prev.get(c)
        still = before is not None and before.shape == small.shape and changed_share(small, before) <= self.cfg.cell_motion
        if still:
            last = past.still.get(c)
            if last is not None and last.shape == small.shape and changed_share(small, last) > OPENED_SHARE:
                past.opened.add(c)
            past.still[c] = small
        return still

    def _edge_sides(self, lat: Lattice, g: tuple) -> set:
        """Sides of the play area that cell g reaches over (empty if it is wholly inside)."""
        p = lat.pitch
        x, y = lat.cell_xy(*g)
        q = lat.to_camera(np.array([[x, y], [x + p, y], [x + p, y + p], [x, y + p]]))
        w, h = lat.size
        x0, y0, x1, y1 = self.cfg.roi or (0, 0, w, h)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        e = 0.04 * p
        out = set()
        if q[:, 0].min() < x0 - e: out.add("west")
        if q[:, 0].max() > x1 + e: out.add("east")
        if q[:, 1].min() < y0 - e: out.add("north")
        if q[:, 1].max() > y1 + e: out.add("south")
        return out

    def _visible_table_share(self, lat: Lattice, g: tuple) -> tuple[float, int]:
        """Share of bare table over the part of cell g that lies inside the play area, and
        how many of the 25 sample points that part holds."""
        if self._is_table is None:
            return 0.0, 0
        p = lat.pitch
        x, y = lat.cell_xy(*g)
        u = np.linspace(0.15, 0.85, 5)
        q = np.round(lat.to_camera(np.array([[x + a * p, y + b * p] for a in u for b in u]))).astype(int)
        H, W = self._is_table.shape
        x0, y0, x1, y1 = self.cfg.roi or (0, 0, W, H)
        ok = (q[:, 0] >= max(x0, 0)) & (q[:, 0] < min(x1, W)) & (q[:, 1] >= max(y0, 0)) & (q[:, 1] < min(y1, H))
        if not ok.any():
            return 0.0, 0
        return float(self._is_table[q[ok, 1], q[ok, 0]].mean()), int(ok.sum())

    def _tileish_share(self, lat: Lattice, g: tuple) -> float:
        """Share of the visible part of cell g that looks like tile face (field green or
        city orange / brown, as in grid.occupancy) - not skin-pale, sleeve, banner or table."""
        fr = getattr(self, "_frame", None)
        if fr is None or self._is_table is None:
            return 0.0
        p = lat.pitch
        x, y = lat.cell_xy(*g)
        u = np.linspace(0.15, 0.85, 5)
        q = np.round(lat.to_camera(np.array([[x + a * p, y + b * p] for a in u for b in u]))).astype(int)
        H, W = self._is_table.shape
        x0, y0, x1, y1 = self.cfg.roi or (0, 0, W, H)
        ok = (q[:, 0] >= max(x0, 0)) & (q[:, 0] < min(x1, W)) & (q[:, 1] >= max(y0, 0)) & (q[:, 1] < min(y1, H))
        if not ok.any():
            return 0.0
        hsv = cv2.cvtColor(fr[q[ok, 1], q[ok, 0]][None], cv2.COLOR_BGR2HSV)[0].astype(int)
        tile = (self._is_table[q[ok, 1], q[ok, 0]] == 0) & (hsv[:, 0] > 5) & (hsv[:, 0] < 60) \
            & (hsv[:, 1] > 60) & (hsv[:, 2] > 70)
        return float(tile.mean())

    def _watch_edge(self, lat: Lattice, cells: list) -> None:
        """Hidden moves.  A cell beside the board that the play-area edge cuts cannot be
        classified; but its visible part turning from bare table to tile, and staying so
        with hands clear, is a tile laid there - a turn.  Change is required, not mere
        occupancy: something tile-coloured lying beyond the edge from the start is not a move.

        The move is dated by the last look at which the cell still showed table
        (`table_any`), not by when the tile was confirmed: a passing hand or a partly
        covered look does not restart the clock, covered looks are counted instead."""
        cfg = self.cfg
        keep = {}
        for c in cells:
            w = self.edge_watch.get(c, {"table": 0, "first": None, "covered": 0, "last_table": None})
            # Not _blocked: a tile laid at the edge of the play area touches it, so it joins the
            # border-touching "arm" blob itself and would block its own cell for half a minute
            # (measured on G (-6,1): table until 674 s, covered from 675 s, "blocked" 675-725 s).
            # Only movement in or round the cell means "cannot tell now".
            blocked = not self._still(lat, c)
            share, npts = self._visible_table_share(lat, c)
            if self.trace_edge:
                self.edge_trace.append([round(self.t, 2), c[0], c[1], round(share, 2), npts, int(blocked),
                                        int(c in self.pending), int(self.hands), self.calm, w["table"], w["covered"]])
            if npts >= 6 and share >= 0.7:
                # still table, whatever moves around it: the tile cannot have been laid before now
                w["table_any"] = self.t
            if blocked or npts < 6:
                keep[c] = w
                continue
            if share >= 0.7:
                w = {"table": w["table"] + 1, "first": None, "covered": 0, "last_table": self.t, "table_any": self.t}
            elif w["table"] >= cfg.confirm_reads:
                w["first"] = w["first"] if w["first"] is not None else self.t
                if share <= 0.25:
                    w["covered"] += 1
                # R2: something tile-like, seen well enough (B: hands and the name banner at the
                # bottom edge made 22 hidden moves, 14 of them withdrawn)
                if self.t - w["first"] >= cfg.hidden_secs and w["covered"] >= 4 * cfg.hidden_secs * 0.5 \
                        and share <= 0.25 and npts >= 15 and self._tileish_share(lat, c) >= 0.5:
                    # (no "not blocked" here: a tile at the play-area edge blocks its own cell
                    #  for 30 s and the turn would be counted after later claims were made;
                    #  the fill of its tile is where rule 1 applies)
                    # Dated by the last look that still showed table, not by the first calm look
                    # that showed the tile: the tile itself keeps its cell "moving" for a long
                    # while (G (-6,1): table until 673 s, tile from 674 s, first calm look 725 s).
                    # its own cell's date only (_update_table_any), never a neighbour's; and only
                    # if the flip was seen (R1) - otherwise the slot inside the window is chosen
                    t_move = self.table_any.get(c) or w.get("table_any") or w["last_table"] or w["first"]
                    flip = self.table_flip.get(c)
                    if not (flip and flip[1]):
                        t_move = flip[0] if flip else self.t     # date not certain: counted now
                    self._hidden_move(c, min(t_move, w["first"]), w["last_table"])
                    continue
            keep[c] = w
        self.edge_watch = keep

    def _update_table_any(self, lat: Lattice) -> None:
        """For EVERY lattice cell round the board inside the play area, the last look at
        which its visible part showed bare table: every tile, wherever and whenever it is
        read, is dated by its own cell (never by a neighbour's)."""
        if self._is_table is None or not self.game.board:
            return
        xs = [c[0] for c in self.game.board] + [c[0] for c in self.game.hidden]
        ys = [c[1] for c in self.game.board] + [c[1] for c in self.game.hidden]
        ii, jj = np.meshgrid(np.arange(min(xs) - 3, max(xs) + 4), np.arange(min(ys) - 3, max(ys) + 4), indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
        p = lat.pitch
        u = np.linspace(0.15, 0.85, 5)
        du, dv = [a.ravel() for a in np.meshgrid(u, u, indexing="ij")]
        cx = np.array([lat.cell_xy(int(a), int(b)) for a, b in zip(ii, jj)], np.float64)
        pts = np.stack([cx[:, None, 0] + du[None, :] * p, cx[:, None, 1] + dv[None, :] * p], -1).reshape(-1, 2)
        q = np.round(lat.to_camera(pts)).astype(int).reshape(len(ii), len(du), 2)
        H, W = self._is_table.shape
        x0, y0, x1, y1 = self.cfg.roi or (0, 0, W, H)
        ok = (q[..., 0] >= max(x0, 0)) & (q[..., 0] < min(x1, W)) & (q[..., 1] >= max(y0, 0)) & (q[..., 1] < min(y1, H))
        val = np.zeros(ok.shape, np.float32)
        val[ok] = self._is_table[q[..., 1][ok], q[..., 0][ok]]
        n = ok.sum(1)
        share = val.sum(1) / np.maximum(n, 1)
        for a, b, nn, sh in zip(ii, jj, n, share):
            if nn < 6:
                continue                                   # not observable now (out of the play area)
            c = (int(a), int(b))
            if sh >= 0.7:
                self.table_any[c] = self.t
                self.table_flip.pop(c, None)
            elif c in self.table_any and c not in self.table_flip:
                # R1: the first observable look after the last table look.  The date is
                # certain only if it came right after it (we saw the flip; a hand arriving
                # counts); after a stretch unobserved the move lies somewhere in between.
                self.table_flip[c] = (self.t, self.t - self.cell_obs.get(c, -1e9) <= 3.0
                                      and self.cell_obs.get(c) == self.table_any[c])
            self.cell_obs[c] = self.t

    def _watch_hidden(self, lat: Lattice) -> None:
        """A hidden move whose cell shows bare table again, clearly and still, for several
        looks was not a tile (a parked drawn tile, a hand, a box): withdraw it."""
        game = self.game
        if self.verifies and self.t - self.verifies[-1]["t1"] < 30.0:
            self.hidden_table.clear()                      # just after a board move pieces are still being laid
            return                                         # back (G (-6,-1): table at 1403 s, its tile back at 1409 s)
        for c in list(game.hidden):
            share, npts = self._visible_table_share(lat, c)
            if npts >= 6 and share >= 0.7 and self._still(lat, c):
                self.hidden_table[c] = self.hidden_table.get(c, 0) + 1
            elif npts >= 6:
                self.hidden_table[c] = 0
            if self.hidden_table.get(c, 0) >= 8:
                log = [dict(e) for e in game.log if not (e["op"] == "hidden" and (e["x"], e["y"]) == c)]
                self._replay(log)
                self.hidden_table.pop(c, None)
                self.edge_watch.pop(c, None)
                self._reorder()
                self.timeline.append({"t": self.t, "ev": "hidden_withdrawn", "x": c[0], "y": c[1]})
                game = self.game

    def _table_share(self, lat: Lattice, g: tuple) -> float:
        """Share of the middle of cell g that shows bare table."""
        if self._is_table is None:
            return 0.0
        # (a cell read beyond the play area: the mask that covers it - the play-area one
        #  reports everything outside as table)
        past = self.past
        mask = past.is_table if g in past.readable and past.is_table is not None else self._is_table
        q = cell_points(lat, g, np.linspace(0.2, 0.8, 5))
        H, W = mask.shape
        ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
        if not ok.any():
            return 0.0
        return float(mask[q[ok, 1], q[ok, 0]].mean())

    def _bootstrap(self, frame: np.ndarray) -> None:
        """Find the start tile (always a D) - or, when joining late, the whole board so far."""
        cfg, clf = self.cfg, self.clf
        islands = self._islands(frame)
        if islands is None:
            return
        lat0 = fit_lattice(frame, cfg.roi, mask=islands)
        if lat0 is None:
            return
        occ = occupancy(lat0, frame, cfg.roi, is_table=self._is_table)
        if not occ:
            return
        board0 = lat0.warp(frame)
        isl_w = lat0.warp(islands * 255, cv2.INTER_NEAREST) > 127
        # Only what lies on the table as an island can start the game: arms and hands
        # reach in from the edge (and skin is tile-coloured), so cells they fill must not
        # outvote a lone start tile.  And only what is still: a tile being slid into
        # place, or a hand moving round it, is no start.
        occ = {c: f for c, f in occ.items() if self._island_share(isl_w, lat0, c) >= 0.5}
        if not occ:
            return
        comps = components(set(occ))
        still = [c for c in comps if all(self._still(lat0, g, grow=0.4) for g in c)]
        if not still or len(still[0]) < len(comps[0]):
            return                                         # the main group is moving: wait
        comps = still
        if len(comps[0]) == 1:
            # normal start of a game: one face-up tile.  If several lone blobs exist,
            # take the one that looks most like a start tile.
            best = None
            for comp in [c for c in comps if len(c) == 1][:5]:
                cell = next(iter(comp))
                x, y = lat0.cell_xy(*cell)
                m = int(0.6 * lat0.pitch)
                x0, y0 = max(int(x) - m, 0), max(int(y) - m, 0)
                patch = isl_w[y0:int(y + lat0.pitch) + m, x0:int(x + lat0.pitch) + m]
                if patch.sum() < 300:
                    continue
                # Size the tile by its coloured face, not by the island: the island
                # includes the soft shadow round the cardboard and comes out ~10 % fat.
                hsv = cv2.cvtColor(board0[y0:y0 + patch.shape[0], x0:x0 + patch.shape[1]], cv2.COLOR_BGR2HSV)
                face = patch & (hsv[..., 0] > 5) & (hsv[..., 0] < 60) & (hsv[..., 1] > 60) & (hsv[..., 2] > 70)
                face = cv2.morphologyEx(face.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                pts = cv2.findNonZero(face)
                if pts is None or len(pts) < 300:
                    continue
                (rcx, rcy), (rw, rh), _ = cv2.minAreaRect(pts)
                if min(rw, rh) < 0.75 * max(rw, rh):
                    continue                               # not square: not a single tile
                centre = np.array([rcx + x0, rcy + y0])
                pitch = float(max(rw, rh)) + 0.5
                lat = Lattice(lat0.angle, pitch, centre[0] - pitch / 2, centre[1] - pitch / 2, lat0.M, lat0.size, 1.0)
                crop = clf.crop(board0, lat, 0, 0)
                if crop is None:
                    continue
                clf.colour.fit([crop])
                for ed in clf.editions:                    # known to be a D: calibrate colour on it
                    for k in D_CANDS:
                        clf.edition = ed
                        clf.gain[:], clf.bias[:] = 1.0, 0.0
                        clf.fit_colour_map([crop])
                        for _ in range(2):
                            c, sh = clf.costs(crop)
                            clf.fit_colour_map([crop], [k], [tuple(sh[k])])
                        c, sh = clf.costs(crop)
                        if best is None or c[k] < best[0]:
                            best = (float(c[k]), ed, k, clf.gain.copy(), clf.bias.copy(), sh[k].copy(),
                                    int(clf.last_tpl[k]), c.copy(), lat, crop)
            if best is None or best[0] > 0.6 * cfg.not_tile_cost:
                return
            cost, ed, k, gain, bias, sh, tpl, cvec, lat, crop = best
            clf.edition, clf.gain, clf.bias = ed, gain, bias
            clf.colour.fit([crop])
            labels = {(0, 0): {"cand": k, "shift": sh, "tpl": tpl, "cost": cvec}}
            start = (0, 0)
        else:
            if self.game is not None:
                return                                     # mid-game we never re-bootstrap from a crowd
            lat = lat0
            crops = {c: clf.crop(board0, lat, *c) for c in comps[0]}
            crops = {c: v for c, v in crops.items() if v is not None}
            if not crops:
                return
            clf.colour.fit(list(crops.values()))
            clf.pick_edition(list(crops.values()))
            for _ in range(2):
                costs, shifts, tpls = {}, {}, {}
                for c, crop in crops.items():
                    costs[c], shifts[c] = clf.costs(crop)
                    tpls[c] = clf.last_tpl.copy()
                res = solve_board(costs)
                cells = list(res)
                clf.fit_colour_map([crops[c] for c in cells], [res[c]["cand"] for c in cells],
                                   [tuple(shifts[c][res[c]["cand"]]) for c in cells])
            # joining a game in progress: only trust it if every cell really looks like a tile
            if any(float(costs[c].min()) > cfg.not_tile_cost for c in costs) or not all(r["legal"] for r in res.values()):
                return
            labels = {c: {"cand": r["cand"], "shift": shifts[c][r["cand"]], "tpl": int(tpls[c][r["cand"]]), "cost": costs[c]}
                      for c, r in res.items()}
            ds = [c for c, r in res.items() if r["type"] == "D"]
            start = min(ds, key=lambda c: res[c]["cost"]) if ds else min(res, key=lambda c: float(costs[c][D_CANDS].min()))
            if not ds:
                k = D_CANDS[int(np.argmin(costs[start][D_CANDS]))]
                labels[start].update(cand=k, shift=shifts[start][k], tpl=int(tpls[start][k]))
        self.pitch, self.angle = lat.pitch, lat.angle
        self.ref_pitch, self.ref_angle = float(lat.pitch), float(lat.angle)
        cx, cy = lat.cell_xy(*start)
        self.origin_cam = lat.to_camera(np.array([[cx + lat.pitch / 2, cy + lat.pitch / 2]]))[0].astype(np.float64)
        if len(labels) == 1:
            # A lone start tile: take the lattice angle from its own outline.  The fit
            # over the whole table can lock onto anything else lying there (a tray, a
            # tile in a hand) and every later read inherits that angle.
            p = lat.pitch
            ccx, ccy = self.origin_cam
            box = np.zeros_like(islands)
            y0, y1 = int(max(ccy - 0.9 * p, 0)), int(ccy + 0.9 * p)
            x0, x1 = int(max(ccx - 0.9 * p, 0)), int(ccx + 0.9 * p)
            box[y0:y1, x0:x1] = islands[y0:y1, x0:x1]
            lat1 = fit_lattice(frame, cfg.roi, mask=box, pitch_range=(0.8 * p, 1.25 * p))
            if lat1 is not None:
                self.angle = self.ref_angle = float(lat1.angle)
        self.lat = self._lattice(frame.shape)
        self._board_moved()
        self.status = "stable"
        k0 = labels[start]["cand"]
        self.game = Game(cfg.players, names=cfg.names, seats=cfg.seats, start_rot=CANDS[k0][1])
        self.game.t = self.t
        self.info.clear(); self.cost.clear(); self.pending.clear(); self.evidence.clear()
        self._remember((0, 0), labels[start])
        if not any(e["ev"] == "start" for e in self.timeline):
            self.timeline.append({"t": self.t, "ev": "start", "x": 0, "y": 0, "type": "D", "rot": CANDS[k0][1]})
        # anything else already on the table (tool started mid-game): add outward from the start tile
        todo = {(c[0] - start[0], c[1] - start[1]): c for c in labels if c != start}
        while todo:
            nxt = [g for g in todo if any((g[0] + dx, g[1] + dy) in self.game.board for dx, dy in NEIGH)]
            if not nxt:
                break
            for g in nxt:
                lab = labels[todo.pop(g)]
                t_, r_ = CANDS[lab["cand"]]
                self.game.place_tile(g[0], g[1], t_, r_, conf=0.9, strict=False)
                self._remember(g, lab)
                self.timeline.append({"t": self.t, "ev": "tile", "x": g[0], "y": g[1], "type": t_, "rot": r_, "bootstrap": True})
        self.pre_join = set(self.game.board) - {(0, 0)}    # joined a game in progress: these turns were not watched,
        self.unwatched = set(self.pre_join)                # so no instant claim is assumed for them
        if self.pre_join:
            self.timeline.append({"t": self.t, "ev": "joined", "tiles": len(self.pre_join)})
        self.last_place_t = self.t
        self.dirty = True

    def _outline_angle(self, frame: np.ndarray, centres: list, p: float):
        """Lattice angle read from the outlines of the given tiles only (camera centres)."""
        islands = self._islands(frame)
        if islands is None or not centres:
            return None
        box = np.zeros_like(islands)
        for ccx, ccy in centres:
            y0, y1 = int(max(ccy - 0.9 * p, 0)), int(ccy + 0.9 * p)
            x0, x1 = int(max(ccx - 0.9 * p, 0)), int(ccx + 0.9 * p)
            box[y0:y1, x0:x1] = islands[y0:y1, x0:x1]
        lat1 = fit_lattice(frame, self.cfg.roi, mask=box, pitch_range=(0.8 * p, 1.25 * p))
        return None if lat1 is None else float(lat1.angle)

    @staticmethod
    def _island_share(isl_w: np.ndarray, lat: Lattice, c: tuple) -> float:
        p = lat.pitch
        x, y = lat.cell_xy(*c)
        xa, ya, xb, yb = int(x + 0.2 * p), int(y + 0.2 * p), int(x + 0.8 * p), int(y + 0.8 * p)
        H, W = isl_w.shape
        if xa < 0 or ya < 0 or xb > W or yb > H or xb <= xa or yb <= ya:
            return 0.0
        return float(isl_w[ya:yb, xa:xb].mean())

    def _refit_colour(self, board: np.ndarray, lat: Lattice) -> None:
        crops, labels, shifts = [], [], []
        for g, inf in self.info.items():
            if self._blocked(lat, g) or g in self.past.part_read:
                continue                                   # (a partly shown tile: its crop holds graphics / edge)
            crop = self.clf.crop(board, lat, *g)
            if crop is None:
                continue
            crops.append(crop)
            labels.append(inf["cand"])
            shifts.append(tuple(int(round(v)) for v in np.clip(inf["shift"], -PAD, PAD)))
        if len(crops) >= 2:
            # A crop that is not what we think (a hand read as a tile) can drag the colour
            # map off, after which nothing aligns any more.  Keep the new map only if the
            # known tiles match their artwork at least about as well as before.
            import copy
            clf = self.clf
            idx = list(range(0, len(crops), max(1, len(crops) // 16)))

            def fit_cost() -> float:
                return float(np.median([clf.align(crops[i], labels[i])[2] for i in idx]))

            before = fit_cost()
            keep = (clf.gain.copy(), clf.bias.copy(), copy.deepcopy(clf.colour))
            clf.colour.fit(crops)
            clf.fit_colour_map(crops, labels, shifts)
            if fit_cost() > 1.05 * before + 5.0:
                clf.gain, clf.bias, clf.colour = keep
                self.timeline.append({"t": self.t, "ev": "colour_kept", "before": round(before, 1)})

    def _islands(self, frame: np.ndarray) -> np.ndarray | None:
        """Mask of face-up tiles lying on the table: colourful blobs not connected to the border.

        Arms (connected to the border), face-down tiles and other grey things are left
        out, so the outline of this mask is made of true tile edges.
        """
        cfg = self.cfg
        H, W = frame.shape[:2]
        rx0, ry0, rx1, ry1 = cfg.roi or (0, 0, W, H)
        thing = (self._is_table[ry0:ry1, rx0:rx1] == 0).astype(np.uint8)
        thing = cv2.morphologyEx(thing, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lbl, st, _ = cv2.connectedComponentsWithStats(thing, connectivity=8)
        if n <= 1:
            return None
        hsv = cv2.cvtColor(frame[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2HSV)
        colourful = ((hsv[..., 0] > 5) & (hsv[..., 0] < 60) & (hsv[..., 1] > 60) & (hsv[..., 2] > 70)).ravel()
        frac = np.bincount(lbl.ravel(), weights=colourful, minlength=n) / np.maximum(st[:, cv2.CC_STAT_AREA], 1)
        h, w = thing.shape
        keep = [k for k in range(1, n)
                if st[k, cv2.CC_STAT_AREA] >= 400 and frac[k] >= 0.45
                and st[k, cv2.CC_STAT_LEFT] > 1 and st[k, cv2.CC_STAT_TOP] > 1
                and st[k, cv2.CC_STAT_LEFT] + st[k, cv2.CC_STAT_WIDTH] < w - 1
                and st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT] < h - 1]
        if not keep:
            return None
        out = np.zeros((H, W), np.uint8)
        out[ry0:ry1, rx0:rx1] = np.isin(lbl, keep)
        return out

    def _find_intruders(self, frame: np.ndarray, lat: Lattice) -> bool:
        """Locate arms / hands.  Returns True when one is close to the board.

        Colour cannot tell skin from city walls, but geometry can: an arm always
        reaches in from outside, so it is a non-table blob connected to the border
        of the play area.  A tile lying on the table - placed or just drawn - is an
        island.  Blobs that have not moved for a long time (a box, a score board
        edge, someone leaning on the table) are learned and ignored - for new tiles
        too (`intruders_all`), after static_reads looks.
        """
        cfg = self.cfg
        p = lat.pitch
        H, W = frame.shape[:2]
        rx0, ry0, rx1, ry1 = cfg.roi or (0, 0, W, H)
        thing = (self._is_table[ry0:ry1, rx0:rx1] == 0).astype(np.uint8)
        known = []
        for g in self.game.board:
            x, y = lat.cell_xy(*g)
            m = 0.14 * p
            q = lat.to_camera(np.array([[x - m, y - m], [x + p + m, y - m], [x + p + m, y + p + m], [x - m, y + p + m]]))
            known.append(q)
            cv2.fillConvexPoly(thing, (q - (rx0, ry0)).astype(np.int32), 0)
        thing = cv2.morphologyEx(thing, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lbl, st, _ = cv2.connectedComponentsWithStats(thing, connectivity=8)
        h, w = thing.shape
        touching = [k for k in range(1, n)
                    if st[k, cv2.CC_STAT_LEFT] <= 1 or st[k, cv2.CC_STAT_TOP] <= 1
                    or st[k, cv2.CC_STAT_LEFT] + st[k, cv2.CC_STAT_WIDTH] >= w - 1
                    or st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT] >= h - 1]
        intruder = np.isin(lbl, touching).astype(np.uint8)
        small = cv2.resize(intruder, (w // 4, h // 4), interpolation=cv2.INTER_NEAREST)
        if self.intruder_age is None or self.intruder_age.shape != small.shape:
            self.intruder_age = np.zeros(small.shape, np.int32)
        self.intruder_age = np.where(small > 0, self.intruder_age + 1, 0)
        self.intruders = (small > 0) & (self.intruder_age <= cfg.static_reads)
        # For NEW tiles also: anything lying still for long (a forearm resting on the
        # table), and any grass-free non-table blob bigger than a tile once the known
        # tiles are cut out tightly - an arm lying along the edge of the board, which
        # the wider cut above can sever from the rest of the arm.
        loose = (self._is_table[ry0:ry1, rx0:rx1] == 0).astype(np.uint8)
        for g in self.game.board:
            x, y = lat.cell_xy(*g)
            m = 0.04 * p
            q = lat.to_camera(np.array([[x - m, y - m], [x + p + m, y - m], [x + p + m, y + p + m], [x - m, y + p + m]]))
            cv2.fillConvexPoly(loose, (q - (rx0, ry0)).astype(np.int32), 0)
        k = max(3, int(0.15 * p)) | 1                      # wipe the slivers between tiles, keep an arm
        loose = cv2.morphologyEx(loose, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        n2, lbl2, st2, _ = cv2.connectedComponentsWithStats(loose, connectivity=8)
        hsv = cv2.cvtColor(frame[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2HSV)
        green = ((hsv[..., 0] > 28) & (hsv[..., 0] < 60) & (hsv[..., 1] > 80) & (hsv[..., 2] > 70)).ravel()
        gfrac = np.bincount(lbl2.ravel(), weights=green, minlength=n2) / np.maximum(st2[:, cv2.CC_STAT_AREA], 1)
        big = []
        for k in range(1, n2):
            if st2[k, cv2.CC_STAT_AREA] <= 1.5 * p * p or gfrac[k] > 0.15:
                continue                                   # small, or has grass on it: tiles
            (_, _), (rw, rh), _ = cv2.minAreaRect(cv2.findNonZero((lbl2 == k).astype(np.uint8)))
            if min(rw, rh) < 0.75 * p or st2[k, cv2.CC_STAT_AREA] > 2.5 * p * p:
                big.append(k)                              # an arm (skin, sleeve), lying along the board
        armlike = cv2.resize(np.isin(lbl2, big).astype(np.uint8), (w // 4, h // 4), interpolation=cv2.INTER_NEAREST)
        # A blob that has not moved for a long time is not an arm: an object lying at the
        # edge of the play area (a score track, a box, a banner) - and a tile laid against
        # it, which joins its blob - must not block the cells beside it for good.
        all_ = (small > 0) | (armlike > 0)
        if getattr(self, "strict_age", None) is None or self.strict_age.shape != all_.shape:
            self.strict_age = np.zeros(all_.shape, np.int32)
        self.strict_age = np.where(all_, self.strict_age + 1, 0)
        self.intruders_all = all_ & (self.strict_age <= cfg.static_reads)
        self.intruder_org = (rx0, ry0)
        allp = np.concatenate(known)
        pts = allp - (rx0, ry0)
        m = 1.0 * p
        x0, y0 = int(max(pts[:, 0].min() - m, 0)) // 4, int(max(pts[:, 1].min() - m, 0)) // 4
        x1, y1 = int(min(pts[:, 0].max() + m, w)) // 4, int(min(pts[:, 1].max() + m, h)) // 4
        self.foreign_area = float(self.intruders[y0:y1, x0:x1].sum()) * 16.0 / (p * p)
        mm = 2.5 * p
        self.board_box = (allp[:, 0].min() - mm, allp[:, 1].min() - mm, allp[:, 0].max() + mm, allp[:, 1].max() + mm)
        return self.foreign_area > cfg.hands_area

    def _blocked(self, lat: Lattice, cell: tuple[int, int], grow: float = 0.35, strict: bool = False) -> bool:
        """Is this lattice cell unfit to read right now?

        Either an arm covers (or comes right up to) it, or something in or right
        round it moved during the last few frames.  This is the per-cell stand-in
        for "the board is calm".
        """
        p = lat.pitch
        x, y = lat.cell_xy(*cell)
        if not self._still(lat, cell):
            return True
        if self._beyond(lat, cell):
            # read beyond the play area (read_past_roi): its own look was checked still in
            # _past_roi.  The arm mask cannot be used: the tile's part inside the play area
            # touches its border and counts as an arm for static_reads looks (G (5,1): 30 s)
            return False
        if self.intruders is None:
            return False
        m = grow * p
        q = lat.to_camera(np.array([[x - m, y - m], [x + p + m, y + p + m], [x + p + m, y - m], [x - m, y + p + m]]))
        ox, oy = self.intruder_org
        mask = getattr(self, "intruders_all", None) if strict else None
        mask = self.intruders if mask is None else mask
        hh, ww = mask.shape
        x0, y0 = int(max(q[:, 0].min() - ox, 0)) // 4, int(max(q[:, 1].min() - oy, 0)) // 4
        x1, y1 = int(min(q[:, 0].max() - ox, ww * 4)) // 4 + 1, int(min(q[:, 1].max() - oy, hh * 4)) // 4 + 1
        return float(mask[y0:y1, x0:x1].sum()) * 16.0 > 0.03 * p * p

    def _still(self, lat: Lattice, cell: tuple[int, int], grow: float = 0.15) -> bool:
        """Has the cell (and a thin ring round it) been still for the last calm_frames frames?"""
        cfg = self.cfg
        if len(self.diffs) < cfg.calm_frames:
            return False
        p = lat.pitch
        x, y = lat.cell_xy(*cell)
        m = grow * p
        q = lat.to_camera(np.array([[x - m, y - m], [x + p + m, y + p + m], [x + p + m, y - m], [x - m, y + p + m]]))
        rx0, ry0 = (cfg.roi or (0, 0))[:2]
        hh, ww = self.diffs[-1].shape
        x0, y0 = int(np.clip((q[:, 0].min() - rx0) // 4, 0, ww)), int(np.clip((q[:, 1].min() - ry0) // 4, 0, hh))
        x1, y1 = int(np.clip((q[:, 0].max() - rx0) // 4 + 1, 0, ww)), int(np.clip((q[:, 1].max() - ry0) // 4 + 1, 0, hh))
        if x1 <= x0 or y1 <= y0:
            return True
        return all(float(d[y0:y1, x0:x1].mean()) <= cfg.cell_motion for d in self.diffs)
