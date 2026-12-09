"""Tile classification: which of the 79 (type, rotation) candidates is in a cell?

Each candidate is a reference image shrunk to SxS and blurred to camera softness.
A cell crop is compared in Lab colour with a *truncated* squared error, so a meeple
standing on the tile costs a bounded amount instead of wrecking the match, and a
small shift search absorbs tiles that were not placed exactly on the lattice.

Camera colour never equals print colour, so observed Lab is first passed through a
per-channel affine map that is fitted to the footage itself (see `fit_colour_map`).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

from .edges import ColourModel, edge_costs, side_features
from .grid import Lattice
from .templates import TILES, UNIQUE_ROTS, candidates, load_edition, rotate, rot_edges

S = 32            # template side
PAD = 5           # shift search radius, in template pixels (~9 camera px at 58 px/tile)
W_LAB = np.array([0.6, 1.0, 1.0], np.float32)   # lightness matters less than hue
TRUNC = 30.0      # per-pixel error cap (Lab units)

CANDS = candidates()
CAND_INDEX = {c: k for k, c in enumerate(CANDS)}
EDGE_CODE = {"C": 0, "R": 1, "F": 2}
# CAND_EDGES[k, side] = edge type shown on side (0=N,1=E,2=S,3=W) by candidate k
_SIDES = np.arange(4)[None, :]
CAND_EDGES = np.array([[EDGE_CODE[e] for e in rot_edges(TILES[t]["edges"], r)] for t, r in CANDS], np.int8)


_yy, _xx = np.mgrid[-PAD:PAD + 1, -PAD:PAD + 1]
_SHIFT_PEN = (0.25 * (_xx ** 2 + _yy ** 2)).astype(np.float32)      # mild preference for staying on the lattice


def _radius_mask(radius: int) -> np.ndarray:
    return np.where((np.abs(_xx) <= radius) & (np.abs(_yy) <= radius), 0.0, 1e9).astype(np.float32)


SHIELD_THRESHOLD = 0.45
# (shield candidate, plain candidate) pairs that show the same shape
SHIELD_TWINS = [(CAND_INDEX[(a, r)], CAND_INDEX[(b, (r + off) % (2 if a == "F" else 4))])
                for a, b, off, n in (("F", "G", 1, 2), ("M", "N", 0, 4), ("O", "P", 0, 4), ("Q", "R", 0, 4), ("S", "T", 0, 4))
                for r in range(n)]


CNN_PATH = Path(__file__).resolve().parent.parent / "models" / "tile_cnn.pt"
CNN_SIDE = 64             # the CNN's input patch: same region as the template crop, at 64x64


def load_cnn(spec=None):
    """The optional learned scorer (vision.cnn_model.CnnScorer), or None.

    spec None -> models/tile_cnn.pt if it exists and torch imports (env CARC_CNN=0 turns
    it off); False -> off; a path -> that model.  Never raises: without torch, or
    without a model file, the classifier is the template matcher alone.
    """
    if spec is False or (spec is None and os.environ.get("CARC_CNN", "1") == "0"):
        return None
    path = CNN_PATH if spec in (None, True) else Path(spec)
    if not path.exists():
        return None
    try:
        from .cnn_model import CnnScorer
        return CnnScorer(path)
    except Exception as e:                       # torch missing or model unreadable
        print(f"[classify] CNN not used: {e}", file=sys.stderr)
        return None


class TileClassifier:
    def __init__(self, editions: tuple[str, ...] = ("c3", "c2"), blur: float = 0.9, cnn=None):
        self.editions = editions
        self.cnn = load_cnn(cnn)                 # learned scorer blended into costs(), if available
        self._patch = None                       # (Lab crop, its 64x64 BGR patch) from the last crop()
        self.templates = {}                      # edition -> (n_tpl, S, S, 3) float32 Lab
        self.tw = {}
        # A tile that is rotationally symmetric for the RULES (monastery, straight road,
        # city band...) is not symmetric as a PICTURE, so such candidates get one
        # template per distinguishable art orientation.  TPL_CAND maps template -> candidate.
        pairs = [(k, r + q * UNIQUE_ROTS[t]) for k, (t, r) in enumerate(CANDS) for q in range(4 // UNIQUE_ROTS[t])]
        self.tpl_cand = np.array([k for k, _ in pairs])
        self.first_tpl = np.array([int(np.argmax(self.tpl_cand == k)) for k in range(len(CANDS))])
        for ed in editions:
            base = load_edition(ed, 96)
            stack = []
            for k, r in pairs:
                img = cv2.resize(rotate(base[CANDS[k][0]], r), (S, S), interpolation=cv2.INTER_AREA)
                if blur > 0:
                    img = cv2.GaussianBlur(img, (0, 0), blur)
                stack.append(cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32))
            self.templates[ed] = np.stack(stack)
            self.tw[ed] = np.ascontiguousarray(self.templates[ed] * W_LAB)   # lightness-weighted, for matching
        # observed Lab -> reference Lab:  ref = gain * obs + bias   (per channel)
        self.gain = np.ones(3, np.float32)
        self.bias = np.zeros(3, np.float32)
        self.edition = editions[0]
        self.colour = ColourModel()          # field / city chroma of the footage, for edge reading
        self.edge_weight = 8.0               # how much one mis-typed edge costs relative to template error
        self.shield_weight = 80.0            # cost per unit of shield evidence on the wrong side of the threshold

    # ------------------------------------------------------------------ crops
    @staticmethod
    def _crop_src(lat: Lattice, i: int, j: int) -> np.ndarray:
        """Board-frame corners (top-left, top-right, bottom-left) of the crop of cell (i, j)."""
        p = lat.pitch
        x, y = lat.cell_xy(i, j)
        m = PAD * p / S
        return np.float32([[x - m, y - m], [x + p + m, y - m], [x - m, y + p + m]])

    def crop(self, board_bgr: np.ndarray, lat: Lattice, i: int, j: int) -> np.ndarray | None:
        """Cell (i, j) of the board frame -> (S+2*PAD)^2 Lab crop (uncorrected colour)."""
        p = lat.pitch
        x, y = lat.cell_xy(i, j)
        m = PAD * p / S
        side = S + 2 * PAD
        src = self._crop_src(lat, i, j)
        dst = np.float32([[0, 0], [side, 0], [0, side]])
        A = cv2.getAffineTransform(src, dst)
        H, W = board_bgr.shape[:2]
        if x - m < -p or y - m < -p or x + p + m > W + p or y + p + m > H + p:
            return None
        patch = cv2.warpAffine(board_bgr, A, (side, side), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
        if self.cnn is not None:
            # same region, at the CNN's resolution (kept so costs() can use it for this crop)
            A64 = cv2.getAffineTransform(src, np.float32([[0, 0], [CNN_SIDE, 0], [0, CNN_SIDE]]))
            self._patch = (lab, cv2.warpAffine(board_bgr, A64, (CNN_SIDE, CNN_SIDE), flags=cv2.INTER_AREA,
                                               borderMode=cv2.BORDER_REPLICATE))
        return lab

    def crop_at(self, board_bgr: np.ndarray, cx: float, cy: float, p: float, angle_deg: float = 0.0) -> np.ndarray | None:
        """Like crop(), but cut round a given centre (board-frame px) at a given small turn:
        for a tile that lies off the lattice (a board pushed out of line)."""
        m = PAD * p / S
        side = S + 2 * PAD
        h = p / 2 + m
        a = np.radians(angle_deg)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        corners = np.array([[-h, -h], [h, -h], [-h, h]]) @ R.T + np.array([cx, cy])
        H, W = board_bgr.shape[:2]
        if cx - h < -p or cy - h < -p or cx + h > W + p or cy + h > H + p:
            return None
        src = corners.astype(np.float32)
        A = cv2.getAffineTransform(src, np.float32([[0, 0], [side, 0], [0, side]]))
        patch = cv2.warpAffine(board_bgr, A, (side, side), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
        if self.cnn is not None:
            A64 = cv2.getAffineTransform(src, np.float32([[0, 0], [CNN_SIDE, 0], [0, CNN_SIDE]]))
            self._patch = (lab, cv2.warpAffine(board_bgr, A64, (CNN_SIDE, CNN_SIDE), flags=cv2.INTER_AREA,
                                               borderMode=cv2.BORDER_REPLICATE))
        return lab

    def crop_weights(self, vis_cam: np.ndarray, lat: Lattice, i: int, j: int) -> np.ndarray:
        """The camera mask vis_cam (1 = this pixel shows the table side) cut like crop() cuts
        cell (i, j): (S+2*PAD)^2 float weights, 0 off the picture.  The board-frame warp and
        the crop are done as one affine map, so the picture edge stays sharp."""
        side = S + 2 * PAD
        A = cv2.getAffineTransform(self._crop_src(lat, i, j), np.float32([[0, 0], [side, 0], [0, side]]))
        A = A @ np.vstack([lat.M, [0.0, 0.0, 1.0]])        # camera -> board frame -> crop
        return cv2.warpAffine(vis_cam.astype(np.float32), A, (side, side), flags=cv2.INTER_AREA,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def correct(self, lab: np.ndarray) -> np.ndarray:
        return lab * self.gain + self.bias

    # ------------------------------------------------------------------ costs
    def _ssd_maps(self, obs_w: np.ndarray, Tw: np.ndarray) -> np.ndarray:
        """Per-pixel squared error of every template at every shift: (n_tpl, 2*PAD+1, 2*PAD+1)."""
        n = 2 * PAD + 1
        maps = np.empty((len(Tw), n, n), np.float32)
        for k in range(len(Tw)):
            maps[k] = cv2.matchTemplate(obs_w, Tw[k], cv2.TM_SQDIFF)
        return maps / float(S * S)

    def costs(self, crop_lab: np.ndarray, edition: str | None = None, radius: int = PAD) -> tuple[np.ndarray, np.ndarray]:
        """Robust distance to every candidate -> (cost[78], best_shift[78, 2]).

        Tiles get nudged off the lattice during play, so every template first finds
        its own best position inside the crop (plain squared error, via OpenCV's
        matchTemplate - all shifts at once).  At that position the comparison is
        redone with a per-pixel cap, so a meeple on the tile costs a bounded amount,
        and the edge reader adds its verdict on the four sides.
        """
        ed = edition or self.edition
        Tw = self.tw[ed]
        obs_w = np.ascontiguousarray((self.correct(crop_lab) * W_LAB).astype(np.float32))
        n = 2 * PAD + 1
        maps = self._ssd_maps(obs_w, Tw) + _SHIFT_PEN
        if radius < PAD:
            maps = maps + _radius_mask(radius)
        j = maps.reshape(len(Tw), -1).argmin(axis=1)
        ty, tx = j // n, j % n                                   # window top-left = shift + PAD
        wins = np.lib.stride_tricks.sliding_window_view(obs_w, (S, S), axis=(0, 1))[ty, tx]      # (n_tpl, 3, S, S)
        d = ((Tw - wins.transpose(0, 2, 3, 1)) ** 2).sum(axis=3)
        ct = np.minimum(d, TRUNC ** 2).mean(axis=(1, 2)) + _SHIFT_PEN.reshape(-1)[j]
        # best art orientation per candidate
        order = np.argsort(self.tpl_cand, kind="stable")
        starts = np.searchsorted(self.tpl_cand[order], np.arange(len(CANDS)))
        cs = ct[order]
        best = np.minimum.reduceat(cs, starts).astype(np.float32)
        ends = list(starts[1:]) + [len(cs)]
        which = order[starts + np.array([int(np.argmin(cs[a:b])) for a, b in zip(starts, ends)])]
        shift = np.stack([tx[which] - PAD, ty[which] - PAD], axis=1).astype(np.int8)
        self.last_tpl = which.copy()

        if self.edge_weight:
            # Edge reading is the slow part, so do it only where the leading candidates
            # sit; everyone else borrows the table from the nearest of those positions.
            tables: dict[tuple[int, int], np.ndarray] = {}
            for k in np.argsort(best)[:10]:
                key = (int(shift[k][0]), int(shift[k][1]))
                if key not in tables:
                    raw = crop_lab[PAD + key[1]:PAD + key[1] + S, PAD + key[0]:PAD + key[0] + S]
                    tables[key] = edge_costs(side_features(*self.colour.t(raw)))
            keys = np.array(list(tables))
            stack = np.stack([tables[tuple(k)] for k in keys])                       # (n_keys, 4, 3)
            near = np.abs(shift[:, None, :].astype(int) - keys[None]).sum(axis=2).argmin(axis=1)
            best = best + self.edge_weight * stack[near[:, None], _SIDES, CAND_EDGES].sum(axis=1)

        # Shield or no shield?  The art of twin tiles (M/N, O/P, Q/R, S/T, F/G) differs
        # by little else, so decide it with the dedicated detector instead.
        if self.shield_weight:
            for ks, kp in SHIELD_TWINS:
                lead = ks if best[ks] <= best[kp] else kp
                dx, dy = int(shift[lead][0]), int(shift[lead][1])
                z = self.colour.shield_score(crop_lab[PAD + dy:PAD + dy + S, PAD + dx:PAD + dx + S])
                base = min(best[ks], best[kp])
                best[ks] = base + self.shield_weight * max(0.0, SHIELD_THRESHOLD - z)
                best[kp] = base + self.shield_weight * max(0.0, z - SHIELD_THRESHOLD)
        if self.cnn is not None:
            best = best + self.cnn.fusion_term(self._cnn_patch(crop_lab))
        return best, shift

    def masked_costs(self, crop_lab: np.ndarray, weights: np.ndarray,
                     edition: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """costs() on the visible part of a crop only: (cost[78], best_shift[78, 2]).

        weights ((S+2*PAD)^2, from crop_weights) is 1 where the crop shows the table side and
        0 where it does not (off the picture, under a broadcast graphic).  Every template
        finds its position by squared error over the pixels it sees there, and is then
        scored by the truncated error averaged over those pixels only (renormalised), as in
        costs().  Template art only: the edge reader, the shield detector and the CNN look
        at the whole crop, hidden part included, so they are left out.
        """
        Tw = self.tw[edition or self.edition]
        obs_w = np.ascontiguousarray((self.correct(crop_lab) * W_LAB).astype(np.float32))
        w = np.ascontiguousarray(weights, np.float32)
        ones = np.ones((S, S), np.float32)
        # sum_p w (T - O)^2 = sum w T^2 - 2 sum (w O) T + sum w O^2, at every shift at once
        seen = cv2.matchTemplate(w, ones, cv2.TM_CCORR)
        wo = np.ascontiguousarray(obs_w * w[..., None])
        wo2 = cv2.matchTemplate(np.ascontiguousarray((obs_w ** 2).sum(axis=2) * w), ones, cv2.TM_CCORR)
        n = 2 * PAD + 1
        maps = np.empty((len(Tw), n, n), np.float32)
        for k in range(len(Tw)):
            t2 = np.ascontiguousarray((Tw[k] ** 2).sum(axis=2))
            maps[k] = cv2.matchTemplate(w, t2, cv2.TM_CCORR) - 2.0 * cv2.matchTemplate(wo, Tw[k], cv2.TM_CCORR) + wo2
        maps = maps / np.maximum(seen, 1.0) + _SHIFT_PEN
        j = maps.reshape(len(Tw), -1).argmin(axis=1)
        ty, tx = j // n, j % n
        wins = np.lib.stride_tricks.sliding_window_view(obs_w, (S, S), axis=(0, 1))[ty, tx]      # (n_tpl, 3, S, S)
        ww = np.lib.stride_tricks.sliding_window_view(w, (S, S))[ty, tx]                         # (n_tpl, S, S)
        d = np.minimum(((Tw - wins.transpose(0, 2, 3, 1)) ** 2).sum(axis=3), TRUNC ** 2)
        ct = (d * ww).sum(axis=(1, 2)) / np.maximum(ww.sum(axis=(1, 2)), 1.0) + _SHIFT_PEN.reshape(-1)[j]
        best = np.full(len(CANDS), np.inf, np.float32)
        which = np.zeros(len(CANDS), int)
        for t in np.argsort(ct)[::-1]:                     # ascending cost wins: the last write is the best
            best[self.tpl_cand[t]], which[self.tpl_cand[t]] = ct[t], t
        shift = np.stack([tx[which] - PAD, ty[which] - PAD], axis=1).astype(np.int8)
        self.last_tpl = which.copy()
        return best, shift

    def _cnn_patch(self, crop_lab: np.ndarray) -> np.ndarray:
        """64x64 BGR patch for the CNN: the one cut alongside this crop, else rebuilt from the Lab crop."""
        if self._patch is not None and self._patch[0] is crop_lab:
            return self._patch[1]
        bgr = cv2.cvtColor(np.clip(crop_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        return cv2.resize(bgr, (CNN_SIDE, CNN_SIDE), interpolation=cv2.INTER_LINEAR)

    def align(self, crop_lab: np.ndarray, cand: int) -> tuple[int, int, float, int]:
        """Where exactly is a tile we already know?  -> (dx, dy, cost, template) in template pixels.

        Only that candidate's own templates are tried, so this is cheap enough to run
        on many tiles every read (used to follow the board when it is bumped and to
        self-calibrate the lattice).
        """
        idx = np.nonzero(self.tpl_cand == cand)[0]
        obs_w = np.ascontiguousarray((self.correct(crop_lab) * W_LAB).astype(np.float32))
        maps = self._ssd_maps(obs_w, self.tw[self.edition][idx])
        k, j = np.unravel_index(int(np.argmin(maps.reshape(len(idx), -1))), (len(idx), maps[0].size))
        n = 2 * PAD + 1
        return int(j % n) - PAD, int(j // n) - PAD, float(maps[k].reshape(-1)[j]), int(idx[k])

    def window(self, crop_lab: np.ndarray, shift=(0, 0)) -> np.ndarray:
        dx, dy = int(shift[0]), int(shift[1])
        return self.correct(crop_lab)[PAD + dy:PAD + dy + S, PAD + dx:PAD + dx + S]

    def residual(self, crop_lab: np.ndarray, cand: int, shift=(0, 0), edition: str | None = None, tpl: int | None = None) -> np.ndarray:
        """Per-pixel colour distance (SxS) between the crop and its matched template."""
        T = self.templates[edition or self.edition][self.first_tpl[cand] if tpl is None else tpl]
        return np.sqrt((((T - self.window(crop_lab, shift)) * W_LAB) ** 2).sum(axis=2))

    # ------------------------------------------------------- colour calibration
    def fit_colour_map(self, crops: list[np.ndarray], labels: list[int] | None = None,
                       shifts: list[tuple[int, int]] | None = None) -> None:
        """Fit observed->reference Lab map.

        Without labels: match per-channel median and spread of all observed tile
        pixels to the reference art pooled in bag proportions.  With labels (a
        first-pass classification): robust least squares against the matched templates.
        """
        T = self.templates[self.edition]
        if labels is None:
            obs = np.concatenate([c[PAD:-PAD, PAD:-PAD].reshape(-1, 3) for c in crops])
            weights = np.array([TILES[t]["count"] / (4 if t not in "BCX" and t not in "FGHU" else 2 if t in "FGHU" else 1)
                                for t, _ in CANDS])
            reps = np.maximum(1, np.round(weights * 4).astype(int))
            ref = np.concatenate([np.repeat(T[self.first_tpl[k]][None], reps[k], axis=0).reshape(-1, 3) for k in range(len(CANDS))])
            for ch in range(3):
                o_lo, o_md, o_hi = np.percentile(obs[:, ch], [10, 50, 90])
                r_lo, r_md, r_hi = np.percentile(ref[:, ch], [10, 50, 90])
                g = (r_hi - r_lo) / max(o_hi - o_lo, 1e-3)
                self.gain[ch] = float(np.clip(g, 0.5, 2.0))
                self.bias[ch] = float(r_md - self.gain[ch] * o_md)
            return
        obs, ref = [], []
        for crop, k, sh in zip(crops, labels, shifts or [(0, 0)] * len(crops)):
            dx, dy = int(sh[0]), int(sh[1])
            obs.append(crop[PAD + dy:PAD + dy + S, PAD + dx:PAD + dx + S].reshape(-1, 3))
            ref.append(T[self.first_tpl[k]].reshape(-1, 3))
        obs, ref = np.concatenate(obs), np.concatenate(ref)
        for ch in range(3):
            g, b = self.gain[ch], self.bias[ch]
            for _ in range(3):                       # trimmed least squares
                res = np.abs(g * obs[:, ch] + b - ref[:, ch])
                keep = res < np.percentile(res, 75)
                A = np.stack([obs[keep, ch], np.ones(keep.sum())], axis=1)
                (g, b), *_ = np.linalg.lstsq(A, ref[keep, ch], rcond=None)
            self.gain[ch], self.bias[ch] = float(np.clip(g, 0.4, 2.5)), float(b)

    def pick_edition(self, crops: list[np.ndarray]) -> str:
        """Choose the art edition whose templates explain the crops best."""
        totals = {}
        for ed in self.editions:
            self.edition = ed
            self.fit_colour_map(crops)
            totals[ed] = float(np.mean([self.costs(c, radius=1)[0].min() for c in crops]))
        self.edition = min(totals, key=totals.get)
        self.fit_colour_map(crops)
        return self.edition
