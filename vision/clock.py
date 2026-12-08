"""Read a two-player chess clock from the overhead video: whose clock runs, and when it switches.

Classical image processing only (colour thresholds, morphology, frame differences,
connected components) - no learned model and no digit OCR.

The clock used at the tournament is a black box with two blue 7-segment LED displays
(mm:ss, counting down, digits lying sideways in the picture), two silver press buttons
and a small white indicator LED beside each display that is lit on the side that is
running.  The module

1. **finds the clock** (`find_clock`): lit LED segments are bright, strongly blue
   pixels that stand out from their neighbourhood (a top-hat on the blue channel), so
   the blue table cloth, which is blue but flat, is rejected.  The segment mask is
   closed into blocks; the two displays are the pair of equally sized elongated blocks
   lying end-to-end with a dark ring (the clock body) around them.  The indicator
   dots are small, bright, colourless blobs beside the displays; given frame pairs one
   second apart, the pair of blobs whose lit side agrees with the display seen
   counting wins (printed letters and glare do not correlate).  Displays are named
   `a`, `b`: `a` is the top one (or the left one if the displays sit side by side).
   Every RECHECK_EVERY s a grey template of the clock is matched around its last
   position, so a bumped or moved clock (or a panned camera) is followed.
2. **reads every frame** (`ClockReader.update`) from two tiny crops:
   * tick cue - the running display's seconds digit changes once a second, so the
     lit-segment image of the display's end digits at t differs from the one at
     t - 1 s.  A stopped display is identical to itself one second earlier.
     Under one minute the clock shows seconds and tenths ("58.2", leading digit
     blank): the end digit is then the tenths, which at 4 frames/s is the SAME one
     second later, so the seconds digit (the middle one of the three lit) is compared
     instead (`last_minute_slot`).  Without that the tick cue reads 0 on the running
     display and only the dot cue works (and a dot-less reader calls it a pause).
   * dot cue - which indicator LED is lit.
   * cover test - a hand over the clock: skin-coloured (red > blue) pixels in a
     display box, or far fewer lit segments than the display usually shows.  Covered
     frames report `visible: False` and hold the last state.
3. **reports switches** with a short debounce, timed at the first frame that showed
   the new state, and labels suspicious ones (short excursions, quick reversals, flip
   runs, pauses) instead of dropping them.  It also lists every covered stretch and
   whether a switch followed it (a hand over the clock with no switch after it is a
   press that failed, or a hand passing by).

Timing notes: a switch read from the dot is timed to the frame (0.25 s); a pause is
recognised NONE_AFTER s late but timed back to just after the last counted second;
a start/resume is timed at the dot lighting up or the first counted second.  The
per-frame `running` value is the debounced state, so it lags those event times.

Which cue wins when they disagree is documented in `ClockReader._decide`.

Frame by frame (`ClockReader(fps, roi)` with no geometry, as a tracker uses it) the
reader finds the displays while they show the starting time, buffers the clock crop
of every frame, finds the dots once a display counts, then replays the buffer: the
start and first switches are reported late but with the same times as a batch run.
See the `ClockReader` docstring for what that means for `events` / `confirmed_at`.

CLI:  python -m vision.clock VIDEO --start S --end E [--roi x0,y0,x1,y1] --out clock.json
      [--debug-dir DIR] [--turns data/gt/wc2026_g_turns.json] [--live]
      (--live: no calibration pass; the reader finds the clock frame by frame, as in a tracker)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np
from .jsonio import load_json

# ---------------------------------------------------------------- thresholds
# (values were measured on game G and checked on games A-E; see the report / tests)
SEG_B_MIN = 140        # lit segment: blue channel at least this bright ...
SEG_BLUE_MARGIN = 50   # ... and this much above both green and red ...
SEG_TOPHAT = 40        # ... and this much above its 9x9 neighbourhood (cloth is flat)
TOPHAT_K = 9
SEG_GR_DIFF = 60       # LED blue is violet-blue (G ~ R); the broadcast banners are cyan (G >> R)
DARK_BODY_V = 110      # median brightness (max of B,G,R) of non-segment pixels around a display
DOT_V = 200            # indicator dot: brighter than this ...
DOT_S = 100            # ... and less saturated than this (white, unlike the blue LEDs)


def seg_mask(img: np.ndarray) -> np.ndarray:
    """Binary mask (uint8 0/1) of lit blue LED segments in a BGR image."""
    b = img[..., 0].astype(np.int16)
    gr = np.maximum(img[..., 1], img[..., 2]).astype(np.int16)
    th = cv2.morphologyEx(img[..., 0], cv2.MORPH_TOPHAT,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (TOPHAT_K, TOPHAT_K)))
    g_r = np.abs(img[..., 1].astype(np.int16) - img[..., 2].astype(np.int16))
    return ((b >= SEG_B_MIN) & (b - gr >= SEG_BLUE_MARGIN) & (th >= SEG_TOPHAT)
            & (g_r <= SEG_GR_DIFF)).astype(np.uint8)


@dataclass
class Geometry:
    a: tuple[int, int, int, int]            # display boxes, full-frame x0, y0, x1, y1 (x1, y1 exclusive)
    b: tuple[int, int, int, int]
    dot_a: tuple[int, int] | None = None    # indicator LED centres (full frame)
    dot_b: tuple[int, int] | None = None
    axis: str = "v"                         # "v": displays stacked vertically, "h": side by side
    score: float = 0.0

    @property
    def short(self) -> float:
        """Short side of a display box (the scale of the clock in pixels)."""
        return float(np.mean([min(r[2] - r[0], r[3] - r[1]) for r in (self.a, self.b)]))

    def centre(self, side: str) -> tuple[float, float]:
        r = self.a if side == "a" else self.b
        return ((r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0)

    def bounds(self, pad: float = 1.0) -> tuple[int, int, int, int]:
        """Box around both displays and their dots, padded by `pad` display short sides."""
        xs = [self.a[0], self.a[2], self.b[0], self.b[2]]
        ys = [self.a[1], self.a[3], self.b[1], self.b[3]]
        for d in (self.dot_a, self.dot_b):
            if d is not None:
                xs.append(d[0]); ys.append(d[1])
        p = int(round(pad * self.short))
        return (min(xs) - p, min(ys) - p, max(xs) + p, max(ys) + p)

    def to_json(self) -> dict:
        d = asdict(self)
        d["centre_a"] = [round(v, 1) for v in self.centre("a")]
        d["centre_b"] = [round(v, 1) for v in self.centre("b")]
        return d


def _clip_roi(roi, shape):
    h, w = shape[:2]
    if roi is None:
        return 0, 0, w, h
    x0, y0, x1, y1 = [int(round(v)) for v in roi]
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def _blocks(mask: np.ndarray, short_guess: int = 11):
    """Close the segment mask into display-sized blocks; return their stats."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (short_guess, short_guess))
    cl = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    n, lab, st, cen = cv2.connectedComponentsWithStats(cl)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        lo, hi = min(w, h), max(w, h)
        if hi < 20 or lo < 6 or hi / max(lo, 1) < 1.6:   # a display is a long block
            continue
        lit = int(mask[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i].sum())
        if lit < 40:
            continue
        out.append(dict(box=(int(x), int(y), int(x + w), int(y + h)), w=int(w), h=int(h), lit=lit,
                        axis="v" if h > w else "h"))
    return out


def _dark_around(img: np.ndarray, box, pad: int) -> float:
    """Median brightness of the ring of width `pad` around a box (the clock body)."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, box[0] - pad), max(0, box[1] - pad), min(W, box[2] + pad), min(H, box[3] + pad)
    v = img[y0:y1, x0:x1].max(axis=2)
    m = np.ones(v.shape, bool)
    m[box[1] - y0:box[3] - y0, box[0] - x0:box[2] - x0] = False
    return float(np.median(v[m])) if m.any() else 255.0


def find_displays(frames: list[np.ndarray], roi=None, top: int = 0):
    """Locate the two displays in the union of the segment masks of `frames`.
    Returns the best Geometry (or None); with top=k a list of up to k candidates."""
    cands = _display_pairs(frames, roi)
    if top:
        return cands[:top]
    return cands[0] if cands else None


def _display_pairs(frames: list[np.ndarray], roi=None) -> list:
    """Locate the two displays in the union of the segment masks of `frames`."""
    x0, y0, x1, y1 = _clip_roi(roi, frames[0].shape)
    union = None
    for f in frames:
        m = seg_mask(f[y0:y1, x0:x1])
        union = m if union is None else (union | m)
    # reference picture for the "dark body" test: per-pixel median (hands vanish),
    # computed only around the blocks that are tested (a full-frame median of 15
    # 1080p frames costs ~0.3 s; the result is the same pixel for pixel)
    stack = [f[y0:y1, x0:x1] for f in frames[:15]]
    H_, W_ = y1 - y0, x1 - x0
    dark_memo = {}

    def dark_of(box, pad):
        key = (box, pad)
        if key not in dark_memo:
            wx0, wy0 = max(0, box[0] - pad), max(0, box[1] - pad)
            wx1, wy1 = min(W_, box[2] + pad), min(H_, box[3] + pad)
            ref = np.median(np.array([s[wy0:wy1, wx0:wx1] for s in stack]), axis=0).astype(np.uint8)
            dark_memo[key] = _dark_around(ref, (box[0] - wx0, box[1] - wy0, box[2] - wx0, box[3] - wy0), pad)
        return dark_memo[key]
    blocks = _blocks(union)
    found = []
    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            p, q = blocks[i], blocks[j]
            if p["axis"] != q["axis"]:
                continue
            asp = [max(r["w"], r["h"]) / max(1, min(r["w"], r["h"])) for r in (p, q)]
            if min(asp) < 2.2 or max(asp) > 4.5:
                continue   # four sideways digits: about 3x as long as wide
            ax = p["axis"]
            lp, lq = max(p["w"], p["h"]), max(q["w"], q["h"])
            sp, sq = min(p["w"], p["h"]), min(q["w"], q["h"])
            if max(lp, lq) / min(lp, lq) > 1.8 or max(sp, sq) / min(sp, sq) > 1.6:
                continue
            cp = ((p["box"][0] + p["box"][2]) / 2, (p["box"][1] + p["box"][3]) / 2)
            cq = ((q["box"][0] + q["box"][2]) / 2, (q["box"][1] + q["box"][3]) / 2)
            along = abs(cp[1] - cq[1]) if ax == "v" else abs(cp[0] - cq[0])
            across = abs(cp[0] - cq[0]) if ax == "v" else abs(cp[1] - cq[1])
            L, Sh = (lp + lq) / 2, (sp + sq) / 2
            # end-to-end along their long axis, one to two display lengths apart
            if not (1.1 * L <= along <= 3.0 * L) or across > 0.8 * Sh:
                continue
            dark = max(dark_of(p["box"], int(Sh)), dark_of(q["box"], int(Sh)))
            if dark > DARK_BODY_V:
                continue
            score = (p["lit"] + q["lit"]) * (1.0 - dark / 255.0) / (1.0 + across / Sh)
            found.append((score, p, q, ax))
    found.sort(key=lambda x: -x[0])
    return [_pair_geometry(*f, x0, y0) for f in found]


def _pair_geometry(score, p, q, ax, x0, y0) -> Geometry:
    key = (lambda r: r["box"][1]) if ax == "v" else (lambda r: r["box"][0])
    p, q = sorted([p, q], key=key)
    # The two displays are identical: give both the larger extent (the lit union can
    # miss an end segment that was never lit, e.g. a leading "1"), centred on each.
    bw, bh = max(p["w"], q["w"]), max(p["h"], q["h"])

    def sh(bx):
        cx, cy = (bx[0] + bx[2]) / 2.0 + x0, (bx[1] + bx[3]) / 2.0 + y0
        return (int(round(cx - bw / 2)), int(round(cy - bh / 2)),
                int(round(cx + bw / 2)), int(round(cy + bh / 2)))
    return Geometry(a=sh(p["box"]), b=sh(q["box"]), axis=ax, score=round(float(score), 1))


def _shift_geo(g: Geometry, dx: int, dy: int) -> Geometry:
    """A copy of `g` translated by (dx, dy)."""
    mv = lambda q: (q[0] + dx, q[1] + dy, q[2] + dx, q[3] + dy)
    mp = lambda p: None if p is None else (p[0] + dx, p[1] + dy)
    return Geometry(a=mv(g.a), b=mv(g.b), dot_a=mp(g.dot_a), dot_b=mp(g.dot_b), axis=g.axis, score=g.score)


def _same_pair(g: Geometry, h: Geometry) -> bool:
    """Same two displays (centres within half a display width)."""
    tol = 0.5 * max(g.short, h.short)
    return g.axis == h.axis and all(
        np.hypot(g.centre(s)[0] - h.centre(s)[0], g.centre(s)[1] - h.centre(s)[1]) <= tol for s in ("a", "b"))


def _dot_window(geo: Geometry, side: str):
    """Search window for a display's indicator LED: beside the display, on both
    sides across the long axis, between 1 and 3.5 short sides from its centre."""
    cx, cy = geo.centre(side)
    s = geo.short
    r = geo.a if side == "a" else geo.b
    L = max(r[2] - r[0], r[3] - r[1])
    if geo.axis == "v":
        return [(int(cx - 3.5 * s), int(cy - 0.35 * L), int(cx - 1.0 * s), int(cy + 0.35 * L)),
                (int(cx + 1.0 * s), int(cy - 0.35 * L), int(cx + 3.5 * s), int(cy + 0.35 * L))]
    return [(int(cx - 0.35 * L), int(cy - 3.5 * s), int(cx + 0.35 * L), int(cy - 1.0 * s)),
            (int(cx - 0.35 * L), int(cy + 1.0 * s), int(cx + 0.35 * L), int(cy + 3.5 * s))]


def _dot_blobs(f: np.ndarray, win, max_area: int):
    """Small white blobs (centres, full frame) fully inside the window `win`."""
    x0, y0, x1, y1 = _clip_roi(win, f.shape)
    if x1 <= x0 or y1 <= y0:
        return []
    hsv = cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 2] >= DOT_V) & (hsv[..., 1] <= DOT_S)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        bx, by, bw, bh, area = st[i]
        if area > max_area or area < 2:
            continue
        if bx == 0 or by == 0 or bx + bw >= x1 - x0 or by + bh >= y1 - y0:
            continue   # touching the window edge: part of something larger (a button)
        out.append((float(cen[i][0] + x0), float(cen[i][1] + y0)))
    return out


def find_dots(frames: list[np.ndarray], geo: Geometry, running: list | None = None) -> Geometry:
    """Find the two indicator LEDs: small white blobs beside the displays, on the same
    side of the clock, of which EXACTLY ONE is lit in a frame (the side that runs).

    Small white things that are always there (the printed letters on the clock's
    name strip) are lit in both places at once and score nothing.  Candidates are
    pooled on a 4-px grid over all `frames`; the pair (one per display, same side)
    with the most "exactly one lit" frames wins.  If only one dot was ever lit in
    the frames, the other is placed at the same offset from its display.  Fills
    geo.dot_a / geo.dot_b (None if not found).

    With `running` (per frame: the display seen counting, "a"/"b"/None - see
    `running_from_pairs` - or "-" for a frame before the clock was started, when no
    dot is lit) the score is instead the agreement between the lit dot and the
    counting display, which no printed letter or glare can fake; up to three
    candidates per window are then tried."""
    use_run = running is not None and sum(r in ("a", "b") for r in running) >= 3
    s = geo.short
    max_area = max(12, int(0.5 * s * s))          # far smaller than a silver button
    best = None
    for w in (0, 1):
        per = {}
        for side in ("a", "b"):
            win = _dot_window(geo, side)[w]
            det = [_dot_blobs(f, win, max_area) for f in frames]
            # a frame with many white specks in the window has a hand (or glare) there
            det = [d if len(d) <= 3 else [] for d in det]
            cells = {}
            for fi, pts in enumerate(det):
                for p in pts:
                    cells.setdefault((int(p[0] // 4), int(p[1] // 4)), set()).add(fi)
            # merge 3x3 neighbourhoods: candidate = cell with its neighbours' frames
            cand = []
            for c in cells:
                fs = set()
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        fs |= cells.get((c[0] + dx, c[1] + dy), set())
                pts = [p for fi in fs for p in det[fi] if abs(p[0] // 4 - c[0]) <= 1 and abs(p[1] // 4 - c[1]) <= 1]
                cand.append((len(fs), fs, tuple(int(round(v)) for v in np.median(np.array(pts), axis=0))))
            cand.sort(key=lambda x: -x[0])
            # distinct candidates (> 8 px apart) seen in at least two frames
            distinct = []
            for c in cand:
                if c[0] >= max(2, 0.1 * len(frames)) and all(np.hypot(c[2][0] - d[2][0], c[2][1] - d[2][1]) > 8 for d in distinct):
                    distinct.append(c)
            if use_run:
                per[side] = distinct[:3]
            else:
                # a window with several recurring white blobs holds printed letters, not one LED
                per[side] = distinct[:1] if len(distinct) == 1 else []
        for ca in per["a"] + [(0, set(), None)]:
            for cb in per["b"] + [(0, set(), None)]:
                if ca[2] is None and cb[2] is None:
                    continue
                if use_run:
                    agree = dis = 0
                    for fi, r in enumerate(running):
                        if r is None:
                            continue
                        la, lb = fi in ca[1], fi in cb[1]
                        if r == "-":                 # nothing has run yet: no dot may be lit
                            ok = not (la or lb)
                            agree += ok
                            dis += not ok
                            continue
                        if ca[2] is None:
                            la = not lb          # single dot: off means the other side
                        if cb[2] is None:
                            lb = not la
                        ok = (la and not lb and r == "a") or (lb and not la and r == "b")
                        agree += ok
                        dis += not ok
                    if agree < 3:
                        continue
                    score = agree - 2 * dis - (0.5 if ca[2] is None or cb[2] is None else 0)
                    if best is None or score > best[0]:
                        best = (score, ca[2], cb[2])
                    continue
                one = len(ca[1] ^ cb[1])                    # frames with exactly one lit
                both = len(ca[1] & cb[1])
                score = one - 2 * both
                if ca[2] is None or cb[2] is None:
                    # single dot: only trust it if it was sometimes off (not a letter)
                    score = 0.5 * max(len(ca[1]), len(cb[1]))
                if best is None or score > best[0]:
                    best = (score, ca[2], cb[2])
    if best is None or best[0] < 2:
        return geo
    _, pa, pb = best
    if pa is None or pb is None:
        # place the other dot at the same offset from its display: the two displays
        # are identical modules mounted the same way round (both read in the same
        # direction), so an error in the display boxes (an end segment never lit)
        # shifts both centres alike - a mirror image would double it (5 px on game G)
        src, dst = ("a", "b") if pa is not None else ("b", "a")
        p = pa if pa is not None else pb
        cs, cd = geo.centre(src), geo.centre(dst)
        q = (int(round(cd[0] + p[0] - cs[0])), int(round(cd[1] + p[1] - cs[1])))
        pa, pb = (p, q) if src == "a" else (q, p)
    geo.dot_a, geo.dot_b = pa, pb
    return geo


def find_clock(frames: list[np.ndarray], roi=None, later: list | None = None) -> Geometry | None:
    """Displays + indicator dots from a handful of frames spread over several seconds
    (or minutes).  `later[i]`, if given, is the frame one second after frames[i]; it
    tells which display was counting and makes the dot search reliable.  Several
    display-pair candidates are tried; the first whose dots are found wins (a pair
    without dots is returned only if no candidate has them)."""
    cands = find_displays(frames, roi, top=3)
    first = None
    for geo in cands:
        run = running_from_pairs(geo, frames, later) if later is not None else None
        if run is not None and sum(r is not None for r in run) < 3:
            continue                                  # neither display counts: not a running clock
        find_dots(frames, geo, run)
        if geo.dot_a is not None and geo.dot_b is not None:
            return geo
        if first is None:
            first = geo
    return first


def last_minute_slot(m, om, axis: str, pad: int):
    """Under one minute the clock shows seconds and tenths ("58.2", three digits, the
    leading digit position blank).  The end digit is then the tenths, which cycles
    once per second: at 4 frames/s the frame one second earlier shows the SAME tenths
    digit, so the end-digit test sees no change on a running display (game E 1632-1650
    s, game A), and the seconds digit is the middle one of the three.
    Returns (start, end) of that seconds digit in the along-axis profile when the lit
    extent (both pictures) reaches one end of the display box (the profile minus `pad`
    at both ends) and stops LAST_MIN_SHORT of the box length short of the other - the
    blank leading digit; else None (minutes:seconds: its leading digit, "0" or "1", is
    lit).  The seconds digit is then the middle third of the lit extent."""
    lit = ((m | om) > 0)
    lp = lit.sum(axis=1) if axis == "v" else lit.sum(axis=0)
    L = len(lp) - 2 * pad
    if L < 10:
        return None
    on = np.flatnonzero(lp >= 2)
    if len(on) == 0:
        return None
    f, l = int(on[0]), int(on[-1]) + 1          # lit extent
    if l - f < 0.5 * L:
        return None                            # not three digits' worth of lit display
    b0, b1 = pad, pad + L                      # display box (from the calibration union)
    near0, near1 = f <= b0 + LAST_MIN_NEAR * L, l >= b1 - LAST_MIN_NEAR * L
    short0, short1 = f >= b0 + LAST_MIN_SHORT * L, l <= b1 - LAST_MIN_SHORT * L
    if not ((near0 and short1) or (near1 and short0)):
        return None
    span = l - f
    return f + int(round(span / 3.0)), f + int(round(2 * span / 3.0))


def end_change(b, m, ob, om, axis: str, pad: int | None = None) -> int:
    """Number of changed lit-segment pixels in the two END digits of a display
    between two pictures (blue channel b/ob as int16, segment masks m/om).

    A changed pixel is lit in one of the two pictures and differs by TICK_DIFF in the
    brightness-normalised blue channel: the whole display dims and brightens by up to
    ~30 % from frame to frame (camera exposure, LED multiplexing), a digit change
    switches a segment fully on or off.  Only the two end digits count: one of them is
    the seconds digit (changes every second), the other the tens of minutes (almost
    never).  The middle holds the minutes digit and the blinking colon.

    With `pad` (the along-axis padding of the crop around the display box) the last
    minute is handled too: when the display shows seconds and tenths (see
    `last_minute_slot`) the seconds digit's slot is counted as well."""
    nb = b * (1.0 / max(30.0, float(np.percentile(b, 98))))
    nob = ob * (1.0 / max(30.0, float(np.percentile(ob, 98))))
    ch = ((m | om) > 0) & (np.abs(nb - nob) >= TICK_DIFF)
    prof = ch.sum(axis=1) if axis == "v" else ch.sum(axis=0)
    q = max(1, len(prof) // 4)
    out = int(max(prof[:q].sum(), prof[-q:].sum()))
    if pad is not None:
        sl = last_minute_slot(m, om, axis, pad)
        if sl is not None:
            out = max(out, int(prof[sl[0]:sl[1]].sum()))
    return out


def running_from_pairs(geo: Geometry, frames, later) -> list:
    """For each (frame, frame one second later) pair: the display that changed
    ("a"/"b"), or None when neither or both did."""
    out = []
    L = max(geo.a[2] - geo.a[0], geo.a[3] - geo.a[1])
    pl = 3 + int(round(0.1 * L))
    px, py = (3, pl) if geo.axis == "v" else (pl, 3)
    for f, g in zip(frames, later):
        if g is None:
            out.append(None)
            continue
        ch = {}
        for s, r in (("a", geo.a), ("b", geo.b)):
            x0, y0, x1, y1 = _clip_roi((r[0] - px, r[1] - py, r[2] + px, r[3] + py), f.shape)
            i0, i1 = f[y0:y1, x0:x1], g[y0:y1, x0:x1]
            ch[s] = end_change(i0[..., 0].astype(np.int16), seg_mask(i0),
                               i1[..., 0].astype(np.int16), seg_mask(i1), geo.axis, pl)
        ca, cb = ch["a"] >= TICK_PIX, ch["b"] >= TICK_PIX
        out.append(("a" if ca else "b") if ca != cb else None)
    return out


# ---------------------------------------------------------------- per-frame reading
TICK_PIX = 6           # changed pixels in an end digit (t vs t-1s) that count as a change
TICK_WIN = 6           # frames looked back for the ticking test (1.5 s at 4 fps)
TICK_MIN = 2           # changes needed in that window
TICK_MIN_START = 3     # ... and to leave None (a stopped display can show two noisy frames)
DISAGREE_MAX = 3.0     # s a dot/tick disagreement is resolved for the dot, then for the ticks
TICK_DIFF = 0.40       # normalised blue-channel difference that counts as a changed pixel
COVER_SKIN = 0.08      # fraction of skin-like (red > blue) pixels in a padded display box
COVER_LIT = 0.30       # lit pixels below this fraction of the display's typical count
DOT_CONTRAST = 125     # dot window peak brightness minus its surround (lit ~190, unlit ~70 on game G)
NONE_AFTER = 4.0       # seconds with no change on either side (while visible) -> None (stopped)
DEBOUNCE = 0.75        # a new state must hold this long before it is accepted
SHORT_MIN = 0.5        # a reverted state held this long (but < DEBOUNCE) is still reported
BOUNCE_WINDOW = 2.0    # A->B->A within this many seconds is flagged "bounce" (no tile can be
                       # drawn, placed and scored that fast; fastest real reply in game G: 3 s)
QUICK_WINDOW = 6.0     # A->B->A within this many seconds is flagged "quick" (usually a fast
                       # real reply, sometimes a correction: the tracker must decide)
FLIP_RUN = 3           # this many switches within FLIP_WINDOW s -> "flip_run"
FLIP_WINDOW = 5.0      # (in game G three consecutive tile placements span at least 9 s)
RECHECK_EVERY = 10.0   # seconds between geometry re-checks
RECHECK_MATCH = 0.6    # template correlation needed to trust a re-located clock
RECHECK_MIN_SHIFT = 4  # px; smaller shifts are match jitter (~2-3 px seen on game B)
RECHECK_RADIUS = 8.0   # search radius in display widths (~180 px here; game B's clock was moved 150 px)
LAST_MIN_NEAR = 0.1     # last minute ("ss.t"): the lit digits reach within 10 % of one end of the box ...
LAST_MIN_SHORT = 0.15   # ... and stop at least 15 % of its length short of the other (blank leading digit)
# frame-by-frame start (no geometry given): see ClockReader._acquire
ACQ_EVERY = 2.0        # s between display searches while no clock is known ...
ACQ_SLOW = 8.0         # ... and after ACQ_SLOW_AFTER failed searches (no clock in the picture)
ACQ_SLOW_AFTER = 30
ACQ_KEEP = 16          # full frames kept for the display search (4 s)
CROP_PAD = 5.0         # buffered crop: displays padded by this many short sides (dots, template)
DOTS_EVERY = 2.0       # s between dot searches once a display counts
DOTS_SPAN = 12.0       # s of buffered frames a dot search looks at (24 pairs one second apart)
DOTS_WAIT = 30.0       # s of counting without decidable dots before reading without them
BUF_IDLE = 40.0        # s of buffer kept while nothing has counted yet (older frames dropped)
BUF_MAX = 150.0        # s: hard cap of the buffer (then read without dots)
REACQ_EVERY = 30.0     # s between re-searches of the displays while nothing has counted
RUN_OF = 8             # a display "counts" when RUN_CONFIRM of the last RUN_OF frames (2 s) ...
RUN_CONFIRM = 6        # ... changed against one second earlier on that display only
DOT_LIT_MIN = 0.6      # a found dot must be lit in this fraction of the frames its side counts ...
DOT_OFF_MIN = 0.5      # ... and dark in this fraction of the frames where it must be off


def dot_contrast(frame: np.ndarray, p, short: float):
    """Indicator LED at p: peak brightness near p minus the median of its surround
    (None if p is None).  Lit ~190, unlit ~70 on game G (DOT_CONTRAST between)."""
    if p is None:
        return None
    s = max(2, int(round(0.25 * short)))
    x0, y0, x1, y1 = _clip_roi((p[0] - 2 * s, p[1] - 2 * s, p[0] + 2 * s + 1, p[1] + 2 * s + 1), frame.shape)
    v = frame[y0:y1, x0:x1].max(axis=2).astype(np.int16)
    cy, cx = p[1] - y0, p[0] - x0
    inner = v[max(0, cy - s):cy + s + 1, max(0, cx - s):cx + s + 1]
    return int(inner.max()) - int(np.median(v))


def _skin(img: np.ndarray) -> float:
    """Fraction of skin-like (red above blue, not dark) pixels: a hand."""
    b = img[..., 0].astype(np.int16)
    r = img[..., 2].astype(np.int16)
    return float(np.mean((r > b + 10) & (img.max(axis=2) > 70)))


@dataclass
class _Side:
    box: tuple[int, int, int, int]
    hist: deque = field(default_factory=lambda: deque(maxlen=8))   # (t, blue-channel image, mask)
    lit_ref: deque = field(default_factory=lambda: deque(maxlen=120))


class ClockReader:
    """Stateful per-frame clock reader.

    reader = ClockReader(fps=4, roi=None)
    reader.update(frame, t) -> {"t", "running", "visible", "conf", ...}
    reader.events -> switch events, reader.finish() labels them.

    Two ways to start:
    * batch: `ClockReader(fps, geometry=find_clock(...))` - the geometry was found
      beforehand (the CLI does this from frames spread over two minutes).
    * frame by frame: `ClockReader(fps, roi)` and just `update(frame, t)`.  The reader
      then finds the clock itself (`_acquire`): first the two displays, which are lit
      (showing the starting time) before the clock is started - from that moment
      every frame's crop around the clock is buffered; then, once a display counts,
      the indicator dots (a dot can only be told from a printed letter once it is
      seen lit on the side that counts).  With the dots found (or after DOTS_WAIT s of
      counting without them) the buffered frames are REPLAYED through the reader, so
      the start and the first switches are not lost.  Until then `geo` is None and
      `events` stays empty; `update` returns placeholder rows ("found": False).

    `events` is append-only.  After a replay, several events are appended at once,
    late: their `t` is the time of first evidence and their `confirmed_at` the
    (replayed) frame time at which the debounce accepted them, exactly as if the
    frames had been read live with the final geometry - so `confirmed_at` keeps
    increasing along the list, but it can be earlier than the moment the event was
    appended (at most the buffer length, BUF_MAX s).
    """

    def __init__(self, fps: float = 4.0, roi=None, geometry: Geometry | None = None, calib_frames: int = 32):
        self.fps = fps
        self.roi = roi
        self.geo = geometry
        self.calib_frames = calib_frames             # (unused; kept for old callers)
        # frame-by-frame acquisition state (see _acquire)
        self._full: deque = deque(maxlen=ACQ_KEEP)    # (t, full frame, row index)
        self._acq_next = -1e9
        self._acq_fail = 0
        self._cand_geo: Geometry | None = None        # display pair seen by the last search
        self._pend: Geometry | None = None            # displays found, dots not yet (full frame)
        self._pend_crop: Geometry | None = None       # the same in crop coordinates
        self._org = (0, 0)                            # crop origin (full frame)
        self._buf: deque = deque()                    # (t, crop, row index, hand) of every frame since
        self._labels: deque = deque()                 # (t, side counting or None) per buffered frame
        self._run_seen: float | None = None           # first time a display was seen counting
        self._dots_next = -1e9
        self._reacq_next = -1e9
        self._reacq_cand: Geometry | None = None
        self._shape = None
        self.acquired_at: float | None = None         # live time at which reading began
        self.lag = max(1, int(round(fps)))          # frames in one second
        self.sides: dict[str, _Side] = {}
        self.state: str | None = None                # accepted (debounced) state
        self.cand: str | None = None                 # candidate new state
        self.cand_t: float | None = None             # first frame showing the candidate
        self.cand_last: float | None = None          # last frame showing the candidate
        self.recent = {"a": deque(maxlen=TICK_WIN), "b": deque(maxlen=TICK_WIN)}
        self.last_active = -1e9                       # last frame on which a display was ticking
        self.last_change = -1e9                       # last frame with any end-digit change
        self.run_start = {"a": -1e9, "b": -1e9}       # first change of each side's current run
        self.dot_onset = {"a": None, "b": None}       # first frame of the current lit-dot stretch
        self.uncovered_at = -1e9                      # first visible frame after a covered stretch
        self.was_covered = False
        self.covers: list[dict] = []                 # stretches with a display covered
        self.disagree_since: float | None = None
        self.events: list[dict] = []
        self.geo_log: list[dict] = []
        self.last_check = -1e9
        self.rows: list[dict] = []
        self.tmpl = None
        self.match = None
        self.sparse: deque = deque(maxlen=30)       # one frame per re-check, for late dot finding
        if geometry is not None:
            self._set_geo(geometry, 0.0)

    # -- geometry ------------------------------------------------------------
    def _set_geo(self, geo: Geometry, t: float):
        self.geo = geo
        self.sparse.clear()
        # pad 3 px across and 10 % of the length along the display, so that a
        # segment the calibration never saw lit still falls inside the end slot
        L = max(geo.a[2] - geo.a[0], geo.a[3] - geo.a[1])
        pl = 3 + int(round(0.1 * L))
        px, py = (3, pl) if geo.axis == "v" else (pl, 3)
        self.pad_along = pl
        self.sides = {s: _Side(box=(r[0] - px, r[1] - py, r[2] + px, r[3] + py))
                      for s, r in (("a", geo.a), ("b", geo.b))}
        self.geo_log.append({"t": t, **geo.to_json()})
        self.last_check = t

    def set_template(self, frames: list[np.ndarray], origin=(0, 0)):
        """Grey picture of the clock (median over `frames`, so passing hands vanish),
        used to notice that the clock was moved.  `frames` may be crops whose top-left
        corner is at `origin` in the full frame."""
        ox, oy = origin
        b = self.geo.bounds(pad=1.5)
        x0, y0, x1, y1 = _clip_roi((b[0] - ox, b[1] - oy, b[2] - ox, b[3] - oy), frames[0].shape)
        g = [cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) for f in frames]
        self.tmpl = (np.median(np.array(g), axis=0).astype(np.uint8), (x0 + ox, y0 + oy))

    def _recheck(self, frame, t):
        """Look for the clock again near where it was (normalised cross-correlation
        of the clock template, search radius RECHECK_RADIUS display widths).  A shift is accepted
        only when the match is good (a hand over the clock gives a poor one) and the
        shift is at least RECHECK_MIN_SHIFT px; the geometry is then translated."""
        self.last_check = t
        if self.tmpl is None:
            return
        tm, (tx, ty) = self.tmpl
        r = int(RECHECK_RADIUS * self.geo.short)
        x0, y0, x1, y1 = _clip_roi((tx - r, ty - r, tx + tm.shape[1] + r, ty + tm.shape[0] + r), frame.shape)
        area = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        if area.shape[0] < tm.shape[0] or area.shape[1] < tm.shape[1]:
            return
        # coarse search at half resolution (4x cheaper), then refine at full
        # resolution within +-2 px of the coarse hit
        res = cv2.matchTemplate(cv2.pyrDown(area), cv2.pyrDown(tm), cv2.TM_CCOEFF_NORMED)
        _, best, _, loc = cv2.minMaxLoc(res)
        cx, cy = 2 * loc[0], 2 * loc[1]
        ax0, ay0 = max(0, cx - 2), max(0, cy - 2)
        sub = area[ay0:min(area.shape[0], cy + 2 + tm.shape[0] + 1), ax0:min(area.shape[1], cx + 2 + tm.shape[1] + 1)]
        if sub.shape[0] >= tm.shape[0] and sub.shape[1] >= tm.shape[1]:
            res = cv2.matchTemplate(sub, tm, cv2.TM_CCOEFF_NORMED)
            _, best, _, loc = cv2.minMaxLoc(res)
            cx, cy = ax0 + loc[0], ay0 + loc[1]
        self.match = round(float(best), 3)
        if best < RECHECK_MATCH:
            return                                    # covered or unreadable: keep the old one
        dx, dy = cx + x0 - tx, cy + y0 - ty
        if max(abs(dx), abs(dy)) < RECHECK_MIN_SHIFT:
            return
        self._set_geo(_shift_geo(self.geo, dx, dy), t)
        self.geo_log[-1]["match"] = self.match
        self.tmpl = (tm, (tx + dx, ty + dy))

    # -- cues ------------------------------------------------------------------
    def _read_side(self, frame, s: str, t: float):
        sd = self.sides[s]
        x0, y0, x1, y1 = _clip_roi(sd.box, frame.shape)
        img = frame[y0:y1, x0:x1]
        m = seg_mask(img)
        lit = int(m.sum())
        b = img[..., 0].astype(np.int16)
        skin = _skin(img)
        ref = float(np.median(sd.lit_ref)) if len(sd.lit_ref) >= 8 else None
        covered = skin > COVER_SKIN or (ref is not None and lit < COVER_LIT * ref)
        tick = None
        if not covered:
            sd.lit_ref.append(lit)
            # compare with the visible frame one second ago (if there is one)
            old = [h for h in sd.hist if abs((t - h[0]) - 1.0) < 0.5 / self.fps]
            if old:
                ob, om = old[-1][1], old[-1][2]
                # a changed segment pixel: lit in one of the two frames, and the blue
                # channel differs strongly (filters compression flicker of edge pixels)
                tick = end_change(b, m, ob, om, self.geo.axis, self.pad_along)
            sd.hist.append((t, b, m))
        else:
            sd.hist.clear()
            self.recent[s].clear()        # ticks seen before the hand say nothing about now
        return dict(lit=lit, skin=round(skin, 3), covered=covered, tick=tick)

    def _read_dot(self, frame, p):
        return dot_contrast(frame, p, self.geo.short)

    # -- decision --------------------------------------------------------------
    def _decide(self, t, ra, rb, da, db):
        """Combine the cues into (raw_state, conf).

        * dot cue: the side whose LED is lit (contrast >= DOT_CONTRAST and the other
          one not).  It changes the instant the button is pressed.
        * tick cue: the side whose display changed in the last second.  It lags a
          switch by up to ~1 s (the new side ticks first after up to a second, the old
          side's last change is still within the 1-s comparison window).
        * Rule: the DOT decides WHICH side runs when it is readable, because it is
          instantaneous; the TICKS decide WHETHER anything runs: if neither display
          has changed for NONE_AFTER s, the state is None (paused/stopped) whatever the
          dot shows.  If dot and ticks disagree for more than 2 s (only one side ticks
          and it is not the dotted one), the ticks win - a display that keeps counting
          is direct evidence, a mis-read dot (glare, finger) is the likelier error.
          If the dot is unreadable the ticking side is used.
        """
        for s, r in (("a", ra), ("b", rb)):
            if r["tick"] is not None:
                if not any(self.recent[s]) and r["tick"] >= TICK_PIX:
                    self.run_start[s] = t                 # first change after a quiet spell
                self.recent[s].append(r["tick"] >= TICK_PIX)
                if r["tick"] >= TICK_PIX and sum(self.recent[s]) >= TICK_MIN:
                    self.last_change = t                  # (a lone noisy frame does not count)
        # a side "ticks" if at least TICK_MIN of its last TICK_WIN compared frames changed:
        # a running display changes in ~90 % of frames (a 9->8 change moves a single
        # segment and can be missed for a second), a stopped one in ~2 % (noise).
        ticking = {s: sum(self.recent[s]) >= TICK_MIN for s in ("a", "b")}
        if ticking["a"] or ticking["b"]:
            self.last_active = t
        dot = None
        if da is not None and db is not None:
            la, lb = da >= DOT_CONTRAST, db >= DOT_CONTRAST
            if la != lb:
                dot = "a" if la else "b"
        for s_ in ("a", "b"):
            if dot != s_:
                self.dot_onset[s_] = None
            elif self.dot_onset[s_] is None:
                self.dot_onset[s_] = t
        tick = None
        if ticking["a"] != ticking["b"]:
            tick = "a" if ticking["a"] else "b"
        # Right after a switch the side that was just stopped still "ticks" for up to
        # TICK_WIN frames (its last changes are still in the window): ignore that
        # stale evidence, or a hand over the dot would undo the switch.
        if self.events and tick is not None and tick == self.events[-1]["from"] \
                and tick != self.state and t - self.events[-1]["t"] < TICK_WIN / self.fps + 0.25:
            tick = None
        # time without any change, not counting time the clock was covered
        idle = t - max(self.last_active, self.uncovered_at) > NONE_AFTER
        if idle:
            self.disagree_since = None
            return None, (0.9 if dot is None else 0.7), dot, tick
        if self.state is None:
            # Leaving None needs exactly one display that counts AND (when the dots
            # are known) its dot lit: the dot stays lit on a paused clock, so the dot
            # alone never starts a clock, and the power-on animation changes both
            # displays with both dots, then no dot.
            dots_known = self.geo.dot_a is not None and self.geo.dot_b is not None
            strong = {s: sum(self.recent[s]) >= TICK_MIN_START for s in ("a", "b")}
            if tick is None or not strong[tick] or (dots_known and dot != tick):
                return None, 0.6, dot, tick
            return tick, 0.8, dot, tick
        if dot is not None and tick is not None and dot != tick:
            if self.disagree_since is None:
                self.disagree_since = t
            if t - self.disagree_since > DISAGREE_MAX:
                return tick, 0.4, dot, tick
            return dot, 0.5, dot, tick
        self.disagree_since = None
        if dot is None and self.cand is not None and self.cand_t is not None \
                and t - self.cand_t < TICK_WIN / self.fps + 0.25:
            # a switch shown by the dot is pending and the dot is hidden now (a finger):
            # the old side's ticks are stale for a while, so keep the pending switch
            return self.cand, 0.4, dot, tick
        if dot is not None:
            return dot, (1.0 if tick == dot else 0.8), dot, tick
        if tick is not None:
            return tick, 0.7, dot, tick
        return self.state, 0.3, dot, tick                 # both or neither ticking, no dot: hold

    def update(self, frame: np.ndarray, t: float) -> dict:
        if self.geo is None:
            return self._acquire(frame, t)
        return self._read(frame, t)

    # -- frame-by-frame acquisition ----------------------------------------------
    def _acquire(self, frame: np.ndarray, t: float) -> dict:
        """No geometry yet.  Phase 1 (no displays): every ACQ_EVERY s search the last
        ACQ_KEEP frames for the display pair; the same pair found twice in a row is
        taken.  Phase 2 (displays, no dots): buffer this frame's crop around the
        clock, note which display counts (this frame vs one second ago, not with a
        hand over it), and every DOTS_EVERY s once a display has clearly counted
        (RUN_CONFIRM of RUN_OF frames), run the display + dot search of `find_clock` on
        the buffered crops of the last DOTS_SPAN s, checked by `_dots_plausible`.  When
        it gives dots (or after DOTS_WAIT s of counting, or BUF_MAX s of buffer: then
        without dots, ticks only, as a batch run whose calibration missed them) the
        reading starts and the buffer is replayed.  While nothing counts, the buffer
        keeps the last BUF_IDLE s and the displays are searched again every REACQ_EVERY s
        (a moved clock or a wrong first pick).  If the video starts with the clock
        already running, the dots wait until each side has counted (no pre-start
        frames to tell a dot from a printed letter), at most DOTS_WAIT s."""
        row = {"t": t, "running": None, "visible": False, "conf": 0.0, "found": False}
        self.rows.append(row)
        ri = len(self.rows) - 1
        if self._shape is None:
            self._shape = frame.shape
        if self._pend is None:
            self._full.append((t, frame, ri))
            if t < self._acq_next or len(self._full) < 4:
                return row
            self._acq_next = t + (ACQ_EVERY if self._acq_fail < ACQ_SLOW_AFTER else ACQ_SLOW)
            g = find_displays([f for _, f, _ in list(self._full)[::2]], self.roi)
            if g is None or self._cand_geo is None or not _same_pair(g, self._cand_geo):
                self._cand_geo = g
                self._acq_fail += 1
                return row
            self._start_buffer(g, list(self._full))
            self._full.clear()
            return self._dots_step(t, row)
        if self._run_seen is None:
            # nothing has counted yet: keep a few full frames to re-search the displays
            # (the clock may be moved, or the first pick was wrong), drop old crops
            self._full.append((t, frame, ri))
            while self._buf and self._buf[0][0] < t - BUF_IDLE:
                self._buf.popleft()
                self._labels.popleft()
            if t >= self._reacq_next:
                self._reacq_next = t + REACQ_EVERY
                g = find_displays([f for _, f, _ in list(self._full)[::2]], self.roi)
                if g is not None and not _same_pair(g, self._pend):
                    if self._reacq_cand is not None and _same_pair(g, self._reacq_cand):
                        self._reacq_cand = None
                        self._start_buffer(g, list(self._full))
                        self._full.clear()
                        return self._dots_step(t, row)
                    self._reacq_cand = g
                    self._reacq_next = t + ACQ_EVERY
                else:
                    self._reacq_cand = None
        self._push_crop(frame, t, ri)
        return self._dots_step(t, row)

    def _start_buffer(self, g: Geometry, full: list):
        """Displays known: fix the crop region and buffer the kept full frames' crops."""
        s = g.short
        p = int(round(CROP_PAD * s))
        x0, y0, x1, y1 = _clip_roi((min(g.a[0], g.b[0]) - p, min(g.a[1], g.b[1]) - p,
                                    max(g.a[2], g.b[2]) + p, max(g.a[3], g.b[3]) + p), self._shape)
        self._org = (x0, y0)
        self._crop_box = (x0, y0, x1, y1)
        self._pend = g
        self._pend_crop = _shift_geo(g, -x0, -y0)
        self._buf.clear()
        self._labels.clear()
        self._run_seen = None
        self._reacq_next = full[-1][0] + REACQ_EVERY if full else -1e9
        self._dots_next = -1e9
        for t, f, ri in full:
            self._push_crop(f, t, ri)

    def _push_crop(self, frame, t, ri):
        x0, y0, x1, y1 = self._crop_box
        c = frame[y0:y1, x0:x1].copy()
        lab = None
        k = self.lag
        g = self._pend_crop
        hand = any(_skin(c[r[1]:r[3], r[0]:r[2]]) > COVER_SKIN for r in (g.a, g.b))
        if not hand and len(self._buf) >= k and abs(self._buf[-k][0] - (t - 1.0)) < 0.5 / self.fps \
                and not self._buf[-k][3]:
            lab = running_from_pairs(g, [self._buf[-k][1]], [c])[0]
        self._buf.append((t, c, ri, hand))
        self._labels.append((t, lab))
        if self._run_seen is None and lab is not None:
            # a display counts: RUN_CONFIRM of the last RUN_OF labels name it (a hand
            # moving over one display gives a few isolated labels, a running display
            # one in nearly every frame)
            last = [x[1] for x in list(self._labels)[-RUN_OF:]]
            if last.count(lab) >= RUN_CONFIRM:
                self._run_seen = t

    def _dots_step(self, t, row):
        if self._run_seen is None or t < self._dots_next:
            return row
        self._dots_next = t + DOTS_EVERY
        span = [i for i, (tl, lab) in enumerate(self._labels) if tl >= t - DOTS_SPAN and lab is not None]
        g = None
        if len(span) >= 3:
            k = self.lag
            n = len(self._buf)
            idx = [i for i in range(n - 1 - k, -1, -2) if self._buf[i][0] >= t - DOTS_SPAN - 1.0
                   and abs(self._buf[i + k][0] - self._buf[i][0] - 1.0) < 0.5 / self.fps][:24][::-1]
            if len(idx) >= 4:
                fr = [self._buf[i][1] for i in idx]
                lt = [self._buf[i + k][1] for i in idx]
                # while only one display has counted, frames from before the start
                # (no dot lit) tell its dot from a printed letter, which is always lit
                pre = []
                if min(sum(self._labels[i][1] == s for i in span) for s in ("a", "b")) < 3:
                    pre = [x[1] for x in self._buf if x[0] < self._run_seen - 4.0 and not x[3]]
                    pre = pre[::max(1, len(pre) // 8)][-8:]
                for c in find_displays(fr, top=3):
                    if not _same_pair(c, self._pend_crop):
                        continue
                    run = running_from_pairs(c, fr, lt)
                    if sum(r is not None for r in run) < 3:
                        continue
                    find_dots(fr + pre, c, run + ["-"] * len(pre))
                    if c.dot_a is not None and c.dot_b is not None and self._dots_plausible(c):
                        g = c
                        break
        if g is not None:
            return self._activate(_shift_geo(g, *self._org), t)
        if t - self._run_seen >= DOTS_WAIT or t - self._buf[0][0] >= BUF_MAX:
            return self._activate(self._pend, t)          # read without dots (ticks only)
        return row

    def _dots_plausible(self, c: Geometry) -> bool:
        """Check found dots (crop coordinates) on the buffer: a dot must be lit in most
        frames in which its display counted, and dark in most frames in which it must
        be off: those in which the other display counted, or - until the other display
        has counted for 4 s - those from before the first count (before the start no
        dot is lit).  A printed letter on the clock is lit in every frame and fails.  A
        side that has not counted for 4 s (its dot may be placed by symmetry) is not
        tested."""
        buf, labs = list(self._buf), list(self._labels)
        step = max(1, len(buf) // 120)
        for s, p in (("a", c.dot_a), ("b", c.dot_b)):
            on, other, off = [], [], []
            for i in range(0, len(buf), step):
                if buf[i][3]:
                    continue                                   # a hand over the clock
                lab = labs[i][1]
                if lab == s:
                    on.append(i)
                elif lab is not None:
                    other.append(i)
                elif buf[i][0] < self._run_seen - 4.0:
                    off.append(i)
            lit = lambda i: dot_contrast(buf[i][1], p, c.short) >= DOT_CONTRAST
            if len(on) >= 2 * RUN_OF:                      # (a few stray labels: not counted)
                if sum(map(lit, on)) < DOT_LIT_MIN * len(on):
                    return False
                if len(other) >= 2 * RUN_OF:
                    off = other                            # (a paused clock keeps its dot lit)
                if len(off) < 3 or sum(not lit(i) for i in off) < DOT_OFF_MIN * len(off):
                    return False
        return True

    def _activate(self, g: Geometry, t: float) -> dict:
        """Start reading with geometry `g` and replay the buffered frames."""
        buf = list(self._buf)
        self._set_geo(g, buf[0][0])
        crops = [x[1] for x in buf]
        self.set_template(crops[::max(1, len(crops) // 24)][:24], origin=self._org)
        self.acquired_at = t
        del self.rows[buf[0][2]:]
        x0, y0, x1, y1 = self._crop_box
        canvas = np.zeros(self._shape, np.uint8)
        row = None
        for tb, c, _, _ in buf:
            canvas[y0:y1, x0:x1] = c
            row = self._read(canvas, tb)
        self._buf.clear()
        self._labels.clear()
        self._full.clear()
        self._pend = self._pend_crop = None
        return row

    # -- reading -----------------------------------------------------------------
    def _read(self, frame: np.ndarray, t: float) -> dict:
        # re-check on a fixed grid of video time (every RECHECK_EVERY s), so that a
        # reader started at another moment (frame by frame vs batch) checks at the
        # same frames
        if np.floor(t / RECHECK_EVERY + 1e-9) > np.floor(self.last_check / RECHECK_EVERY + 1e-9):
            self._recheck(frame, t)
            if self.geo.dot_a is None or self.geo.dot_b is None:
                # dots not found yet (e.g. one side never ran during calibration):
                # retry on a sparse sample of the frames seen since
                self.sparse.append(frame.copy())
                if len(self.sparse) >= 6:
                    g = Geometry(a=self.geo.a, b=self.geo.b, axis=self.geo.axis, score=self.geo.score)
                    find_dots(list(self.sparse), g)
                    if g.dot_a is not None and g.dot_b is not None:
                        self.geo.dot_a, self.geo.dot_b = g.dot_a, g.dot_b
                        self.geo_log.append({"t": t, **self.geo.to_json()})
        ra = self._read_side(frame, "a", t)
        rb = self._read_side(frame, "b", t)
        da = self._read_dot(frame, self.geo.dot_a)
        db = self._read_dot(frame, self.geo.dot_b)
        visible = not (ra["covered"] or rb["covered"])
        if visible and self.was_covered:
            self.uncovered_at = t
            if self.covers and self.covers[-1]["t1"] is None:
                self.covers[-1]["t1"] = t
        if not visible and not self.was_covered:
            self.covers.append({"t0": t, "t1": None})
        self.was_covered = not visible
        if not visible:
            # keep the state; a pending candidate keeps its first-evidence time
            row = {"t": t, "running": self.state, "visible": False, "conf": 0.0,
                   "lit": [ra["lit"], rb["lit"]], "tick": [ra["tick"], rb["tick"]], "dot": [da, db]}
            self.rows.append(row)
            return row
        raw, conf, dot, tick = self._decide(t, ra, rb, da, db)
        self._debounce(raw, t)
        row = {"t": t, "running": self.state, "visible": True, "conf": round(conf, 2), "raw": raw,
               "lit": [ra["lit"], rb["lit"]], "tick": [ra["tick"], rb["tick"]], "dot": [da, db],
               "dot_side": dot, "tick_side": tick}
        self.rows.append(row)
        return row

    def _debounce(self, raw, t):
        """Accept a new state once it has held DEBOUNCE s (visible frames only); the
        event is timed at the first frame that showed it.  A new state that held for
        at least SHORT_MIN s but less than DEBOUNCE and then went back is NOT dropped:
        it is reported as two switches flagged "short" (a press undone at once)."""
        if raw == self.state:
            if self.cand_t is not None and self.cand_last is not None \
                    and self.cand_last - self.cand_t + 1.0 / self.fps >= SHORT_MIN - 1e-6:
                self.events.append({"t": self.cand_t, "from": self.state, "to": self.cand,
                                    "confirmed_at": None, "short": True})
                self.events.append({"t": t, "from": self.cand, "to": self.state,
                                    "confirmed_at": None, "short": True})
            self.cand, self.cand_t, self.cand_last = None, None, None
            return
        if self.cand_t is None or raw != self.cand:
            self.cand, self.cand_t = raw, t
        self.cand_last = t
        if t - self.cand_t >= DEBOUNCE - 1e-6:
            t_ev = self.cand_t
            if raw is None and self.last_change > -1e8:
                # a stop is only recognised NONE_AFTER s late; its first evidence is
                # the first frame after the last change of a display
                t_ev = min(t_ev, max(self.last_change + 1.0 / self.fps, self.uncovered_at))
            elif raw is not None and self.state is None:
                # a resume is decided by the ticks: the first change of the new side's
                # run (at most 3 s earlier: 1 s of history + TICK_MIN_START changes)
                # is earlier evidence than the decision
                if t_ev - 3.0 <= self.run_start[raw] < t_ev:
                    t_ev = self.run_start[raw]
                # at a start the dot lights up at the press, before the first counted
                # second (at a resume after a pause it stayed lit: too old to use)
                if self.dot_onset[raw] is not None and t_ev - 4.0 <= self.dot_onset[raw] < t_ev:
                    t_ev = self.dot_onset[raw]
            self.events.append({"t": t_ev, "from": self.state, "to": raw, "confirmed_at": t})
            self.state = raw
            self.cand, self.cand_t, self.cand_last = None, None, None

    def finish(self) -> list[dict]:
        """Label the switch events (all kept); also closes and labels the cover
        stretches (`self.covers`: t0, t1, `switch` = a switch was first seen within
        1.5 s after the hand left - a press, or a hand passing over without one)."""
        if self.covers and self.covers[-1]["t1"] is None:
            self.covers[-1]["t1"] = self.rows[-1]["t"] if self.rows else self.covers[-1]["t0"]
        for c in self.covers:
            c["switch"] = any(c["t0"] - 0.5 <= e["t"] <= c["t1"] + 1.5 for e in self.events)
        return label_events(self.events)


def label_events(events: list[dict]) -> list[dict]:
    """Add `flags` to each switch event (all events are kept):
    * "short": the new state held less than DEBOUNCE s and was undone.
    * "bounce": this switch undoes the previous one within BOUNCE_WINDOW s (A->B->A);
      both switches of the pair are flagged.  Treat as a press that was corrected.
    * "quick": the same pattern within QUICK_WINDOW s - most often a genuinely fast
      reply, sometimes a correction.
    * "flip_run": part of >= FLIP_RUN switches within FLIP_WINDOW s.
    * "pause" / "resume": a switch to / from None (nobody's clock running).
    * "start": the first switch from None.
    """
    ev = []
    for e in events:
        d = {k: v for k, v in e.items() if k != "short"}
        d["flags"] = ["short"] if e.get("short") else []
        ev.append(d)
    for i, e in enumerate(ev):
        if e["to"] is None:
            e["flags"].append("pause")
        if e["from"] is None:
            e["flags"].append("start" if i == 0 else "resume")
    for i in range(1, len(ev)):
        p, e = ev[i - 1], ev[i]
        if e["to"] == p["from"] and e["from"] == p["to"]:
            dt = e["t"] - p["t"]
            f = "bounce" if dt <= BOUNCE_WINDOW else ("quick" if dt <= QUICK_WINDOW else None)
            if f:
                for x in (p, e):
                    if f not in x["flags"]:
                        x["flags"].append(f)
    for i in range(len(ev) - FLIP_RUN + 1):
        if ev[i + FLIP_RUN - 1]["t"] - ev[i]["t"] <= FLIP_WINDOW:
            for x in ev[i:i + FLIP_RUN]:
                if "flip_run" not in x["flags"]:
                    x["flags"].append("flip_run")
    return ev


# ---------------------------------------------------------------- CLI
def _per_second(rows: list[dict]) -> list[dict]:
    out, by = [], {}
    for r in rows:
        by.setdefault(int(np.floor(r["t"])), []).append(r)
    for s in sorted(by):
        rs = by[s]
        vis = [r for r in rs if r["visible"]]
        last = rs[-1]
        out.append({"t": s, "running": last["running"], "visible": len(vis) / len(rs),
                    "conf": round(float(np.mean([r["conf"] for r in rs])), 2)})
    return out


def evaluate(events: list[dict], rows: list[dict], turns: dict, seat: dict) -> dict:
    """Compare switch events with the answer key (see module docstring of the task)."""
    tl = sorted(turns["turns"], key=lambda x: x["t"])
    times = np.array([r["t"] for r in rows])
    res = []
    for k, mv in enumerate(tl):
        tk = mv["t"]
        tn = tl[k + 1]["t"] if k + 1 < len(tl) else (times[-1] if len(times) else tk)
        side = seat[mv["player"]]
        # (a) state just before t_k: last visible row in [tk-3, tk)
        # state from the switch events (timed at first evidence), not the debounced rows
        prev = [e for e in events if e["t"] < tk]
        st_before = prev[-1]["to"] if prev else None
        away = [e for e in events if tk <= e["t"] < tn and e["from"] == side]
        anysw = [e for e in events if tk <= e["t"] < tn]
        res.append({"n": mv["n"], "t": tk, "player": mv["player"], "side": side,
                    "running_before": st_before, "ok_before": st_before == side,
                    "n_away": len(away), "n_switches": len(anysw),
                    "delay": round(away[0]["t"] - tk, 2) if away else None,
                    "switches": [{"t": e["t"], "from": e["from"], "to": e["to"], "flags": e["flags"]} for e in anysw]})
    matched = set()
    for k, mv in enumerate(tl):
        tk = mv["t"]
        tn = tl[k + 1]["t"] if k + 1 < len(tl) else 1e18
        for e in events:
            if tk <= e["t"] < tn and e["from"] == seat[mv["player"]]:
                matched.add(id(e))
    unmatched = [e for e in events if id(e) not in matched]
    delays = [r["delay"] for r in res if r["delay"] is not None]
    summary = {
        "moves": len(res),
        "running_for_mover_before": sum(r["ok_before"] for r in res),
        "away_0": sum(r["n_away"] == 0 for r in res),
        "away_1": sum(r["n_away"] == 1 for r in res),
        "away_2plus": sum(r["n_away"] >= 2 for r in res),
        "delay_median": float(np.median(delays)) if delays else None,
        "delay_p90": float(np.percentile(delays, 90)) if delays else None,
        "delay_max": max(delays) if delays else None,
    }
    return {"summary": summary, "moves": res, "unmatched_switches": unmatched}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--roi", default=None, help="x0,y0,x1,y1 search box for the clock")
    ap.add_argument("--out", default="clock.json")
    ap.add_argument("--debug-dir", default=None)
    ap.add_argument("--turns", default=None, help="answer key with turns (evaluation)")
    ap.add_argument("--seat", default="blue=a,yellow=b", help="player=display mapping for --turns")
    ap.add_argument("--live", action="store_true",
                    help="frame-by-frame mode: no calibration pass, the reader finds the clock itself")
    a = ap.parse_args(argv)
    roi = tuple(float(v) for v in a.roi.split(",")) if a.roi else None

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 4.0
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(round(a.start * fps))
    f1 = nfr if a.end is None else min(nfr, int(round(a.end * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    # Geometry from 24 frames spread over 2 minutes; if the clock is not found there
    # (switched off, covered, not yet on the table) or its dots are not, try the next
    # 2 minutes, and so on.
    if a.live:
        reader = ClockReader(fps=fps, roi=roi)
    else:
        t_last = f1 / fps - 1
        geo, probe = None, []
        w0 = a.start
        while w0 < t_last and (geo is None or geo.dot_a is None):
            pr, lt = [], []
            for t in np.linspace(w0, min(w0 + 120, t_last - 1), 24):
                # each probe is a pair of frames one second apart (shows which side counts)
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
                ok, fr = cap.read()
                for _ in range(int(round(fps)) - 1):
                    cap.read()
                ok2, fr2 = cap.read()
                if ok and ok2:
                    pr.append(fr)
                    lt.append(fr2)
            g = find_clock(pr, roi, later=lt) if pr else None
            if g is not None and (geo is None or g.dot_a is not None):
                geo, probe = g, pr
                geo_t = w0
            w0 += 120
        if geo is None:
            raise SystemExit("clock not found")
        print(f"calibrated on {geo_t:.0f}-{geo_t + 120:.0f} s")
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        reader = ClockReader(fps=fps, roi=roi, geometry=geo)
        reader.set_template(probe)
        reader.geo_log[0]["t"] = a.start
    if a.debug_dir:
        os.makedirs(a.debug_dir, exist_ok=True)
    cost = 0.0
    n = 0
    for fi in range(f0, f1):
        ok, fr = cap.read()
        if not ok:
            break
        t = fi / fps
        t0 = time.perf_counter()
        reader.update(fr, t)
        cost += time.perf_counter() - t0
        n += 1
    events = reader.finish()
    out = {"video": a.video, "start": a.start, "end": f1 / fps, "fps": fps,
           "geometry": reader.geo_log, "events": events, "covers": reader.covers,
           "timeline": _per_second(reader.rows),
           "ms_per_frame": round(1000 * cost / max(n, 1), 3), "live": a.live,
           "acquired_at": reader.acquired_at}
    if a.turns:
        seat = dict(kv.split("=") for kv in a.seat.split(","))
        ev = evaluate(events, reader.rows, load_json(a.turns), seat)
        out["evaluation"] = ev
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    if a.debug_dir:
        with open(os.path.join(a.debug_dir, "rows.json"), "w") as fh:
            json.dump(reader.rows, fh, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    _print_summary(out)


def _print_summary(out):
    if not out["geometry"]:
        print("clock not found")
        return
    if out.get("live"):
        print(f"frame-by-frame: reading began at {out['acquired_at']} s (replayed from {out['geometry'][0]['t']} s)")
    g = out["geometry"][0]
    print(f"clock: a={g['a']} b={g['b']} dots a={g['dot_a']} b={g['dot_b']} axis={g['axis']}"
          f"  ({len(out['geometry']) - 1} re-locations)")
    ev = out["events"]
    print(f"{len(ev)} switch events, {out['ms_per_frame']} ms/frame")
    from collections import Counter
    fl = Counter(f for e in ev for f in e["flags"])
    print("flags:", dict(fl))
    cv = out["covers"]
    print(f"{len(cv)} covered stretches, {sum(not c['switch'] for c in cv)} without a switch "
          f"({sum((not c['switch']) and c['t1'] - c['t0'] >= 0.75 for c in cv)} of them >= 0.75 s)")
    vis = np.mean([r["visible"] for r in out["timeline"]]) if out["timeline"] else 0
    print(f"visible (mean per second): {vis:.3f}")
    if "evaluation" in out:
        m = out["evaluation"]["moves"]
        ok = sum(x["ok_before"] for x in m)
        c0 = sum(x["n_away"] == 0 for x in m)
        c1 = sum(x["n_away"] == 1 for x in m)
        c2 = sum(x["n_away"] >= 2 for x in m)
        d = [x["delay"] for x in m if x["delay"] is not None]
        print(f"moves {len(m)}: running for mover just before t_k: {ok}")
        print(f"switches away from mover in [t_k, t_k+1): 0 -> {c0}, 1 -> {c1}, 2+ -> {c2}")
        if d:
            print(f"delay t_k -> switch: median {np.median(d):.2f} s, min {min(d):.2f}, max {max(d):.2f}")
        um = out["evaluation"]["unmatched_switches"]
        print(f"switches not explained by a move (start/pause/resume/extra presses): {len(um)}")
        for e in um:
            print(f"  {e['t']}: {e['from']} -> {e['to']} {e['flags']}")
        for x in m:
            if not x["ok_before"] or x["n_away"] != 1 or x["n_switches"] != 1:
                print(f"  move {x['n']} t={x['t']} {x['player']}({x['side']}): before={x['running_before']}"
                      f" away={x['n_away']} delay={x['delay']} switches={[(e['t'], e['from'], e['to'], e['flags']) for e in x['switches']]}")


if __name__ == "__main__":
    main()
