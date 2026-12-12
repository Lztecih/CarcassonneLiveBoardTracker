"""Learning a player's figure colour from the footage (TrackerConfig.learn_colours).

The built-in figure colours (meeples.DEFAULT_LAB) were measured on one broadcast.  Another camera,
another light or another copy of the game shows them otherwise: game K's yellow figures are amber
(Lab 143,127,186 against the built-in 200,110,194); the built-in test passes at most the lit top of
some, and that part is refused as an orange disc.  The colours of the other figures of the game
(red, green, black, pink) were never measured on any footage.  A colour measured off the figures
the built-in test does find is no help: on game E such a "body" was mostly grass, the yellow test
it replaced had worked, and the final lost 28 points.

A player puts a figure only on the tile they have just laid.  So the tracker looks at each player's
newest tile for blobs of figure size and shape that differ strongly from the art (the art residual
over STRONG: a figure covers the print, while print the camera shows otherwise than the reference
art mostly differs mildly - on game K, the amber figure on (1,1) at 530 s differs by 61, steady
print artefacts on yellow's newest tiles by 6-34), are not table, that the colours which work do not
explain (MeepleDetector.unexplained) and lie well inside the tile.  A blob that stays at one spot
for most of a few seconds is a sample.  A player whose colour has found none of their figures, once
they have laid a few tiles, gets a colour when samples on two of their tiles, not side by side (a
figure on a seam is seen from both), agree on one that

- shows in no sample on another player's tiles (their figures are explained there, so what is
  left is this footage's print: K's olive of shaded grass, on yellow's and blue's tiles alike),
- is vivid or dark like a figure, not the beige and grey of print and table,
- lies clear of every colour the players are tested with, and
- is rare on the board: a player has seven figures, while print colours (grass, roofs, walls)
  show on most tiles.

It is then tested like a colour given for the footage (MeepleDetector.set_colour).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .meeples import W_L

STEADY, WINDOW = 8, 12          # a blob at one spot on at least STEADY of the last WINDOW looks
SPOT = 0.15                     # tiles: blobs within this of each other are at one spot
PER_TILE = 4                    # samples kept per tile
STRONG = 45.0                   # art residual (TileClassifier.residual) over which a pixel is something on the tile
AGREE = 15.0                    # weighted Lab distance (as the colour test) two samples of one colour may differ by
VIVID, DARK = 20.0, 70.0        # a figure is coloured (chroma at least VIVID) or black (L at most DARK)
RARE_SHARE = 0.03               # a tile "shows" a colour when it covers this share of it (a figure: 5-15 %)
RARE_TILES, RARE_PART = 2, 0.25  # ... and a figure colour shows on at most this many other tiles, or this part of them
AFTER_TILES = 4                 # a player is learned for only after laying this many tiles


def lab_dist(a, b) -> float:
    """The colour test's distance between two OpenCV 8-bit Lab colours (lightness weighted W_L)."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    return float(np.sqrt(W_L * d[0] ** 2 + d[1] ** 2 + d[2] ** 2))


def figure_like(lab) -> bool:
    """Coloured or black, as figures are - not the beige, grey and brown of print, table and shadow."""
    L, a, b = (float(x) for x in lab)
    return np.hypot(a - 128.0, b - 128.0) >= VIVID or L <= DARK


def rare(share: dict, own: set) -> bool:
    """`share`: tile -> share of it in a colour; `own`: the tiles the colour was sampled on.  Does it
    show on few of the other tiles, as a player's figures would, and not on many, as print would?"""
    others = [s for g, s in share.items() if g not in own]
    return sum(s >= RARE_SHARE for s in others) <= max(RARE_TILES, RARE_PART * len(others))


class ColourLearner:
    def __init__(self):
        self.looks: dict = {}       # (player, cell) -> deque of looks, each [(u, v, Lab)] of its blobs
        self.samples: dict = {}     # player -> {cell: [(u, v, Lab)]}: steady unexplained blobs on their newest tiles
        self.learned: dict = {}     # player -> Lab

    def look(self, player: str, cell: tuple, blobs: list) -> None:
        """One look at the player's newest tile: `blobs` are its unexplained figure-sized blobs
        (u, v, area, Lab).  A blob at a spot on STEADY of the last WINDOW looks is a sample."""
        hist = self.looks.setdefault((player, cell), deque(maxlen=WINDOW))
        hist.append([(b[0], b[1], np.asarray(b[3], np.float64)) for b in blobs])
        got = self.samples.setdefault(player, {}).setdefault(cell, [])
        for u, v, _ in hist[-1]:
            if len(got) >= PER_TILE or any(np.hypot(u - su, v - sv) < SPOT for su, sv, _ in got):
                continue
            near = [[lab for bu, bv, lab in lk if np.hypot(bu - u, bv - v) < SPOT] for lk in hist]
            if sum(bool(x) for x in near) >= STEADY:
                got.append((u, v, np.median([x[0] for x in near if x], axis=0)))

    def learn(self, player: str, current: dict, tolerance: dict, share=None):
        """The player's colour, once two of their samples agree on one that passes every test in the
        module's description (`current`: player -> Lab tested now, `tolerance`: per player, `share`:
        Lab -> {tile: share of it in that colour}, None to skip the rarity test); None until then."""
        if player in self.learned:
            return None
        pool = [(c, lab) for c, ss in self.samples.get(player, {}).items() for _, _, lab in ss]
        theirs = [lab for p, d in self.samples.items() if p != player for ss in d.values() for _, _, lab in ss]
        for i in range(len(pool)):
            for j in range(i + 1, len(pool)):
                (ti, a), (tj, b) = pool[i], pool[j]
                if max(abs(ti[0] - tj[0]), abs(ti[1] - tj[1])) <= 1 or lab_dist(a, b) >= AGREE:
                    continue                               # neighbours may see one figure; two colours are not one
                lab = (a + b) / 2.0
                if any(lab_dist(lab, t) < AGREE for t in theirs) or not figure_like(lab) \
                        or any(lab_dist(lab, c) <= tolerance[p] for p, c in current.items()):
                    continue
                if share is not None and not rare(share(lab), {ti, tj}):
                    continue
                self.learned[player] = lab
                return lab
        return None
