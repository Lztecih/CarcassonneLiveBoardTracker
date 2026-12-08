"""Read a whole board from one still frame (no history).

    python -m vision.snapshot FRAME.jpg --roi 640,0,1400,1010 --out debug.jpg
"""
from __future__ import annotations

import argparse
from collections import Counter

import cv2
import numpy as np

from .classify import CANDS, S, TileClassifier
from .grid import Lattice, components, fit_lattice, occupancy
from .solve import edge_conflicts, solve_board
from .templates import TYPES, load_edition, rotate


def read_board(frame: np.ndarray, roi=None, clf: TileClassifier | None = None,
               prior: Lattice | None = None, use_bag: bool = True) -> dict | None:
    lat = fit_lattice(frame, roi, prior=prior)
    if lat is None:
        return None
    occ = occupancy(lat, frame, roi)
    comps = components(set(occ))
    if not comps:
        return None
    board_cells = comps[0]
    board = lat.warp(frame)
    clf = clf or TileClassifier()
    crops = {c: clf.crop(board, lat, *c) for c in board_cells}
    crops = {c: v for c, v in crops.items() if v is not None}
    clf.colour.fit(list(crops.values()))
    edition = clf.pick_edition(list(crops.values()))

    result = None
    for _ in range(2):                                   # classify, refit colour on the result, classify again
        costs, shifts = {}, {}
        for c, crop in crops.items():
            costs[c], shifts[c] = clf.costs(crop)
        result = solve_board(costs, use_bag=use_bag)
        cells = list(result)
        clf.fit_colour_map([crops[c] for c in cells], [result[c]["cand"] for c in cells],
                           [tuple(shifts[c][result[c]["cand"]]) for c in cells])
    for c, r in result.items():
        r["shift"] = tuple(int(v) for v in shifts[c][r["cand"]])
        r["fill"] = occ[c]
    raw = {c: r["raw"] for c, r in result.items()}
    return {
        "lattice": lat, "board": board, "cells": result, "crops": crops, "edition": edition,
        "extra_components": comps[1:], "raw_conflicts": edge_conflicts(raw),
        "conflicts": edge_conflicts({c: r["cand"] for c, r in result.items()}),
        "clf": clf,
    }


def render(res: dict, scale: int = 2) -> np.ndarray:
    """Side-by-side: camera crop with lattice + labels | reconstruction from reference art."""
    lat, cells = res["lattice"], res["cells"]
    p = lat.pitch
    ii = [c[0] for c in cells]
    jj = [c[1] for c in cells]
    i0, i1, j0, j1 = min(ii) - 1, max(ii) + 1, min(jj) - 1, max(jj) + 1
    x0, y0 = lat.cell_xy(i0, j0)
    x1, y1 = lat.cell_xy(i1 + 1, j1 + 1)
    x0, y0 = max(int(x0), 0), max(int(y0), 0)
    view = res["board"][y0:int(y1), x0:int(x1)].copy()
    view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    T = int(round(p * scale))
    art = load_edition(res["edition"], 96)
    recon = np.full_like(view, 40)
    for (i, j), r in cells.items():
        cx, cy = lat.cell_xy(i, j)
        a, b = int(round((cx - x0) * scale)), int(round((cy - y0) * scale))
        tile = cv2.resize(rotate(art[r["type"]], r["rot"]), (T, T), interpolation=cv2.INTER_AREA)
        hh, ww = recon[b:b + T, a:a + T].shape[:2]
        recon[b:b + T, a:a + T] = tile[:hh, :ww]
        changed = CANDS[r["raw"]] != (r["type"], r["rot"])
        col = (0, 0, 255) if not r["legal"] else (0, 200, 255) if changed else (255, 255, 255)
        # on the photo, draw the box where THIS tile was actually found (tiles get nudged off the ideal grid)
        sx, sy = r.get("shift", (0, 0))
        a2, b2 = int(round((cx + sx * p / S - x0) * scale)), int(round((cy + sy * p / S - y0) * scale))
        cv2.rectangle(view, (a2, b2), (a2 + T, b2 + T), col, 1)
        label = f"{r['type']}{r['rot']}"
        for img, (ox, oy) in ((view, (a2, b2)), (recon, (a, b))):
            cv2.putText(img, label, (ox + 4, oy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(img, label, (ox + 4, oy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    return np.hstack([view, recon])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("frame")
    ap.add_argument("--roi", default=None, help="x0,y0,x1,y1 play area in camera pixels")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-bag", action="store_true")
    a = ap.parse_args()
    frame = cv2.imread(a.frame)
    roi = tuple(int(v) for v in a.roi.split(",")) if a.roi else None
    res = read_board(frame, roi, use_bag=not a.no_bag)
    lat = res["lattice"]
    print(f"lattice: angle {lat.angle:+.2f} deg, pitch {lat.pitch:.2f}px, score {lat.score:.2f}, edition {res['edition']}")
    print(f"tiles on board: {len(res['cells'])}   other blobs: {[len(c) for c in res['extra_components']]}")
    print(f"edge conflicts  classifier alone: {res['raw_conflicts']}   after rules: {res['conflicts']}")
    changed = sum(CANDS[r['raw']] != (r['type'], r['rot']) for r in res['cells'].values())
    print(f"cells changed by the rules: {changed}   illegal left: {sum(not r['legal'] for r in res['cells'].values())}")
    counts = Counter(r["type"] for r in res["cells"].values())
    print("on board by type:", " ".join(f"{t}{counts.get(t, 0)}" for t in TYPES))
    clf = res["clf"]
    print("colour map gain", np.round(clf.gain, 2), "bias", np.round(clf.bias, 1))
    if a.out:
        cv2.imwrite(a.out, render(res))


if __name__ == "__main__":
    main()
