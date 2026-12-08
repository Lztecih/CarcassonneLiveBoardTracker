"""Evaluation helper: propose a final-board labelling for one frame and draw sheets to check it by eye.

    python -m vision.eval_gt_board FRAME.png --roi x0,y0,x1,y1 --out data/gt/X_proposal.json --sheets data/debug/X/gt
    python -m vision.eval_gt_board FRAME.png --roi ... --labels data/gt/X_final.json --sheets ...   (redraw a corrected file)

The proposal comes from vision.snapshot.read_board on that frame (no history).  Each
sheet panel: camera picture of the cell (straightened, with a margin) | reference art of
the proposed type/rotation, labelled "i,j TYPE rot".
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .grid import Lattice
from .snapshot import read_board
from .templates import face_art, rotate
from .jsonio import load_json, save_json

P = 150


def panel(board: np.ndarray, lat: Lattice, i: int, j: int, t: str, r: int, ed: str) -> np.ndarray:
    p = lat.pitch
    x, y = lat.cell_xy(i, j)
    m = 0.15 * p
    src = np.float32([[x - m, y - m], [x + p + m, y - m], [x - m, y + p + m]])
    side = int(P * (1 + 0.3))
    dst = np.float32([[0, 0], [side, 0], [0, side]])
    cam = cv2.warpAffine(board, cv2.getAffineTransform(src, dst), (side, side), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_CONSTANT)
    k = int(round(m / (p + 2 * m) * side))
    cv2.rectangle(cam, (k, k), (side - k, side - k), (255, 255, 255), 1)
    art = np.full((side, side, 3), 40, np.uint8)
    if t:
        a = cv2.resize(rotate(face_art(ed, t, 256), r), (side - 2 * k, side - 2 * k), interpolation=cv2.INTER_AREA)
        art[k:side - k, k:side - k] = a
    out = np.hstack([cam, art])
    lab = f"{i},{j} {t}{r}"
    cv2.putText(out, lab, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
    cv2.putText(out, lab, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    return cv2.copyMakeBorder(out, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(0, 0, 255))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("frame")
    ap.add_argument("--roi", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--sheets", required=True)
    ap.add_argument("--per", type=int, default=24)
    a = ap.parse_args()
    frame = cv2.imread(a.frame)
    roi = tuple(int(v) for v in a.roi.split(","))
    if a.labels:
        d = load_json(a.labels)
        res = read_board(frame, roi)                       # only to get the same lattice / board frame
        lat = res["lattice"]
        assert abs(lat.pitch - d["lattice"]["pitch"]) < 1 and abs(lat.ox - d["lattice"]["ox"]) < 2, "lattice changed"
        cells = [(c["i"], c["j"], c["type"], c["rot"]) for c in d["cells"]]
        ed = res["edition"]
    else:
        res = read_board(frame, roi)
        lat = res["lattice"]
        ed = res["edition"]
        cells = sorted(((i, j, r["type"], r["rot"]) for (i, j), r in res["cells"].items()), key=lambda c: (c[1], c[0]))
        if a.out:
            save_json({"frame": a.frame, "roi": list(roi), "edition": ed,
                       "lattice": {"angle": lat.angle, "pitch": lat.pitch, "ox": lat.ox, "oy": lat.oy},
                       "cells": [{"i": i, "j": j, "type": t, "rot": r} for i, j, t, r in cells]}, a.out, indent=1)
    board = lat.warp(frame)
    Path(a.sheets).parent.mkdir(parents=True, exist_ok=True)
    cols = 4
    for s in range(0, len(cells), a.per):
        chunk = [panel(board, lat, *c, ed) for c in cells[s:s + a.per]]
        while len(chunk) % cols:
            chunk.append(np.zeros_like(chunk[0]))
        rows = [np.hstack(chunk[k:k + cols]) for k in range(0, len(chunk), cols)]
        cv2.imwrite(f"{a.sheets}_{s // a.per}.png", np.vstack(rows))
    print(f"{len(cells)} cells, pitch {lat.pitch:.2f}, edition {ed}")


if __name__ == "__main__":
    main()
