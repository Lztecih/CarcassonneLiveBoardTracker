"""Score board reading against a hand-verified ground-truth frame.

    python -m vision.evaluate data/gt/wc2026_t27900.json

Reports accuracy of the classifier alone ("raw") and after the rule solver, at two
strictness levels: exact (type + rotation) and shape (shield / no-shield twins merged).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

from .classify import CANDS
from .snapshot import read_board
from .templates import canon

ROOT = Path(__file__).resolve().parent.parent
TWIN = {"G": ("F", 1), "N": ("M", 0), "P": ("O", 0), "R": ("Q", 0), "T": ("S", 0)}   # plain -> (shield twin, rot offset)


def shape(t: str, r: int) -> tuple[str, int]:
    if t in TWIN:
        t2, off = TWIN[t]
        return canon(t2, r + off)
    return canon(t, r)


def evaluate(gt_path: str, verbose: bool = True, **kw) -> dict:
    gt = json.loads(Path(gt_path).read_text())
    frame = cv2.imread(str(ROOT / gt["frame"]))
    res = read_board(frame, tuple(gt["roi"]), **kw)
    lat = res["lattice"]
    # GT cells are indexed in the GT lattice; map through pixel centres in case the fit moved.
    g = gt["lattice"]
    truth = {}
    for c in gt["cells"]:
        cx, cy = g["ox"] + (c["i"] + 0.5) * g["pitch"], g["oy"] + (c["j"] + 0.5) * g["pitch"]
        truth[lat.cell_of(cx, cy)] = (c["type"], c["rot"])
    cells = res["cells"]
    n = len(truth)
    stats = {"n": n, "found": sum(c in cells for c in truth), "extra": sum(c not in truth for c in cells)}
    for key in ("raw", "solved"):
        exact = shp = 0
        wrong = []
        for c, (t, r) in truth.items():
            if c not in cells:
                continue
            pt, pr = CANDS[cells[c]["raw"]] if key == "raw" else (cells[c]["type"], cells[c]["rot"])
            if canon(pt, pr) == canon(t, r):
                exact += 1
            else:
                wrong.append(f"{c}:{t}{r}->{pt}{pr}")
            shp += shape(pt, pr) == shape(t, r)
        stats[key] = {"exact": exact / n, "shape": shp / n, "wrong": wrong}
    if verbose:
        print(f"{Path(gt_path).name}: {stats['found']}/{n} tiles found, {stats['extra']} extra cells")
        for key in ("raw", "solved"):
            s = stats[key]
            label = "classifier alone" if key == "raw" else "after rule solver"
            print(f"  {label:18s} exact {s['exact']:.1%}  shape {s['shape']:.1%}  wrong: {' '.join(s['wrong']) or '-'}")
    return stats


if __name__ == "__main__":
    for p in sys.argv[1:]:
        evaluate(p)
