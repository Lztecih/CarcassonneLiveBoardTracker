"""Compare a tracker run (vision.run_video --out) with a hand-verified final board.

Game coordinates of the run and lattice indices of the ground truth differ by an
unknown translation; the one that makes most tiles agree is used.

    python -m vision.compare_run data/runs/wc2026.json data/gt/wc2026_t27900.json
"""
from __future__ import annotations

import sys

from .det_common import best_offset
from .templates import canon
from .jsonio import load_json


def compare(run_path: str, gt_path: str, verbose: bool = True) -> dict:
    run = load_json(run_path)
    gt = {(c["i"], c["j"]): canon(c["type"], c["rot"]) for c in load_json(gt_path)["cells"]}
    board = {(b["x"], b["y"]): canon(b["type"], b["rot"]) for b in run["board"]}
    (dx, dy), _ = best_offset(board, gt, min_match=1)
    ok, wrong, phantom = [], [], []
    for (x, y), lab in board.items():
        g = gt.get((x + dx, y + dy))
        if g is None:
            phantom.append(((x, y), lab))
        elif g == lab:
            ok.append((x, y))
        else:
            wrong.append(((x, y), lab, g))
    missing = [c for c in gt if (c[0] - dx, c[1] - dy) not in board]
    out = {"offset": (dx, dy), "tracked": len(board), "correct": len(ok), "wrong": wrong, "phantom": phantom, "missing": len(missing)}
    if verbose:
        print(f"tracked {len(board)} tiles: {len(ok)} correct, {len(wrong)} wrong type/rotation, "
              f"{len(phantom)} not in the real board; real board has {len(gt)} ({len(missing)} not tracked)")
        for (x, y), lab, g in wrong:
            print(f"   wrong   ({x},{y}): said {lab[0]}{lab[1]}, truth {g[0]}{g[1]}")
        for (x, y), lab in phantom:
            print(f"   phantom ({x},{y}): said {lab[0]}{lab[1]}, truth: no tile there")
    return out


if __name__ == "__main__":
    compare(sys.argv[1], sys.argv[2])
