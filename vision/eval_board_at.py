"""Evaluation helper: the tracker's board at time t (replayed from the run's timeline) against a
hand-verified final board, and meeple check with an arbitrary board ground truth.

    python -m vision.eval_board_at RUN.json GT_FINAL.json --times 700,720,740
    python -m vision.eval_board_at RUN.json GT_FINAL.json --meeples GT_MEEPLES.json

Tiles on the table at t are a subset of the final board, so "correct" / "wrong" / "phantom"
are exact; "not yet tracked" counts final-board tiles the tracker did not have at t, which
includes tiles not yet played (compare with the number of tiles really on the table).
"""
from __future__ import annotations

import argparse

from .det_common import best_offset
from .templates import canon
from .jsonio import load_json


def board_at(run: dict, t: float) -> dict:
    b = {}
    for e in run["timeline"]:
        if e["t"] > t:
            break
        if e["ev"] in ("start", "tile", "correct"):
            b[(e["x"], e["y"])] = (e["type"], e["rot"])
        elif e["ev"] == "retract":
            b.pop((e["x"], e["y"]), None)
    return b


def score(board: dict, gt: dict) -> dict:
    lab = {c: canon(*v) for c, v in board.items()}
    off, _ = best_offset(lab, gt, min_match=1)
    if off is None:
        return {"tracked": len(lab), "correct": 0, "wrong": [], "phantom": list(lab), "offset": None}
    dx, dy = off
    ok = [c for c, l in lab.items() if gt.get((c[0] + dx, c[1] + dy)) == l]
    wrong = [(c, l, gt[(c[0] + dx, c[1] + dy)]) for c, l in lab.items()
             if (c[0] + dx, c[1] + dy) in gt and gt[(c[0] + dx, c[1] + dy)] != l]
    phantom = [(c, l) for c, l in lab.items() if (c[0] + dx, c[1] + dy) not in gt]
    return {"tracked": len(lab), "correct": len(ok), "wrong": wrong, "phantom": phantom, "offset": (dx, dy)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("gt")
    ap.add_argument("--times", default="")
    ap.add_argument("--meeples", default=None)
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    run = load_json(a.run)
    gtj = load_json(a.gt)
    gt = {(c["i"], c["j"]): canon(c["type"], c["rot"]) for c in gtj["cells"]}
    for t in [float(v) for v in a.times.split(",") if v]:
        r = score(board_at(run, t), gt)
        print(f"t={t:6.0f}: tracked {r['tracked']:2d}  correct {r['correct']:2d}  wrong {len(r['wrong']):2d}  "
              f"phantom {len(r['phantom']):2d}  offset {r['offset']}")
        if a.v:
            for c, l, g in r["wrong"]:
                print(f"      wrong {c}: said {l}, truth {g}")
            for c, l in r["phantom"]:
                print(f"      phantom {c}: said {l}")
    if a.meeples:
        from . import compare_meeples
        compare_meeples.BOARD_GT = a.gt
        compare_meeples.check(a.run, a.meeples)


if __name__ == "__main__":
    main()
