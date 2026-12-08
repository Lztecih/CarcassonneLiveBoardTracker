"""Check which feature each meeple was attached to against meeples checked by eye.

    python -m vision.compare_meeples data/runs/wc2026.json data/gt/wc2026_meeples_t2250.json [BOARD_KEY.json]

Uses the run's checkpoint at the ground truth's time (run_video --checkpoints must
include it) and compare_run's translation from game cells to ground-truth cells, taken
from BOARD_KEY (that game's final-board answer key; default: game A's).
Also reports the "earlier" cases: meeples that left the board before that time,
judged by what the run did with them (the feature they were placed on, and whether
their player scored the city they sat in).
"""
from __future__ import annotations

import sys
from pathlib import Path

from .compare_run import compare
from .jsonio import load_json

ROOT = Path(__file__).resolve().parent.parent
BOARD_GT = ROOT / "data/gt/wc2026_t27900.json"


def check(run_path: str, gt_path: str, board_gt: str | None = None, verbose: bool = True) -> dict:
    run = load_json(run_path)
    gt = load_json(gt_path)
    dx, dy = compare(run_path, board_gt or str(BOARD_GT), verbose=False)["offset"]
    cp = next((c for c in run.get("checkpoints", []) if abs(c["t"] - gt["t"]) < 1e-6), None)
    if cp is None or "meeples" not in cp:
        raise SystemExit(f"run has no checkpoint with meeples at t={gt['t']}")
    ours = {}
    for m in cp["meeples"]:
        ours.setdefault((m["x"] + dx, m["y"] + dy, m["player"]), []).append(m)
    right, rows = 0, []
    for m in gt["meeples"]:
        key = (m["i"], m["j"], m["player"])
        got = ours.pop(key, [])
        said = got[0]["feature_type"] if got else None
        ok = said == m["feature_type"]
        right += ok
        rows.append((key, m["feature_type"], said, ok))
    extra = [(k, [m["feature_type"] for m in v]) for k, v in ours.items()]
    # earlier cases: the meeple's placement event in the timeline, and the city score when it left
    early = []
    for e in gt.get("earlier", []):
        gx, gy = e["i"] - dx, e["j"] - dy
        evs = [ev for ev in run["timeline"] if ev["ev"] in ("meeple", "refine", "reattach") and ev["x"] == gx
               and ev["y"] == gy and ev["player"] == e["player"]]
        said = evs[-1]["ftype"] if evs else None
        lo, hi = e.get("left_t", [0, 1e9])
        scored = [ev for ev in run["timeline"] if ev["ev"] == "score" and ev["player"] == e["player"]
                  and lo - 60 <= ev["t"] <= hi + 60 and "city" in ev.get("text", "").lower()]
        # banked gain of that player across the departure, from the dashboard checkpoints
        cps = sorted(run.get("checkpoints", []), key=lambda c: c["t"])
        before = [c for c in cps if c["t"] <= lo - 20]
        after = [c for c in cps if c["t"] >= hi]
        gain = (after[0]["players"][e["player"]]["score"] - before[-1]["players"][e["player"]]["score"]) \
            if before and after else None
        span = (before[-1]["t"], after[0]["t"]) if before and after else None
        early.append({"cell": (e["i"], e["j"]), "player": e["player"], "truth": e["feature_type"], "said": said,
                      "ok": said == e["feature_type"], "city_points_when_left": sum(ev["points"] for ev in scored),
                      "gain": gain, "span": span})
    if verbose:
        print(f"meeples at t={gt['t']}: {right} of {len(gt['meeples'])} on the right kind of feature (offset {dx},{dy})")
        for key, truth, said, ok in rows:
            print(f"   {'ok   ' if ok else 'WRONG'} {key[2]:6s} ({key[0]},{key[1]}): truth {truth:9s} said {said}")
        for key, kinds in extra:
            print(f"   extra  {key[2]:6s} ({key[0]},{key[1]}): {kinds} (not on the table)")
        for e in early:
            print(f"   earlier {e['player']} ({e['cell'][0]},{e['cell'][1]}): truth {e['truth']}, said {e['said']}; "
                  f"{e['player']} banked gain {e['span']}: {e['gain']} (live city score events then: "
                  f"{e['city_points_when_left']})")
    return {"right": right, "of": len(gt["meeples"]), "rows": rows, "extra": extra, "earlier": early}


if __name__ == "__main__":
    check(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
