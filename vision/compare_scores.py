"""Compare a tracker run's live scores with scores read off the broadcast graphic.

    python -m vision.compare_scores data/runs/wc2026_full.json data/gt/wc2026_scores.json
"""
from __future__ import annotations

import sys
from .jsonio import load_json


def compare(run_path: str, gt_path: str, verbose: bool = True) -> dict:
    run = load_json(run_path)
    gt = {float(t): v for t, v in load_json(gt_path)["scores"].items()}
    events = [e for e in run["timeline"] if e["ev"] == "score"]
    cps = {c["t"]: c for c in run.get("checkpoints", [])}
    rows, err = [], []
    for t in sorted(gt):
        ours = {p: sum(e["points"] for e in events if e["player"] == p and e["t"] <= t) for p in ("yellow", "blue")}
        y, yp, b, bp = gt[t]
        cp = cps.get(t)
        if cp:                                   # what the dashboard actually showed at that moment
            ours = {p: cp["players"][p]["score"] for p in ("yellow", "blue")}
        proj = (cp["players"]["yellow"]["projected"], cp["players"]["blue"]["projected"]) if cp else (None, None)
        rows.append((t, ours["yellow"], y, ours["blue"], b, proj, (yp, bp)))
        err += [abs(ours["yellow"] - y), abs(ours["blue"] - b)]
    mae = sum(err) / len(err)
    if verbose:
        print("   t    yellow ours/real   blue ours/real    projected ours / real")
        for t, oy, y, ob, b, proj, real in rows:
            p = f"{proj[0]}-{proj[1]} / {real[0]}-{real[1]}" if proj[0] is not None else f"   / {real[0]}-{real[1]}"
            print(f"{t:6.0f}   {oy:4d} / {y:<4d}        {ob:4d} / {b:<4d}       {p}")
        print(f"mean absolute error of the banked score: {mae:.1f} points  (max {max(err)})")
        early = [abs(r[1] - r[2]) for r in rows if r[0] <= 1980] + [abs(r[3] - r[4]) for r in rows if r[0] <= 1980]
        if early:
            print(f"  up to t=1980: {sum(early) / len(early):.1f} points (max {max(early)}) over {len(early) // 2} times")
        # The honest "live" figure: only while the game was still being played.  After the
        # system's own final the dashboard shows final totals, which the score box's
        # banked column never includes.
        finals = [e["t"] for e in run["timeline"] if e["ev"] == "final"]
        t_end = min(finals) if finals else float("inf")
        live = [abs(r[1] - r[2]) for r in rows if r[0] < t_end] + [abs(r[3] - r[4]) for r in rows if r[0] < t_end]
        if live:
            print(f"  live, before the system's final: {sum(live) / len(live):.1f} points (max {max(live)}) "
                  f"over {len(live) // 2} times")
    return {"mae": mae, "max": max(err), "rows": rows}


if __name__ == "__main__":
    compare(sys.argv[1], sys.argv[2])
