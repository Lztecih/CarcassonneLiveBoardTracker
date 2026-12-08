"""Pose reading (standing / lying) against meeples labelled by eye from contact sheets.

    python -m vision.compare_pose data/runs/wc2026.json data/gt/wc2026_meeple_poses.json

Uses the tracker's "pose" timeline events (the pooled reading after a new meeple's
refinement looks).  Cells are game cells of the test game (the lattice is pinned to
the start tile, so they are the same in every run).  "Edge" = the figure is more
than 380 px from the centre of the 1920x1080 picture.
"""
from __future__ import annotations

import sys

import numpy as np
from .jsonio import load_json


def check(run_path: str, gt_path: str, verbose: bool = True) -> dict:
    run = load_json(run_path)
    gt = load_json(gt_path)
    centre = np.array(gt.get("frame_centre", [960, 540]), float)
    first = {}
    for e in run["timeline"]:
        if e["ev"] == "pose":
            first.setdefault((e["x"], e["y"], e["player"]), e)
    rows = []
    for m in gt["meeples"]:
        key = (m["x"], m["y"], m["player"])
        e = first.get(key)
        said = None if e is None or e["pose"] is None else ("lying" if e["pose"] else "standing")
        edge = e is not None and float(np.hypot(*(np.array(e["cam"]) - centre))) > gt.get("edge_px", 380)
        rows.append({"key": key, "truth": m["pose"], "said": said, "score": None if e is None else e["score"],
                     "edge": edge, "seen": e is not None})
    out = {}
    for name, sel in (("all", lambda r: True), ("yellow", lambda r: r["key"][2] == "yellow"),
                      ("blue", lambda r: r["key"][2] == "blue"), ("edge", lambda r: r["edge"]),
                      ("middle", lambda r: r["seen"] and not r["edge"])):
        rs = [r for r in rows if sel(r)]
        out[name] = {"n": len(rs), "right": sum(r["said"] == r["truth"] for r in rs),
                     "unsure": sum(r["seen"] and r["said"] is None for r in rs),
                     "wrong": sum(r["said"] is not None and r["said"] != r["truth"] for r in rs),
                     "unseen": sum(not r["seen"] for r in rs)}
    if verbose:
        for name, o in out.items():
            print(f"{name:7s} {o['right']:2d} of {o['n']:2d} right, {o['unsure']} unsure, {o['wrong']} wrong, {o['unseen']} not read")
        for r in rows:
            if r["said"] != r["truth"]:
                print(f"   {r['key']}: truth {r['truth']}, said {r['said']} (score {r['score']}, edge {r['edge']})")
    return out


if __name__ == "__main__":
    check(sys.argv[1], sys.argv[2])
