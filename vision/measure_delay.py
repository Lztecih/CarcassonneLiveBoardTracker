"""How long after a tile / meeple is physically down does the engine know about it?

    python -m vision.measure_delay data/runs/wc2026.json [--video ...]

Works on a run saved by `vision.run_video --out` (tile and meeple events carry the
camera position of their cell / figure).  The video is read once, independently of
the tracker and its gates:

  tile    reference = pixel-wise median of the cell over the 8 s after the engine
          placed it (a clean picture of the tile as it lies).  Going back from the
          placement, the cell "is occupied by the tile" while at least 35 % of its
          pixels look like that reference (an arm may still cover the rest).  The
          onset is the start of that unbroken stretch (gaps up to 1 s allowed).
  meeple  reference = share of meeple-coloured pixels in a small disc round the
          figure over the 8 s after placement.  Going back, the figure is there
          while the disc keeps at least half that share.  Onset as above.

Only tiles still on the final board and meeples placed for the first time (not
re-sightings after the tracker had dropped them) are measured.  Delay = engine
placement time minus onset, in video seconds.
"""
from __future__ import annotations

import argparse
from collections import deque

import cv2
import numpy as np

from .meeples import MeepleDetector
from .jsonio import load_json, save_json

LOOKBACK = 60.0
AFTER = 8.0
GAP = 1.0


def _crop(frame, c, half):
    x, y = int(round(c[0])), int(round(c[1]))
    h, w = frame.shape[:2]
    if x - half < 0 or y - half < 0 or x + half > w or y + half > h:
        return None
    return frame[y - half:y + half, x - half:x + half]


def onset(series: list[tuple[float, bool]], t_place: float) -> float:
    """Start of the unbroken (gaps <= GAP) run of True ending at/just before t_place."""
    start = t_place
    last_true = None
    for t, ok in sorted(series, reverse=True):
        if t > t_place:
            continue
        if ok:
            last_true = t
            start = t
        elif last_true is not None and last_true - t > GAP:
            break
        elif last_true is None and t_place - t > GAP:
            break
    return start


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--video", default=None)
    ap.add_argument("--out", default=None, help="write per-item delays as JSON")
    a = ap.parse_args()
    run = load_json(a.run)
    video = a.video or run["video"]
    tl = run["timeline"]
    final = {(b["x"], b["y"]) for b in run["board"]}
    tiles = {}
    for e in tl:                                   # last placement of each cell on the final board
        if e["ev"] == "tile" and not e.get("bootstrap") and (e["x"], e["y"]) in final and "cam" in e:
            tiles[(e["x"], e["y"])] = e
    gone = set()
    meeples = []
    for e in tl:
        if e["ev"] == "meeple_gone":
            gone.add((e["x"], e["y"], e["player"]))
        elif e["ev"] == "meeple" and "cam" in e and (e["x"], e["y"], e["player"]) not in gone:
            meeples.append(e)
    items = [("tile", e) for e in tiles.values()] + [("meeple", e) for e in meeples]
    det = MeepleDetector(sorted({e["player"] for e in meeples}) or ["blue"])
    pitch = run["lattice"]["pitch"]
    half_t = int(0.42 * pitch)                     # inner 84 % of the cell
    half_m = max(int(0.13 * pitch), 4)

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 4.0
    t_first = min(e["t"] for _, e in items) - LOOKBACK
    t_last = max(e["t"] for _, e in items) + AFTER
    start = max(t_first, 0.0)
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    buf: deque = deque()
    todo = sorted(items, key=lambda it: it[1]["t"])
    results = []
    n = 0
    while todo:
        ok, frame = cap.read()
        if not ok:
            break
        t = start + n / fps
        n += 1
        buf.append((t, frame))
        while buf and buf[0][0] < t - LOOKBACK - AFTER - 1:
            buf.popleft()
        while todo and todo[0][1]["t"] + AFTER <= t:
            kind, e = todo.pop(0)
            tp = e["t"]
            if kind == "tile":
                after = [c for tt, f in buf if tp <= tt <= tp + AFTER for c in [_crop(f, e["cam"], half_t)] if c is not None]
                if not after:
                    continue
                ref = cv2.cvtColor(np.median(np.stack(after), 0).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
                ref = cv2.GaussianBlur(ref, (5, 5), 0)
                series = []
                for tt, f in buf:
                    if tt > tp or tt < tp - LOOKBACK:
                        continue
                    c = _crop(f, e["cam"], half_t)
                    if c is None:
                        continue
                    lab = cv2.GaussianBlur(cv2.cvtColor(c, cv2.COLOR_BGR2LAB).astype(np.float32), (5, 5), 0)
                    d = np.sqrt(((lab - ref) ** 2).sum(-1))
                    series.append((tt, float((d < 18).mean()) >= 0.35))
            else:
                def share(f):
                    c = _crop(f, e["cam"], half_m)
                    if c is None:
                        return None
                    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).astype(np.float32)
                    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).astype(np.float32)
                    yy, xx = np.mgrid[:c.shape[0], :c.shape[1]]
                    disc = (yy - half_m) ** 2 + (xx - half_m) ** 2 <= half_m ** 2
                    return float(det._mask(lab, e["player"], hsv)[disc].mean())
                after = [s for tt, f in buf if tp <= tt <= tp + AFTER for s in [share(f)] if s is not None]
                if not after or np.median(after) < 0.05:
                    continue
                ref = float(np.median(after))
                series = [(tt, (s if s is not None else 0.0) >= 0.5 * ref) for tt, f in buf
                          if tp - LOOKBACK <= tt <= tp for s in [share(f)]]
            t0 = onset(series, tp)
            results.append({"kind": kind, "x": e["x"], "y": e["y"], "t": tp, "onset": t0, "delay": tp - t0,
                            "first_read": e.get("first"), "player": e.get("player")})
        if t > t_last:
            break
    for kind in ("tile", "meeple"):
        d = np.array([r["delay"] for r in results if r["kind"] == kind])
        if len(d):
            print(f"{kind:6s} n={len(d):3d}  delay median {np.median(d):.2f} s   p90 {np.percentile(d, 90):.2f} s   "
                  f"mean {d.mean():.2f} s   max {d.max():.2f} s")
            fr = np.array([r["t"] - r["first_read"] for r in results if r["kind"] == kind and r["first_read"] is not None])
            if len(fr):
                print(f"        of which first clean read -> engine: median {np.median(fr):.2f} s  p90 {np.percentile(fr, 90):.2f} s")
    # "By the time the next tile comes down, the previous one is on screen."
    tl_res = sorted([r for r in results if r["kind"] == "tile"], key=lambda r: r["onset"])
    late = []
    for a_, b_ in zip(tl_res, tl_res[1:]):
        if a_["t"] >= b_["onset"]:
            late.append((a_, b_))
    if tl_res:
        n_ = len(tl_res) - 1
        print(f"tile shown before the next tile appears: {n_ - len(late)} of {n_} ({100 * (n_ - len(late)) / max(n_, 1):.0f} %)")
        for a_, b_ in late:
            print(f"   late: tile ({a_['x']},{a_['y']}) onset {a_['onset']:.2f} shown {a_['t']:.2f}; next ({b_['x']},{b_['y']}) appeared {b_['onset']:.2f}")
        nxt = {(a_["x"], a_["y"]): b_ for a_, b_ in zip(tl_res, tl_res[1:])}
        mrows = [(r, nxt.get((r["x"], r["y"]))) for r in results if r["kind"] == "meeple"]
        mrows = [(r, b_) for r, b_ in mrows if b_ is not None and b_["onset"] > r["onset"]]
        mlate = [(r, b_) for r, b_ in mrows if r["t"] >= b_["onset"]]
        print(f"meeple shown before the next tile appears: {len(mrows) - len(mlate)} of {len(mrows)}")
        for r, b_ in mlate:
            print(f"   late: {r['player']} meeple ({r['x']},{r['y']}) onset {r['onset']:.2f} shown {r['t']:.2f}; "
                  f"next tile ({b_['x']},{b_['y']}) appeared {b_['onset']:.2f}")
    from collections import Counter
    burst = Counter(e["t"] for e in tl if e["ev"] == "tile" and not e.get("bootstrap"))
    print(f"most tiles placed in one read: {max(burst.values()) if burst else 0} "
          f"(reads placing 2+: {sum(1 for v in burst.values() if v >= 2)})")
    prof = run.get("prof") or []
    if prof:
        for target in (20, 40, 70):
            rows = [p for p in prof if abs(p["tiles"] - target) <= 2]
            if not rows:
                continue
            tot = np.array([p["total"] for p in rows])
            keys = sorted({k for p in rows for k in p if k not in ("t", "tiles", "total")})
            parts = {k: float(np.mean([p.get(k, 0.0) for p in rows])) for k in keys}
            top = sorted(parts.items(), key=lambda kv: -kv[1])[:5]
            print(f"read @~{target} tiles: n={len(rows)} median {1000 * np.median(tot):.0f} ms  mean {1000 * tot.mean():.0f} ms  "
                  f"p90 {1000 * np.percentile(tot, 90):.0f} ms;  " + ", ".join(f"{k} {1000 * v:.0f}" for k, v in top))
    if a.out:
        save_json(results, a.out, indent=1)


if __name__ == "__main__":
    main()
