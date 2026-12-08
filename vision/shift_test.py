"""Injected-shift test: does the tracker notice when the whole board moves?

Plays a stretch of a recorded game twice - as recorded, and with every frame from
time --at on translated by (--dx, --dy) tile pitches (the table colour filled in
behind) - and reports whether the shifted run noticed (a "lost" event), how long it
was lost, whether it relocated or resynced, and whether its board at the end is the
same as the unshifted run's.

    python -m vision.shift_test data/footage/wc2026/final_4fps.mp4 --start 560 --at 600 --end 640 \
        --dx 1 --dy 0 --roi 640,0,1400,1010 --players blue,yellow --seats blue=north,yellow=south
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from .run_video import add_args, build_config
from .tracker import GameTracker
from .jsonio import save_json


def play(a, shift: bool) -> GameTracker:
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 4.0
    cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
    tr = GameTracker(build_config(a))
    n, fill, M = 0, None, None
    cut = False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = a.start + n / fps + (a.skip if cut else 0.0)   # video time
        n += 1
        if t > a.end:
            break
        if shift and a.mode == "cut" and t >= a.at and not cut:
            # jump-cut: the video skips --skip seconds (several tiles appear at once)
            cut = True
            t += a.skip
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok:
                break
        if shift and a.mode == "turn" and t < a.at:
            # before --at the whole picture is turned by --angle and offset by (dx, dy)
            # pitches about the start of the play area: a lone start tile lying askew
            if M is None:
                x0, y0, x1, y1 = build_config(a).roi or (0, 0, frame.shape[1], frame.shape[0])
                M = cv2.getRotationMatrix2D(((x0 + x1) / 2, (y0 + y1) / 2), a.angle, 1.0)
                M[0, 2] += a.dx * 60.0
                M[1, 2] += a.dy * 60.0
                fill = cv2.mean(frame[y0:y1, x0:x1])[:3]
            frame = cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=fill)
            tr.process(frame, t)
            continue
        if shift and a.mode == "turn":
            tr.process(frame, t)
            continue
        if shift and a.mode == "cut":
            tr.process(frame, t)
            continue
        if shift and t >= a.at:
            if M is None:
                p = tr.pitch or 60.0
                ang = np.deg2rad(tr.angle)          # pitches are along the lattice; turn them into camera pixels
                c, s_ = np.cos(ang), np.sin(ang)
                ux, uy = a.dx * p, a.dy * p
                M = np.float32([[1, 0, c * ux + s_ * uy], [0, 1, -s_ * ux + c * uy]])
                lab = tr.table_lab if tr.table_lab is not None else np.array([128, 128, 128], np.float32)
                fill = cv2.cvtColor(np.uint8([[np.clip(lab, 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0].tolist()
            frame = cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=fill)
        tr.process(frame, t)
    return tr


def board_of(tr: GameTracker) -> dict:
    return {} if tr.game is None else {g: (t["type"], t["rot"]) for g, t in tr.game.board.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    add_args(ap)
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--at", type=float, required=True, help="video time from which frames are shifted")
    ap.add_argument("--end", type=float, required=True)
    ap.add_argument("--dx", type=float, default=1.0, help="shift in tile pitches, along the lattice")
    ap.add_argument("--dy", type=float, default=0.0)
    ap.add_argument("--mode", default="shift", choices=["shift", "turn", "cut"],
                    help="shift: translate from --at on; turn: picture turned/offset BEFORE --at; cut: skip --skip s at --at")
    ap.add_argument("--angle", type=float, default=10.0)
    ap.add_argument("--skip", type=float, default=120.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ref, sh = play(a, False), play(a, True)
    rb, sb = board_of(ref), board_of(sh)
    ev = [e for e in sh.timeline if e["ev"] in ("lost", "relocate", "resync", "resync_failed", "resync_rejected", "refit")
          and (e["t"] >= a.at or a.mode == "turn")]
    lost = next((e["t"] for e in ev if e["ev"] == "lost"), None)
    back = next((e["t"] for e in ev if e["ev"] in ("relocate", "resync") and lost is not None and e["t"] >= lost), None)
    same = rb == sb
    diff = {"only_ref": sorted(set(rb) - set(sb)), "only_shifted": sorted(set(sb) - set(rb)),
            "relabelled": sorted(g for g in set(rb) & set(sb) if rb[g] != sb[g])}
    first_tile = next((e["t"] for e in sh.timeline if e["ev"] == "tile" and not e.get("bootstrap")), None)
    rep = {"mode": a.mode, "shift_pitches": [a.dx, a.dy], "at": a.at, "noticed": lost is not None, "first_tile": first_tile,
           "lost_at": lost, "back_at": back, "lost_secs": None if lost is None or back is None else round(back - lost, 2),
           "events": [{k: v for k, v in e.items() if k in ("t", "ev", "why", "matched", "readable", "kept", "from_snapshot")}
                      for e in ev],
           "tiles_ref": len(rb), "tiles_shifted": len(sb), "board_identical": same, "diff": diff,
           "scores_ref": dict(ref.game.scores) if ref.game else None, "scores_shifted": dict(sh.game.scores) if sh.game else None}
    print(json.dumps(rep, indent=1, default=str))
    if a.out:
        save_json(rep, a.out, indent=1, default=str)


if __name__ == "__main__":
    main()
