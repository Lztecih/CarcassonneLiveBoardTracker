"""Evaluation helper: labelled contact sheets of a region of a video at given times.

    python -m vision.eval_sheets VIDEO OUT.png --times 180,260 --crop x,y,w,h --scale 3 --cols 4
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np


def grab(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    return f if ok else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--times", required=True)
    ap.add_argument("--crop", default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--cols", type=int, default=4)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    times = [float(v) for v in a.times.split(",") if v]
    tiles = []
    for t in times:
        f = grab(cap, t)
        if f is None:
            continue
        if a.crop:
            x, y, w, h = (int(v) for v in a.crop.split(","))
            f = f[y:y + h, x:x + w]
        f = cv2.resize(f, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_CUBIC)
        cv2.putText(f, f"{t:.0f}", (f.shape[1] - 110, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.rectangle(f, (0, 0), (f.shape[1] - 1, f.shape[0] - 1), (255, 255, 255), 1)
        tiles.append(f)
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + a.cols - 1) // a.cols
    sheet = np.zeros((rows * h, a.cols * w, 3), np.uint8)
    for k, im in enumerate(tiles):
        r, c = divmod(k, a.cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = im[:h, :w]
    cv2.imwrite(a.out, sheet)


if __name__ == "__main__":
    main()
