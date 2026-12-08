"""Per-frame board reading on game I (never used for training, selection or debugging):
the trained per-tile detector against the classical single-frame reader, both scored
against the hand-made turn list (which tiles are on the table at time t).

Same measure as vision.det_eval's "board" numbers for games G and H:
    precision = cells read with the right type+rotation / cells read
    recall    = the same / tiles on the table
Run from the project root:  .venv/bin/python <this file> [pitch]
"""
import json
import pathlib
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # the project root
from vision.det_api import DetReader                                     # noqa: E402
from vision.det_common import classical_read, classical_tiles, expected_from_turns  # noqa: E402
from vision.det_eval import board_score, cls_cells, det_cells, sum_scores  # noqa: E402
from vision.jsonio import load_json, save_json

VIDEO = "data/footage/wc2026_r/game_i_4fps.mp4"
ROI = (650, 0, 1800, 1010)
PITCH = float(sys.argv[1]) if len(sys.argv) > 1 else 60.5
tu = load_json("data/gt/wc2026_i_turns.json")
st = tu["start_tile"]
T0, T1 = st["t"] + 10, max(e["t"] for e in tu["turns"]) + 20

rd = DetReader()
cap = cv2.VideoCapture(VIDEO)
b_det, b_cls, rows = [], [], []
t_det = t_cls = 0.0
for t in np.arange(T0, T1, 9.0):
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
    ok, frame = cap.read()
    if not ok:
        continue
    exp, unsure = expected_from_turns(tu, float(t))
    a = time.time()
    res = rd.read(frame, ROI)
    t_det += time.time() - a
    sd = board_score(det_cells(res), exp, unsure)
    a = time.time()
    cr = classical_read(frame, ROI, PITCH)
    t_cls += time.time() - a
    sc = board_score(cls_cells(classical_tiles(cr)) if cr else {}, exp, unsure)
    b_det.append(sd)
    b_cls.append(sc)
    rows.append({"t": float(t), "det": sd, "cls": sc})
    print(f"{t:7.1f}  expected {len(exp):2d}   det {sd['correct']:2d} ok {sd['wrong']} wrong {sd['phantom']} phantom"
          f"   classical {sc['correct']:2d} ok {sc['wrong']} wrong {sc['phantom']} phantom", flush=True)
out = {"game": "i", "frames": len(rows), "pitch": PITCH, "detector": sum_scores(b_det), "classical": sum_scores(b_cls),
       "sec_per_frame": {"detector": t_det / max(len(rows), 1), "classical": t_cls / max(len(rows), 1)}, "per_frame": rows}
save_json(out, "data/runs/det_frames_i.json", indent=1)
print(json.dumps({k: out[k] for k in ("frames", "detector", "classical", "sec_per_frame")}, indent=1))
