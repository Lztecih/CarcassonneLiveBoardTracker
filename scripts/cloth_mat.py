"""Small-mat case done properly: the blue cloth is kept only in a rectangle round the board (one tile of margin),
everything else in the play area that was cloth becomes wood.  Board rectangle = detector read of the untouched frame."""
import pathlib
import sys
import cv2, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # the project root
from vision.det_api import DetReader
from vision.det_common import classical_read, classical_tiles, expected_from_turns
from vision.det_eval import board_score, cls_cells, det_cells, sum_scores
from vision.grid import table_mask
from vision.jsonio import load_json, save_json

OUT = sys.argv[1]
VIDEO, ROI, PITCH = "data/footage/wc2026_r/game_i_4fps.mp4", (650, 0, 1800, 1010), 60.97
tu = load_json("data/gt/wc2026_i_turns.json")
x0, y0, x1, y1 = ROI
H, W = y1 - y0, x1 - x0
rng = np.random.default_rng(0)
g = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=40, sigmaY=2)
g = (g - g.min()) / (g.max() - g.min())
WOOD = (np.array([60, 105, 150]) + (g[..., None] - 0.5) * np.array([50, 60, 70])).clip(0, 255).astype(np.uint8)
rd = DetReader()
cap = cv2.VideoCapture(VIDEO)
res = {m: {"det": [], "cls": []} for m in (1.0, 0.6)}
shown = False
for t in np.arange(420, 2000, 80.0):
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
    ok, frame = cap.read()
    if not ok:
        continue
    is_table, _ = table_mask(frame, ROI)
    cloth = cv2.erode(is_table[y0:y1, x0:x1].copy(), np.ones((3, 3), np.uint8))
    r0 = rd.read(frame, ROI)
    pts = np.array([c["cam"] for c in r0["cells"].values()]) if r0.get("cells") else np.zeros((0, 2))
    exp, unsure = expected_from_turns(tu, float(t))
    panels = []
    for m in res:
        f = frame.copy()
        roi = f[y0:y1, x0:x1]
        if len(pts):
            a, b = int(pts[:, 0].min() - x0 - PITCH * (0.5 + m)), int(pts[:, 1].min() - y0 - PITCH * (0.5 + m))
            c, d = int(pts[:, 0].max() - x0 + PITCH * (0.5 + m)), int(pts[:, 1].max() - y0 + PITCH * (0.5 + m))
            out = np.ones((H, W), bool); out[max(b, 0):max(d, 0), max(a, 0):max(c, 0)] = False
            sel = out & (cloth > 0)
            roi[sel] = WOOD[sel]
        r = rd.read(f, ROI)
        res[m]["det"].append(board_score(det_cells(r), exp, unsure))
        cr = classical_read(f, ROI, PITCH)
        res[m]["cls"].append(board_score(cls_cells(classical_tiles(cr)) if cr else {}, exp, unsure))
        if not shown and t >= 1200:
            panels.append(cv2.resize(roi[80:900, 0:820], (410, 410)))
    if panels:
        cv2.imwrite(OUT + "/cloth_mat.jpg", np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 88]); shown = True
out = {}
f1 = lambda s: 2 * s["precision"] * s["recall"] / max(s["precision"] + s["recall"], 1e-9)
for m in res:
    d, c = sum_scores(res[m]["det"]), sum_scores(res[m]["cls"])
    out[f"mat margin {m} tile"] = {"detector": {**d, "f1": f1(d)}, "classical": {**c, "f1": f1(c)}}
    print(f"mat margin {m} tile   classical P {c['precision']:.3f} R {c['recall']:.3f} F1 {f1(c):.3f} (wrong {c['wrong']}, phantom {c['phantom']}) | "
          f"detector P {d['precision']:.3f} R {d['recall']:.3f} F1 {f1(d):.3f} (wrong {d['wrong']}, phantom {d['phantom']})")
save_json(out, OUT + "/mat_test.json", indent=1)
