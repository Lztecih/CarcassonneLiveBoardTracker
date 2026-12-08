"""Two checks on the cloth test.
1. No real-cloth rim: the pattern is pasted on the cloth mask DILATED by 2 px, so no blue cloth is left round tiles.
2. Small mat: how many detections the reader drops as 'off_table' (its ring test uses the same dominant-colour mask)."""
import pathlib
import sys
import cv2, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # the project root
from vision.det_api import DetReader
from vision.det_common import classical_read, classical_tiles, expected_from_turns
from vision.det_eval import board_score, cls_cells, det_cells, sum_scores
from vision.det_read import read_board_det
from vision.grid import table_mask
from vision.jsonio import load_json, save_json

OUT = sys.argv[1]
VIDEO, ROI, PITCH = "data/footage/wc2026_r/game_i_4fps.mp4", (650, 0, 1800, 1010), 60.97
tu = load_json("data/gt/wc2026_i_turns.json")
x0, y0, x1, y1 = ROI
H, W = y1 - y0, x1 - x0
yy, xx = np.mgrid[0:H, 0:W]
a = np.where(((xx + yy) // 14) % 2 == 0, 1.0, 0.0)[..., None]
STR = (a * np.array([150, 75, 25]) + (1 - a) * np.array([235, 235, 235])).astype(np.uint8)
a = np.where(((xx // 30) + (yy // 30)) % 2 == 0, 1.0, 0.0)[..., None]
CHK = (a * np.array([60, 60, 170]) + (1 - a) * np.array([225, 225, 225])).astype(np.uint8)
rng = np.random.default_rng(0)
g = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=40, sigmaY=2)
g = (g - g.min()) / (g.max() - g.min())
WOOD = (np.array([60, 105, 150]) + (g[..., None] - 0.5) * np.array([50, 60, 70])).clip(0, 255).astype(np.uint8)
rd = DetReader()
cap = cv2.VideoCapture(VIDEO)
res = {k: {"det": [], "cls": []} for k in ("stripes no rim", "checks no rim")}
drop = {"orig": [0, 0], "mat": [0, 0]}
shown = False
for t in np.arange(420, 2000, 80.0):
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
    ok, frame = cap.read()
    if not ok:
        continue
    is_table, _ = table_mask(frame, ROI)
    cl = is_table[y0:y1, x0:x1].astype(np.uint8)
    big = cv2.dilate(cl, np.ones((5, 5), np.uint8))
    exp, unsure = expected_from_turns(tu, float(t))
    panels = []
    for name, pat in (("stripes no rim", STR), ("checks no rim", CHK)):
        f = frame.copy(); roi = f[y0:y1, x0:x1]
        roi[big > 0] = pat[big > 0]
        r = rd.read(f, ROI)
        res[name]["det"].append(board_score(det_cells(r), exp, unsure))
        cr = classical_read(f, ROI, PITCH)
        res[name]["cls"].append(board_score(cls_cells(classical_tiles(cr)) if cr else {}, exp, unsure))
        if not shown and t >= 1200:
            panels.append(cv2.resize(roi[80:900, 0:820], (410, 410)))
    if panels:
        cv2.imwrite(OUT + "/cloth_norim.jpg", np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 90]); shown = True
    # small mat, margin 1 tile: what the reader drops
    r0 = read_board_det(frame, ROI)
    drop["orig"][0] += len(r0["detections"]) + sum(1 for i in r0["ignored"] if i["reason"] == "off_table")
    drop["orig"][1] += sum(1 for i in r0["ignored"] if i["reason"] == "off_table")
    pts = np.array([c["cam"] for c in r0["cells"].values()])
    f = frame.copy(); roi = f[y0:y1, x0:x1]
    if len(pts):
        m = 1.0
        a_, b_ = int(pts[:, 0].min() - x0 - PITCH * (0.5 + m)), int(pts[:, 1].min() - y0 - PITCH * (0.5 + m))
        c_, d_ = int(pts[:, 0].max() - x0 + PITCH * (0.5 + m)), int(pts[:, 1].max() - y0 + PITCH * (0.5 + m))
        out = np.ones((H, W), bool); out[max(b_, 0):max(d_, 0), max(a_, 0):max(c_, 0)] = False
        sel = out & (cv2.erode(cl, np.ones((3, 3), np.uint8)) > 0)
        roi[sel] = WOOD[sel]
    r1 = read_board_det(f, ROI)
    off = sum(1 for i in r1["ignored"] if i["reason"] == "off_table")
    drop["mat"][0] += len(r1["detections"]) + off
    drop["mat"][1] += off
f1 = lambda s: 2 * s["precision"] * s["recall"] / max(s["precision"] + s["recall"], 1e-9)
out = {"drop": drop}
for k in res:
    d, c = sum_scores(res[k]["det"]), sum_scores(res[k]["cls"])
    out[k] = {"detector": {**d, "f1": f1(d)}, "classical": {**c, "f1": f1(c)}}
    print(f"{k:16s} classical P {c['precision']:.3f} R {c['recall']:.3f} F1 {f1(c):.3f} | detector P {d['precision']:.3f} R {d['recall']:.3f} F1 {f1(d):.3f} (wrong {d['wrong']}, phantom {d['phantom']})")
print("detections seen / dropped as off_table:", drop)
save_json(out, OUT + "/check2.json", indent=1)
