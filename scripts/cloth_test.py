"""What if the table cloth is patterned?  Software test on game I (the small-mat case is scripts/cloth_mat.py;
the same patterns with no rim of real cloth left, and what the reader drops on a mat, are scripts/cloth_check.py):
the cloth pixels of real frames are replaced by a pattern, then both single-frame readers are scored
against the turn list (same scoring as scripts/det_frames_game_i.py)."""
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
yy, xx = np.mgrid[0:H, 0:W]


def stripes():
    a = np.where(((xx + yy) // 14) % 2 == 0, 1.0, 0.0)[..., None]
    return (a * np.array([150, 75, 25]) + (1 - a) * np.array([235, 235, 235])).astype(np.uint8)      # blue / white diagonal stripes


def checks():
    a = np.where(((xx // 30) + (yy // 30)) % 2 == 0, 1.0, 0.0)[..., None]
    return (a * np.array([60, 60, 170]) + (1 - a) * np.array([225, 225, 225])).astype(np.uint8)      # red / white checks, half a tile each


def wood():
    rng = np.random.default_rng(0)
    g = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=40, sigmaY=2)
    g = (g - g.min()) / (g.max() - g.min())
    return (np.array([60, 105, 150]) + (g[..., None] - 0.5) * np.array([50, 60, 70])).clip(0, 255).astype(np.uint8)   # brown wood grain


def small_mat(frame_roi, cloth):                     # blue mat only round the board; bare wood elsewhere
    ys, xs = np.nonzero(cloth == 0)
    img = wood()
    if len(xs):
        a, b, c, d = max(xs.min() - 45, 0), max(ys.min() - 45, 0), min(xs.max() + 45, W), min(ys.max() + 45, H)
        img[b:d, a:c] = frame_roi[b:d, a:c]
    return img


PAT = {"original": None, "diagonal stripes": stripes(), "red/white checks": checks(), "wood grain": wood()}
rd = DetReader()
cap = cv2.VideoCapture(VIDEO)
times = np.arange(420, 2000, 80.0)
res = {k: {"det": [], "cls": []} for k in PAT}
shown = False
for t in times:
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
    ok, frame = cap.read()
    if not ok:
        continue
    is_table, _ = table_mask(frame, ROI)
    cloth = is_table[y0:y1, x0:x1].copy()
    cloth = cv2.erode(cloth, np.ones((3, 3), np.uint8))       # keep a thin rim of real cloth round every object
    exp, unsure = expected_from_turns(tu, float(t))
    panels = []
    for name, pat in PAT.items():
        f = frame.copy()
        roi = f[y0:y1, x0:x1]
        if isinstance(pat, str):
            roi[:] = small_mat(roi.copy(), cloth)
        elif pat is not None:
            roi[cloth > 0] = pat[cloth > 0]
        r = rd.read(f, ROI)
        res[name]["det"].append(board_score(det_cells(r), exp, unsure))
        cr = classical_read(f, ROI, PITCH)
        res[name]["cls"].append(board_score(cls_cells(classical_tiles(cr)) if cr else {}, exp, unsure))
        if not shown and t >= 1200:
            p = roi[80:900, 0:820].copy()
            cv2.putText(p, name, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5); cv2.putText(p, name, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            panels.append(cv2.resize(p, (410, 410)))
    if panels:
        cv2.imwrite(OUT + "/cloth_patterns.jpg", np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 88]); shown = True
out = {}
for name in PAT:
    d, c = sum_scores(res[name]["det"]), sum_scores(res[name]["cls"])
    f1 = lambda s: 2 * s["precision"] * s["recall"] / max(s["precision"] + s["recall"], 1e-9)
    out[name] = {"frames": len(res[name]["det"]), "detector": {**d, "f1": f1(d)}, "classical": {**c, "f1": f1(c)}}
    print(f"{name:20s} classical P {c['precision']:.3f} R {c['recall']:.3f} F1 {f1(c):.3f} (wrong {c['wrong']}, phantom {c['phantom']}) | "
          f"detector P {d['precision']:.3f} R {d['recall']:.3f} F1 {f1(d):.3f} (wrong {d['wrong']}, phantom {d['phantom']})")
save_json(out, OUT + "/cloth_test.json", indent=1)
