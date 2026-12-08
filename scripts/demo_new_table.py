"""Demo clip on a video the system never saw: the tile reader (detector -> board assembly -> CNN + rules) run on
one frame every STEP seconds, with a light memory so a tile hidden by a hand stays drawn.  No meeples, no turns.
usage: python scripts/demo_new_table.py VIDEO OUTDIR T0 T1 STEP [test]
   test: writes OUTDIR/test_<t>.jpg for each t in T0..T1 by STEP and stops."""
import math, pathlib, sys, time
from collections import Counter
import cv2, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # the project root
import torch
torch.set_num_threads(2)
from vision.det_read import read_board_det
from vision.templates import load_edition, rotate
from vision.jsonio import save_json

VIDEO, OUT, T0, T1, STEP = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
TEST = len(sys.argv) > 6 and sys.argv[6] == "test"
S = 0.72                                  # tiles are ~105 px in this video; the detector was trained on ~60 px
THRESH = 0.3                              # heat threshold (0.5 in the project); lower because this camera is hazier
ROI = (0, 0, 1460, 1080)                  # full-frame play area: everything left of the score track


def stretch(img):                         # this video is low-contrast: stretch L, boost a/b a little
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l = lab[..., 0].astype(np.float32); lo, hi = np.percentile(l, 2), np.percentile(l, 98)
    lab[..., 0] = np.clip((l - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    lab[..., 1:] = np.clip((lab[..., 1:].astype(np.float32) - 128) * 1.35 + 128, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
ART = load_edition("c3", 128)
PW, PH = 952, 704                         # each panel
K = PW / ROI[2]                           # full-frame px -> panel px  (1460 -> 952)
HEAD = 96
BG = (46, 26, 15)                         # dark navy (BGR)
MEMORY = 20.0                             # seconds a tile stays drawn after it was last seen
tracks = []


def corners(x, y, a, s):
    c, n = math.cos(a), math.sin(a)
    return np.array([[x + (dx * c - dy * n) * s / 2, y + (dx * n + dy * c) * s / 2] for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))], np.float32)


def update(t, cells):
    dets = [{"x": c["cam"][0] / S, "y": c["cam"][1] / S, "a": c["angle"], "s": c["size"] / S, "tr": (c["type"], c["rot"]), "conf": c.get("conf", 0.5)} for c in cells]
    if not dets:
        return
    size = float(np.median([d["s"] for d in dets]))
    if tracks:
        P = np.array([[k["x"], k["y"]] for k in tracks])
        offs = []
        for d in dets:
            dd = np.hypot(P[:, 0] - d["x"], P[:, 1] - d["y"]); j = int(dd.argmin())
            if dd[j] < 0.6 * size:
                offs.append((d["x"] - P[j, 0], d["y"] - P[j, 1]))
        if len(offs) >= 3:
            sx, sy = np.median(offs, axis=0)
            if math.hypot(sx, sy) > 3:            # the board was pushed: move every remembered tile with it
                for k in tracks:
                    k["x"] += sx; k["y"] += sy
    used = set()
    for d in sorted(dets, key=lambda d: -d["conf"]):
        best, bd = None, 0.45 * size
        for i, k in enumerate(tracks):
            if i in used:
                continue
            dist = math.hypot(k["x"] - d["x"], k["y"] - d["y"])
            if dist < bd:
                best, bd = i, dist
        if best is None:
            tracks.append({"x": d["x"], "y": d["y"], "a": d["a"], "s": d["s"], "votes": Counter(), "n": 0, "first": t, "last": t})
            best = len(tracks) - 1
        k = tracks[best]; used.add(best)
        k.update(x=d["x"], y=d["y"], a=d["a"], s=d["s"], last=t)
        k["n"] += 1; k["votes"][d["tr"]] += d["conf"]


def shown(t):
    return [k for k in tracks if k["n"] >= 2 and t - k["last"] <= MEMORY]


def put(img, text, org, scale, col, th=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, col, th, cv2.LINE_AA)


def render(t, frame, res):
    cam = cv2.resize(frame[ROI[1]:ROI[3], ROI[0]:ROI[2]], (PW, PH), interpolation=cv2.INTER_AREA)
    rec = np.full((PH, PW, 3), BG, np.uint8)
    vis = shown(t)
    for k in vis:
        tr = k["votes"].most_common(1)[0][0]
        art = rotate(ART[tr[0]], tr[1])
        dst = corners(k["x"] * K, k["y"] * K, k["a"], k["s"] * K * 0.985)
        M = cv2.getAffineTransform(np.float32([[0, 0], [127, 0], [127, 127]]), dst[:3])
        w = cv2.warpAffine(art, M, (PW, PH), flags=cv2.INTER_AREA)
        m = cv2.warpAffine(np.full((128, 128), 255, np.uint8), M, (PW, PH))
        rec[m > 128] = w[m > 128]
        seen = t - k["last"] < 0.5
        cv2.polylines(cam, [dst.astype(np.int32)], True, (90, 220, 90) if seen else (60, 200, 240), 2 if seen else 1, cv2.LINE_AA)
    for a in res.get("aside", []):
        x, y = a["cam"][0] / S * K, a["cam"][1] / S * K
        cv2.polylines(cam, [corners(x, y, a["angle"], a["size"] / S * K).astype(np.int32)], True, (40, 140, 255), 2, cv2.LINE_AA)
    out = np.full((HEAD + PH + 16 + 52, 1920, 3), (250, 247, 240), np.uint8)
    out[HEAD:HEAD + PH, 0:PW] = cam
    out[HEAD:HEAD + PH, 1920 - PW:] = rec
    put(out, "CAMERA", (16, HEAD - 18), 0.9, (61, 33, 20))
    put(out, "READ BY THE SYSTEM", (1920 - PW + 16, HEAD - 18), 0.9, (61, 33, 20))
    mm, ss = divmod(int(t), 60)
    put(out, f"{mm:02d}:{ss:02d}", (1920 - 150, 40), 1.0, (47, 81, 194))
    put(out, f"tiles on the board: {len(vis)}", (16, 40), 1.0, (61, 33, 20))
    y = HEAD + PH + 16 + 34
    cv2.rectangle(out, (16, y - 18), (40, y - 2), (90, 220, 90), 2); put(out, "seen in this frame", (50, y), 0.62, (80, 80, 80), 1)
    cv2.rectangle(out, (300, y - 18), (324, y - 2), (60, 200, 240), 1); put(out, "remembered (hidden for a moment)", (334, y), 0.62, (80, 80, 80), 1)
    cv2.rectangle(out, (690, y - 18), (714, y - 2), (40, 140, 255), 2); put(out, "face-up tile not on the board", (724, y), 0.62, (80, 80, 80), 1)
    return out


cap = cv2.VideoCapture(VIDEO)
log, n = [], 0
t = T0
t_start = time.time()
while t <= T1:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    if not ok:
        break
    small = stretch(cv2.resize(frame, None, fx=S, fy=S, interpolation=cv2.INTER_AREA))
    roi = tuple(int(v * S) for v in ROI)
    res = read_board_det(small, roi, thresh=THRESH)
    cells = list(res["cells"].values()) + [{"cam": a["cam"], "angle": a["angle"], "size": a["size"], "type": a["type"], "rot": a["rot"], "conf": a["conf"]}
                                           for a in res["aside"] if a.get("grid_cell") is not None]
    res["aside"] = [a for a in res["aside"] if a.get("grid_cell") is None]
    update(t, cells)
    img = render(t, frame, res)
    if TEST:
        cv2.imwrite(f"{OUT}/test_{int(t)}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    else:
        cv2.imwrite(f"{OUT}/f{n:05d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    log.append({"t": t, "det": len(res["detections"]), "board": len(res["cells"]), "aside": len(res["aside"]), "shown": len(shown(t))})
    n += 1
    t += STEP
save_json({"log": log, "tracks": [{"x": k["x"], "y": k["y"], "n": k["n"], "first": k["first"], "last": k["last"], "tr": list(k["votes"].most_common(1)[0][0])} for k in tracks]}, f"{OUT}/{'test' if TEST else 'run'}_log.json")
print("frames", n, "seconds", round(time.time() - t_start), "last", log[-1] if log else None)
