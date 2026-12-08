"""Read a whole board from one frame by detecting each tile on its own (the second reader).

    python -m vision.det_read FRAME.jpg --roi 650,0,1500,1010 --out det.jpg
    python -m vision.det_read data/footage/wc2026_r/game_g_4fps.mp4 --t 1200 --roi 650,0,1500,1010 --out det.jpg

Steps: detector (models/tile_det.pt) on the half-resolution play area -> every detection
cut out upright at full resolution and classified by the tile CNN (models/tile_cnn.pt,
its existing code path; the four 90-degree turns of the crop are scored and pooled) ->
detections not lying on the table dropped -> cells from neighbouring detections with
matching edges (vision.det_grid): the board, tiles aside, ignored -> optional rule decoding
of the board (vision.solve.solve_board on the CNN costs, same as the classical reader).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from .classify import CAND_INDEX, CANDS, PAD, S
from .det_grid import assign
from .templates import UNIQUE_ROTS

ROOT = Path(__file__).resolve().parent.parent
SPAN = 1.0 + 2.0 * PAD / S                 # same region as the lattice crops the CNN was trained on
_DET = {}
_CNN = {}


def get_detector(path=None):
    from .det_model import Detector
    path = str(path or ROOT / "models" / "tile_det.pt")
    if path not in _DET:
        _DET[path] = Detector(path)
    return _DET[path]


def get_cnn(path=None):
    from .cnn_model import CnnScorer
    path = str(path or ROOT / "models" / "tile_cnn.pt")
    if path not in _CNN:
        _CNN[path] = CnnScorer(path)
    return _CNN[path]


def cut_upright(img: np.ndarray, x: float, y: float, angle: float, size: float, out: int = 64) -> np.ndarray:
    """out x out patch centred on (x, y), turned by -angle so the tile edges are axis-aligned, SPAN tiles wide."""
    half = 0.5 * SPAN * size
    c, s = math.cos(angle), math.sin(angle)
    u, v = np.array([c, s]) * half, np.array([-s, c]) * half
    ctr = np.array([x, y])
    src = np.float32([ctr - u - v, ctr + u - v, ctr - u + v])
    dst = np.float32([[0, 0], [out, 0], [0, out]])
    A = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(img, A, (out, out), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


# candidate index of (t, (r + k) mod U) for every candidate and k, to pool the four turned crops
_TURN = np.array([[CAND_INDEX[(t, (r + k) % UNIQUE_ROTS[t])] for (t, r) in CANDS] for k in range(4)])


def recognise(patches: np.ndarray, cnn, tta: bool = True) -> np.ndarray:
    """(N, 64, 64, 3) upright patches -> (N, 79) costs (mean negative log-prob over the four turns)."""
    if len(patches) == 0:
        return np.zeros((0, len(CANDS)), np.float32)
    if not tta:
        return cnn.nll(patches)
    tot = np.zeros((len(patches), len(CANDS)), np.float32)
    for k in range(4):
        turned = np.ascontiguousarray(np.rot90(patches, -k, axes=(1, 2)))     # k quarter turns clockwise
        nll = cnn.nll(turned)
        tot += nll[:, _TURN[k]]          # a tile (t, r) turned k times looks like (t, r + k)
    return tot / 4


def on_table(frame: np.ndarray, roi, dets: list[dict], min_frac: float = 0.5, cloth: np.ndarray | None = None) -> np.ndarray:
    """Per detection: share of the ring just outside its square (1.05..1.6 tile) that is table cloth
    or another detection.  Only what lies on the table counts: a broadcast inset or an object
    off the table has neither round it.  Returns the shares (ring pixels outside the roi do not count)."""
    from .grid import table_mask
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = roi or (0, 0, W, H)
    if cloth is None:
        is_table, _ = table_mask(frame, (x0, y0, x1, y1))
        cloth = is_table[y0:y1, x0:x1]
    s = 0.5                                                     # work at half resolution
    h, w = int((y1 - y0) * s), int((x1 - x0) * s)
    cl = cv2.resize(cloth.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    foot = np.zeros((h, w), np.uint8)
    polys = []
    for d in dets:
        c, sn = math.cos(d["angle"]), math.sin(d["angle"])
        R = np.array([[c, -sn], [sn, c]])
        sq = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * 0.5
        polys.append(lambda g, R=R, d=d: (((sq * d["size"] * g) @ R.T) + [d["x"] - x0, d["y"] - y0]) * s)
        cv2.fillConvexPoly(foot, np.round(polys[-1](1.02)).astype(np.int32), 1)
    good = (cl > 0) | (foot > 0)
    fr = np.zeros(len(dets))
    for k, d in enumerate(dets):
        m = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(m, np.round(polys[k](1.6)).astype(np.int32), 1)
        cv2.fillConvexPoly(m, np.round(polys[k](1.05)).astype(np.int32), 0)
        n = m.sum()
        fr[k] = float(good[m > 0].mean()) if n > 0 else 1.0
    return fr


def read_board_det(frame: np.ndarray, roi=None, detector=None, cnn=None, thresh: float = 0.5,
                   rules: bool = True, tta: bool = True, min_table: float = 0.5, min_conf: float = 0.5) -> dict:
    """Same kind of result as vision.snapshot.read_board, from one frame.

    cells    {(i, j): {type, rot, conf, cam, angle, size, det_score}} -- the connected board (the
             group holding the anchor), cells relative to the anchor detection (the caller
             fixes the offset, e.g. with det_api.DetReader.locate)
    aside    [{type, rot, conf, cam, angle, grid_cell}] -- face-up tiles NOT linked to the board
             (a drawn tile lying beside it; grid_cell set when it sits on the board's grid,
             e.g. a part cut off by a missed detection)
    ignored  [{cam, reason, score}] -- detections not lying on the table ("off_table"),
             not clearly a tile ("unsure": recognition confidence below min_conf), or a
             second detection on one tile ("half_step", "duplicate")
    """
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = roi or (0, 0, W, H)
    det = detector or get_detector()
    cnn = cnn or get_cnn()
    dets = det.detect(frame[y0:y1, x0:x1], thresh)
    for d in dets:
        d["x"] += x0
        d["y"] += y0
    ignored = []
    if dets and min_table > 0:
        fr = on_table(frame, (x0, y0, x1, y1), dets)
        for d, f in zip(dets, fr):
            d["table"] = float(f)
        keep = [d for d in dets if d["table"] >= min_table]
        ignored += [{"cam": (d["x"], d["y"]), "reason": "off_table", "score": d["score"], "table": d["table"]}
                    for d in dets if d["table"] < min_table]
        dets = keep
    size = float(np.median([d["size"] for d in dets])) if dets else 60.0
    patches = np.stack([cut_upright(frame, d["x"], d["y"], d["angle"], size) for d in dets]) if dets else np.zeros((0, 64, 64, 3), np.uint8)
    costs = recognise(patches, cnn, tta)
    raw = [int(np.argmin(c)) for c in costs]
    probs = np.exp(-costs) if len(costs) else costs
    conf_raw = [float(p[k] / max(p.sum(), 1e-9)) for p, k in zip(probs, raw)]
    g = assign(dets, raw)
    cells: dict[tuple[int, int], dict] = {}
    for k, c in g["cells"].items():
        cells[c] = {"det": k, "raw": raw[k]}
    if rules and cells:
        from .solve import solve_board
        sol = solve_board({c: costs[v["det"]] for c, v in cells.items()})
        for c, r in sol.items():
            cells[c]["cand"] = r["cand"]
    for c, v in cells.items():
        k = v["det"]
        cand = v.get("cand", v["raw"])
        t, r = CANDS[cand]
        d = dets[k]
        v.update({"type": t, "rot": int(r), "cand": int(cand), "conf": float(probs[k][cand] / max(probs[k].sum(), 1e-9)),
                  "det_score": d["score"], "cam": (d["x"], d["y"]), "angle": d["angle"], "size": d["size"]})
    aside = []
    for grp in g["aside"]:
        for k in grp["dets"]:
            d = dets[k]
            if conf_raw[k] < min_conf:
                ignored.append({"cam": (d["x"], d["y"]), "reason": "unsure", "score": d["score"], "conf": conf_raw[k]})
                continue
            t, r = CANDS[raw[k]]
            aside.append({"det": k, "type": t, "rot": int(r), "conf": conf_raw[k], "cam": (d["x"], d["y"]),
                          "angle": d["angle"], "size": d["size"], "det_score": d["score"],
                          "grid_cell": (grp["grid_cell"] or {}).get(k)})
    for k, why in g["dropped"].items():
        d = dets[k]
        ignored.append({"cam": (d["x"], d["y"]), "reason": why, "score": d["score"]})
    for k, d in enumerate(dets):
        d["cand"] = raw[k]
    return {"cells": cells, "aside": aside, "ignored": ignored, "detections": dets, "costs": costs,
            "problems": g["problems"], "anchor": g["anchor"], "size": size}


def _square(img, x, y, angle, size, col, th=2):
    c, s = math.cos(angle), math.sin(angle)
    h = size / 2
    pts = np.array([[-h, -h], [h, -h], [h, h], [-h, h]]) @ np.array([[c, s], [-s, c]]) + [x, y]
    cv2.polylines(img, [np.round(pts).astype(np.int32)], True, col, th)


def draw(frame: np.ndarray, res: dict, roi=None, offset=(0, 0)) -> np.ndarray:
    """green = board cell, orange = aside (face-up tile off the board), red cross = ignored."""
    img = frame.copy()
    if roi:
        cv2.rectangle(img, roi[:2], roi[2:], (255, 255, 255), 1)
    cells = res["cells"]
    for (i, j), v in cells.items():
        _square(img, *v["cam"], v["angle"], v["size"], (0, 220, 0))
    for a in res.get("aside", []):
        _square(img, *a["cam"], a["angle"], a["size"], (0, 160, 255))
        p = tuple(int(round(t)) for t in a["cam"])
        cv2.putText(img, f"aside {a['type']}{a['rot']}", (p[0] - 22, p[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 160, 255), 1, cv2.LINE_AA)
    for z in res.get("ignored", []):
        p = tuple(int(round(t)) for t in z["cam"])
        cv2.drawMarker(img, p, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
    for (i, j), v in cells.items():
        a = tuple(int(round(t)) for t in v["cam"])
        for n in ((i + 1, j), (i, j + 1)):
            if n in cells:
                b = tuple(int(round(t)) for t in cells[n]["cam"])
                cv2.line(img, a, b, (255, 200, 0), 1, cv2.LINE_AA)
        lab = f"{v['type']}{v['rot']}"
        cv2.putText(img, lab, (a[0] - 12, a[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, lab, (a[0] - 12, a[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cl = f"{i + offset[0]},{j + offset[1]}"
        cv2.putText(img, cl, (a[0] - 14, a[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 0), 1, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="an image, or a video with --t")
    ap.add_argument("--t", type=float, default=None, help="seconds into the video")
    ap.add_argument("--roi", default=None)
    ap.add_argument("--out", default="det_read.jpg")
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--no-rules", action="store_true")
    ap.add_argument("--model", default=None, help="detector checkpoint (default models/tile_det.pt)")
    a = ap.parse_args()
    if a.t is not None:
        cap = cv2.VideoCapture(a.src)
        cap.set(cv2.CAP_PROP_POS_MSEC, a.t * 1000)
        ok, frame = cap.read()
    else:
        frame = cv2.imread(a.src)
    roi = tuple(int(v) for v in a.roi.split(",")) if a.roi else None
    res = read_board_det(frame, roi, detector=get_detector(a.model), thresh=a.thresh, rules=not a.no_rules)
    print(f"detections {len(res['detections'])}, board cells {len(res['cells'])}, aside {len(res['aside'])}, "
          f"ignored {len(res['ignored'])}, tile size {res['size']:.1f}px")
    for x in res["aside"]:
        print(f"  aside: {x['type']}{x['rot']} at ({x['cam'][0]:.0f},{x['cam'][1]:.0f}) conf {x['conf']:.2f} grid {x['grid_cell']}")
    for x in res["ignored"]:
        print(f"  ignored: {x['reason']} at ({x['cam'][0]:.0f},{x['cam'][1]:.0f})")
    for p in res["problems"]:
        print("  problem:", p)
    cv2.imwrite(a.out, draw(frame, res, roi))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
