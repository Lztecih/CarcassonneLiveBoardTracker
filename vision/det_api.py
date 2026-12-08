"""The per-tile detector as a service for the tracker: one frame in, answers out, no history.

    from vision.det_api import DetReader
    rd = DetReader()                                  # loads models/tile_det.pt + models/tile_cnn.pt once
    res = rd.read(frame, roi)                         # board cells, tiles aside, ignored detections
    loc = rd.locate(frame, roi, known)                # is this still the saved board?  where did it go?
    hit = rd.tile_at(frame, x, y, tol=15)             # is there really a tile centred here, and which?

    python -m vision.det_api --test                   # unit tests of locate (synthetic boards)
    python -m vision.det_api --time                   # time per frame on CPU and on MPS
"""
from __future__ import annotations

import argparse
import math
import time
from collections import Counter

import numpy as np

from .templates import canon


class DetReader:
    def __init__(self, det_path=None, cnn_path=None, device: str | None = None, thresh: float = 0.5):
        from .det_model import Detector
        from .det_read import ROOT, get_cnn
        self.det = Detector(det_path or ROOT / "models" / "tile_det.pt", device=device)
        self.cnn = get_cnn(cnn_path)
        self.thresh = thresh

    # ------------------------------------------------------------------ read
    def read(self, frame: np.ndarray, roi=None, rules: bool = True) -> dict:
        """vision.det_read.read_board_det with the loaded models: {"cells", "aside", "ignored", ...}.

        cells: {(i, j): {"type", "rot", "conf", "cam": (x, y), "angle", "size", "det_score"}},
        relative to an anchor detection; use `locate` to put them in game coordinates.
        """
        from .det_read import read_board_det
        return read_board_det(frame, roi, self.det, self.cnn, thresh=self.thresh, rules=rules)

    # ------------------------------------------------------------------ locate
    def locate(self, frame: np.ndarray, roi, known: dict, res: dict | None = None, min_votes: int = 3) -> dict:
        """Find the saved board `known` {(x, y): (type, rot)} in this frame.

        The read board (plus tiles aside that sit on its grid) is matched to `known` by the
        cell offset under which most tiles agree in type+rotation (rotation compared under
        each type's symmetry).  Returns
            offset      (dx, dy): read cell + offset = game cell, or None if fewer than
                        `min_votes` tiles agree (not the same board, or not visible)
            confirmed   game cells where the known tile is seen
            differ      {game cell: (seen type, rot)} where something else is seen
            new         {game cell: (type, rot)} tiles seen where nothing is known
            missing     known game cells with no tile seen (hidden, or out of view)
            cam         {game cell: camera (x, y)} of every tile seen
            agree       number of agreeing tiles; second: votes for the runner-up offset
        """
        res = res or self.read(frame, roi)
        seen = {c: (v["type"], v["rot"], v["cam"]) for c, v in res["cells"].items()}
        for a in res.get("aside", []):
            if a.get("grid_cell") is not None and tuple(a["grid_cell"]) not in seen:
                seen[tuple(a["grid_cell"])] = (a["type"], a["rot"], a["cam"])
        kn = {tuple(c): canon(*v) for c, v in known.items()}
        by_lab: dict = {}
        for c, lab in kn.items():
            by_lab.setdefault(lab, []).append(c)
        votes = Counter()
        for c, (t, r, _) in seen.items():
            for k in by_lab.get(canon(t, r), []):
                votes[(k[0] - c[0], k[1] - c[1])] += 1
        out = {"offset": None, "agree": 0, "second": 0, "confirmed": [], "differ": {}, "new": {}, "missing": sorted(kn),
               "cam": {}, "n_seen": len(seen)}
        if not votes:
            return out
        (off, n), *rest = votes.most_common(2)
        out["agree"], out["second"] = n, (rest[0][1] if rest else 0)
        if n < min_votes:
            return out
        out["offset"] = off
        gseen = {(c[0] + off[0], c[1] + off[1]): v for c, v in seen.items()}
        for c, (t, r, cam) in gseen.items():
            out["cam"][c] = cam
            if c in kn:
                if kn[c] == canon(t, r):
                    out["confirmed"].append(c)
                else:
                    out["differ"][c] = (t, r)
            else:
                out["new"][c] = (t, r)
        out["confirmed"].sort()
        out["missing"] = sorted(c for c in kn if c not in gseen)
        return out

    # ------------------------------------------------------------------ tile_at
    def tile_at(self, frame: np.ndarray, x: float, y: float, tol: float = 15.0, roi=None, res: dict | None = None) -> dict | None:
        """Is a tile detected with its centre within `tol` camera px of (x, y)?

        Looks only at a window of about three tiles round the point (fast) unless a full read
        `res` is given.  Returns None, or {"type", "rot", "conf", "cam", "angle", "size",
        "det_score", "dist", "where": "board" | "aside"}.  Detections that do not lie on
        the table (hand, inset) or are not clearly a tile are never returned.
        """
        if res is None:
            H, W = frame.shape[:2]
            r = 110
            x0, y0 = max(int(x) - r, 0), max(int(y) - r, 0)
            x1, y1 = min(int(x) + r, W), min(int(y) + r, H)
            if roi is not None:
                x0, y0, x1, y1 = max(x0, roi[0]), max(y0, roi[1]), min(x1, roi[2]), min(y1, roi[3])
            res = self.read(frame, (x0, y0, x1, y1), rules=False)
        best = None
        for where, items in (("board", res["cells"].values()), ("aside", res.get("aside", []))):
            for v in items:
                d = math.hypot(v["cam"][0] - x, v["cam"][1] - y)
                if d <= tol and (best is None or d < best["dist"]):
                    best = {k: v[k] for k in ("type", "rot", "conf", "cam", "angle", "size", "det_score")}
                    best.update({"dist": d, "where": where})
        return best


# ---------------------------------------------------------------------------------- tests
def _known_from(labels: list[dict]) -> dict:
    return {tuple(l["cell"]): (l["type"], l["rot"]) for l in labels if l["cell"] is not None}


def test_locate(rd: DetReader, seeds=(5, 7, 9)) -> dict:
    """Synthetic boards (vision.det_synth): read once, then find the same board moved by 2.3 tiles,
    and with the lower rows pushed out of line by 0.35 tile."""
    from .det_synth import render
    report = []
    for seed in seeds:
        img0, _, lab0 = render(seed, origin_shift=(0, 0), push_mode="none", clean=True)
        known = _known_from(lab0)
        for name, kw in (("moved 2.3 tiles", dict(origin_shift=(2.3, -1.1), push_mode="none")),
                         ("moved + rows pushed 0.35 tile", dict(origin_shift=(2.3, -1.1), push_mode=(0, 0.5, 0.35)))):
            img, _, lab = render(seed, clean=True, **kw)
            loc = rd.locate(img, None, known)
            truth = _known_from(lab)
            ok_offset = loc["offset"] is not None
            # every confirmed cell must be a real known cell; the offset is right if confirmed tiles are at their true cells
            cam_ok = 0
            for c in loc["confirmed"]:
                l = next(l for l in lab if l["cell"] is not None and tuple(l["cell"]) == c)
                cam_ok += math.hypot(loc["cam"][c][0] - l["x"], loc["cam"][c][1] - l["y"]) < 0.25 * l["size"]
            row = {"seed": seed, "case": name, "tiles": len(known), "offset_found": ok_offset,
                   "confirmed": len(loc["confirmed"]), "confirmed_at_true_position": cam_ok,
                   "differ": len(loc["differ"]), "new": len(loc["new"]), "missing": len(loc["missing"]),
                   "agree": loc["agree"], "runner_up": loc["second"]}
            row["pass"] = bool(ok_offset and cam_ok == len(loc["confirmed"]) and len(loc["confirmed"]) >= 0.85 * len(truth)
                               and not loc["new"])
            report.append(row)
            print(row, flush=True)
    return {"cases": report, "passed": sum(r["pass"] for r in report), "total": len(report)}


def time_it(frame_path: str | None = None, n: int = 10) -> dict:
    import cv2
    from .det_common import DET_DIR
    if frame_path is None:
        frame_path = str(sorted((DET_DIR / "g" / "frames").glob("1500*.jpg"))[0])
    img = cv2.imread(frame_path)
    out = {}
    for dev in ("cpu", "mps"):
        try:
            import torch
            if dev == "cpu":
                torch.set_num_threads(4)
            rd = DetReader(device=dev)
        except Exception as e:
            out[dev] = str(e)
            continue
        rd.read(img)
        t0 = time.time()
        for _ in range(n):
            res = rd.read(img)
        t_read = (time.time() - t0) / n
        c = next(iter(res["cells"].values()))
        t0 = time.time()
        for _ in range(n):
            rd.tile_at(img, *c["cam"], tol=15)
        t_at = (time.time() - t0) / n
        out[dev] = {"read_s": round(t_read, 3), "tile_at_s": round(t_at, 3), "tiles": len(res["cells"]),
                    "frame": f"{img.shape[1]}x{img.shape[0]} play area"}
        print(dev, out[dev], flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    if a.test:
        rd = DetReader(a.model)
        r = test_locate(rd)
        print(f"locate: {r['passed']}/{r['total']} cases passed")
    if a.time:
        time_it()


if __name__ == "__main__":
    main()
