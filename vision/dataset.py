"""Harvest labelled tile crops from a recorded game, for training / testing a learned classifier.

    python -u -m vision.dataset data/footage/wc2026/final_4fps.mp4 --game wc2026_final --start 365 \
        --roi 640,0,1400,1010 --players blue,yellow --seats blue=north,yellow=south

The ordinary tracker runs over the clip (unchanged: harvesting only watches).  After
every read, each tile the tracker knows about is cut out, unless an arm is over it or
it looks hidden (same tests the tracker uses before trusting a tile):

    patch    64x64 BGR, centred on the tile's MEASURED position (lattice + its own
             alignment shift), covering the tile plus PAD/S = 5/32 of a tile of context
             on every side - exactly the region the template classifier looks at.
    costs    what the existing template classifier says about the SAME pixels: the
             patch is resized to its 42x42 input and scored.  The colour calibration in
             force at that moment is stored too, so the score can be recomputed later on
             altered pixels (glare test) with identical settings.

Consecutive near-identical crops of one tile are dropped (mean |difference| below a
threshold).  Labels come at the end from the tracker's final board; a crop is kept
only if it was taken after the LAST placement at its cell (players sometimes put a
tile down, think, and move it: crops of the tile that was taken back are discarded).

Output: data/tiles/<game>/crops.npz, data/tiles/<game>/run.json (tracker result, same
format as vision.run_video --out), contact sheets in data/tiles/<game>/sheets/.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .classify import CAND_INDEX, CANDS, PAD, S, TileClassifier
from .run_video import add_args, build_config
from .templates import UNIQUE_ROTS
from .tracker import GameTracker
from .jsonio import save_json

ROOT = Path(__file__).resolve().parent.parent
P = 64                                   # patch side
SPAN = 1.0 + 2.0 * PAD / S               # patch side in tiles (same region as the template crop)
EDITIONS = ("c3", "c2")


def cut_patch(board_bgr: np.ndarray, cx: float, cy: float, pitch: float, size: int = P) -> np.ndarray:
    """size x size BGR patch centred on (cx, cy) of the board frame, SPAN tiles wide."""
    half = 0.5 * SPAN * pitch
    src = np.float32([[cx - half, cy - half], [cx + half, cy - half], [cx - half, cy + half]])
    dst = np.float32([[0, 0], [size, 0], [0, size]])
    A = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(board_bgr, A, (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def patch_to_lab(patch_bgr: np.ndarray) -> np.ndarray:
    """64x64 BGR patch -> the template classifier's (S+2*PAD)^2 Lab input."""
    side = S + 2 * PAD
    small = cv2.resize(patch_bgr, (side, side), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)


def calib_of(clf: TileClassifier) -> np.ndarray:
    """Colour calibration of the template classifier as 12 floats (see `apply_calib`)."""
    c = clf.colour
    return np.concatenate([clf.gain, clf.bias, c.field, c.city, [c.field_L, EDITIONS.index(clf.edition)]]).astype(np.float32)


def apply_calib(clf: TileClassifier, v: np.ndarray) -> None:
    clf.gain = v[0:3].astype(np.float32).copy()
    clf.bias = v[3:6].astype(np.float32).copy()
    clf.colour.set(v[6:8], v[8:10])
    clf.colour.field_L = float(v[10])
    clf.edition = EDITIONS[int(v[11])]


class HarvestTracker(GameTracker):
    def __init__(self, cfg, min_diff: float = 3.0):
        cfg.cnn = False                                       # harvest = the template classifier's own view
        super().__init__(cfg)
        self.min_diff = min_diff
        self.last_saved: dict[tuple, np.ndarray] = {}
        self.rows: list[dict] = []
        self.n_hidden = self.n_dup = 0
        self.boot_t = -1e9                                    # last time the start tile was (re)found

    def _bootstrap(self, frame: np.ndarray) -> None:
        before = self.game
        super()._bootstrap(frame)
        if self.game is not before:                           # start tile re-read (it gets squared up / turned)
            self.boot_t = self.t
            self.last_saved.clear()

    def _read(self, frame: np.ndarray) -> None:
        super()._read(frame)
        if self.game is None or self.status == "lost" or self.lat is None:
            return
        lat = self.lat
        board = lat.warp(frame)
        p = lat.pitch
        px = p / S
        calib = None
        for g, inf in list(self.info.items()):
            if g not in self.game.board:
                continue
            if self._blocked(lat, g, grow=0.3):
                self.n_hidden += 1
                continue
            crop = self.clf.crop(board, lat, *g)
            if crop is None:
                continue
            sh = np.clip(np.round(inf["shift"]), -PAD, PAD).astype(int)
            res = self.clf.residual(crop, inf["cand"], sh, tpl=inf["tpl"])
            if (res > 30).mean() > self.cfg.occluded_fraction:
                self.n_hidden += 1                             # hand / sleeve / something on top
                continue
            x, y = lat.cell_xy(*g)
            cx = x + p / 2 + float(inf["shift"][0]) * px
            cy = y + p / 2 + float(inf["shift"][1]) * px
            patch = cut_patch(board, cx, cy, p)
            prev = self.last_saved.get(g)
            if prev is not None and float(np.abs(patch.astype(np.float32) - prev).mean()) < self.min_diff:
                self.n_dup += 1
                continue
            self.last_saved[g] = patch.astype(np.float32)
            cost, _ = self.clf.costs(patch_to_lab(patch))
            if calib is None:
                calib = calib_of(self.clf)
            self.rows.append({"patch": patch, "cell": g, "t": self.t, "cost": cost.astype(np.float32),
                              "calib": calib, "cur": int(inf["cand"]), "pitch": p})


def canon_index(t: str, r: int) -> int:
    return CAND_INDEX[(t, r % UNIQUE_ROTS[t])]


def contact_sheet(patches: np.ndarray, titles: list[str], cols: int = 16, scale: int = 2) -> np.ndarray:
    n = len(patches)
    rows = max(1, (n + cols - 1) // cols)
    cell = P * scale
    lab_h = 16
    out = np.full((rows * (cell + lab_h), cols * cell, 3), 255, np.uint8)
    for k in range(n):
        r, c = divmod(k, cols)
        y0, x0 = r * (cell + lab_h), c * cell
        out[y0 + lab_h:y0 + lab_h + cell, x0:x0 + cell] = cv2.resize(patches[k], (cell, cell), interpolation=cv2.INTER_NEAREST)
        cv2.putText(out, titles[k], (x0 + 2, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def write_sheets(out_dir: Path, data: dict, per_label: int = 8, seed: int = 0) -> list[str]:
    """Crops grouped by assigned label: each label's first looks, then random later crops."""
    rng = np.random.default_rng(seed)
    sheets = out_dir / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    for old in sheets.glob("*.png"):
        old.unlink()
    labels, patches, first = data["label"], data["patch"], data["first"]
    written = []
    types = sorted({CANDS[k][0] for k in np.unique(labels)})
    for t in types:
        imgs, titles = [], []
        for k in [k for k, (tt, _) in enumerate(CANDS) if tt == t]:
            idx = np.nonzero(labels == k)[0]
            if not len(idx):
                continue
            f = idx[first[idx]]
            rest = np.setdiff1d(idx, f)
            pick = list(f) + list(rng.choice(rest, size=min(len(rest), per_label), replace=False)) if len(rest) else list(f)
            for i in pick:
                imgs.append(patches[i])
                c = data["cell"][i]
                titles.append(f"{CANDS[k][0]}{CANDS[k][1]} {c[0]},{c[1]}" + ("*" if first[i] else ""))
        path = sheets / f"type_{t}.png"
        cv2.imwrite(str(path), contact_sheet(np.stack(imgs), titles, cols=12))
        written.append(str(path))
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    add_args(ap)
    ap.add_argument("--game", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--min-diff", type=float, default=3.0, help="mean |grey difference| below which a crop is a duplicate")
    a = ap.parse_args()

    out_dir = ROOT / "data" / "tiles" / a.game
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 4.0
    if a.start:
        cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
    tr = HarvestTracker(build_config(a), min_diff=a.min_diff)
    t0 = time.time()
    n = 0
    shown = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = a.start + n / fps
        n += 1
        if a.end and t > a.end:
            break
        tr.process(frame, t)
        for e in tr.timeline[shown:]:
            if e["ev"] in ("start", "tile", "correct", "retract", "final"):
                print(f"{e['t']:7.1f}s {e['ev']:7s} {({k: v for k, v in e.items() if k not in ('t', 'ev')})}", flush=True)
        shown = len(tr.timeline)
        if n % 800 == 0:
            print(f"   [{t:.0f}s video, {time.time() - t0:.0f}s wall, {len(tr.rows)} crops kept, "
                  f"{tr.n_dup} duplicates, {tr.n_hidden} hidden]", flush=True)
    wall = time.time() - t0
    g = tr.game
    print(f"processed {n} frames in {wall:.0f}s wall")
    if g is None:
        print("no game found")
        return
    st = tr.state()
    board = [{"x": x, "y": y, "type": tt["type"], "rot": tt["rot"], "turn": tt["turn"], "player": tt["player"]}
             for (x, y), tt in sorted(g.board.items(), key=lambda kv: kv[1]["turn"])]
    save_json({"video": a.video, "timeline": tr.timeline, "board": board, "final_state": st,
               "origin_cam": tr.origin_cam.tolist(), "lattice": {"angle": tr.angle, "pitch": tr.pitch}}, out_dir / "run.json", indent=1, default=float)

    # ---- labels from the final board; drop crops of tiles that were later taken back
    final = {(b["x"], b["y"]): canon_index(b["type"], b["rot"]) for b in board}
    placed_at: dict[tuple, float] = {}
    for e in tr.timeline:
        if e["ev"] in ("tile", "start"):
            placed_at[(e["x"], e["y"])] = e["t"]
    placed_at[(0, 0)] = tr.boot_t
    keep = [r for r in tr.rows if r["cell"] in final and r["t"] >= placed_at.get(r["cell"], -1e9)]
    dropped = len(tr.rows) - len(keep)
    keep.sort(key=lambda r: (r["t"]))
    seen = set()
    first = []
    for r in keep:
        first.append(r["cell"] not in seen)
        seen.add(r["cell"])
    data = {
        "patch": np.stack([r["patch"] for r in keep]).astype(np.uint8),
        "label": np.array([final[r["cell"]] for r in keep], np.int16),
        "cell": np.array([r["cell"] for r in keep], np.int16),
        "t": np.array([r["t"] for r in keep], np.float32),
        "cost": np.stack([r["cost"] for r in keep]).astype(np.float32),
        "calib": np.stack([r["calib"] for r in keep]).astype(np.float32),
        "tracker_label": np.array([r["cur"] for r in keep], np.int16),
        "first": np.array(first, bool),
        "pitch": np.array([r["pitch"] for r in keep], np.float32),
    }
    np.savez_compressed(out_dir / "crops.npz", **data)
    acc = float((data["cost"].argmin(1) == data["label"]).mean())
    meta = {"game": a.game, "video": a.video, "start": a.start, "roi": a.roi, "players": a.players, "seats": a.seats,
            "crops": len(keep), "tiles": len(seen), "dropped_retracted": dropped, "duplicates_skipped": tr.n_dup,
            "hidden_skipped": tr.n_hidden, "tiles_on_board": len(g.board), "bag_left": st["bag"]["remaining"],
            "template_acc_all_crops": acc, "min_diff": a.min_diff, "wall_s": wall}
    save_json(meta, out_dir / "meta.json", indent=1)
    write_sheets(out_dir, data)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
