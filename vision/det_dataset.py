"""Build the tile-detection dataset: frames of the play area with every verified tile's centre, angle, size, type, rot.

    python -u -m vision.det_dataset --games a c d e g h      # one process per game is fine, see --games
    python -u -m vision.det_dataset --games a c d e g h --check-only    # redo only the art check

For each game, a frame every STEP seconds of play (from the run settings in
scripts/run_dev_games.sh) is read by the classical single-frame reader
(vision.snapshot.read_board, via det_common.classical_read).  Its cells are matched to
the answer key (data/gt/...) by the cell offset with most type+rotation agreement; a tile
becomes a LABEL only if its type and rotation agree with the key at that offset, and its
centre is not contradicted by the tile art (`check_labels`).

Everything that is neither table cloth nor inside a verified tile (unconfirmed tiles,
hands, sleeves, meeples off the board, banners) is an IGNORE region for training; the
table-cloth mask is certain background.  Both are rebuilt from the stored cloth mask and
the labels by `masks()` so training and the statistics use the same definition.

Output in data/det/<game>/:
    frames/<t>.jpg   full-resolution play-area crop (roi), JPEG q92
    cloth/<t>.png    table-cloth mask at HALF resolution (255 = cloth)
    labels.json      per frame: tiles (x, y in roi pixels, angle rad, size px, type, rot, key cell),
                     the whole classical read (for the evaluation), offset, agreement, area stats
    overlay_*.jpg    a few frames with labels (green) and ignore regions (red tint)
"""
from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np

from .det_common import DET_DIR, GAMES, PITCH, Video, best_offset, classical_read, classical_tiles, load_key
from .grid import table_mask
from .templates import canon
from .jsonio import save_json

STEP = 9.0
HALF = 0.5


def tile_poly(x: float, y: float, angle: float, size: float, scale: float = 1.0, grow: float = 1.0) -> np.ndarray:
    """Corners of a tile square (camera / roi pixels times `scale`)."""
    c, s = np.cos(angle), np.sin(angle)
    h = 0.5 * size * grow
    pts = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
    R = np.array([[c, -s], [s, c]])
    return ((pts @ R.T) + [x, y]) * scale


def masks(cloth: np.ndarray, tiles: list[dict], scale: float = HALF, img: np.ndarray | None = None,
          tile_px: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(background, ignore) uint8 masks at the cloth mask's resolution.

    background = table cloth (eroded a little, so tile borders and shadows are not called cloth)
    ignore     = not cloth (dilated) and not inside a verified tile
    With `img` (same resolution as `cloth`), not-cloth areas with no tile face nearby
    (`negatives`: face-down stacks, score track, boxes, broadcast insets, hands away from
    the board) are taken OUT of the ignore set and become explicit background.
    """
    bg = cv2.erode((cloth > 127).astype(np.uint8), np.ones((3, 3), np.uint8))
    notcloth = cv2.dilate((cloth <= 127).astype(np.uint8), np.ones((5, 5), np.uint8))
    lab = np.zeros_like(bg)
    for t in tiles:
        cv2.fillConvexPoly(lab, np.round(tile_poly(t["x"], t["y"], t["angle"], t["size"], scale, 1.04)).astype(np.int32), 1)
    ignore = (notcloth & (1 - lab)).astype(np.uint8)
    if img is not None:
        if tile_px is None:
            tile_px = float(np.median([t["size"] for t in tiles])) * scale if tiles else 60.0 * scale
        neg = negatives(img, tile_px) & ignore
        ignore = (ignore & (1 - neg)).astype(np.uint8)
        bg = (bg | neg).astype(np.uint8)
    bg = (bg & (1 - lab) & (1 - ignore)).astype(np.uint8)
    return bg, ignore


def negatives(img: np.ndarray, tile_px: float, max_face: float = 0.05) -> np.ndarray:
    """Pixels with (almost) no tile face within about one tile: not a face-up tile, whatever they are.

    Tile face = field green, which every base-game tile except the all-city ones shows; a
    tile-sized window round a face-up tile, even a city tile inside a board, always holds
    some.  Face-down backs (grey or pink), score tracks, boxes, insets and hands do not.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    face = ((h > 28) & (h < 60) & (s > 70) & (v > 60)).astype(np.float32)
    k = max(3, int(round(1.3 * tile_px)) | 1)
    frac = cv2.blur(face, (k, k))
    return (frac < max_face).astype(np.uint8)


def skin_mask(bgr: np.ndarray) -> np.ndarray:
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycc[..., 1].astype(int), ycc[..., 2].astype(int)
    return ((cr > 140) & (cr < 175) & (cb > 85) & (cb < 125)).astype(np.uint8)


def draw_overlay(roi_img: np.ndarray, rec: dict, cloth_half: np.ndarray) -> np.ndarray:
    img = roi_img.copy()
    H, W = img.shape[:2]
    half = cv2.resize(img, (cloth_half.shape[1], cloth_half.shape[0]), interpolation=cv2.INTER_AREA)
    _, ign0 = masks(cloth_half, rec["tiles"])
    bg, ign = masks(cloth_half, rec["tiles"], img=half)
    neg = cv2.resize(ign0 & (1 - ign), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    ign = cv2.resize(ign, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    img[ign] = (0.55 * img[ign] + 0.45 * np.array([0, 0, 255])).astype(np.uint8)
    img[neg] = (0.55 * img[neg] + 0.45 * np.array([0, 230, 255])).astype(np.uint8)
    for t in rec["tiles"]:
        p = np.round(tile_poly(t["x"], t["y"], t["angle"], t["size"])).astype(np.int32)
        cv2.polylines(img, [p], True, (0, 255, 0), 2)
        cv2.circle(img, (int(t["x"]), int(t["y"])), 3, (0, 255, 0), -1)
        cv2.putText(img, f"{t['type']}{t['rot']}", (int(t["x"]) - 12, int(t["y"]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"t={rec['t']:.0f}s  labels {len(rec['tiles'])}  read {rec['n_read']}  (red = ignore, yellow = explicit negative)", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def build_game(game: str, step: float = STEP) -> dict:
    v = Video(game)
    x0, y0, x1, y1 = v.roi
    key = load_key(game)
    out = DET_DIR / game
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "cloth").mkdir(parents=True, exist_ok=True)
    recs = []
    t_start = time.time()
    for t in v.times(step):
        f = v.frame(t)
        if f is None:
            continue
        is_table, _ = table_mask(f, v.roi)
        cloth = is_table[y0:y1, x0:x1]
        rec = {"t": t, "frame": f"frames/{t:.1f}.jpg", "cloth": f"cloth/{t:.1f}.png", "tiles": [], "read": [],
               "offset": None, "agree": 0, "n_read": 0, "cloth_frac": float(cloth.mean())}
        if rec["cloth_frac"] < 0.3:                      # broadcast cut away from the table
            rec["skip"] = "no table"
            recs.append(rec)
            continue
        res = classical_read(f, v.roi, PITCH[game])
        read = classical_tiles(res) if res else []
        for r in read:
            r["x"] -= x0
            r["y"] -= y0
        rec["read"] = read
        rec["n_read"] = len(read)
        rd = {r["cell"]: canon(r["type"], r["rot"]) for r in read}
        off, n = best_offset(rd, key)
        rec["agree"] = n
        if off is not None:
            rec["offset"] = list(off)
            for r in read:
                kc = (r["cell"][0] + off[0], r["cell"][1] + off[1])
                if key.get(kc) == canon(r["type"], r["rot"]):
                    rec["tiles"].append({**r, "key_cell": list(kc)})
        else:
            rec["skip"] = "no key agreement"
        cloth_half = cv2.resize(cloth * 255, None, fx=HALF, fy=HALF, interpolation=cv2.INTER_AREA)
        cloth_half = np.where(cloth_half > 127, 255, 0).astype(np.uint8)
        bg, ign = masks(cloth_half, rec["tiles"])
        tile_area_half = (HALF * np.median([r["size"] for r in read])) ** 2 if read else (HALF * PITCH[game]) ** 2
        rec["ignore_tiles"] = float(ign.sum() / tile_area_half)            # ignore area in tile units
        skin = skin_mask(cv2.resize(f[y0:y1, x0:x1], None, fx=HALF, fy=HALF, interpolation=cv2.INTER_AREA)) & ign
        if read:                                         # only over the board (tile backs in the stacks look pink)
            xs, ys = np.array([r["x"] for r in read]) * HALF, np.array([r["y"] for r in read]) * HALF
            m = np.sqrt(tile_area_half)
            box = np.zeros_like(skin)
            box[max(int(ys.min() - m), 0):int(ys.max() + m), max(int(xs.min() - m), 0):int(xs.max() + m)] = 1
            skin &= box
        rec["skin_tiles"] = float(skin.sum() / tile_area_half)        # skin-coloured unlabelled area over the board
        if "skip" not in rec:
            cv2.imwrite(str(out / rec["frame"]), f[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(out / rec["cloth"]), cloth_half)
        recs.append(rec)
        print(f"{game} t={t:7.1f} read {rec['n_read']:2d} agree {n:2d} labels {len(rec['tiles']):2d} "
              f"ignore {rec['ignore_tiles']:5.1f} skin {rec['skin_tiles']:4.1f} ({time.time() - t_start:.0f}s)", flush=True)
    kept = [r for r in recs if "skip" not in r]
    summary = {"game": game, "video": v.path, "roi": v.roi, "step": step, "frames_sampled": len(recs),
               "frames": len(kept), "labelled_tiles": int(sum(len(r["tiles"]) for r in kept)),
               "classical_tiles_read": int(sum(r["n_read"] for r in kept)),
               "frames_with_ignore": float(np.mean([r["ignore_tiles"] > 0.25 for r in kept])) if kept else 0.0,
               "frames_with_skin": float(np.mean([r["skin_tiles"] > 0.25 for r in kept])) if kept else 0.0,
               "wall_s": time.time() - t_start}
    save_json({"summary": summary, "frames": recs}, out / "labels.json", indent=0, default=float)
    # overlays: early, middle, late, and the frame with most ignore
    if kept:
        picks = {kept[len(kept) // 6]["t"], kept[len(kept) // 2]["t"], kept[-3]["t"],
                 max(kept, key=lambda r: r["ignore_tiles"])["t"]}
        for r in kept:
            if r["t"] in picks:
                img = cv2.imread(str(out / r["frame"]))
                cl = cv2.imread(str(out / r["cloth"]), cv2.IMREAD_GRAYSCALE)
                cv2.imwrite(str(out / f"overlay_{r['t']:.0f}.jpg"), draw_overlay(img, r, cl), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(json.dumps(summary))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=["a", "c", "d", "e", "g", "h"])
    ap.add_argument("--step", type=float, default=STEP)
    ap.add_argument("--check-only", action="store_true", help="only (re)run the art check on existing labels")
    a = ap.parse_args()
    cv2.setNumThreads(2)
    for g in a.games:
        assert g in GAMES
        if not a.check_only:
            build_game(g, a.step)
        check_labels(g)



# ----------------------------------------------------------------------------- label check
def check_labels(game: str, max_rel_shift: float = 0.12, min_gain: float = 0.08) -> dict:
    """Drop verified labels whose centre the tile art itself contradicts (they become ignore regions).

    The type+rotation filter cannot catch one failure of the lattice reader: where part of
    the board is out of line by a quarter tile, the shift search can still find the right
    type although the cell centre (= label centre) is a quarter tile off.  For each label the
    reference art of its type/rotation (all art orientations of symmetric types) is matched
    (normalised cross-correlation, colour) in a window of +-0.5 tile; if the art fits clearly
    better (by `min_gain`) more than `max_rel_shift` tiles away from the label, the label is
    dropped.  Labels are never moved, only dropped.
    """
    from .templates import UNIQUE_ROTS, load_edition, rotate
    art = load_edition("c3", 110)
    path = DET_DIR / game / "labels.json"
    d = json.loads(path.read_text())
    n_in = n_drop = 0
    for rec in d["frames"]:
        if "skip" in rec or not rec["tiles"]:
            continue
        if "tiles_unchecked" in rec:
            rec["tiles"] = rec["tiles_unchecked"]
        img = cv2.GaussianBlur(cv2.imread(str(DET_DIR / game / rec["frame"])), (0, 0), 1.0)
        keep, dropped = [], []
        for t in rec["tiles"]:
            n_in += 1
            s = t["size"]
            n = int(round(s)) - 2
            r = int(round(0.5 * s))
            cx, cy = int(round(t["x"])), int(round(t["y"]))
            x0, y0 = cx - n // 2 - r, cy - n // 2 - r
            if x0 < 0 or y0 < 0 or x0 + n + 2 * r > img.shape[1] or y0 + n + 2 * r > img.shape[0]:
                keep.append(t)
                continue
            win = img[y0:y0 + n + 2 * r, x0:x0 + n + 2 * r]
            best = None
            for k in range(t["rot"] % UNIQUE_ROTS[t["type"]], 4, UNIQUE_ROTS[t["type"]]):
                tp = cv2.resize(rotate(art[t["type"]], k), (n, n), interpolation=cv2.INTER_AREA)
                m = cv2.matchTemplate(win, tp, cv2.TM_CCOEFF_NORMED)
                s0 = float(m[r, r])
                _, s1, _, loc = cv2.minMaxLoc(m)
                if best is None or s1 > best[1]:
                    best = (s0, s1, loc)
            s0, s1, loc = best
            shift = float(np.hypot(loc[0] - r, loc[1] - r)) / s
            t["art_check"] = [round(s0, 3), round(s1, 3), round(shift, 3)]
            if shift > max_rel_shift and s1 - s0 > min_gain:
                dropped.append(t)
                n_drop += 1
            else:
                keep.append(t)
        rec["tiles_unchecked"] = rec["tiles"]
        rec["tiles"] = keep
        rec["dropped_by_art_check"] = len(dropped)
    kept = [r for r in d["frames"] if "skip" not in r]
    d["summary"]["labelled_tiles_before_art_check"] = n_in
    d["summary"]["dropped_by_art_check"] = n_drop
    d["summary"]["labelled_tiles"] = int(sum(len(r["tiles"]) for r in kept))
    path.write_text(json.dumps(d, indent=0, default=float))
    print(f"{game}: {n_in} labels, dropped {n_drop} ({100 * n_drop / max(n_in, 1):.1f} %) by the art check", flush=True)
    return d["summary"]


if __name__ == "__main__":
    main()
