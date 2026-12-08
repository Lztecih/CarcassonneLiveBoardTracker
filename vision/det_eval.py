"""Evaluate the per-tile detector reader against the classical single-frame reader.

    python -u -m vision.det_eval                         # models/tile_det.pt + the variants in models/variants/
    python -u -m vision.det_eval --models models/tile_det.pt --quick

Writes data/runs/det_results.json and docs/figures/det_*.png.

Sets (game G = validation, game H = test; nothing here trains or tunes on H):
  frames      every kept frame of data/det/{g,h} (one per 9 s of play)
    detection    precision / recall of tile centres within 1/4 tile against the VERIFIED labels
                 (tiles where the classical reader agreed with the answer key); detections in an
                 ignore region (unverified tile, hand) count neither way
    recognition  type + rotation accuracy on detections matched to a label (CNN alone, and
                 after the board rules)
    grid         share of matched detections given the right cell relative to the start tile
    NOTE the verified labels are by construction tiles the classical reader got right, so
    the classical numbers on them are 100 % and say nothing; the fair comparisons are:
    board        both readers against the turn list (which tiles are on the table at t):
                 cells read with the right type+rot / cells read (precision), / tiles expected
                 (recall), and phantoms (cells read where no tile lies).  Each reader's cells
                 are aligned to the game's cells by its own best offset.
  final       the last clear frame of each game against the full answer key (72 centres,
              cells and types; start tile located by its key centre)
  robust      (a) game B 1470-1600 s and 1640-1710 s (pushed board) against B's final key;
              (b) G/H frames with a hand over the board; (c) G/H frames turned 8 deg and
              scaled 0.9 in software.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .classify import CANDS
from .det_common import (DET_DIR, GAMES, PITCH, ROOT, Video, best_offset, classical_read, classical_tiles,
                         expected_at, load_key, load_key_full)
from .det_dataset import masks
from .det_model import Detector
from .det_read import cut_upright, get_cnn, read_board_det, recognise
from .det_train import match
from .templates import canon
from .jsonio import save_json

FIG = ROOT / "docs" / "figures"
CACHE = DET_DIR / "eval_cache.json"
G_REBUILD = (1325, 1415)          # game G's board is rebuilt in this window: skipped for board-level scores


def frames_of(game: str) -> list[dict]:
    d = json.loads((DET_DIR / game / "labels.json").read_text())
    out = [r for r in d["frames"] if "skip" not in r]
    if game == "g":
        out = [r for r in out if not (G_REBUILD[0] <= r["t"] <= G_REBUILD[1])]
    return out


def board_score(read: dict[tuple, tuple], expected: dict[tuple, tuple], unsure: set) -> dict:
    """read cells -> (type, rot) against expected tiles; aligned by the reader's best offset."""
    off, _ = best_offset(read, expected, min_match=1)
    off = off or (0, 0)
    correct = wrong = phantom = 0
    for c, lab in read.items():
        kc = (c[0] + off[0], c[1] + off[1])
        if kc in unsure:
            continue
        if kc not in expected:
            phantom += 1
        elif expected[kc] == lab:
            correct += 1
        else:
            wrong += 1
    n_read = correct + wrong + phantom
    return {"correct": correct, "wrong": wrong, "phantom": phantom, "read": n_read, "expected": len(expected)}


def sum_scores(rows: list[dict]) -> dict:
    s = Counter()
    for r in rows:
        s.update(r)
    s = dict(s)
    s["precision"] = s.get("correct", 0) / max(s.get("read", 0), 1)
    s["recall"] = s.get("correct", 0) / max(s.get("expected", 0), 1)
    s["frames"] = len(rows)
    return s


def det_cells(res: dict) -> dict:
    return {c: canon(v["type"], v["rot"]) for c, v in res["cells"].items()}


def cls_cells(tiles: list[dict]) -> dict:
    return {tuple(t["cell"]): canon(t["type"], t["rot"]) for t in tiles}


# ------------------------------------------------------------------------------------------ frames
def eval_frames(det: Detector, cnn, game: str, recs: list[dict], hand_thresh: float = 1.0) -> dict:
    tp = fp = fn = 0
    rec_ok = rec_ok_rules = rec_n = 0
    grid_ok = grid_n = 0
    lat_ok = lat_n = 0
    b_det, b_cls, b_det_h, b_cls_h = [], [], [], []
    per_frame = []
    for r in recs:
        img = cv2.imread(str(DET_DIR / game / r["frame"]))
        res = read_board_det(img, None, det, cnn)
        dets = res["detections"]
        cl = cv2.imread(str(DET_DIR / game / r["cloth"]), cv2.IMREAD_GRAYSCALE)
        half = cv2.resize(img, (cl.shape[1], cl.shape[0]), interpolation=cv2.INTER_AREA)
        _, ign = masks(cl, r["tiles"], img=half)          # off-board objects count as background (false detections count)
        ign_full = cv2.resize(ign, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        m = match(dets, r["tiles"], ign_full)
        tp, fp, fn = tp + m["tp"], fp + m["fp"], fn + m["fn"]
        # recognition (CNN alone = argmin of its pooled costs; with rules = the cell's decoded label)
        det2cell = {v["det"]: (c, v) for c, v in res["cells"].items()}
        offs = Counter()
        start_off = None
        for i, j, _ in m["pairs"]:
            lab = canon(r["tiles"][j]["type"], r["tiles"][j]["rot"])
            rec_n += 1
            rec_ok += canon(*CANDS[dets[i]["cand"]]) == lab
            if i in det2cell:
                c, v = det2cell[i]
                rec_ok_rules += canon(v["type"], v["rot"]) == lab
                kc = tuple(r["tiles"][j]["key_cell"])
                offs[(kc[0] - c[0], kc[1] - c[1])] += 1
                if kc == (0, 0):
                    start_off = (-c[0], -c[1])
        # the same CNN on the lattice crop of the same tile (label position, classical angle / size)
        if r["tiles"]:
            P = np.stack([cut_upright(img, t["x"], t["y"], t["angle"], t["size"]) for t in r["tiles"]])
            costs = recognise(P, cnn)
            for t, c in zip(r["tiles"], costs):
                lat_n += 1
                lat_ok += canon(*CANDS[int(np.argmin(c))]) == canon(t["type"], t["rot"])
        off = start_off or (offs.most_common(1)[0][0] if offs else None)
        for i, j, _ in m["pairs"]:
            if i in det2cell and off is not None:
                c, _v = det2cell[i]
                grid_n += 1
                grid_ok += (c[0] + off[0], c[1] + off[1]) == tuple(r["tiles"][j]["key_cell"])
        # board level against the turn list
        exp, unsure = expected_at(game, r["t"])
        sd = board_score(det_cells(res), exp, unsure)
        sc = board_score(cls_cells(r["read"]), exp, unsure)
        b_det.append(sd)
        b_cls.append(sc)
        if r.get("skin_tiles", 0) > hand_thresh:
            b_det_h.append(sd)
            b_cls_h.append(sc)
        per_frame.append({"t": r["t"], "det": sd, "cls": sc, "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
                          "skin": r.get("skin_tiles", 0), "problems": Counter(p["kind"] for p in res["problems"]),
                          "aside": len(res.get("aside", [])), "ignored": len(res.get("ignored", []))})
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"frames": len(recs), "labels": tp + fn,
            "detection": {"precision": P, "recall": R, "f1": 2 * P * R / max(P + R, 1e-9), "tp": tp, "fp": fp, "fn": fn},
            "recognition": {"cnn_on_detections": rec_ok / max(rec_n, 1), "with_rules": rec_ok_rules / max(rec_n, 1),
                            "cnn_on_lattice_crops": lat_ok / max(lat_n, 1), "n": rec_n},
            "grid": {"right_cell": grid_ok / max(grid_n, 1), "n": grid_n},
            "board_det": sum_scores(b_det), "board_classical": sum_scores(b_cls),
            "hand_det": sum_scores(b_det_h), "hand_classical": sum_scores(b_cls_h),
            "per_frame": per_frame}


# ------------------------------------------------------------------------------------------ final frame
def final_frame(game: str) -> tuple[np.ndarray, dict]:
    k = load_key_full(game)
    p = ROOT / k["frame"]
    img = cv2.imread(str(p)) if p.exists() else None
    if img is None or img.shape[:2] != (1080, 1920):
        t = float(Path(k["frame"]).stem.replace("med", ""))
        img = Video(game).frame(t)
    return img, k


def eval_final(det: Detector, cnn, game: str, cls_res: list[dict] | None) -> dict:
    img, k = final_frame(game)
    roi = GAMES[game][1]
    key = [{"x": c["frame_centre_px"][0], "y": c["frame_centre_px"][1], "size": PITCH[game], "cell": (c["i"], c["j"]),
            "lab": canon(c["type"], c["rot"])} for c in k["cells"]]
    out = {}
    res = read_board_det(img, roi, det, cnn)
    cls = cls_res
    readers = {"detector": [{"x": d["cam"][0], "y": d["cam"][1], "cell": c, "lab": canon(d["type"], d["rot"]), "score": 1.0}
                            for c, d in res["cells"].items()]
                           + [{"x": d["cam"][0], "y": d["cam"][1], "cell": None, "lab": None, "score": 1.0}
                              for d in res.get("aside", [])],
               "classical": [{"x": t["x"], "y": t["y"], "cell": tuple(t["cell"]), "lab": canon(t["type"], t["rot"]), "score": 1.0}
                             for t in cls]}
    for name, rd in readers.items():
        m = match(rd, key, None)
        start = next(j for j, t in enumerate(key) if t["cell"] == (0, 0))
        so = next((i for i, j, _ in m["pairs"] if j == start), None)
        off = None if so is None or rd[so]["cell"] is None else (-rd[so]["cell"][0], -rd[so]["cell"][1])
        rec = sum(rd[i]["lab"] == key[j]["lab"] for i, j, _ in m["pairs"] if rd[i]["lab"] is not None)
        cell_ok = sum(off is not None and rd[i]["cell"] is not None and
                      (rd[i]["cell"][0] + off[0], rd[i]["cell"][1] + off[1]) == key[j]["cell"] for i, j, _ in m["pairs"])
        n = m["tp"]
        out[name] = {"precision": n / max(n + m["fp"], 1), "recall": n / len(key), "tp": n, "fp": m["fp"], "fn": m["fn"],
                     "type_rot_acc": rec / max(n, 1), "right_cell": cell_ok / max(n, 1), "start_tile_found": off is not None}
    out["problems"] = [p for p in res["problems"]]
    out["aside"] = [{k: a[k] for k in ("type", "rot", "cam", "grid_cell")} for a in res.get("aside", [])]
    out["ignored"] = res.get("ignored", [])
    return out, img, res


# ------------------------------------------------------------------------------------------ robustness
def transform(frame: np.ndarray, roi, angle: float = 8.0, scale: float = 0.9) -> np.ndarray:
    """Turn and shrink the picture about the play area's centre; uncovered parts are filled with the
    cloth colour (a replicated border would draw axis-aligned streaks into the play area)."""
    from .grid import table_mask
    x0, y0, x1, y1 = roi
    is_table, _ = table_mask(frame, roi)
    sub = frame[y0:y1, x0:x1][is_table[y0:y1, x0:x1] > 0]
    fill = tuple(float(v) for v in np.median(sub, axis=0)) if len(sub) else (0, 0, 0)
    M = cv2.getRotationMatrix2D(((x0 + x1) / 2, (y0 + y1) / 2), angle, scale)
    return cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def classical_cached(cache: dict, key: str, frame_fn, roi, pitch) -> list[dict]:
    if key not in cache:
        f = frame_fn()
        r = classical_read(f, roi, pitch)
        cache[key] = [{**t, "cell": list(t["cell"])} for t in classical_tiles(r)] if r else []
    return cache[key]


def key_score(read: dict, key: dict) -> dict:
    """Cells read against a final answer key (tiles later placed are absent at time t: those count as phantom too)."""
    off, n = best_offset(read, key, min_match=1)
    off = off or (0, 0)
    c = w = ph = 0
    phantoms = []
    for cell, lab in read.items():
        kc = (cell[0] + off[0], cell[1] + off[1])
        if kc not in key:
            ph += 1
            phantoms.append(list(kc))
        elif key[kc] == lab:
            c += 1
        else:
            w += 1
    return {"read": len(read), "correct": c, "wrong_or_not_yet": w, "phantom_empty_cell": ph, "phantom_cells": phantoms}


def side_by_side(frame, roi, det_res, cls_tiles, title: str) -> np.ndarray:
    from .det_read import draw
    x0, y0, x1, y1 = roi
    a = draw(frame, det_res)[y0:y1, x0:x1]
    b = frame.copy()
    for t in cls_tiles:
        h = t["size"] / 2
        c, s = math.cos(t["angle"]), math.sin(t["angle"])
        pts = np.array([[-h, -h], [h, -h], [h, h], [-h, h]]) @ np.array([[c, s], [-s, c]]) + [t["x"], t["y"]]
        cv2.polylines(b, [np.round(pts).astype(np.int32)], True, (0, 220, 0), 2)
        lab = f"{t['type']}{t['rot']}"
        cv2.putText(b, lab, (int(t["x"]) - 12, int(t["y"]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(b, lab, (int(t["x"]) - 12, int(t["y"]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    b = b[y0:y1, x0:x1]
    for im, lab in ((a, "detector"), (b, "classical (lattice)")):
        cv2.putText(im, f"{lab}  {title}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return np.hstack([a, np.full((a.shape[0], 8, 3), 255, np.uint8), b])


def eval_robust(det: Detector, cnn, cache: dict, figs: bool, tag: str = "") -> dict:
    out = {}
    # (a) pushed board, game B
    v = Video("b")
    keyb = load_key("b")
    ts = list(np.arange(1470, 1601, 10)) + list(np.arange(1640, 1711, 10))
    rd, rc = [], []
    for t in ts:
        f = v.frame(float(t))
        dres = read_board_det(f, v.roi, det, cnn)
        ct = classical_cached(cache, f"b@{t}", lambda: f, v.roi, PITCH["b"])
        rd.append({"t": float(t), **key_score(det_cells(dres), keyb)})
        rc.append({"t": float(t), **key_score(cls_cells(ct), keyb)})
        if figs and t in (1540, 1680):
            cv2.imwrite(str(FIG / f"det_robust_b_{int(t)}{tag}.jpg"), side_by_side(f, v.roi, dres, ct, f"game B t={int(t)}s"),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
    agg = lambda rows: {k: int(sum(r[k] for r in rows)) for k in ("read", "correct", "wrong_or_not_yet", "phantom_empty_cell")}
    out["a_pushed_board_B"] = {"frames": len(ts), "detector": agg(rd), "classical": agg(rc),
                               "per_frame": {"detector": rd, "classical": rc}}
    # (c) turned 8 deg and scaled 0.9, G and H
    for game in ("g", "h"):
        vv = Video(game)
        recs = frames_of(game)[::4]
        sd, sc = [], []
        for r in recs:
            f0 = vv.frame(r["t"])
            f = transform(f0, vv.roi)
            dres = read_board_det(f, vv.roi, det, cnn)
            ct = classical_cached(cache, f"{game}@{r['t']}@rot8s0.9fill", lambda: f, vv.roi, 0.9 * PITCH[game])
            exp, unsure = expected_at(game, r["t"])
            sd.append(board_score(det_cells(dres), exp, unsure))
            sc.append(board_score(cls_cells(ct), exp, unsure))
            if figs and r is recs[len(recs) * 3 // 4]:
                cv2.imwrite(str(FIG / f"det_robust_rot_{game}{tag}.jpg"), side_by_side(f, vv.roi, dres, ct, f"{game.upper()} t={r['t']:.0f}s, turned 8 deg, x0.9"),
                            [cv2.IMWRITE_JPEG_QUALITY, 80])
        out[f"c_rot8_scale09_{game}"] = {"detector": sum_scores(sd), "classical": sum_scores(sc)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--quick", action="store_true", help="every 3rd frame, no robustness set")
    ap.add_argument("--out", default=str(ROOT / "data" / "runs" / "det_results.json"))
    ap.add_argument("--merge", nargs="+", default=None,
                    help="combine per-variant result files, pick the variant with the best board F1 on game G "
                         "(validation) as models/tile_det.pt, write --out and the comparison figure")
    a = ap.parse_args()
    if a.merge:
        merge(a.merge, a.out)
        return
    models = a.models or [str(ROOT / "models" / "tile_det.pt")] + sorted(str(p) for p in (ROOT / "models" / "variants").glob("tile_det_*.pt"))
    FIG.mkdir(parents=True, exist_ok=True)
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    cnn = get_cnn()
    results = {"models": {}, "notes": __doc__}
    # classical reads of the final frames
    cls_final = {}
    for game in ("g", "h"):
        img, _k = final_frame(game)
        cls_final[game] = classical_cached(cache, f"{game}@final", lambda: img, GAMES[game][1], PITCH[game])
    for mp in models:
        name = Path(mp).stem
        det = Detector(mp)
        t0 = time.time()
        R = {"meta": {k: v for k, v in det.meta.items() if k != "val"}}
        for game in ("g", "h"):
            recs = frames_of(game)
            if a.quick:
                recs = recs[::3]
            R[game] = eval_frames(det, cnn, game, recs)
            fr, img, res = eval_final(det, cnn, game, cls_final[game])
            R[game]["final"] = fr
            from .det_read import draw
            x0, y0, x1, y1 = GAMES[game][1]
            cv2.imwrite(str(FIG / f"det_final_{game}_{name}.jpg"), draw(img, res)[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 85])
            d, c = R[game]["board_det"], R[game]["board_classical"]
            print(f"[{name}] {game}: det P {R[game]['detection']['precision']:.3f} R {R[game]['detection']['recall']:.3f} | "
                  f"recog {R[game]['recognition']['cnn_on_detections']:.3f}/{R[game]['recognition']['with_rules']:.3f} "
                  f"(lattice crops {R[game]['recognition']['cnn_on_lattice_crops']:.3f}) | grid {R[game]['grid']['right_cell']:.3f} | "
                  f"board det P {d['precision']:.3f} R {d['recall']:.3f} ph {d.get('phantom', 0)} vs classical P {c['precision']:.3f} "
                  f"R {c['recall']:.3f} ph {c.get('phantom', 0)} | final {json.dumps({k: (round(v['recall'], 3), round(v['type_rot_acc'], 3), round(v['right_cell'], 3)) for k, v in fr.items() if k in ('detector', 'classical')})}",
                  flush=True)
        if not a.quick:
            R["robust"] = eval_robust(det, cnn, cache, figs=True, tag="_" + name)
            print(f"[{name}] robust: {json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'per_frame'} for k, v in R['robust'].items()}, default=float)[:1500]}", flush=True)
        R["eval_s"] = time.time() - t0
        results["models"][name] = R
        CACHE.write_text(json.dumps(cache))
    save_json(results, a.out, indent=1, default=lambda o: dict(o) if isinstance(o, Counter) else float(o))
    print("wrote", a.out)


def merge(files: list[str], out: str, suffix: str = "") -> None:
    import shutil
    res = {"models": {}, "notes": __doc__}
    for f in files:
        res["models"].update(json.loads(Path(f).read_text())["models"])

    def f1(b):
        return 2 * b["precision"] * b["recall"] / max(b["precision"] + b["recall"], 1e-9)

    def val_score(R):
        b = R["robust"]["a_pushed_board_B"]["detector"]
        parts = {"g_board_f1": f1(R["g"]["board_det"]), "g_turned_f1": f1(R["robust"]["c_rot8_scale09_g"]["detector"]),
                 "b_precision": b["correct"] / max(b["read"], 1)}
        parts["mean"] = float(np.mean(list(parts.values())))
        return parts
    sel = {m: val_score(R) for m, R in res["models"].items() if m.endswith(suffix)}
    best = max(sel, key=lambda m: sel[m]["mean"])
    res["selection"] = {"rule": "mean of board F1 on game G, board F1 on G turned 8 deg and scaled 0.9, and cell precision "
                                "on game B 1470-1710 s (B is not in training); game H not used",
                        "scores": sel, "chosen": best}
    shutil.copy(ROOT / "models" / "variants" / f"{best}.pt", ROOT / "models" / "tile_det.pt")
    shutil.copy(ROOT / "models" / "variants" / f"{best}.json", ROOT / "models" / "tile_det.json")
    res["models"] = {best: res["models"][best], **{m: R for m, R in res["models"].items() if m != best}}
    save_json(res, out, indent=1, default=lambda o: dict(o) if isinstance(o, Counter) else float(o))
    print("chosen", best, json.dumps(sel, indent=1), "->", out)
    figures(res)


def figures(results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = list(results["models"])
    first = results["models"][models[0]]
    groups = [("G board P", "g", "board", "precision"), ("G board R", "g", "board", "recall"),
              ("H board P", "h", "board", "precision"), ("H board R", "h", "board", "recall"),
              ("G hand P", "g", "hand", "precision"), ("H hand P", "h", "hand", "precision")]
    if "robust" in first:
        groups += [("G turned P", "c_rot8_scale09_g", None, "precision"), ("G turned R", "c_rot8_scale09_g", None, "recall"),
                   ("H turned P", "c_rot8_scale09_h", None, "precision"), ("H turned R", "c_rot8_scale09_h", None, "recall")]

    def val(R, game, kind, k, who):
        if kind is None:
            return R["robust"][game]["classical" if who == "cls" else "detector"][k]
        return R[game][f"{kind}_{'classical' if who == 'cls' else 'det'}"][k]
    series = [("classical", lambda gr: val(first, *gr[1:], "cls"))] + \
             [(m, (lambda m: lambda gr: val(results["models"][m], *gr[1:], "det"))(m)) for m in models]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    w = 0.8 / len(series)
    for k, (name, f) in enumerate(series):
        ys = [f(gr) for gr in groups]
        ax.bar(np.arange(len(groups)) + k * w, ys, w, label=name)
    ax.set_xticks(np.arange(len(groups)) + 0.4 - w / 2)
    ax.set_xticklabels([g[0] for g in groups], rotation=20)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("share of cells")
    ax.set_title("Board read vs turn list: precision = right cell+type+rot / cells read, recall = / tiles on table")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "det_compare.png", dpi=120)


if __name__ == "__main__":
    main()
