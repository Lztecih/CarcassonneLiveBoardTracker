"""Score tile-CNN variants on held-out games, crop by crop, against the template classifier.

    python -u -m vision.eval_games --variants syn_real,syn_real_occ2 --tag occ2
    python -u -m vision.eval_games --variants syn_real,syn_real_occ2 --weight syn_real_occ2=75 --tag occ2_w75 \
                                   --watch wc2026_semi:0,1

Crops, their tracker labels and template costs come from data/tiles/<game>/crops.npz.  Where
a hand key is known (KEYS, or --key) the labels are taken from it instead: the key is
matched to the harvest by the cell offset that agrees on most tiles, and crops of cells
the key does not hold are dropped.  A variant is models/variants/<name>.pt; fused =
cost + w * min(nll, cap), w as chosen on game-A held-out tiles when it was trained (stored
in the model) unless --weight overrides it.

Writes data/runs/cnn_<tag>_<game>.json (rows: accuracy, macro P / R / F1, wrong crops,
shield-twin and per-tile counts) and data/runs/cnn_<tag>_<game>_preds.npz; refuses to
overwrite either.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .classify import CAND_INDEX, CANDS
from .cnn_model import CnnScorer
from .eval_cnn import SHIELDED, load
from .templates import UNIQUE_ROTS

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data" / "runs"
GAMES = ["wc2026_semi", "wc2026_g", "wc2026_h", "wc2026_i"]
# hand keys in the harvest's cell coordinates.  (wc2026_semi's key is in other coordinates -
# no offset matches a single tile - so its harvest labels are used.)
KEYS = {g: f"data/gt/{g}_final.json" for g in ("wc2026_g", "wc2026_h", "wc2026_i")}
TYPE_OF = np.array([t for t, _ in CANDS])
TWIN_TYPES = list("MNOPQRSTFG")
CHUNK = 2000                                      # crops per CNN call


def keyed_labels(data: dict, key_path: Path) -> tuple[np.ndarray, dict]:
    """Labels from a hand key for each crop (-1: cell not in the key), and how the key was matched."""
    label = data["label"].astype(int)
    key = {(t["i"], t["j"]): CAND_INDEX[(t["type"], t["rot"] % UNIQUE_ROTS[t["type"]])]
           for t in json.loads(key_path.read_text())["cells"]}
    cells = [tuple(c) for c in data["cell"].tolist()]
    tiles = sorted(set(cells))
    harvest = {c: int(label[cells.index(c)]) for c in tiles}
    agree, dx, dy = max((sum(key.get((c[0] + dx, c[1] + dy)) == harvest[c] for c in tiles), dx, dy)
                        for dx in range(-6, 7) for dy in range(-6, 7))
    if 2 * agree < len(tiles):
        raise SystemExit(f"{key_path}: agrees with the harvest on only {agree}/{len(tiles)} tiles at best")
    moved = {c: (c[0] + dx, c[1] + dy) for c in tiles}
    info = {"offset": [dx, dy], "tiles_harvested": len(tiles), "tiles_in_key": len(key), "tiles_agree": agree,
            "tiles_not_in_key": sum(moved[c] not in key for c in tiles),
            "tiles_relabelled": [[list(c), "%s%d" % CANDS[harvest[c]], "%s%d" % CANDS[key[moved[c]]]]
                                 for c in tiles if moved[c] in key and key[moved[c]] != harvest[c]]}
    return np.array([key.get(moved[c], -1) for c in cells]), info


def prf(pred: np.ndarray, label: np.ndarray) -> tuple[float, float, float]:
    """Macro precision, recall and F1 (%) over the classes present in label."""
    P, R, F = [], [], []
    for c in np.unique(label):
        tp = int(((pred == c) & (label == c)).sum())
        fp = int(((pred == c) & (label != c)).sum())
        fn = int(((pred != c) & (label == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        P.append(p)
        R.append(r)
        F.append(2 * p * r / (p + r) if p + r else 0.0)
    return 100 * float(np.mean(P)), 100 * float(np.mean(R)), 100 * float(np.mean(F))


def row(pred: np.ndarray, label: np.ndarray, cells: np.ndarray) -> dict:
    """One method's scores: per crop, on shield twins (shielded read as plain or back), per tile (majority)."""
    acc = 100 * float((pred == label).mean())
    P, R, F = prf(pred, label)
    twin = np.isin(TYPE_OF[label], TWIN_TYPES)
    wrong_shield = int((np.isin(TYPE_OF[pred[twin]], list(SHIELDED)) != np.isin(TYPE_OF[label[twin]], list(SHIELDED))).sum())
    by = {}
    for i, c in enumerate(map(tuple, cells.tolist())):
        by.setdefault(c, []).append(i)
    maj_ok = 0
    for ii in by.values():
        v, n = np.unique(pred[ii], return_counts=True)
        maj_ok += int(v[n.argmax()] == label[ii[0]])
    return {"accuracy": round(acc, 2), "precision": round(P, 2), "recall": round(R, 2), "f1": round(F, 2),
            "wrong": int((pred != label).sum()), "twin_crops": int(twin.sum()), "wrong_shield": wrong_shield,
            "tiles": len(by), "tiles_majority_ok": maj_ok}


def score_game(game: str, scorers: dict, key: str | None) -> tuple[dict, dict]:
    """(report, arrays for the _preds.npz) of every variant on one game."""
    d = load(game)
    label, info = d["label"].astype(int), {}
    if key:
        label, info = keyed_labels(d, ROOT / key)
    keep = label >= 0
    label, cells, cost, patch = label[keep], d["cell"][keep], d["cost"][keep], d["patch"][keep]
    preds = {"template": cost.argmin(1)}
    for name, s in scorers.items():
        nll = np.concatenate([s.nll(patch[i:i + CHUNK]) for i in range(0, len(patch), CHUNK)])
        preds[name] = nll.argmin(1)
        preds["fused_" + name] = (cost + s.weight * np.minimum(nll, s.cap)).argmin(1)
    out = {"game": game, "key": key, **info, "crops": int(len(label)), "classes": int(len(np.unique(label))),
           "fusion_weight": {n: s.weight for n, s in scorers.items()},
           "rows": {k: row(p, label, cells) for k, p in preds.items()}}
    return out, {"label": label, "cell": cells, "first": d["first"][keep], **preds}


def parse_weights(text: str | None, names: list[str]) -> dict:
    """"75" (every variant) or "name=75,name2=250" -> {name: weight}."""
    if not text:
        return {}
    if "=" not in text:
        return {n: float(text) for n in names}
    return {k: float(v) for k, v in (kv.split("=") for kv in text.split(","))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="syn_real", help="models/variants/<name>.pt, comma-separated")
    ap.add_argument("--games", default=",".join(GAMES))
    ap.add_argument("--tag", required=True, help="output: data/runs/cnn_<tag>_<game>.json / _preds.npz")
    ap.add_argument("--weight", default=None, help="fusion weight for every variant (75) or per variant (name=75,...)")
    ap.add_argument("--key", action="append", default=[], help="game=path of its hand key (relative to the repo root), "
                                                               "or game=none; repeatable (default: KEYS)")
    ap.add_argument("--watch", action="append", default=[], help="game:x,y - also count the crops of this cell; repeatable")
    a = ap.parse_args()
    names = a.variants.split(",")
    games = a.games.split(",")
    keys = {**KEYS, **dict(kv.split("=", 1) for kv in a.key)}
    watch = {}
    for w in a.watch:
        g, xy = w.split(":")
        watch.setdefault(g, []).append(tuple(int(v) for v in xy.split(",")))
    for game in games:
        for f in (RUNS / f"cnn_{a.tag}_{game}.json", RUNS / f"cnn_{a.tag}_{game}_preds.npz"):
            if f.exists():
                raise SystemExit(f"exists: {f.relative_to(ROOT)} (pick another --tag)")
    scorers = {n: CnnScorer(ROOT / "models" / "variants" / f"{n}.pt", threads=4) for n in names}
    for n, w in parse_weights(a.weight, names).items():
        scorers[n].weight = w
    for n, s in scorers.items():
        print(f"{n}: fusion weight {s.weight} cap {s.cap}", flush=True)
    for game in games:
        key = keys.get(game)
        out, arrays = score_game(game, scorers, None if key in (None, "none") else key)
        for k, r in out["rows"].items():
            print(f"{game:12s} {k:24s} acc {r['accuracy']:6.2f} wrong {r['wrong']:6d}  shield {r['wrong_shield']:5d}  "
                  f"tiles {r['tiles_majority_ok']}/{r['tiles']}", flush=True)
        for x, y in watch.get(game, []):
            m = (arrays["cell"][:, 0] == x) & (arrays["cell"][:, 1] == y)
            out[f"cell_{x}_{y}"] = {k: f"{int((arrays[k][m] == arrays['label'][m]).sum())}/{int(m.sum())}"
                                    for k in out["rows"]}
            print(f"  cell ({x},{y}):", out[f"cell_{x}_{y}"], flush=True)
        np.savez_compressed(RUNS / f"cnn_{a.tag}_{game}_preds.npz", **arrays)
        (RUNS / f"cnn_{a.tag}_{game}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
