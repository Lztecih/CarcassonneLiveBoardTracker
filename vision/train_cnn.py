"""Train the small tile CNN in three variants and pick fusion weights on game A only.

    python -u -m vision.train_cnn --train-game wc2026_final

Variants
    syn        synthetic patches rendered from reference art only (no camera data at all)
    real       game-A camera crops only
    syn_real   both, half of every batch each

Game A is split by PHYSICAL TILE (game cell), never by crop: crops of one tile are
near-duplicates, so a crop-level split would leak.  ~20 % of the cells are held out
and used for (a) choosing the best epoch, (b) the CNN/template fusion weight,
(c) choosing which variant to ship.  Game B is not read here at all.

Outputs: models/variants/<name>.pt, models/tile_cnn.pt + models/tile_cnn.json (the
chosen variant), data/runs/cnn_train.json (curves, split, fusion search).
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .augment import augment, render_synthetic, rot_image, rot_label
from .classify import CANDS
from .cnn_model import TileNet, to_tensor
from .evaluate import shape
from .jsonio import save_json

ROOT = Path(__file__).resolve().parent.parent
TILES_DIR = ROOT / "data" / "tiles"
MODELS = ROOT / "models"
N_SYN_PER = 60          # synthetic patches per candidate per edition
SHAPE_OF = np.array([CANDS.index(shape(*c)) for c in CANDS])
FUSION_CAP = 15.0


def load_game(name: str) -> dict:
    d = np.load(TILES_DIR / name / "crops.npz")
    return {k: d[k] for k in d.files}


def synthetic(seed: int = 0) -> dict:
    path = TILES_DIR / "synthetic" / "crops.npz"
    if path.exists():
        d = np.load(path)
        return {k: d[k] for k in d.files}
    rng = np.random.default_rng(seed)
    patches, labels, eds = [], [], []
    for ed in ("c3", "c2"):
        for k in range(len(CANDS)):
            for _ in range(N_SYN_PER):
                patches.append(render_synthetic(k, ed, rng))
                labels.append(k)
                eds.append(ed)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {"patch": np.stack(patches), "label": np.array(labels, np.int16), "edition": np.array(eds)}
    np.savez_compressed(path, **out)
    return out


def split_cells(data: dict, frac: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list]:
    cells = sorted({tuple(c) for c in data["cell"].tolist()})
    rng = np.random.default_rng(seed)
    val = {cells[i] for i in rng.choice(len(cells), size=int(round(frac * len(cells))), replace=False)}
    is_val = np.array([tuple(c) in val for c in data["cell"].tolist()])
    return np.nonzero(~is_val)[0], np.nonzero(is_val)[0], sorted(val)


class Mix(Dataset):
    """Draws from (patches, labels, weights) sources with given shares; random turn + augmentation."""

    def __init__(self, sources: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]], n: int, occ: int = 0):
        self.sources = sources
        self.n = n
        self.occ = occ                     # realistic / shield-aimed meeple occluders (augment occ=1/2)
        self.p = np.array([s[3] for s in sources], np.float64)
        self.p /= self.p.sum()
        self.rng = None

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        if self.rng is None:
            self.rng = np.random.default_rng(torch.initial_seed() % 2 ** 32)
        rng = self.rng
        patches, labels, w, _ = self.sources[int(rng.choice(len(self.sources), p=self.p))]
        j = int(rng.choice(len(labels), p=w))
        q = int(rng.integers(4))
        y = int(rot_label(int(labels[j]), q))
        img = augment(rot_image(patches[j], q), rng, label=y, occ=self.occ)
        return torch.from_numpy(np.ascontiguousarray(img)), y


def device() -> torch.device:
    # Apple MPS is reported available here, but torch 2.15's MPS kernels abort on this
    # macOS (14.1: "MPSNDArray initWithBuffer... unrecognized selector"), so CPU unless asked.
    import os
    if os.environ.get("CARC_MPS") == "1" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_nll(net: TileNet, patches: np.ndarray, dev: torch.device, bs: int = 512) -> np.ndarray:
    net.eval()
    out = []
    for i in range(0, len(patches), bs):
        x = to_tensor(patches[i:i + bs]).to(dev)
        out.append((-F.log_softmax(net(x), dim=1)).cpu().numpy())
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, len(CANDS)), np.float32)


def accuracy(pred: np.ndarray, label: np.ndarray) -> tuple[float, float]:
    if not len(label):
        return float("nan"), float("nan")
    return float((pred == label).mean()), float((SHAPE_OF[pred] == SHAPE_OF[label]).mean())


def train_variant(name: str, sources, val_patch, val_label, epochs: int, per_epoch: int, seed: int, workers: int,
                  occ: int = 0) -> dict:
    torch.manual_seed(seed)
    torch.set_num_threads(6)
    dev = device()
    net = TileNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=5e-4)
    steps = epochs * (per_epoch // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.15)
    dl = DataLoader(Mix(sources, per_epoch, occ=occ), batch_size=128, num_workers=workers, persistent_workers=workers > 0,
                    drop_last=True)
    best = (-1.0, None, -1)
    curve = []
    for ep in range(epochs):
        net.train()
        t0 = time.time()
        tot = n = 0
        for x, y in dl:
            x = (x.float().permute(0, 3, 1, 2) / 127.5 - 1.0).to(dev)
            y = y.to(dev)
            loss = F.cross_entropy(net(x), y, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(y)
            n += len(y)
        nll = predict_nll(net, val_patch, dev)
        ex, sh = accuracy(nll.argmin(1), val_label)
        curve.append({"epoch": ep + 1, "loss": tot / n, "val_exact": ex, "val_shape": sh})
        print(f"  {name} ep {ep + 1:2d} loss {tot / n:.3f}  A-val exact {ex:.3f} shape {sh:.3f}  ({time.time() - t0:.0f}s)",
              flush=True)
        if ex >= best[0]:
            best = (ex, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, ep + 1)
    net.load_state_dict(best[1])
    return {"net": net.cpu(), "curve": curve, "best_epoch": best[2], "best_val_exact": best[0]}


def fusion_search(cost: np.ndarray, nll: np.ndarray, label: np.ndarray) -> dict:
    """Weight w in  cost_template + w * min(nll, cap)  maximising game-A validation accuracy."""
    grid = [0.0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 250, 500, 1000]
    rows = []
    for w in grid:
        fused = cost + w * np.minimum(nll, FUSION_CAP)
        ex, sh = accuracy(fused.argmin(1), label)
        rows.append({"w": w, "exact": ex, "shape": sh})
    best = max(rows, key=lambda r: (r["exact"], r["shape"], -r["w"]))
    return {"grid": rows, "weight": best["w"], "val_exact": best["exact"], "val_shape": best["shape"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-game", default="wc2026_final")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--per-epoch", type=int, default=5120)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--variants", default="syn,real,syn_real")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report", default="data/runs/cnn_train.json", help="training report (relative to the repo root)")
    ap.add_argument("--no-ship", action="store_true", help="only write models/variants/<name>.pt; leave models/tile_cnn.* alone")
    a = ap.parse_args()

    A = load_game(a.train_game)
    syn = synthetic()
    tr, va, val_cells = split_cells(A, seed=a.seed)
    print(f"game A: {len(A['label'])} crops of {len({tuple(c) for c in A['cell'].tolist()})} tiles; "
          f"train {len(tr)} crops, val {len(va)} crops ({len(val_cells)} tiles); synthetic {len(syn['label'])}", flush=True)
    # each physical tile ~equally represented: weight a crop by 1/sqrt(#crops of its tile)
    cell_key = [tuple(c) for c in A["cell"][tr].tolist()]
    counts = {c: cell_key.count(c) for c in set(cell_key)}
    w_real = np.array([1.0 / np.sqrt(counts[c]) for c in cell_key])
    w_real /= w_real.sum()
    w_syn = np.full(len(syn["label"]), 1.0 / len(syn["label"]))
    real_src = (A["patch"][tr], A["label"][tr], w_real, 1.0)
    syn_src = (syn["patch"], syn["label"], w_syn, 1.0)
    # variant -> (data sources, augment occ level), simplest first: a tie ships the earlier one
    recipes = {"syn": ([syn_src], 0), "real": ([real_src], 0), "syn_real": ([syn_src, real_src], 0),
               "syn_real_occ": ([syn_src, real_src], 1),     # syn_real + realistic / shield-aimed meeples
               "syn_real_occ2": ([syn_src, real_src], 2)}    # ... + figures on the context strips too
    report_path = ROOT / a.report

    MODELS.joinpath("variants").mkdir(parents=True, exist_ok=True)
    report = {"train_game": a.train_game, "split": {"val_cells": [list(c) for c in val_cells], "n_train_crops": int(len(tr)),
              "n_val_crops": int(len(va)), "n_train_tiles": len(counts), "n_val_tiles": len(val_cells)},
              "synthetic": {"n": int(len(syn["label"])), "per_candidate_per_edition": N_SYN_PER, "editions": ["c3", "c2"]},
              "epochs": a.epochs, "per_epoch": a.per_epoch, "device": str(device()), "variants": {}}
    val_patch, val_label, val_cost = A["patch"][va], A["label"][va].astype(int), A["cost"][va]
    tpl_ex, tpl_sh = accuracy(val_cost.argmin(1), val_label)
    report["template_on_val"] = {"exact": tpl_ex, "shape": tpl_sh}
    print(f"template classifier on A-val: exact {tpl_ex:.3f} shape {tpl_sh:.3f}", flush=True)
    for name in a.variants.split(","):
        t0 = time.time()
        sources, occ = recipes[name]
        res = train_variant(name, sources, val_patch, val_label, a.epochs, a.per_epoch, a.seed, a.workers, occ=occ)
        nll = predict_nll(res["net"], val_patch, torch.device("cpu"))
        fus = fusion_search(val_cost, nll, val_label)
        ex, sh = accuracy(nll.argmin(1), val_label)
        meta = {"variant": name, "width": 24, "input": "64x64 BGR uint8, tile + 5/32 tile context each side",
                "classes": [f"{t}{r}" for t, r in CANDS], "fusion_weight": fus["weight"], "fusion_cap": FUSION_CAP,
                "train_game": a.train_game, "best_epoch": res["best_epoch"], "augment_occ": occ}
        torch.save({"state_dict": res["net"].state_dict(), "meta": meta}, MODELS / "variants" / f"{name}.pt")
        report["variants"][name] = {"curve": res["curve"], "best_epoch": res["best_epoch"], "val_exact": ex, "val_shape": sh,
                                    "fusion": fus, "train_s": time.time() - t0}
        print(f"== {name}: A-val CNN exact {ex:.3f} shape {sh:.3f}; fused (w={fus['weight']}) exact {fus['val_exact']:.3f} "
              f"shape {fus['val_shape']:.3f}", flush=True)
        save_json(report, report_path, indent=1)
    # ship the variant whose FUSED accuracy on A-val is best (ties: CNN-alone accuracy, then simpler data)
    order = {n: i for i, n in enumerate(recipes)}
    best = max(report["variants"], key=lambda n: (report["variants"][n]["fusion"]["val_exact"],
                                                  report["variants"][n]["val_exact"], -order[n]))
    if a.no_ship:
        print("best on A-val:", best, "(not shipped: --no-ship)")
        return
    report["shipped"] = best
    save_json(report, report_path, indent=1)
    shutil.copy(MODELS / "variants" / f"{best}.pt", MODELS / "tile_cnn.pt")
    blob = torch.load(MODELS / "tile_cnn.pt", weights_only=False)
    n_params = sum(int(v.numel()) for k, v in blob["state_dict"].items() if "running" not in k and "num_batches" not in k)
    save_json({**blob["meta"], "params": n_params, "selected_by": "fused exact accuracy on game-A held-out tiles",
               "val_cells": report["split"]["val_cells"]}, MODELS / "tile_cnn.json", indent=1)
    print("shipped", best)


if __name__ == "__main__":
    main()
