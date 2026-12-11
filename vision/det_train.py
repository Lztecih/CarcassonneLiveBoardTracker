"""Train the tile detector (vision/det_model.py) on data/det/ (built by vision.det_dataset).

    python -u -m vision.det_train --sources real --minutes 8     # run again to resume; stops after --total-iters
    python -u -m vision.det_train --sources real --finish        # -> models/variants/tile_det_real.pt + curves
    (--sources synth | both: synthetic boards from vision.det_synth, alone or mixed half and half)
    The best of the three variants on game G is copied to models/tile_det.pt (see det_eval).
    For tables like game K's it was then trained on from its own weights with the --wide boards
    too (--synth: the synthetic folders; --keep last: its last step, not the one best on G alone):
    python -u -m vision.det_train --sources both --synth synth synth2 --tag _v4 \
        --init models/variants/tile_det_both_v2.pt --lr 5e-4 --total-iters 4000
    python -u -m vision.det_train --sources both --tag _v4 --finish --keep last

Train games A, C, D, E; validation G (model selection only); game H is never read here.
Each sample: a 256x256 crop of a half-resolution play-area frame, mostly centred near a
labelled tile, through a random similarity transform (rotation +-10 deg, scale +-15 %),
colour / brightness / contrast jitter, blur, noise, and synthetic skin-coloured occluders
(arms and hands).  Loss (CenterNet): penalty-reduced focal loss on the centre heatmap,
L1 on the sub-cell offset, on (cos 4θ, sin 4θ) and on log size at the labelled centres.
Pixels that are neither cloth nor inside a verified tile (and the occluders) have weight 0.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .det_common import DET_DIR, ROOT, SPLIT
from .det_dataset import masks
from .det_model import SIZE_REF, STRIDE, TileDet, decode, n_params, to_input
from .jsonio import save_json

CROP = 256
OUT = CROP // STRIDE
CKPT_DIR = DET_DIR / "ckpt"


def half_image(game: str, rec: dict) -> np.ndarray:
    """Half-resolution play-area frame (cached as data/det/<game>/half/<t>.jpg)."""
    p = DET_DIR / game / rec["frame"].replace("frames/", "half/")
    img = cv2.imread(str(p)) if p.exists() else None
    if img is None:
        full = cv2.imread(str(DET_DIR / game / rec["frame"]))
        img = cv2.resize(full, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        p.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return img


def load_frames(games: list[str]) -> list[tuple[str, dict]]:
    assert "h" not in games and "i" not in games
    out = []
    for g in games:
        d = json.loads((DET_DIR / g / "labels.json").read_text())
        out += [(g, r) for r in d["frames"] if "skip" not in r and r["tiles"]]
    return out


def half_tiles(rec: dict) -> list[dict]:
    return [{"x": t["x"] / 2, "y": t["y"] / 2, "angle": t["angle"], "size": t["size"] / 2} for t in rec["tiles"]]


def frame_masks(game: str, rec: dict, shape, img: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(background, ignore) at half resolution; with the half image, off-board objects are explicit negatives."""
    cloth = cv2.imread(str(DET_DIR / game / rec["cloth"]), cv2.IMREAD_GRAYSCALE)
    if cloth.shape != shape:
        cloth = cv2.resize(cloth, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return masks(cloth, rec["tiles"], img=img)


# --------------------------------------------------------------------------- augmentation
def add_occluders(img: np.ndarray, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """Draw 1-2 skin-coloured arms/hands; return their mask."""
    H, W = img.shape[:2]
    occ = np.zeros((H, W), np.uint8)
    for _ in range(rng.integers(1, 3)):
        side = rng.integers(4)
        e = rng.uniform(0, W)
        e2 = rng.uniform(0, H)
        start = [(e, -20), (W + 20, e2), (e, H + 20), (-20, e2)][side]
        tip = np.array([rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H])
        arm_w = rng.uniform(25, 45) * scale
        m = np.zeros((H, W), np.uint8)
        cv2.line(m, tuple(int(v) for v in start), tuple(int(v) for v in tip), 1, int(arm_w))
        ang = math.degrees(math.atan2(tip[1] - start[1], tip[0] - start[0]))
        cv2.ellipse(m, tuple(int(v) for v in tip), (int(arm_w * 0.9), int(arm_w * 0.6)), ang, 0, 360, 1, -1)
        for _f in range(rng.integers(0, 4)):                          # fingers
            fa = math.radians(ang + rng.uniform(-40, 40))
            L = rng.uniform(15, 30) * scale
            p2 = tip + L * np.array([math.cos(fa), math.sin(fa)])
            cv2.line(m, tuple(int(v) for v in tip), tuple(int(v) for v in p2), 1, int(rng.uniform(5, 9) * scale))
        base = np.array([rng.uniform(90, 160), rng.uniform(120, 185), rng.uniform(170, 240)])   # BGR skin
        if rng.random() < 0.25:
            base = rng.uniform(30, 220, 3)                                                       # a sleeve
        shade = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 6 * scale) * 25
        col = np.clip(base[None, None] + shade[..., None], 0, 255)
        mm = m.astype(bool)
        img[mm] = col[mm].astype(np.uint8)
        occ |= m
    return occ


def photometric(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = img.astype(np.float32)
    x = x * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20)                       # brightness
    mean = x.mean()
    x = (x - mean) * rng.uniform(0.75, 1.3) + mean                                # contrast
    x = x * rng.uniform(0.9, 1.1, 3)[None, None]                                  # colour balance
    x = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:                                                        # saturation / hue
        hsv = cv2.cvtColor(x, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + rng.integers(-4, 5)) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.75, 1.25), 0, 255)
        x = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.35:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 1.3))
    if rng.random() < 0.3:
        x = np.clip(x + rng.normal(0, rng.uniform(2, 6), x.shape), 0, 255).astype(np.uint8)
    return x


def make_targets(tiles: list[dict], ignore: np.ndarray) -> dict[str, np.ndarray]:
    """Tiles (crop pixels) + crop ignore mask -> heat, weights and regression targets at stride 4."""
    heat = np.zeros((OUT, OUT), np.float32)
    neg_w = (cv2.resize(ignore.astype(np.float32), (OUT, OUT), interpolation=cv2.INTER_AREA) < 0.5).astype(np.float32)
    reg = np.zeros((5, OUT, OUT), np.float32)        # offx, offy, cos4, sin4, logsize
    reg_m = np.zeros((OUT, OUT), np.float32)
    yy, xx = np.mgrid[0:OUT, 0:OUT].astype(np.float32)
    for t in tiles:
        cx, cy = t["x"] / STRIDE, t["y"] / STRIDE
        u, v = int(math.floor(cx)), int(math.floor(cy))
        if not (0 <= u < OUT and 0 <= v < OUT):
            continue
        sig = max(0.7, t["size"] / STRIDE / 8)
        g = np.exp(-((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2) / (2 * sig * sig))
        heat = np.maximum(heat, g)
        heat[v, u] = 1.0
        reg[:, v, u] = [cx - u, cy - v, math.cos(4 * t["angle"]), math.sin(4 * t["angle"]), math.log(t["size"] / SIZE_REF)]
        reg_m[v, u] = 1.0
        neg_w[v, u] = 1.0
    f = np.float32
    return {"heat": heat[None].astype(f), "neg_w": neg_w[None].astype(f), "reg": reg.astype(f), "reg_m": reg_m[None].astype(f)}


class DetSet(Dataset):
    def __init__(self, frames: list[tuple[str, dict]], n: int, seed: int = 0, augment: bool = True, negatives: bool = True):
        self.frames, self.n, self.seed, self.augment, self.negatives = frames, n, seed, augment, negatives
        self.epoch = 0
        # real and synthetic frames are drawn half and half when both are present
        syn = np.array([g.startswith("synth") for g, _ in frames])
        w = np.ones(len(frames))
        if syn.any() and (~syn).any():
            w[syn] = 0.5 / syn.sum()
            w[~syn] = 0.5 / (~syn).sum()
        self.cum = np.cumsum(w / w.sum())

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        rng = np.random.default_rng((self.seed, self.epoch, idx))
        g, rec = self.frames[min(int(np.searchsorted(self.cum, rng.random())), len(self.frames) - 1)]
        img = half_image(g, rec)
        H, W = img.shape[:2]
        bg, ign = frame_masks(g, rec, (H, W), img if self.negatives else None)
        tiles = half_tiles(rec)
        if rng.random() < 0.8:
            t = tiles[rng.integers(len(tiles))]
            c = np.array([t["x"], t["y"]]) + rng.uniform(-90, 90, 2)
        else:
            c = np.array([rng.uniform(0, W), rng.uniform(0, H)])
        phi = rng.uniform(-10, 10) if self.augment else 0.0
        s = rng.uniform(0.85, 1.15) if self.augment else 1.0
        A = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), phi, s)
        A[:, 2] += np.array([CROP / 2, CROP / 2]) - c
        crop = cv2.warpAffine(img, A, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(90, 90, 90))
        valid = cv2.warpAffine(np.ones((H, W), np.uint8), A, (CROP, CROP), flags=cv2.INTER_NEAREST)
        ig = cv2.warpAffine(ign, A, (CROP, CROP), flags=cv2.INTER_NEAREST) | (1 - valid)
        rot = math.atan2(A[1, 0], A[0, 0])
        out_t = []
        for t in tiles:
            x, y = A @ np.array([t["x"], t["y"], 1.0])
            out_t.append({"x": x, "y": y, "angle": t["angle"] + rot, "size": t["size"] * s})
        if self.augment:
            if rng.random() < 0.5:
                occ = add_occluders(crop, rng)
                occ = cv2.dilate(occ, np.ones((7, 7), np.uint8))
                ig |= occ
                out_t = [t for t in out_t if not (0 <= int(t["x"]) < CROP and 0 <= int(t["y"]) < CROP and occ[int(t["y"]), int(t["x"])])]
            crop = photometric(crop, rng)
        out_t = [t for t in out_t if 0 <= int(t["y"]) < CROP and 0 <= int(t["x"]) < CROP and not ig[int(t["y"]), int(t["x"])]]
        tg = make_targets(out_t, ig)
        x = to_input(crop)[0]
        return x, {k: torch.from_numpy(v) for k, v in tg.items()}


def det_loss(out: dict, tg: dict) -> tuple[torch.Tensor, dict]:
    p = torch.sigmoid(out["heat"]).clamp(1e-4, 1 - 1e-4)
    y = tg["heat"]
    pos = (y == 1).float()
    neg = (1 - pos) * tg["neg_w"]
    npos = pos.sum().clamp(min=1)
    l_pos = -(pos * (1 - p) ** 2 * torch.log(p)).sum() / npos
    l_neg = -(neg * (1 - y) ** 4 * p ** 2 * torch.log(1 - p)).sum() / npos
    m = tg["reg_m"]
    nm = m.sum().clamp(min=1)
    l_off = (torch.abs(out["off"] - tg["reg"][:, 0:2]) * m).sum() / nm
    l_ang = (torch.abs(out["ang"] - tg["reg"][:, 2:4]) * m).sum() / nm
    l_size = (torch.abs(out["size"] - tg["reg"][:, 4:5]) * m).sum() / nm
    loss = l_pos + l_neg + l_off + l_ang + 0.5 * l_size
    return loss, {"heat": float(l_pos + l_neg), "off": float(l_off), "ang": float(l_ang), "size": float(l_size)}


# --------------------------------------------------------------------------- evaluation helpers
def match(dets: list[dict], tiles: list[dict], ignore: np.ndarray | None, tol: float = 0.25) -> dict:
    """Greedy matching of detections to labelled centres within tol * tile size.

    Unmatched detections whose centre lies in an ignore region count neither way.
    """
    used, pairs = set(), []
    order = sorted(range(len(dets)), key=lambda i: -dets[i]["score"])
    for i in order:
        d = dets[i]
        best, bd = None, 1e9
        for j, t in enumerate(tiles):
            if j in used:
                continue
            dd = math.hypot(d["x"] - t["x"], d["y"] - t["y"])
            if dd < tol * t["size"] and dd < bd:
                best, bd = j, dd
        if best is not None:
            used.add(best)
            pairs.append((i, best, bd))
    matched = {i for i, _, _ in pairs}
    fp = 0
    for i, d in enumerate(dets):
        if i in matched:
            continue
        if ignore is not None:
            yy, xx = int(round(d["y"])), int(round(d["x"]))
            if 0 <= yy < ignore.shape[0] and 0 <= xx < ignore.shape[1] and ignore[yy, xx]:
                continue
        fp += 1
    return {"tp": len(pairs), "fp": fp, "fn": len(tiles) - len(pairs), "pairs": pairs}


@torch.no_grad()
def validate(net, frames: list[tuple[str, dict]], dev, thresh: float = 0.3) -> dict:
    net.eval()
    tp = fp = fn = 0
    aerr, perr = [], []
    for g, rec in frames:
        img = half_image(g, rec)
        H, W = img.shape[:2]
        ph, pw = (-H) % 16, (-W) % 16
        out = net(to_input(np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="edge")).to(dev))
        dets = [d for d in decode(out, thresh)[0] if d["x"] < W and d["y"] < H]
        _, ign = frame_masks(g, rec, (H, W), img)
        tiles = half_tiles(rec)
        m = match(dets, tiles, ign)
        tp, fp, fn = tp + m["tp"], fp + m["fp"], fn + m["fn"]
        for i, j, d in m["pairs"]:
            perr.append(d)
            da = (dets[i]["angle"] - tiles[j]["angle"] + math.pi / 4) % (math.pi / 2) - math.pi / 4
            aerr.append(abs(math.degrees(da)))
    net.train()
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": P, "recall": R, "f1": 2 * P * R / max(P + R, 1e-9), "tp": tp, "fp": fp, "fn": fn,
            "pos_err_px_half": float(np.mean(perr)) if perr else None, "angle_err_deg": float(np.mean(aerr)) if aerr else None}


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=8.0, help="stop (after a checkpoint) once this much wall time is used")
    ap.add_argument("--total-iters", type=int, default=12000)
    ap.add_argument("--iters-per-epoch", type=int, default=500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sources", default="real", choices=["real", "synth", "both"])
    ap.add_argument("--synth", nargs="+", default=["synth"], help="synthetic folders under data/det/")
    ap.add_argument("--finish", action="store_true", help="write models/variants/tile_det_<sources><tag>.pt and its curves")
    ap.add_argument("--tag", default="", help="suffix for the variant name (e.g. _v2)")
    ap.add_argument("--no-negatives", action="store_true", help="v1 behaviour: off-board objects are ignore, not background")
    ap.add_argument("--init", default=None, help="start from these weights (a model file) instead of from scratch")
    ap.add_argument("--keep", default="best", choices=["best", "last"],
                    help="--finish writes the step best on game G (default) or the last step")
    a = ap.parse_args()
    torch.manual_seed(0)
    ck = CKPT_DIR / (a.sources + a.tag)
    ck.mkdir(parents=True, exist_ok=True)
    last, best_p = ck / "last.pt", ck / "best.pt"
    if a.finish:
        finish(best_p, last, a.sources + a.tag, a.keep)
        return
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train = load_frames({"real": SPLIT["train"], "synth": a.synth, "both": SPLIT["train"] + a.synth}[a.sources])
    val = load_frames(SPLIT["val"])[::2]
    net = TileDet(a.width).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.total_iters, pct_start=0.05)
    state = {"it": 0, "epoch": 0, "curve": [], "best_f1": -1.0, "train_s": 0.0}
    if a.init and not last.exists():
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["state_dict"])
        print(f"starting from {a.init}")
    if last.exists():
        blob = torch.load(last, map_location="cpu", weights_only=False)
        net.load_state_dict(blob["state_dict"])
        opt.load_state_dict(blob["opt"])
        sched.load_state_dict(blob["sched"])
        state = blob["state"]
        print(f"resumed at iter {state['it']} (epoch {state['epoch']}, {state['train_s'] / 60:.1f} min trained)")
    print(f"train frames {len(train)} ({sum(len(r['tiles']) for _, r in train)} tile labels), val frames {len(val)}; "
          f"params {n_params(net)}; device {dev}", flush=True)
    ds = DetSet(train, a.iters_per_epoch * a.batch, negatives=not a.no_negatives)
    t_start = time.time()
    net.train()
    while state["it"] < a.total_iters and time.time() - t_start < a.minutes * 60:
        ds.epoch = state["epoch"]
        dl = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.workers, persistent_workers=False)
        t_ep = time.time()
        agg, n = {}, 0
        for x, tg in dl:
            if state["it"] >= a.total_iters:
                break
            x = x.to(dev)
            tg = {k: v.to(dev) for k, v in tg.items()}
            out = net(x)
            loss, parts = det_loss(out, tg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            state["it"] += 1
            n += 1
            for k, v in {"loss": float(loss), **parts}.items():
                agg[k] = agg.get(k, 0.0) + v
        state["epoch"] += 1
        state["train_s"] += time.time() - t_ep
        v = validate(net, val, dev)
        row = {"epoch": state["epoch"], "iter": state["it"], **{k: v_ / max(n, 1) for k, v_ in agg.items()},
               **{f"val_{k}": v_ for k, v_ in v.items()}, "lr": sched.get_last_lr()[0], "train_min": state["train_s"] / 60}
        state["curve"].append(row)
        print(f"ep {row['epoch']:2d} it {row['iter']:5d} loss {row['loss']:.3f} (heat {row['heat']:.3f} off {row['off']:.3f} "
              f"ang {row['ang']:.3f} size {row['size']:.3f})  G-val P {v['precision']:.3f} R {v['recall']:.3f} "
              f"F1 {v['f1']:.3f} pos {v['pos_err_px_half']} ang {v['angle_err_deg']}  [{state['train_s'] / 60:.1f} min]",
              flush=True)
        meta = {"width": a.width, "stride": STRIDE, "input": "half-resolution play area, BGR->RGB [-1,1]",
                "sources": a.sources, "train_games": SPLIT["train"] if a.sources != "synth" else [],
                "synthetic": a.sources != "real", "val_games": SPLIT["val"], "explicit_negatives": not a.no_negatives}
        if a.sources != "real":
            meta["synth_sets"] = a.synth
        if a.init:
            meta["init"] = a.init
        blob = {"state_dict": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "state": state, "meta": meta}
        torch.save(blob, last)
        if v["f1"] > state["best_f1"]:
            state["best_f1"] = v["f1"]
            torch.save({"state_dict": net.state_dict(), "meta": {**meta, "epoch": state["epoch"], "val": v}}, best_p)
            torch.save(blob, last)
    print("stopped at iter", state["it"], "of", a.total_iters)


def finish(best_p: Path, last: Path, sources: str, keep: str = "best") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blob = torch.load(best_p, map_location="cpu", weights_only=False)
    lb = torch.load(last, map_location="cpu", weights_only=False)
    st = lb["state"]
    if keep == "last":                                     # the last step, not the one best on G alone
        blob = {"state_dict": lb["state_dict"], "meta": dict(lb["meta"], epoch=st["epoch"], kept="last")}
    blob["meta"].update({"train_minutes": st["train_s"] / 60, "iters": st["it"], "params": n_params(TileDet(blob["meta"]["width"]))})
    vd = ROOT / "models" / "variants"
    vd.mkdir(parents=True, exist_ok=True)
    torch.save(blob, vd / f"tile_det_{sources}.pt")
    save_json({"meta": blob["meta"], "curve": st["curve"]}, vd / f"tile_det_{sources}.json", indent=1, default=float)
    c = st["curve"]
    ep = [r["epoch"] for r in c]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k in ("loss", "heat", "off", "ang", "size"):
        ax[0].plot(ep, [r[k] for r in c], label=k)
    ax[0].set_yscale("log"); ax[0].set_xlabel("epoch (500 iterations x 16 crops)"); ax[0].set_title(f"training loss ({sources})")
    ax[0].legend()
    for k in ("precision", "recall", "f1"):
        ax[1].plot(ep, [r[f"val_{k}"] for r in c], label=k)
    ax[1].set_ylim(0.5, 1.0); ax[1].set_xlabel("epoch"); ax[1].set_title("validation, game G (centres within 1/4 tile)")
    ax[1].axvline(blob["meta"]["epoch"], color="grey", ls=":", label="kept")
    ax[1].legend()
    fig.tight_layout()
    (ROOT / "docs" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "docs" / "figures" / f"det_training_{sources}.png", dpi=120)
    print(json.dumps(blob["meta"], indent=1, default=float))


if __name__ == "__main__":
    main()
