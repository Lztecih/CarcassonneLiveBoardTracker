"""Train the meeple pose CNN (vision/meeple_cnn.py) on crops of keyed figures, split by game.

    python -m vision.train_meeple_cnn --sets data/meeple_pose --train a,b,c,d,f --val g,h \
        --out models/meeple_cnn.pt

Each set_<game>.npz (made by vision/build_meeple_set.py) holds X (n, SIDE, SIDE, 3) board-frame
crops centred on a keyed figure's blob, y (0 standing, 1 lying), mid (which physical meeple) and
colour.  Frames of one figure are near-duplicates, so games - never frames - are split, and
validation is reported per crop and per meeple (median P(lying) over its crops).  With --out
the weights are saved there, and a .json beside them with the settings and validation numbers.
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from .meeple_cnn import CROP, SIDE, build_net, to_tensor_batch

BATCH = 64                    # crops per optimiser step
EVAL_BATCH = 256              # crops per forward pass when validating
VAL_EVERY = 5                 # epochs between validation lines
POOL_LYING, POOL_STANDING = 0.7, 0.3   # as the tracker pools: median P(lying) above / below = decided

# The detector's yellow test (vision/meeples.py), a little looser for the figure's shaded rim.
YELLOW_HUE = (18, 35)
YELLOW_MIN_SATURATION = 120
YELLOW_MIN_LIGHTNESS = 140
# Target blue in OpenCV Lab, from the real figures of games G and H (median L 84, a 131, b 101; the
# lightness target is set a little darker, 82, and the shading round it kept).
BLUE_L, BLUE_A, BLUE_B = 82, 131, 101


def load_games(sets: str, games: list[str]):
    """Concatenate the crops of the given games: (X, y, mid, colour, game of each crop)."""
    crops, labels, mids, colours, game_of = [], [], [], [], []
    for game in games:
        data = np.load(f"{sets}/set_{game}.npz")
        if len(data["X"]) == 0:
            continue
        crops.append(data["X"]); labels.append(data["y"]); mids.append(data["mid"]); colours.append(data["colour"])
        game_of += [game] * len(data["y"])
    return (np.concatenate(crops), np.concatenate(labels), np.concatenate(mids), np.concatenate(colours),
            np.array(game_of))


def to_blue(im: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A MADE example: the yellow figure in a crop recoloured to the measured blue of the real
    figures (OpenCV Lab median 84,131,101 on G and H; shading kept, compressed)."""
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    mask = ((hsv[..., 0] > YELLOW_HUE[0]) & (hsv[..., 0] < YELLOW_HUE[1]) & (hsv[..., 1] > YELLOW_MIN_SATURATION)
            & (lab[..., 0] > YELLOW_MIN_LIGHTNESS)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return im
    # the figure is the yellow blob at the crop's centre, else the largest one
    mid_y, mid_x = labels.shape[0] // 2, labels.shape[1] // 2
    centre = labels[mid_y - 4:mid_y + 4, mid_x - 4:mid_x + 4]
    ids = centre[centre > 0]
    figure = np.bincount(ids).argmax() if len(ids) else 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    weight = cv2.GaussianBlur((labels == figure).astype(np.float32), (3, 3), 0.7)[..., None]
    lightness = lab[..., 0]
    median_lightness = float(np.median(lightness[labels == figure]))
    target = np.empty_like(lab)
    target[..., 0] = np.clip(BLUE_L + rng.uniform(-8, 8) + (lightness - median_lightness) * rng.uniform(0.4, 0.6), 50, 125)
    target[..., 1] = BLUE_A + rng.uniform(-3, 3) + (lab[..., 1] - 128) * 0.15
    target[..., 2] = BLUE_B + rng.uniform(-4, 4) - (target[..., 0] - BLUE_L) * 0.15
    out = lab * (1 - weight) + target * weight
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def jitter_pixels(im: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light gain / offset, noise and sometimes a blur: the part of the augmentation that does not
    move anything (shared with vision/meeple_pose_logo.py)."""
    pixels = im.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)
    pixels += rng.normal(0, 3, pixels.shape)
    im = np.clip(pixels, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        im = cv2.GaussianBlur(im, (3, 3), rng.uniform(0.3, 1.0))
    return im


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rotation (any angle: pose does not depend on it), flip, small shift / scale, light and blur.

    vision/meeple_pose_logo.augment is the same recipe at any crop size that also turns a
    position vector with the crop; here the crops are always SIDE px and carry no position."""
    out = np.empty_like(x)
    for i, im in enumerate(x):
        angle = rng.uniform(0, 360)
        scale = rng.uniform(0.9, 1.1)
        matrix = cv2.getRotationMatrix2D((SIDE / 2, SIDE / 2), angle, scale)
        matrix[:, 2] += rng.uniform(-3, 3, 2)
        im = cv2.warpAffine(im, matrix, (SIDE, SIDE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if rng.random() < 0.5:
            im = im[:, ::-1]
        out[i] = jitter_pixels(im, rng)
    return out


def sampling_weights(figure_key: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-crop sampling probabilities: every figure weighs the same in total (1 / sqrt of its crop
    count, so many-crop figures still count a little more), and both poses weigh the same."""
    _, inverse, counts = np.unique(figure_key, return_inverse=True, return_counts=True)
    weights = 1.0 / np.sqrt(counts[inverse])
    for pose in (0, 1):
        weights[y == pose] /= weights[y == pose].sum()
    return weights / weights.sum()


def evaluate(net, X, y, mid, colour, game_of) -> dict:
    """Per game: crop accuracy, per-meeple accuracy (median P(lying) of its crops), pooled
    right / unsure / wrong counts as the tracker decides, and the wrongly read meeples."""
    import torch
    net.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), EVAL_BATCH):
            probs.append(torch.softmax(net(to_tensor_batch(X[i:i + EVAL_BATCH])), 1)[:, 1].numpy())
    p = np.concatenate(probs) if probs else np.zeros(0)
    results = {}
    for game in sorted(set(game_of)):
        in_game = game_of == game
        res = {"crops": int(in_game.sum()), "crop_acc": float(((p[in_game] > 0.5) == y[in_game]).mean())}
        mids = sorted(set(mid[in_game]))
        per = []   # per meeple: (label, median P(lying), colour, crops)
        for m in mids:
            of_meeple = in_game & (mid == m)
            per.append((int(y[of_meeple][0]), float(np.median(p[of_meeple])), str(colour[of_meeple][0]),
                        int(of_meeple.sum())))
        res["meeples"] = len(per)
        res["meeple_acc"] = float(np.mean([(pm > 0.5) == label for label, pm, _, _ in per]))
        for name in ("blue", "yellow"):
            of_colour = [(label, pm) for label, pm, c, _ in per if c == name]
            if of_colour:
                res[f"meeple_acc_{name}"] = f"{sum((pm > 0.5) == label for label, pm in of_colour)}/{len(of_colour)}"
        res["pooled_right_unsure_wrong"] = [
            sum((pm > POOL_LYING and label == 1) or (pm < POOL_STANDING and label == 0) for label, pm, _, _ in per),
            sum(POOL_STANDING <= pm <= POOL_LYING for _, pm, _, _ in per),
            sum((pm > POOL_LYING and label == 0) or (pm < POOL_STANDING and label == 1) for label, pm, _, _ in per)]
        res["wrong"] = [(int(m), label, round(pm, 2), c, n) for m, (label, pm, c, n) in zip(mids, per)
                        if (pm > 0.5) != label]
        results[game] = res
    return results


def describe_train_set(y: np.ndarray, mid: np.ndarray, game_of: np.ndarray) -> None:
    """Print the crop and meeple counts of the training set, in total and per game."""
    print(f"train: {len(y)} crops, lying {int(y.sum())}, standing {int((1 - y).sum())}")
    for game in sorted(set(game_of)):
        in_game = game_of == game
        print(f"  {game}: {int(in_game.sum())} crops ({int(y[in_game].sum())} lying), meeples {len(set(mid[in_game]))}"
              f" ({len(set(mid[in_game & (y == 1)]))} lying)")


def save_model(net, path: str, args: argparse.Namespace, y: np.ndarray, val) -> None:
    """Save the weights to `path` and the settings and validation numbers to the .json beside it."""
    import torch
    torch.save(net.state_dict(), path)
    meta = {"input": f"board-frame patch centred on the blob centroid, 1 tile = {SIDE} px, central {CROP} px, RGB",
            "output": "softmax [standing, lying]", "train_games": args.train, "val_games": args.val,
            "train_crops": int(len(y)), "train_lying": int(y.sum()), "epochs": args.epochs, "seed": args.seed,
            "val": val}
    with open(path.replace(".pt", ".json"), "w") as fh:
        json.dump(meta, fh, indent=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sets", default="data/meeple_pose")
    ap.add_argument("--train", default="a,b,c,d,f")
    ap.add_argument("--val", default="g,h")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="weights file (.pt); a .json with the settings goes beside it")
    args = ap.parse_args()
    import torch
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train_x, train_y, train_mid, _, train_game = load_games(args.sets, args.train.split(","))
    val = load_games(args.sets, args.val.split(",")) if args.val else None
    describe_train_set(train_y, train_mid, train_game)
    net = build_net()
    print("parameters", sum(p.numel() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=args.epochs * (len(train_y) // BATCH + 1))
    figure_key = np.array([f"{g}:{m}" for g, m in zip(train_game, train_mid)])
    weights = sampling_weights(figure_key, train_y)
    loss_fn = torch.nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        net.train()
        order = rng.choice(len(train_y), size=len(train_y), p=weights)
        total = 0.0
        for i in range(0, len(order), BATCH):
            batch = order[i:i + BATCH]
            inputs = to_tensor_batch(augment(train_x[batch], rng))
            targets = torch.from_numpy(train_y[batch].astype(np.int64))
            loss = loss_fn(net(inputs), targets)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += loss.item() * len(batch)
        msg = f"epoch {epoch + 1:2d} loss {total / len(order):.3f}"
        if val is not None and (epoch + 1) % VAL_EVERY == 0:
            res = evaluate(net, val[0], val[1], val[2], val[3], val[4])
            msg += "  " + "  ".join(f"{g}: crop {r['crop_acc']:.3f} meeple {r['meeple_acc']:.3f}" for g, r in res.items())
        print(msg, flush=True)
    val_results = None
    if val is not None:
        val_results = evaluate(net, val[0], val[1], val[2], val[3], val[4])
        print(json.dumps(val_results, indent=1))
    if args.out:
        save_model(net, args.out, args, train_y, val_results)


if __name__ == "__main__":
    main()
