"""Leave-one-game-out experiments for the meeple pose CNN (blue figures in particular).

    python -m vision.meeple_pose_logo --variant v1 --out data/meeple_pose/logo_v1.json
    python -m vision.meeple_pose_logo --variant v2 --games abc --epochs 3 --seed 1 --out /tmp/logo_v2.json

Variants (fixed before any result was looked at):
  v0  the shipped recipe: old sets (set_<g>.npz: keyed figures still on the board at the end
      of the game, 48 px per tile)
  v1  new real data (set2_<g>.npz: plus figures the rules returned mid-game - standing by the
      table's convention - plus end-key figures on seams, all crops of each figure over time),
      resized to 48 px per tile
  v2  v1 plus MADE blue lying figures: real yellow lying crops of the training games recoloured
      to the measured blue (train_meeple_cnn.to_blue); never used for evaluation
  v3  v1 plus the figure's position in the camera picture as an input (rotated / flipped with
      the crop in augmentation)
  v4  v1 at the stored resolution, 64 px per tile (the footage has about 60 px per tile)

Every fold trains on seven of A-H and is judged on the eighth, per figure: median P(lying)
over its real crops, > 0.7 lying, < 0.3 standing, else unsure.  Game I is never loaded.
The JSON written to --out holds, per held-out game, one row per figure and the made-crop count.
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from .meeple_cnn import CROP, SIDE
from .train_meeple_cnn import BATCH, EVAL_BATCH, POOL_LYING, POOL_STANDING, jitter_pixels, sampling_weights, to_blue

GAMES = "abcdefgh"
NATIVE_SIDE = 64              # v4: stored px per tile (the footage has about 60)
MAX_CROPS_PER_EPOCH = 6000    # crops drawn per epoch (fewer when the training set is smaller)
MADE_GROUP = 40               # made crops are grouped 40 to a pseudo figure for the sampling weights
# A recoloured copy is kept only when it changed this share of its pixels: less means the yellow was
# not found, more that the "figure" was a large yellow area and not one meeple.
MADE_CHANGED_MIN, MADE_CHANGED_MAX = 0.02, 0.16
MADE_CHANGED_PIXEL = 30       # summed BGR difference above which a pixel counts as changed


def build_net(with_position: bool):
    """The shipped net of vision/meeple_cnn.build_net, optionally with the figure's camera
    position (2 numbers) joined to the trunk's features before a small head (variant v3)."""
    import torch
    import torch.nn as nn

    def block(n_in, n_out):
        return nn.Sequential(nn.Conv2d(n_in, n_out, 3, padding=1, bias=False), nn.BatchNorm2d(n_out), nn.ReLU(inplace=True),
                             nn.Conv2d(n_out, n_out, 3, padding=1, bias=False), nn.BatchNorm2d(n_out), nn.ReLU(inplace=True))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = nn.Sequential(block(3, 16), nn.MaxPool2d(2), block(16, 32), nn.MaxPool2d(2), block(32, 48),
                                       nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3))
            self.head = nn.Sequential(nn.Linear(50, 32), nn.ReLU(inplace=True), nn.Linear(32, 2)) if with_position \
                else nn.Linear(48, 2)

        def forward(self, x, position=None):
            features = self.trunk(x)
            return self.head(torch.cat([features, position], 1) if with_position else features)
    return Net()


def load_sets(prefix: str, games: str, side: int) -> dict:
    """Per game, from <prefix>_<game>.npz resized to `side` px per tile: crops X, labels y, figure
    index mid, colour, camera position (offset from the frame centre in half frame heights) and a
    per-figure key '<game>:<cell>:<colour>'.  (vision/train_meeple_cnn.load_games instead pools the
    games into flat arrays for the shipped recipe.)"""
    out = {}
    for game in games:
        data = np.load(f"data/meeple_pose/{prefix}_{game}.npz")
        crops = data["X"]
        if crops.shape[1] != side:
            crops = np.stack([cv2.resize(c, (side, side), interpolation=cv2.INTER_AREA) for c in crops])
        height, width = (data["frame"] if "frame" in data else (1080, 1920))   # the older sets did not store it
        cam = data["cam"].astype(np.float32)
        position = np.stack([(cam[:, 0] - width / 2) / (height / 2), (cam[:, 1] - height / 2) / (height / 2)], 1
                            ).astype(np.float32)
        keys = [json.loads(k) for k in data["keys"]]
        out[game] = dict(X=crops, y=data["y"].astype(np.int64), mid=data["mid"], colour=data["colour"], p=position,
                         key=np.array([f"{game}:{keys[m][0][0]},{keys[m][0][1]}:{keys[m][1]}" for m in data["mid"]]))
    return out


def made_blue(X: np.ndarray, y: np.ndarray, colour: np.ndarray, rng: np.random.Generator) -> list:
    """Recoloured copies of the yellow lying crops (skipped when the yellow area is not one figure)."""
    out = []
    for i in np.nonzero((colour == "yellow") & (y == 1))[0]:
        blue = to_blue(X[i], rng)
        changed = (np.abs(blue.astype(int) - X[i].astype(int)).sum(2) > MADE_CHANGED_PIXEL).mean()
        if MADE_CHANGED_MIN < changed < MADE_CHANGED_MAX:
            out.append(blue)
    return out


def tensors(X: np.ndarray, position: np.ndarray, crop: int):
    """Crops (n, side, side, 3) uint8 BGR -> normalised (n, 3, crop, crop) tensor of the central
    part, and the positions as a tensor.  The same as meeple_cnn.to_tensor_batch, for any side."""
    import torch
    offset = (X.shape[1] - crop) // 2
    x = X[:, offset:offset + crop, offset:offset + crop, ::-1].astype(np.float32) / 255.0
    x = (x - 0.5) / 0.25
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2))), torch.from_numpy(position)


def augment(X: np.ndarray, position: np.ndarray, rng: np.random.Generator):
    """train_meeple_cnn.augment at any crop size (the shift scales with it), which also turns the
    camera-position vector with each crop's rotation and flip.  Returns (crops, positions)."""
    out = np.empty_like(X)
    position_out = position.copy()
    side = X.shape[1]
    for i, im in enumerate(X):
        angle = rng.uniform(0, 360)
        scale = rng.uniform(0.9, 1.1)
        matrix = cv2.getRotationMatrix2D((side / 2, side / 2), angle, scale)
        matrix[:, 2] += rng.uniform(-3, 3, 2) * side / SIDE
        im = cv2.warpAffine(im, matrix, (side, side), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        position_out[i] = (matrix[:, :2] / scale) @ position[i]       # the camera offset turns with the crop
        if rng.random() < 0.5:
            im = im[:, ::-1]
            position_out[i, 0] = -position_out[i, 0]
        out[i] = jitter_pixels(im, rng)
    return out, position_out


def training_set(data: dict, test: str, variant: str, rng: np.random.Generator):
    """Pool the crops of every game but `test` (plus made blue crops for v2).
    Returns X, y, position, per-figure key and the number of made crops."""
    train_games = [g for g in data if g != test]
    X = np.concatenate([data[g]["X"] for g in train_games]); y = np.concatenate([data[g]["y"] for g in train_games])
    position = np.concatenate([data[g]["p"] for g in train_games])
    key = np.concatenate([data[g]["key"] for g in train_games])
    colour = np.concatenate([data[g]["colour"] for g in train_games])
    n_made = 0
    if variant == "v2":
        made = made_blue(X, y, colour, rng)
        n_made = len(made)
        if made:
            X = np.concatenate([X, np.stack(made)]); y = np.concatenate([y, np.ones(len(made), np.int64)])
            position = np.concatenate([position, np.zeros((len(made), 2), np.float32)])
            key = np.concatenate([key, np.array([f"made:{i // MADE_GROUP}" for i in range(len(made))])])
    return X, y, position, key, n_made


def train_net(X, y, position, key, with_position: bool, crop: int, epochs: int, rng: np.random.Generator):
    """Train a net on the pooled crops with the shipped recipe's optimiser, sampling and augmentation."""
    import torch
    net = build_net(with_position)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    steps = epochs * (len(y) // BATCH + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    weights = sampling_weights(key, y)
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        net.train()
        order = rng.choice(len(y), size=min(len(y), MAX_CROPS_PER_EPOCH), p=weights)
        for i in range(0, len(order), BATCH):
            batch = order[i:i + BATCH]
            crops, positions = augment(X[batch], position[batch], rng)
            inputs, position_inputs = tensors(crops, positions, crop)
            loss = loss_fn(net(inputs, position_inputs), torch.from_numpy(y[batch]))
            opt.zero_grad(); loss.backward(); opt.step()
            if sched.last_epoch < steps - 1:      # the one-cycle schedule must not step past its last step
                sched.step()
    return net


def score_figures(net, test_data: dict, crop: int) -> list[dict]:
    """One row per figure of the test game: median P(lying) over its crops and the pooled decision."""
    import torch
    net.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(test_data["y"]), EVAL_BATCH):
            inputs, position_inputs = tensors(test_data["X"][i:i + EVAL_BATCH], test_data["p"][i:i + EVAL_BATCH], crop)
            probs.append(torch.softmax(net(inputs, position_inputs), 1)[:, 1].numpy())
    p = np.concatenate(probs)
    rows = []
    for key in sorted(set(test_data["key"])):
        of_figure = test_data["key"] == key
        median = float(np.median(p[of_figure]))
        label = int(test_data["y"][of_figure][0])
        said = 1 if median > POOL_LYING else 0 if median < POOL_STANDING else None
        rows.append({"key": key, "colour": str(test_data["colour"][of_figure][0]), "y": label, "p": round(median, 3),
                     "n": int(of_figure.sum()), "said": said,
                     "res": "unsure" if said is None else "right" if said == label else "wrong"})
    return rows


def fold(data: dict, test: str, variant: str, epochs: int, seed: int):
    """Train on every game but `test` and judge on it.  Returns (rows per figure, made crops)."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    side = data[test]["X"].shape[1]
    crop = int(round(side * CROP / SIDE))
    X, y, position, key, n_made = training_set(data, test, variant, rng)
    net = train_net(X, y, position, key, variant == "v3", crop, epochs, rng)
    return score_figures(net, data[test], crop), n_made


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", required=True, choices=["v0", "v1", "v2", "v3", "v4"])
    ap.add_argument("--games", default=GAMES, help="letters of the games to use, e.g. abcdefgh")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="JSON file: per game, the rows per figure")
    args = ap.parse_args()
    games = args.games.replace(",", "")
    if "i" in games:
        ap.error("game I is the held-out test game and is never loaded")
    side = NATIVE_SIDE if args.variant == "v4" else SIDE
    train = load_sets("set" if args.variant == "v0" else "set2", games, side)
    evals = load_sets("set2", games, side)     # every variant is judged on the same real figures
    results = {}
    for game in games:
        data = {g: (evals[g] if g == game else train[g]) for g in games}
        rows, n_made = fold(data, game, args.variant, args.epochs, args.seed)
        results[game] = {"rows": rows, "made_blue_crops": n_made}
        counts = {c: [sum(r["res"] == t for r in rows if r["colour"] == c) for t in ("right", "unsure", "wrong")]
                  for c in ("blue", "yellow")}
        print(args.variant, game, counts, "made", n_made, flush=True)
        json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
