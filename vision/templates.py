"""Reference tile art -> templates aligned with carcassonne/tiles.json.

The reference images are drawn in "rulebook" orientation, which for a few tile types
is rotated relative to the rot-0 definition in tiles.json.  We read the edge types
straight off the art (green = field, white stripe in the middle = road, anything
else = city) and rotate each image until its edges equal the definition, so that
"template rot r" always means "tiles.json definition turned r times clockwise".
"""
from __future__ import annotations

import json
from functools import lru_cache, cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REF_DIR = ROOT / "data" / "reference"
TILES = json.loads((ROOT / "carcassonne" / "tiles.json").read_text())["tiles"]
TYPES = sorted(TILES)

# How many distinct orientations each type has.
UNIQUE_ROTS = {t: (1 if t in "BCX" else 2 if t in "FGHU" else 4) for t in TYPES}


def canon(t: str, r: int) -> tuple[str, int]:
    """(type, rot) with the rotation folded by the tile's symmetry: equal tiles give equal labels."""
    return t, int(r) % UNIQUE_ROTS[t]


def read_edges(img_bgr: np.ndarray) -> str:
    """Edge signature (N,E,S,W) read from a clean reference image."""
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    green = (hsv[..., 0] > 28) & (hsv[..., 0] < 62) & (hsv[..., 1] > 70)
    white = (hsv[..., 1] < 75) & (hsv[..., 2] > 150)
    d = max(3, int(0.08 * h))          # strip depth
    o = max(2, int(0.07 * h))          # skip the dark bevelled border

    def strip(mask, side):
        if side == 0:
            return mask[o:o + d, :]
        if side == 2:
            return mask[h - o - d:h - o, :]
        if side == 3:
            return mask[:, o:o + d].T
        return mask[:, w - o - d:w - o].T

    out = ""
    for side in range(4):
        g, wh = strip(green, side), strip(white, side)
        n = g.shape[1]
        mid = slice(int(0.25 * n), int(0.75 * n))
        centre = slice(int(0.38 * n), int(0.64 * n))
        g_frac = g[:, mid].mean()
        # A road is a thin white stripe crossing the strip: look for 2+ adjacent
        # columns that are white through most of the strip depth.
        col = wh[:, centre].mean(axis=0) > 0.6
        road = bool(np.any(col[:-1] & col[1:]))
        if road and g_frac > 0.35:
            out += "R"
        elif g_frac > 0.6:
            out += "F"
        else:
            out += "C"
    return out


def rot_edges(edges: str, r: int) -> str:
    return "".join(edges[(i - r) % 4] for i in range(4))


def align(img: np.ndarray, type_: str) -> tuple[np.ndarray, int]:
    """Rotate reference art so it matches the tiles.json rot-0 definition."""
    want = TILES[type_]["edges"]
    for k in range(4):                       # k = clockwise quarter turns applied to the art
        cand = np.rot90(img, -k) if k else img
        if read_edges(cand) == want:
            return np.ascontiguousarray(cand), k
    raise ValueError(f"tile {type_}: art edges {read_edges(img)} never match definition {want}")


@cache
def load_edition(edition: str, size: int = 96) -> dict[str, np.ndarray]:
    """{type: BGR image at rot 0, size x size} for one art edition ('c2' or 'c3')."""
    out = {}
    for t in TYPES:
        path = next((REF_DIR / edition).glob(f"{t}.*"))
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        img, _ = align(img, t)
        # Trim the dark bevel so the template is pure tile face.
        m = int(0.02 * img.shape[0])
        img = img[m:img.shape[0] - m, m:img.shape[1] - m]
        out[t] = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return out


@cache
def face_art(edition: str, type_: str, size: int = 256) -> np.ndarray:
    """Tile face for display: aligned to the rot-0 definition, bevel cropped off, upscaled.

    The dark bevel round the reference scans is trimmed so neighbouring faces meet
    without a visible frame; roads and walls still line up because the crop is even.
    """
    path = next((REF_DIR / edition).glob(f"{type_}.*"))
    img, _ = align(cv2.imread(str(path), cv2.IMREAD_COLOR), type_)
    m = int(round(0.05 * img.shape[0]))
    img = img[m:img.shape[0] - m, m:img.shape[1] - m]
    big = cv2.resize(img, (size, size), interpolation=cv2.INTER_LANCZOS4)
    soft = cv2.GaussianBlur(big, (0, 0), 1.2)
    return cv2.addWeighted(big, 1.35, soft, -0.35, 0)        # light unsharp mask after upscaling


def editions_available() -> list[str]:
    return [d.name for d in sorted(REF_DIR.iterdir()) if d.is_dir() and any(d.glob("A.*"))] if REF_DIR.is_dir() else []


def candidates() -> list[tuple[str, int]]:
    """All distinct (type, rot) pairs: 79 for the base game."""
    return [(t, r) for t in TYPES for r in range(UNIQUE_ROTS[t])]


def rotate(img: np.ndarray, r: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(img, -r)) if r % 4 else img


if __name__ == "__main__":
    for ed in ("c2", "c3"):
        rows = []
        for t in TYPES:
            path = next((REF_DIR / ed).glob(f"{t}.*"))
            raw = cv2.imread(str(path))
            _, k = align(raw, t)
            rows.append(f"{t}:{k}")
        print(ed, "art->definition quarter turns:", " ".join(rows))
    imgs = load_edition("c3", 110)
    sheet = [np.hstack([imgs[t] for t in TYPES[i:i + 8]]) for i in range(0, 24, 8)]
    cv2.imwrite(str(REF_DIR / "sheet_c3_aligned.jpg"), np.vstack(sheet))
