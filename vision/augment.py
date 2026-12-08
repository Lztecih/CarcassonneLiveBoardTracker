"""Synthetic tile patches and photometric / geometric augmentation (numpy + OpenCV only).

Three things live here:
  render_synthetic   reference art -> a fake camera patch (neighbours, table, blur, colour cast, JPEG)
  augment            training-time corruption, incl. the failure modes we worry about:
                     specular glare, blur, exposure / white balance, shadows, JPEG,
                     small shifts / rotations, meeple-like occluders, 90-degree turns
  stress_glare       the glare used for the TEST (deliberately a different model from the
                     training glare: a saturated specular highlight with a hard-ish core,
                     whose size and strength grow with one parameter)
"""
from __future__ import annotations

import cv2
import numpy as np

from .classify import CAND_INDEX, CANDS
from .dataset import P, SPAN
from .templates import TYPES, UNIQUE_ROTS, face_art, rotate

MEEPLE_BGR = {"red": (40, 40, 200), "blue": (190, 90, 30), "yellow": (40, 210, 235), "green": (60, 160, 50),
              "black": (30, 30, 30), "pink": (180, 120, 230)}


def rot_label(k: int, q: int) -> int:
    """Candidate index after turning the picture q quarter turns clockwise."""
    t, r = CANDS[k]
    return CAND_INDEX[(t, (r + q) % UNIQUE_ROTS[t])]


def rot_image(img: np.ndarray, q: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(img, -q)) if q % 4 else img


# ---------------------------------------------------------------- synthetic
_ART: dict = {}


def _art(ed: str, t: str, size: int) -> np.ndarray:
    key = (ed, t, size)
    if key not in _ART:
        big = face_art(ed, t, 160)
        _ART[key] = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    return _ART[key]


def render_synthetic(k: int, ed: str, rng: np.random.Generator) -> np.ndarray:
    """One fake 64x64 camera patch of candidate k drawn from edition `ed` art."""
    t, r = CANDS[k]
    ts = int(rng.integers(54, 64))                       # camera pixels per tile
    # A rotation-symmetric candidate still has distinct art orientations: pick one.
    r_art = r + UNIQUE_ROTS[t] * int(rng.integers(0, 4 // UNIQUE_ROTS[t]))
    canvas_n = 3 * ts + 8
    table = np.array(rng.uniform([60, 20, 10], [200, 120, 90]) if rng.random() < 0.7 else rng.uniform(20, 200, 3), np.float32)
    canvas = np.empty((canvas_n, canvas_n, 3), np.float32)
    canvas[:] = table
    canvas += rng.normal(0, 4, canvas.shape)
    gap = int(rng.integers(0, 2))
    for i in range(3):
        for j in range(3):
            y0, x0 = 4 + i * ts, 4 + j * ts
            if i == 1 and j == 1:
                tile = rotate(_art(ed, t, ts), r_art % 4)
            elif rng.random() < 0.55:
                tile = rotate(_art(ed if rng.random() < 0.8 else "c2", TYPES[int(rng.integers(24))], ts), int(rng.integers(4)))
            else:
                continue
            tile = tile.astype(np.float32)
            canvas[y0:y0 + ts, x0:x0 + ts] = tile
            if gap:
                canvas[y0:y0 + ts, x0:x0 + 1] *= 0.55
                canvas[y0:y0 + 1, x0:x0 + ts] *= 0.55
    # camera: soft optics, colour cast, sensor noise
    canvas = cv2.GaussianBlur(canvas, (0, 0), float(rng.uniform(0.5, 1.3)))
    gain = rng.uniform(0.75, 1.2) * rng.uniform(0.9, 1.1, 3)
    canvas = canvas * gain + rng.uniform(-15, 15, 3)
    sat = rng.uniform(0.8, 1.35)
    grey = canvas.mean(axis=2, keepdims=True)
    canvas = grey + sat * (canvas - grey)
    # cut the patch around the centre tile, slightly off-centre and turned
    c = 4 + 1.5 * ts + rng.uniform(-2.5, 2.5, 2)
    ang = rng.uniform(-2.5, 2.5)
    side = SPAN * ts
    M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, P / side)
    M[:, 2] += np.array([P / 2, P / 2]) - c
    patch = cv2.warpAffine(np.clip(canvas, 0, 255).astype(np.uint8), M, (P, P), flags=cv2.INTER_AREA,
                           borderMode=cv2.BORDER_REPLICATE)
    return jpeg(patch, int(rng.integers(30, 85)))


def jpeg(img: np.ndarray, q: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# ------------------------------------------------------------- augmentation
def _soft_blob(rng, n=P, rmin=4, rmax=18):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    cx, cy = rng.uniform(0, n, 2)
    sx, sy = rng.uniform(rmin, rmax, 2)
    th = rng.uniform(0, np.pi)
    dx, dy = xx - cx, yy - cy
    u = (dx * np.cos(th) + dy * np.sin(th)) / sx
    v = (-dx * np.sin(th) + dy * np.cos(th)) / sy
    return np.exp(-0.5 * (u * u + v * v))


def _streak(rng, n=P):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    cx, cy = rng.uniform(0, n, 2)
    th = rng.uniform(0, np.pi)
    w = rng.uniform(1.5, 5)
    d = (xx - cx) * np.sin(th) - (yy - cy) * np.cos(th)
    along = (xx - cx) * np.cos(th) + (yy - cy) * np.sin(th)
    return np.exp(-0.5 * (d / w) ** 2) * np.exp(-0.5 * (along / rng.uniform(10, 40)) ** 2)


def train_glare(img: np.ndarray, rng) -> np.ndarray:
    """Soft bright blobs / streaks pulled toward a (slightly tinted) white."""
    m = np.zeros((P, P), np.float32)
    for _ in range(int(rng.integers(1, 3))):
        m = np.maximum(m, (_soft_blob(rng) if rng.random() < 0.6 else _streak(rng)) * rng.uniform(0.3, 1.0))
    light = np.array([255, 255, 255], np.float32) * rng.uniform(0.9, 1.0, 3)
    out = img.astype(np.float32) * (1 - m[..., None]) + light * m[..., None]
    return out


def _meeple(img: np.ndarray, rng) -> np.ndarray:
    col = np.array(MEEPLE_BGR[list(MEEPLE_BGR)[int(rng.integers(len(MEEPLE_BGR)))]], np.float32) * rng.uniform(0.7, 1.2)
    s = rng.uniform(9, 16)
    cx, cy = rng.uniform(12, P - 12, 2)
    mask = np.zeros((P, P), np.uint8)
    body = np.array([[-0.5, 0.5], [0.5, 0.5], [0.25, -0.1], [0.12, -0.25], [-0.12, -0.25], [-0.25, -0.1]]) * s
    a = rng.uniform(0, 2 * np.pi)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = (body @ R.T + [cx, cy]).astype(np.int32)
    cv2.fillPoly(mask, [pts], 1)
    head = (np.array([0, -0.42]) * s) @ R.T + [cx, cy]
    cv2.circle(mask, (int(head[0]), int(head[1])), max(2, int(0.2 * s)), 1, -1)
    m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.8)[..., None]
    shade = 1.0 + 0.25 * (np.linspace(-1, 1, P)[None, :, None])
    return img * (1 - m) + np.clip(col * shade, 0, 255) * m


def augment(img: np.ndarray, rng: np.random.Generator, strong: bool = True) -> np.ndarray:
    """uint8 64x64 BGR -> corrupted uint8 64x64 BGR (label unchanged; turns handled by caller)."""
    x = img.astype(np.float32)
    # geometry: small shift / rotation / scale (the lattice is never exact)
    if rng.random() < 0.8:
        ang, sc = rng.uniform(-4, 4), rng.uniform(0.94, 1.06)
        M = cv2.getRotationMatrix2D((P / 2, P / 2), ang, sc)
        M[:, 2] += rng.uniform(-3.5, 3.5, 2)
        x = cv2.warpAffine(x, M, (P, P), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if rng.random() < 0.3:
        x = _meeple(x, rng)
    # exposure and white balance
    if rng.random() < 0.8:
        x = x * rng.uniform(0.7, 1.3) * rng.uniform(0.88, 1.12, 3) + rng.uniform(-12, 12, 3)
        g = rng.uniform(0.8, 1.25)
        x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** g
    if rng.random() < 0.4:
        grey = x.mean(axis=2, keepdims=True)
        x = grey + rng.uniform(0.7, 1.3) * (x - grey)
    # shadow: a soft-edged darker region (an arm, a cup, the camera boom)
    if rng.random() < 0.3:
        yy, xx = np.mgrid[0:P, 0:P].astype(np.float32)
        th = rng.uniform(0, 2 * np.pi)
        d = (xx - P / 2) * np.cos(th) + (yy - P / 2) * np.sin(th) - rng.uniform(-20, 20)
        m = 1.0 / (1.0 + np.exp(-d / rng.uniform(2, 8)))
        x = x * (1 - rng.uniform(0.25, 0.55) * m[..., None])
    # specular glare
    if strong and rng.random() < 0.4:
        x = train_glare(x, rng)
    # optics: blur
    if rng.random() < 0.5:
        if rng.random() < 0.7:
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 1.6))
        else:
            k = int(rng.integers(3, 7))
            ker = np.zeros((k, k), np.float32)
            ker[k // 2] = 1.0 / k
            M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
            ker = cv2.warpAffine(ker, M, (k, k))
            x = cv2.filter2D(x, -1, ker / max(ker.sum(), 1e-6))
    if rng.random() < 0.4:
        x = x + rng.normal(0, rng.uniform(2, 7), x.shape)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        x = jpeg(x, int(rng.integers(15, 80)))
    return x


# --------------------------------------------------------------- test glare
def stress_glare(img: np.ndarray, strength: float, seed: int) -> np.ndarray:
    """Specular highlight for the robustness test (NOT the training glare).

    A highlight of a lamp on glossy cardboard: an elliptical region whose core is
    blown out (clipped white) with a smooth halo, plus a wide low veil that lifts
    and desaturates the whole tile.  `strength` in [0, 1] scales the core radius,
    the halo and the veil together; the position / shape depend only on `seed`,
    so every method sees the same pixels at every strength.
    """
    if strength <= 0:
        return img
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:P, 0:P].astype(np.float32)
    cx, cy = rng.uniform(0.3 * P, 0.7 * P, 2)            # on the tile face, not the context
    th = rng.uniform(0, np.pi)
    ecc = rng.uniform(1.0, 2.2)
    dx, dy = xx - cx, yy - cy
    u = (dx * np.cos(th) + dy * np.sin(th)) / ecc
    v = -dx * np.sin(th) + dy * np.cos(th)
    r = np.sqrt(u * u + v * v)
    core = 0.16 * P * strength
    halo = np.exp(-np.maximum(r - core, 0) ** 2 / (2 * (0.10 * P * (0.4 + strength)) ** 2))
    a = np.clip(halo * (0.55 + 0.45 * strength), 0, 1)
    veil = 0.35 * strength * np.exp(-r ** 2 / (2 * (0.45 * P) ** 2))
    a = np.maximum(a, veil)[..., None]
    light = np.array([250, 252, 255], np.float32)         # a cool lamp
    x = img.astype(np.float32)
    out = x * (1 - a) + light * a
    out = out + 60.0 * strength * (r <= core)[..., None]      # blown-out core
    return np.clip(out, 0, 255).astype(np.uint8)
