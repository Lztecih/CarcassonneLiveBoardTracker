"""Shared bits for the per-tile detector (vision/det_*.py): games, frames, answer keys, the classical reader,
and best_offset, which the compare tools also use to align a read board with an answer key.

Games I and J are never listed here: no model is trained or validated on them (each was the clean
test of the whole system in its turn).
Split for the detector: train A, C, D, E; validation G; test H.  B is kept out of training
and used only for the robustness set (pushed board).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .templates import canon

ROOT = Path(__file__).resolve().parent.parent
DET_DIR = ROOT / "data" / "det"

# video, play-area roi (x0,y0,x1,y1), start, end, answer key -- from scripts/run_dev_games.sh
GAMES = {
    "a": ("data/footage/wc2026/final_4fps.mp4", (640, 0, 1400, 1010), 365, 2450, "wc2026_t27900"),
    "b": ("data/footage/wc2026_semi/semi_4fps.mp4", (680, 40, 1360, 1080), 92, 2060, "wc2026_semi_final"),
    "c": ("data/footage/wc2026_qf/qf_4fps.mp4", (650, 60, 1570, 1010), 112, 1645, "wc2026_f_final"),
    "d": ("data/footage/wc2026_r/game_d_4fps.mp4", (650, 60, 1800, 1010), 60, 1780, "wc2026_d_final"),
    "e": ("data/footage/wc2026_r/game_e_4fps.mp4", (650, 0, 1500, 1010), 10, 1960, "wc2026_e_final"),
    "g": ("data/footage/wc2026_r/game_g_4fps.mp4", (650, 0, 1500, 1010), 200, 1960, "wc2026_g_final"),
    "h": ("data/footage/wc2026_r/game_h_4fps.mp4", (650, 0, 1800, 1010), 120, 2100, "wc2026_h_final"),
}
SPLIT = {"train": ["a", "c", "d", "e"], "val": ["g"], "test": ["h"]}
assert "i" not in GAMES and "j" not in GAMES


def load_key(game: str) -> dict[tuple[int, int], tuple[str, int]]:
    d = json.loads((ROOT / "data" / "gt" / f"{GAMES[game][4]}.json").read_text())
    return {(c["i"], c["j"]): canon(c["type"], c["rot"]) for c in d["cells"]}


def load_key_full(game: str) -> dict:
    return json.loads((ROOT / "data" / "gt" / f"{GAMES[game][4]}.json").read_text())


def load_turns(game: str) -> dict | None:
    p = ROOT / "data" / "gt" / f"wc2026_{game}_turns.json"
    return json.loads(p.read_text()) if p.exists() and game in ("g", "h") else None


def expected_at(game: str, t: float, margin: float = 4.0) -> tuple[dict, set]:
    """Tiles surely on the table at time t (cell -> canon (type, rot)) and cells whose state is uncertain."""
    return expected_from_turns(load_turns(game), t, margin)


def expected_from_turns(tu: dict, t: float, margin: float = 4.0) -> tuple[dict, set]:
    """expected_at for a turn list already loaded (data/gt/*_turns.json)."""
    st = tu["start_tile"]
    sure, unsure = {}, set()
    if st["t"] <= t - margin:
        sure[tuple(st["cell"])] = canon(st["type"], st["rot"])
    for e in tu["turns"]:
        if e["t"] <= t - margin:
            sure[tuple(e["cell"])] = canon(e["type"], e["rot"])
        elif e["t"] <= t + margin:
            unsure.add(tuple(e["cell"]))
    return sure, unsure


class Video:
    def __init__(self, game: str):
        self.game = game
        self.path, self.roi, self.start, self.end, _ = GAMES[game]
        self.cap = cv2.VideoCapture(str(ROOT / self.path))

    def frame(self, t: float) -> np.ndarray | None:
        self.cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, f = self.cap.read()
        return f if ok else None

    def times(self, step: float = 9.0) -> list[float]:
        return [float(t) for t in np.arange(self.start + step / 2, self.end, step)]


# ----------------------------------------------------------------------------- classical reader
# tile size the tracker settled on per game (data/runs/*_m2.json, h_n10.json "lattice.pitch")
PITCH = {"a": 60.2, "b": 59.6, "c": 60.5, "d": 61.5, "e": 60.1, "g": 61.3, "h": 60.3}


def classical_read(frame: np.ndarray, roi, pitch: float, clf=None) -> dict | None:
    """vision.snapshot.read_board on one frame, with the tile size known to +-5 %.

    read_board's own lattice search allows pitches 24..200 px; on single frames of this
    footage it often settles on a wrong period (68-72 px or 2-3x the tile, seen on games
    D and G).  The tracker avoids that with its history and by fitting the outline of
    everything lying on the table.  Here the lattice is fitted the tracker's way (mask =
    not table cloth, inside the roi), with the pitch limited to pitch*0.95..1.05 (angle
    searched over +-20 deg as usual), and
    read_board then runs unchanged on that lattice (its fit_lattice call is pointed at
    the ready lattice for the duration of the call).
    """
    from . import snapshot
    from .grid import fit_lattice, table_mask
    is_table, _ = table_mask(frame, roi)
    lat0 = fit_lattice(frame, roi, pitch_range=(0.95 * pitch, 1.05 * pitch), mask=1 - is_table)
    if lat0 is None:
        return None
    orig = snapshot.fit_lattice
    snapshot.fit_lattice = lambda *a, **k: lat0
    try:
        return snapshot.read_board(frame, roi, clf=clf)
    except Exception as e:                      # empty board, odd frame
        print("[classical] failed:", e)
        return None
    finally:
        snapshot.fit_lattice = orig


def classical_tiles(res: dict) -> list[dict]:
    """read_board result -> per tile: cell, type, rot, camera centre, angle (rad, tile x-axis in camera), size."""
    from .classify import S
    lat = res["lattice"]
    p = lat.pitch
    out = []
    for (i, j), r in res["cells"].items():
        x, y = lat.cell_xy(i, j)
        sx, sy = r.get("shift", (0, 0))
        cx, cy = x + p / 2 + sx * p / S, y + p / 2 + sy * p / S
        pts = lat.to_camera(np.array([[cx, cy], [cx + p, cy]]))
        d = pts[1] - pts[0]
        out.append({"cell": (int(i), int(j)), "type": r["type"], "rot": int(r["rot"]),
                    "x": float(pts[0][0]), "y": float(pts[0][1]),
                    "angle": float(np.arctan2(d[1], d[0])), "size": float(np.hypot(*d)),
                    "conf": float(r.get("fill", 1.0))})
    return out


def best_offset(read: dict[tuple, tuple], key: dict[tuple, tuple], min_match: int = 3):
    """Cell offset (di, dj) with read cell + offset = key cell that maximises type+rot agreement."""
    votes = Counter()
    by_lab: dict[tuple, list] = {}
    for c, lab in key.items():
        by_lab.setdefault(lab, []).append(c)
    for c, lab in read.items():
        for k in by_lab.get(lab, []):
            votes[(k[0] - c[0], k[1] - c[1])] += 1
    if not votes:
        return None, 0
    off, n = votes.most_common(1)[0]
    return (off if n >= min_match else None), n
