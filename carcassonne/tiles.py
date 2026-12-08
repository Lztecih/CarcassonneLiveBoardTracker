"""Tile catalogue: loads tiles.json and provides rotation / geometry helpers.

Conventions (see tiles.json `_doc`):
- sides are indexed 0=N, 1=E, 2=S, 3=W; rot = clockwise quarter turns.
- after rot r, side i shows edges[(i - r) % 4]; a feature edge at side s moves to (s + r) % 4.
- half-edge h moves to (h + 2r) % 8.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache, cache

TILES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tiles.json")

with open(TILES_PATH, encoding="utf-8") as _fh:
    RAW = json.load(_fh)

TILES: dict = RAW["tiles"]
TYPES: list[str] = sorted(TILES)
COUNTS: dict[str, int] = {t: TILES[t]["count"] for t in TYPES}
TOTAL: int = sum(COUNTS.values())
START: str = RAW["start"]
MEEPLES_PER_PLAYER: int = RAW.get("meeples_per_player", 7)

SIDES = "NESW"
SIDE_INDEX = {c: i for i, c in enumerate(SIDES)}
# grid deltas per side: y grows south
DELTA = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}

# geometry (u right, v down)
EDGE_MID = {0: (0.5, 0.0), 1: (1.0, 0.5), 2: (0.5, 1.0), 3: (0.0, 0.5)}
INWARD = {0: (0.0, 1.0), 1: (-1.0, 0.0), 2: (0.0, -1.0), 3: (1.0, 0.0)}
HALF_MID = {0: (0.25, 0.0), 1: (0.75, 0.0), 2: (1.0, 0.25), 3: (1.0, 0.75),
            4: (0.75, 1.0), 5: (0.25, 1.0), 6: (0.0, 0.75), 7: (0.0, 0.25)}

CITY_INSET = 0.15
ROAD_INSET = 0.27
FIELD_INSET = 0.14


def opposite(side: int) -> int:
    return (side + 2) % 4


def half_partner(h: int) -> int:
    """Half-edge of the neighbouring tile that touches half h across the shared edge."""
    return (5 - h) % 8 if h // 2 in (0, 2) else (1 - h) % 8


@cache
def rot_edges(ttype: str, rot: int) -> str:
    """Edge letters by side (N,E,S,W) after rotation."""
    e = TILES[ttype]["edges"]
    return "".join(e[(i - rot) % 4] for i in range(4))


def rot_half(h: int, rot: int) -> int:
    return (h + 2 * rot) % 8


def rot_halves(halves, rot: int) -> list[int]:
    return sorted(rot_half(h, rot) for h in halves)


def rot_feature_edges(edges, rot: int) -> list[str]:
    """Rotate a list of side letters, e.g. ['N','W'] rot 1 -> ['E','N'] (sorted N,E,S,W)."""
    out = sorted((SIDE_INDEX[s] + rot) % 4 for s in edges)
    return [SIDES[i] for i in out]


@cache
def features(ttype: str, rot: int) -> tuple:
    """Features of a placed tile, rotated. Each item is a dict:
    {id, type, sides (tuple of side ints), halves (tuple), shield, cities (tuple of local ids)}"""
    out = []
    for f in TILES[ttype]["features"]:
        out.append({
            "id": f["id"],
            "type": f["type"],
            "sides": tuple(sorted((SIDE_INDEX[s] + rot) % 4 for s in f.get("edges", []))),
            "halves": tuple(rot_halves(f.get("halves", []), rot)),
            "shield": bool(f.get("shield", False)),
            "cities": tuple(f.get("cities", [])),
        })
    return tuple(out)


def feature(ttype: str, rot: int, fid: str) -> dict | None:
    for f in features(ttype, rot):
        if f["id"] == fid:
            return f
    return None


def feature_type(ttype: str, fid: str) -> str | None:
    for f in TILES[ttype]["features"]:
        if f["id"] == fid:
            return f["type"]
    return None


def _inset(point, side, d):
    (x, y), (dx, dy) = point, INWARD[side]
    return (round(x + dx * d, 4), round(y + dy * d, 4))


@cache
def _anchors(ttype: str, rot: int) -> tuple:
    has_monastery = any(f["type"] == "monastery" for f in features(ttype, rot))
    out = []
    for f in features(ttype, rot):
        pts: list[tuple[float, float]] = []
        if f["type"] == "monastery":
            pts = [(0.5, 0.5)]
        elif f["type"] == "city":
            pts = [_inset(EDGE_MID[s], s, CITY_INSET) for s in f["sides"]]
            if len(pts) >= 2:
                c = (round(sum(p[0] for p in pts) / len(pts), 4), round(sum(p[1] for p in pts) / len(pts), 4))
                pts = [c] + pts
        elif f["type"] == "road":
            pts = [_inset(EDGE_MID[s], s, ROAD_INSET) for s in f["sides"]]
            if len(f["sides"]) == 2 and not has_monastery:
                pts = [(0.5, 0.5)] + pts
        elif f["type"] == "field":
            pts = [_inset(HALF_MID[h], h // 2, FIELD_INSET) for h in f["halves"]]
        out.append((f["id"], tuple(pts)))
    return tuple(out)


def anchors(ttype: str, rot: int) -> dict[str, list[tuple[float, float]]]:
    """{feature_id: [(u, v), ...]} in placed orientation. The first anchor is the
    preferred spot to draw a meeple."""
    return {fid: list(pts) for fid, pts in _anchors(ttype, rot)}


def primary_anchor(ttype: str, rot: int, fid: str) -> tuple[float, float]:
    for f, pts in _anchors(ttype, rot):
        if f == fid:
            return pts[0]
    return (0.5, 0.5)


def feature_at(ttype: str, rot: int, u: float, v: float) -> str:
    """Feature whose nearest anchor is closest to (u, v)."""
    best, best_d = None, None
    for fid, pts in _anchors(ttype, rot):
        for (au, av) in pts:
            d = (au - u) ** 2 + (av - v) ** 2
            if best_d is None or d < best_d:
                best, best_d = fid, d
    return best


@cache
def _signature(ttype: str, rot: int):
    sig = []
    for f in features(ttype, rot):
        sig.append((f["type"], f["sides"], f["halves"], f["shield"], len(f["cities"])))
    return (rot_edges(ttype, rot), tuple(sorted(sig)))


@cache
def _unique_rotations(ttype: str) -> tuple:
    seen, out = set(), []
    for r in range(4):
        s = _signature(ttype, r)
        if s not in seen:
            seen.add(s)
            out.append(r)
    return tuple(out)


def unique_rotations(ttype: str) -> list[int]:
    return list(_unique_rotations(ttype))


@lru_cache(maxsize=4096)
def fitting(pattern: str) -> tuple:
    """All (type, rot) (unique rotations) whose edges match `pattern`, a 4-char
    string N,E,S,W where '?' means no neighbour on that side."""
    out = []
    for t in TYPES:
        for r in _unique_rotations(t):
            e = rot_edges(t, r)
            if all(p == "?" or p == c for p, c in zip(pattern, e)):
                out.append((t, r))
    return tuple(out)
