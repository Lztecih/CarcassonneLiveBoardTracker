"""Where on a tile is each feature?  ->  which feature does a meeple claim?

For every tile type we build a label map from the reference art: each pixel is
assigned to one of the tile's features (as listed in tiles.json).  The art is
segmented by colour (grass / road / everything else) and the pieces are tied to
features through the edges they touch:

  road      pale pixels connected to the middle of an R edge
  city      non-grass pixels connected to a C edge
  monastery the non-grass blob in the middle of tiles that have one
  field     grass regions, matched through the half-edges they reach

A meeple at (u, v) then claims whatever feature lies under it - with roads, which
are only a few pixels wide, given a small catchment so a thief standing on a road
is not mistaken for a farmer.
"""
from __future__ import annotations

from functools import lru_cache, cache

import cv2
import numpy as np

from .templates import TILES, TYPES, load_edition

N = 96
SIDE = "NESW"


def _edge_point(side: int, frac: float, depth: int) -> tuple[int, int]:
    """(x, y) of a point `frac` along a side (clockwise from its start), `depth` px inside."""
    a = int(round(frac * (N - 1)))
    if side == 0:
        return a, depth
    if side == 1:
        return N - 1 - depth, a
    if side == 2:
        return N - 1 - a, N - 1 - depth
    return depth, N - 1 - a


def _grow(seed: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Pixels of `allowed` connected to `seed`."""
    n, lbl = cv2.connectedComponents(allowed.astype(np.uint8), connectivity=8)
    ids = np.unique(lbl[seed & allowed])
    return np.isin(lbl, ids[ids > 0])


@cache
def label_map(type_: str, edition: str = "c3") -> np.ndarray:
    """(N, N) int8: index into TILES[type]['features'] at rot 0, or -1."""
    img = load_edition(edition, N)[type_]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    grass = (h > 28) & (h < 62) & (s > 70)
    pale = (s < 85) & (v > 140)
    feats = TILES[type_]["features"]
    out = np.full((N, N), -1, np.int8)
    yy, xx = np.mgrid[0:N, 0:N]
    # The printed tile has a dark bevel all round.  It is neither grass nor road and
    # would join every region to every other, so nothing may grow through this ring;
    # it is filled from its neighbours at the end.
    R = 5
    ring = (xx < R) | (xx > N - 1 - R) | (yy < R) | (yy > N - 1 - R)

    # roads: pale pixels reachable from the middle of each road edge
    road_px = np.zeros((N, N), bool)
    not_grass = ~grass & ~ring
    for k, f in enumerate(feats):
        if f["type"] != "road":
            continue
        seed = np.zeros((N, N), bool)
        for e in f["edges"]:
            x, y = _edge_point(SIDE.index(e), 0.5, R + 3)
            seed |= (np.abs(xx - x) <= 6) & (np.abs(yy - y) <= 6)
        allowed = (cv2.dilate((pale & ~_city_seed_zone(type_)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~ring
        reg = _grow(seed & allowed, allowed)
        if len(f["edges"]) == 1:
            # A road that ends on this tile (junction, monastery, city gate): the art
            # hides its last stretch under a village, so close it geometrically - a
            # straight stub from the edge to the tile centre.  This is also what
            # keeps the fields either side of it apart.
            stub = np.zeros((N, N), np.uint8)
            cv2.line(stub, _edge_point(SIDE.index(f["edges"][0]), 0.5, 0), (N // 2, N // 2), 1, 5)
            reg = reg | (stub > 0)
        out[reg & (out < 0)] = k
        road_px |= reg

    # cities: non-grass pixels connected to a city edge (roads excluded)
    cities = [(k, f) for k, f in enumerate(feats) if f["type"] == "city"]
    edge_dist = {"N": yy, "E": N - 1 - xx, "S": N - 1 - yy, "W": xx}
    for k, f in cities:
        seed = np.zeros((N, N), bool)
        for e in f["edges"]:
            for frac in (0.3, 0.5, 0.7):
                x, y = _edge_point(SIDE.index(e), frac, R + 3)
                seed |= (np.abs(xx - x) <= 3) & (np.abs(yy - y) <= 3)
        allowed = cv2.morphologyEx((not_grass & ~road_px).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        allowed &= out < 0
        reg = _grow(seed & allowed, allowed)
        if len(cities) > 1:
            # two separate caps on one tile (types H, I) may touch in the art: a pixel
            # belongs to the cap whose own edge is nearest
            mine = np.min([edge_dist[e] for e in f["edges"]], axis=0)
            for k2, f2 in cities:
                if k2 != k:
                    reg &= mine <= np.min([edge_dist[e] for e in f2["edges"]], axis=0)
        out[reg & (out < 0)] = k

    # monastery: the building in the middle
    for k, f in enumerate(feats):
        if f["type"] == "monastery":
            allowed = cv2.morphologyEx((not_grass & ~road_px).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
            seed = (np.abs(xx - N // 2) <= 10) & (np.abs(yy - N // 2) <= 10)
            reg = _grow(seed & allowed, allowed)
            reg |= ((xx - N / 2) ** 2 + (yy - N / 2) ** 2) < (0.17 * N) ** 2
            out[reg & (out < 0)] = k

    # fields: free pixels, split by roads and cities, matched through half-edges
    free = (out < 0) & ~ring
    n, lbl = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    for k, f in enumerate(feats):
        if f["type"] != "field":
            continue
        ids = set()
        for hf in f["halves"]:
            side, second = divmod(hf, 2)
            for frac in ((0.62, 0.75, 0.88) if second else (0.12, 0.25, 0.38)):
                for depth in (R + 2, R + 6):
                    x, y = _edge_point(side, frac, depth)
                    if lbl[y, x] > 0:
                        ids.add(int(lbl[y, x]))
        if ids:
            out[np.isin(lbl, list(ids)) & (out < 0)] = k

    # anything still unlabelled (farmhouses, bushes, slivers) joins the nearest labelled feature
    if (out < 0).any():
        _, idx = cv2.distanceTransformWithLabels((out < 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        src = np.zeros(idx.max() + 1, np.int8)
        src[idx[out >= 0]] = out[out >= 0]
        out = np.where(out < 0, src[idx], out).astype(np.int8)
    return out


def _city_seed_zone(type_: str) -> np.ndarray:
    """Strips along city edges: pale wall pixels there must not be taken for road."""
    z = np.zeros((N, N), bool)
    d = int(0.16 * N)
    for i, e in enumerate(TILES[type_]["edges"]):
        if e != "C":
            continue
        if i == 0:
            z[:d, :] = True
        elif i == 1:
            z[:, N - d:] = True
        elif i == 2:
            z[N - d:, :] = True
        else:
            z[:, :d] = True
    return z


def feature_at(type_: str, rot: int, u: float, v: float, lying: bool | None = None,
               taken: set[str] | None = None) -> tuple[str, str]:
    """(feature id, feature type) claimed by a meeple at (u, v) on a tile placed with `rot`.

    lying: True = certainly lying down (farmer), False = certainly standing, None = unknown.
    taken: feature ids that cannot be claimed (already occupied), skipped when a
    reasonable alternative is close by.
    """
    feats = TILES[type_]["features"]
    lm = np.rot90(label_map(type_), -(rot % 4))
    x = int(np.clip(u * N, 0, N - 1))
    y = int(np.clip(v * N, 0, N - 1))
    yy, xx = np.mgrid[0:N, 0:N]
    d = np.hypot(xx - x, yy - y) / N
    best, best_score = None, 1e9
    for k, f in enumerate(feats):
        reg = lm == k
        if not reg.any():
            continue
        dist = float(d[reg].min())
        kind = f["type"]
        # roads are only a few pixels wide: a meeple centred within ~0.06 tile of one is
        # standing on it, while a farmer lying next to it is centred ~0.12 away
        score = dist - (0.06 if kind == "road" else 0.0)
        if kind == "monastery":
            # A monk stands on the building, and a standing figure seen from above is
            # displaced outward from its base: give the building a generous catchment.
            score = dist - 0.12
        if lying is True and kind != "field":
            score += 0.25
        if lying is False and kind == "field":
            score += 0.2
        if taken and f["id"] in taken:
            score += 0.15
        if score < best_score:
            best, best_score = k, score
    return feats[best]["id"], feats[best]["type"]


# ---------------------------------------------------------------- footprints
# A meeple's footprint is every pixel of its blob, not just the centre.  Thresholds
# (shares of the in-tile footprint), chosen from what the figures in the test game
# look like rather than fitted case by case:
#   * a knight / monk standing at the rim of a city cap or monastery still has its
#     base inside: about a quarter to a third of the visible figure lies on it
#     (0.32 was the smallest seen).  A farmer lying on the grass next to a wall
#     overlaps the printed wall by its outline only (<= 0.1 seen).  The line is
#     drawn between the two, at 0.2.
#   * roads are thin, so area share says little.  A figure is on a road when the
#     road crosses it - the footprint minus the road falls into pieces on both
#     sides, each a real part of the figure (>= 10 %) - or when the road simply
#     takes up a large part of it (>= 0.4).  A farmer lying beside a road touches
#     it with one edge and stays in one piece.
#   * pose (lying / standing) only nudges these lines by 0.05; it never decides.
CLAIM_SHARE = 0.20
ROAD_SHARE = 0.40
ROAD_TOUCH = 0.12
SIDE_SHARE = 0.10
POSE_NUDGE = 0.05
TAKEN_NUDGE = 0.10


def footprint_mask(pts: np.ndarray) -> np.ndarray:
    """(N, N) bool: the footprint (u, v points) rasterised on the label-map grid, holes closed."""
    m = np.zeros((N, N), np.uint8)
    if pts is None or len(pts) == 0:
        return m.astype(bool)
    p = np.asarray(pts, np.float64)
    p = p[(p[:, 0] >= 0) & (p[:, 0] < 1) & (p[:, 1] >= 0) & (p[:, 1] < 1)]
    if len(p) == 0:
        return m.astype(bool)
    m[(p[:, 1] * N).astype(int), (p[:, 0] * N).astype(int)] = 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return m > 0


def footprint_shares(type_: str, rot: int, pts: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    """{feature index: share of the in-tile footprint}, the footprint mask and the rotated label map."""
    lm = np.rot90(label_map(type_), -(rot % 4))
    fm = footprint_mask(pts)
    n = int(fm.sum())
    if n == 0:
        return {}, fm, lm
    lab = lm[fm]
    return {int(k): float((lab == k).sum()) / n for k in np.unique(lab) if k >= 0}, fm, lm


def _across(fm: np.ndarray, road: np.ndarray) -> bool:
    """Does the road cut the footprint into two real pieces?"""
    rest = (fm & ~cv2.dilate(road.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(rest, connectivity=4)
    total = max(int(fm.sum()), 1)
    big = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= SIDE_SHARE * total]
    return len(big) >= 2


def _by_pose(feats, shares, lm, u, v, standing: bool, taken: set, exclude: set):
    """Pose decides the kind (standing: monastery / road / city; lying: field); footprint
    overlap, then distance from the figure's centre, decides which one."""
    want = [k for k, f in enumerate(feats) if (f["type"] != "field") == standing and f["id"] not in exclude]
    free = [k for k in want if feats[k]["id"] not in taken]
    pool = free or want
    if not pool:
        return None
    best = max(pool, key=lambda k: shares.get(k, 0.0))
    if shares.get(best, 0.0) > 0.0:
        return best
    x, y = int(np.clip(u * N, 0, N - 1)), int(np.clip(v * N, 0, N - 1))
    yy, xx = np.mgrid[0:N, 0:N]
    d = np.hypot(xx - x, yy - y)
    return min(pool, key=lambda k: float(d[lm == k].min()) if (lm == k).any() else 1e9)


def claim(type_: str, rot: int, pts: np.ndarray | None, u: float, v: float, lying: bool | None = None,
          taken: set[str] | None = None, exclude: set[str] | None = None,
          pose_decides: bool = False, taken_hard: bool = False) -> tuple[str, str, dict]:
    """(feature id, feature type, detail) claimed by a meeple with footprint `pts` ((u, v) points).

    lying: pose (True lying, False standing, None unknown).  With `pose_decides` (the
    table's convention that farmers - and only farmers - lie down) a known pose picks
    the kind of feature; otherwise it is only a weak tie-breaker.
    taken: feature ids already holding a meeple: avoided when there is an alternative.
    exclude: feature ids that cannot be claimed at all (completed before this meeple
    could have been put there).
    taken_hard: the rule of the game, taken at its word: a meeple may not be put on a
    feature that already holds one, so `taken` cannot be claimed either - as long as the
    tile has a feature left that can.
    """
    feats = TILES[type_]["features"]
    exclude = exclude or set()
    taken = taken or set()
    if taken_hard and any(f["id"] not in taken and f["id"] not in exclude for f in feats):
        exclude = exclude | taken
    shares, fm, lm = footprint_shares(type_, rot, pts)
    if pose_decides and lying is not None:
        k = _by_pose(feats, shares, lm, u, v, standing=not lying, taken=taken, exclude=exclude)
        if k is not None:
            return feats[k]["id"], feats[k]["type"], {"how": "pose", "lying": lying,
                                                      "shares": {feats[j]["id"]: round(s_, 2) for j, s_ in shares.items()}}
    if fm.sum() < 12:                                      # no usable footprint: fall back on the centre
        fid, ftype = feature_at(type_, rot, u, v, lying=lying, taken=taken | exclude)
        if fid in exclude:
            fields = [f for f in feats if f["type"] == "field" and f["id"] not in exclude]
            if fields:
                fid, ftype = feature_at(type_, rot, u, v, lying=True, taken=taken | exclude)
        return fid, ftype, {"how": "centre"}
    nudge = POSE_NUDGE if lying is True else -POSE_NUDGE if lying is False else 0.0
    on = []
    for k, f in enumerate(feats):
        if f["id"] in exclude or f["type"] == "field":
            continue
        s = shares.get(k, 0.0)
        need = (TAKEN_NUDGE if f["id"] in taken else 0.0) + nudge
        if f["type"] in ("city", "monastery"):
            if s >= CLAIM_SHARE + need:
                on.append((s, k))
        elif f["type"] == "road":
            # fields on both sides of it: two different field features each holding a
            # real part of the figure, or the road cutting the figure in two
            sides = sum(1 for k2, f2 in enumerate(feats) if f2["type"] == "field" and shares.get(k2, 0.0) >= SIDE_SHARE)
            if s >= ROAD_SHARE + need or (s >= ROAD_TOUCH + need and (sides >= 2 or _across(fm, lm == k))):
                on.append((s + 0.2, k))                   # crossing a thin road is strong evidence
    detail = {"how": "footprint", "shares": {feats[k]["id"]: round(v_, 2) for k, v_ in shares.items()}}
    if on:
        k = max(on)[1]
        return feats[k]["id"], feats[k]["type"], detail
    fields = [(shares.get(k, 0.0) - (0.05 if f["id"] in taken else 0.0), k) for k, f in enumerate(feats)
              if f["type"] == "field" and f["id"] not in exclude]
    if fields and max(fields)[0] > 0:
        k = max(fields)[1]
        return feats[k]["id"], feats[k]["type"], detail
    if fields:                                             # footprint on no field (e.g. on an excluded city)
        fid, ftype = feature_at(type_, rot, u, v, lying=True, taken=taken | exclude)
        if fid not in exclude:
            return fid, ftype, dict(detail, how="footprint+centre")
    rest = [(s, k) for k, s in shares.items() if feats[k]["id"] not in exclude]
    if rest:
        k = max(rest)[1]
        return feats[k]["id"], feats[k]["type"], detail
    fid, ftype = feature_at(type_, rot, u, v, lying=lying, taken=taken)
    return fid, ftype, dict(detail, how="centre")


if __name__ == "__main__":
    palette = {"field": [(70, 170, 70), (40, 120, 40), (120, 210, 120), (20, 80, 20)],
               "road": [(255, 255, 255), (200, 200, 200), (150, 150, 150), (100, 100, 100)],
               "city": [(40, 110, 220), (20, 60, 160)], "monastery": [(40, 40, 230)]}
    tiles = []
    for t in TYPES:
        lm = label_map(t)
        vis = np.zeros((N, N, 3), np.uint8)
        seen: dict[str, int] = {}
        for k, f in enumerate(TILES[t]["features"]):
            c = palette[f["type"]][seen.get(f["type"], 0) % len(palette[f["type"]])]
            seen[f["type"]] = seen.get(f["type"], 0) + 1
            vis[lm == k] = c
        art = load_edition("c3", N)[t]
        pair = np.vstack([art, vis])
        cv2.putText(pair, t, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(pair, t, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(cv2.copyMakeBorder(pair, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(0, 0, 0)))
    sheet = np.vstack([np.hstack(tiles[i:i + 12]) for i in (0, 12)])
    cv2.imwrite("data/debug/feature_maps.jpg", sheet)
    for t in TYPES:
        lm = label_map(t)
        missing = [f["id"] for k, f in enumerate(TILES[t]["features"]) if not (lm == k).any()]
        if missing:
            print("tile", t, "features with no region:", missing)
    print("sheet written")
