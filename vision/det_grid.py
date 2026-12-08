"""Map tile detections to integer board cells from their neighbours alone (no global lattice).

Each detection has a centre c, an angle θ (its x edge, folded into [-45, 45) deg) and a
size s.  For a pair (i, j) the offset c_j - c_i is expressed in i's own axes and in j's
own axes (averaged) in units of the pair's mean size: (a, b), rounded to integers (k, l)
with residual r = max distance from those integers.

Only ONE-STEP links (|k| + |l| = 1) whose touching edges match (city-city, road-road,
field-field, from each tile's recognised candidate) can join a tile to the board:

  1. groups of detections joined by tight one-step matching links (r < TOL) are formed;
     the largest is the BOARD and is walked from its best-connected detection (Prim's
     order, cheapest link first), so every tile gets its cell from the tiles right next to it
     and parts slightly out of line still get consistent cells;
  2. a part pushed further out of line (0.25..0.45 tile) joins the board only if at least
     TWO loose one-step matching links agree on where it goes (a pushed part shares a
     seam; a tile merely lying beside the board touches it at one edge at most);
  3. everything else is ASIDE: each such group keeps its own detections, and `grid_cell`
     is filled in when a tight link of up to two steps puts it on the board's grid (a part
     cut off by a missed detection), else None (a drawn tile lying beside the board).

Reported problems:
    duplicate   two detections walked into the same cell (the weaker one is left out)
    half_step   two detections closer than 0.7 tile (the weaker one is left out)
    loose       a group joined by loose links (pushed out of line)
    conflict    tight one-step links disagreeing with the cells finally given (count)
"""
from __future__ import annotations

import heapq
import math
from collections import Counter

import numpy as np

TOL = 0.25
LOOSE = 0.45
STEP_SIDE = {(1, 0): 1, (0, 1): 2, (-1, 0): 3, (0, -1): 0}       # side of tile i facing its neighbour (N=0 E=1 S=2 W=3)


def _frame_coords(d, ci, cj, s):
    u = np.array([math.cos(d["angle"]), math.sin(d["angle"])])
    v = np.array([-u[1], u[0]])
    dd = cj - ci
    return np.array([dd @ u, dd @ v]) / s


def links(dets: list[dict], max_step: int = 2) -> tuple[list, list]:
    """All pair links (cost, residual, i, j, k, l) with residual < LOOSE, and pairs closer than 0.7 tile."""
    n = len(dets)
    C = np.array([[d["x"], d["y"]] for d in dets], float) if n else np.zeros((0, 2))
    out, close = [], []
    for i in range(n):
        for j in range(i + 1, n):
            s = 0.5 * (dets[i]["size"] + dets[j]["size"])
            dist = float(np.hypot(*(C[j] - C[i])))
            if dist > (max_step + 0.6) * s * 1.42:
                continue
            if dist < 0.7 * s:
                close.append((i, j, dist / s))
                continue
            ab = 0.5 * (_frame_coords(dets[i], C[i], C[j], s) - _frame_coords(dets[j], C[j], C[i], s))
            k = np.round(ab)
            res = float(np.abs(ab - k).max())
            if (k[0] == 0 and k[1] == 0) or max(abs(k)) > max_step or res >= LOOSE:
                continue
            out.append((res + 0.15 * (abs(k[0]) + abs(k[1]) - 1), res, i, j, int(k[0]), int(k[1])))
    return out, close


def edges_match(cands, i: int, j: int, k: int, l: int) -> bool:
    if cands is None:
        return True
    from .classify import CAND_EDGES
    s = STEP_SIDE[(k, l)]
    return bool(CAND_EDGES[cands[i], s] == CAND_EDGES[cands[j], (s + 2) % 4])


def _walk(start: int, adj: dict, members: set) -> dict:
    """Prim's walk over tight one-step links inside `members` -> local cells."""
    cell = {start: (0, 0)}
    taken = {(0, 0)}
    heap = [(c, j, k, l, start) for c, r, j, k, l in adj[start] if j in members]
    heapq.heapify(heap)
    while heap:
        c, j, k, l, i = heapq.heappop(heap)
        if j in cell:
            continue
        cc = (cell[i][0] + k, cell[i][1] + l)
        if cc in taken:
            continue
        cell[j] = cc
        taken.add(cc)
        for c2, r2, j2, k2, l2 in adj[j]:
            if j2 in members and j2 not in cell:
                heapq.heappush(heap, (c2, j2, k2, l2, j))
    return cell


def assign(dets: list[dict], cands=None, anchor: int | None = None) -> dict:
    """detections (+ their recognised candidate index) ->
    {"cells": {det: (i, j)} board only, "aside": [{"dets": [...], "grid_cell": {det: (i, j)} or None}],
     "problems": [...], "anchor": det, "dropped": {det: reason}}"""
    n = len(dets)
    out = {"cells": {}, "aside": [], "problems": [], "anchor": None, "dropped": {}}
    if n == 0:
        return out
    L, close = links(dets)
    bad = set()
    for i, j, r in close:                                     # two detections on one tile: keep the stronger
        weak = i if dets[i]["score"] < dets[j]["score"] else j
        if weak not in bad:
            bad.add(weak)
            out["dropped"][weak] = "half_step"
            out["problems"].append({"kind": "half_step", "det": weak, "other": i + j - weak, "dist_tiles": round(r, 2)})
    tight = {i: [] for i in range(n)}                          # tight one-step matching links
    loose = []                                                 # loose one-step matching links
    any_tight = {i: [] for i in range(n)}                      # tight links of any step (grid alignment of aside groups)
    for cost, res, i, j, k, l in L:
        if i in bad or j in bad:
            continue
        if res < TOL:
            any_tight[i].append((j, k, l))
            any_tight[j].append((i, -k, -l))
        if abs(k) + abs(l) != 1 or not edges_match(cands, i, j, k, l):
            continue
        if res < TOL:
            tight[i].append((cost, res, j, k, l))
            tight[j].append((cost, res, i, -k, -l))
        else:
            loose.append((i, j, k, l))
    good = [i for i in range(n) if i not in bad]
    # groups over tight one-step matching links
    comp_of, comps = {}, []
    for s0 in good:
        if s0 in comp_of:
            continue
        comp, stack = [s0], [s0]
        comp_of[s0] = len(comps)
        while stack:
            a = stack.pop()
            for c, r, b, k, l in tight[a]:
                if b not in comp_of:
                    comp_of[b] = len(comps)
                    comp.append(b)
                    stack.append(b)
        comps.append(comp)
    if anchor is None or anchor in bad:
        main = max(comps, key=lambda c: (len(c), sum(dets[i]["score"] for i in c)))
        anchor = max(main, key=lambda i: (len(tight[i]), dets[i]["score"]))
    board_comp = comp_of[anchor]
    cell = dict(_walk(anchor, tight, set(comps[board_comp])))
    owner = {c: i for i, c in cell.items()}
    joined = {board_comp}
    # pushed parts: a whole group joins if >= 2 loose matching links agree on its offset
    changed = True
    while changed:
        changed = False
        for ci, comp in enumerate(comps):
            if ci in joined:
                continue
            local = _walk(comp[0], tight, set(comp))
            votes = Counter()
            for i, j, k, l in loose:
                for a, b, kk, ll in ((i, j, k, l), (j, i, -k, -l)):
                    if a in cell and b in local:
                        votes[(cell[a][0] + kk - local[b][0], cell[a][1] + ll - local[b][1])] += 1
            if not votes:
                continue
            off, nv = votes.most_common(1)[0]
            if nv < 2:
                continue
            new = {b: (lc[0] + off[0], lc[1] + off[1]) for b, lc in local.items()}
            if any(c in owner for c in new.values()):
                continue
            cell.update(new)
            owner.update({c: b for b, c in new.items()})
            joined.add(ci)
            changed = True
            out["problems"].append({"kind": "loose", "dets": sorted(new), "links": nv})
    # tiles inside board groups that the walk could not place (two in one cell)
    for ci in joined:
        for i in comps[ci]:
            if i not in cell:
                out["dropped"][i] = "duplicate"
                out["problems"].append({"kind": "duplicate", "det": i})
    conflicts = sum(1 for i in cell for c, r, j, k, l in tight[i]
                    if j in cell and (cell[j][0] - cell[i][0], cell[j][1] - cell[i][1]) != (k, l))
    if conflicts:
        out["problems"].append({"kind": "conflict", "links": conflicts // 2})
    for ci, comp in enumerate(comps):
        if ci in joined:
            continue
        local = _walk(comp[0], tight, set(comp))
        votes = Counter()
        for b, lc in local.items():
            for a, k, l in any_tight[b]:
                if a in cell:                                   # b = a + (-k, -l) in the board grid? (link stored from b's side)
                    votes[(cell[a][0] - k - lc[0], cell[a][1] - l - lc[1])] += 1
        grid = None
        if votes:
            off, _ = votes.most_common(1)[0]
            grid = {b: (lc[0] + off[0], lc[1] + off[1]) for b, lc in local.items()}
        out["aside"].append({"dets": sorted(comp), "grid_cell": grid})
    out["cells"] = cell
    out["anchor"] = anchor
    return out
