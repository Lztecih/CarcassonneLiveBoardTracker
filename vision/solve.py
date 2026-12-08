"""Use the rules of Carcassonne as an error-correcting code for the classifier.

Two hard facts constrain what a board can be:
  * touching edges always match (city-city, road-road, field-field)
  * the bag holds a fixed number of each tile type

`solve_board` takes per-cell candidate costs and returns the jointly most plausible
legal board: min-sum belief propagation over shared edges (messages are just 3
numbers - one per edge type), then a most-confident-first decode that enforces both
facts exactly.
"""
from __future__ import annotations

import numpy as np

from .classify import CAND_EDGES, CANDS
from .templates import TILES, TYPES

Cell = tuple[int, int]
SIDES = ((0, -1), (1, 0), (0, 1), (-1, 0))        # N, E, S, W as (di, dj); j grows downward
TYPE_OF = np.array([TYPES.index(t) for t, _ in CANDS])
BAG = np.array([TILES[t]["count"] for t in TYPES])
BIG = 1e6


def legal_mask(cell: Cell, fixed: dict[Cell, int]) -> np.ndarray:
    """Candidates whose edges agree with every already-decided neighbour."""
    ok = np.ones(len(CANDS), bool)
    for s, (di, dj) in enumerate(SIDES):
        n = (cell[0] + di, cell[1] + dj)
        if n in fixed:
            ok &= CAND_EDGES[:, s] == CAND_EDGES[fixed[n], (s + 2) % 4]
    return ok


def solve_board(costs: dict[Cell, np.ndarray], fixed: dict[Cell, int] | None = None,
                bag: np.ndarray | None = None, iters: int = 8, use_bag: bool = True) -> dict[Cell, dict]:
    """Jointly decode a board.

    costs: cell -> cost[78] (lower = better match).  fixed: cells already known.
    Returns cell -> {"cand", "type", "rot", "cost", "margin", "raw"} where `raw` is the
    unconstrained argmin (what the classifier alone would have said).
    """
    fixed = dict(fixed or {})
    cells = [c for c in costs if c not in fixed]
    left = (BAG if bag is None else bag).copy().astype(int)
    for k in fixed.values():
        left[TYPE_OF[k]] -= 1

    # unary costs, with fixed neighbours folded in as hard constraints
    U = {}
    for c in cells:
        u = costs[c].astype(np.float64).copy()
        u[~legal_mask(c, fixed)] += BIG
        U[c] = u

    # min-sum BP; message m[(a, s)] is what cell a tells its neighbour across side s
    nbrs = {c: [(s, (c[0] + di, c[1] + dj)) for s, (di, dj) in enumerate(SIDES)
                if (c[0] + di, c[1] + dj) in U] for c in cells}
    msg = {(c, s): np.zeros(3) for c in cells for s, _ in nbrs[c]}
    for _ in range(iters):
        new = {}
        for c in cells:
            incoming = {s: msg[(n, (s + 2) % 4)] for s, n in nbrs[c]}
            total = U[c].copy()
            for s, m in incoming.items():
                total += m[CAND_EDGES[:, s]]
            for s, _ in nbrs[c]:
                excl = total - incoming[s][CAND_EDGES[:, s]]
                out = np.array([excl[CAND_EDGES[:, s] == e].min(initial=BIG) for e in range(3)])
                out -= out.min()
                new[(c, s)] = np.minimum(out, BIG)
        msg = new
    belief = {}
    for c in cells:
        b = U[c].copy()
        for s, n in nbrs[c]:
            b += msg[(n, (s + 2) % 4)][CAND_EDGES[:, s]]
        belief[c] = b

    # most-confident-first decode with exact edge + bag constraints
    result: dict[Cell, dict] = {}
    decided = dict(fixed)
    todo = set(cells)
    while todo:
        best_cell, best_k, best_margin, best_cost = None, None, -1.0, None
        for c in todo:
            b = belief[c].copy()
            b[~legal_mask(c, decided)] += BIG
            if use_bag:
                b[left[TYPE_OF] <= 0] += BIG / 2
            order = np.argsort(b)[:2]
            margin = b[order[1]] - b[order[0]]
            if b[order[0]] >= BIG / 2:           # nothing legal: decide these last
                margin = -1.0 + 1e-9 * (-b[order[0]])
            if margin > best_margin or best_cell is None:
                best_cell, best_k, best_margin, best_cost = c, int(order[0]), margin, b[order[0]]
        c, k = best_cell, best_k
        t, r = CANDS[k]
        result[c] = {
            "cand": k, "type": t, "rot": r,
            "cost": float(costs[c][k]),
            "margin": float(max(best_margin, 0.0)),
            "legal": bool(best_cost < BIG / 2),
            "raw": int(np.argmin(costs[c])),
        }
        decided[c] = k
        left[TYPE_OF[k]] -= 1
        todo.remove(c)
    return result


def rebalance(assign: dict[Cell, int], costs: dict[Cell, np.ndarray], bag: np.ndarray | None = None,
              locked: frozenset = frozenset(), max_delta: float | None = None) -> list[tuple[Cell, int, int]]:
    """Use the fixed tile counts to find misreads.

    If the board shows more tiles of a type than exist (say five three-way junctions
    when the game has four), one of them is certainly something else.  The one to
    doubt is the one that gives up least by becoming its best alternative - a type
    that still has copies to spare and whose edges fit the neighbours.  Repeat until
    nothing is over-subscribed.  Returns [(cell, old candidate, new candidate)].
    With `max_delta`, a tile that would give up more than that (one read with a large
    margin) is never changed: if only such tiles are left, nothing is done (the caller
    flags it - a phantom elsewhere is the likelier cause).
    """
    bag = BAG if bag is None else bag
    assign = dict(assign)
    changes: list[tuple[Cell, int, int]] = []
    for _ in range(len(assign)):
        used = np.bincount(TYPE_OF[list(assign.values())], minlength=len(TYPES))
        over = set(np.nonzero(used > bag)[0].tolist())
        if not over:
            break
        spare = used[TYPE_OF] < bag[TYPE_OF]
        best = None
        for cell, k in assign.items():
            if cell in locked or cell not in costs or int(TYPE_OF[k]) not in over:
                continue
            others = {c: v for c, v in assign.items() if c != cell}
            ok = legal_mask(cell, others) & spare
            if not ok.any():
                continue
            c = costs[cell]
            alt = int(np.argmin(np.where(ok, c, np.inf)))
            delta = float(c[alt] - c[k])
            if best is None or delta < best[0]:
                best = (delta, cell, alt)
        if best is None or (max_delta is not None and best[0] > max_delta):
            break
        _, cell, alt = best
        changes.append((cell, assign[cell], alt))
        assign[cell] = alt
    return changes


def edge_conflicts(assign: dict[Cell, int]) -> int:
    """Number of touching edge pairs that do not match."""
    bad = 0
    for (i, j), k in assign.items():
        for s in (1, 2):                      # count each pair once: E and S
            di, dj = SIDES[s]
            n = (i + di, j + dj)
            if n in assign and CAND_EDGES[k, s] != CAND_EDGES[assign[n], (s + 2) % 4]:
                bad += 1
    return bad
