"""Who laid each tile: the turn order inferred over the whole sequence of tiles.

Players take turns in seating order, so the placer of each tile follows from the
placer of the one before - as long as the tracker saw every tile, in the order it
was laid.  It does not always: a tile laid out of sight is counted late or never,
a board that was lost and found again comes back with tiles adopted in bulk.  Each
such hole flips every later turn.

So the sequence is decoded as a hidden-Markov chain (Viterbi, at most 72 steps):

    prior        the next player in seating order, with a small chance of a slip
                 (much more where the tracker was lost, relocated or resynced between
                 two tiles, or where tiles were adopted together)
    evidence     a meeple of colour c that appeared on the tile in its own turn
                 (strong: only the placer may put one there), one found later on an
                 older tile (medium); for the first tile, optionally the side the hand
                 came from (weak: the `first` prior, P_FROM); optionally the side of
                 the chess clock running just before the tile was laid (P_CLOCK)

A hidden move (a tile laid where the camera cannot read it, counted from the change
it makes at the edge of the picture) is an ordinary step: a turn with no evidence.
A tile adopted after an outage ("free") is outside the chain: it was laid some
time before, so it neither advances nor breaks the alternation of the tiles laid
live.  Its placer comes from its own evidence, or from the chain where it sits.
"""
from __future__ import annotations

import math

P_NEW = 0.95          # a meeple seen on the newest tile in its turn has the placer's colour
P_RETRO = 0.85        # a meeple first seen later on an older tile
P_FROM = 0.6          # the side the hand came from (measured: ~65-80% right where it is north/south)
P_CLOCK = 0.9         # the chess clock's running side 1.5 s before the tile was first read (measured on G:
                      # the clock ran for the placer just before the tile was laid in 70 of 71 moves; sampled
                      # 0.5-3 s before the tracker's first read it named the placer for 61 of 66 tiles, 3 of
                      # the other 5 falling in a pause; at the first read itself only 44 of 66)
SLIP = 0.005          # slip between two tiles laid live, nothing unusual between them
SLIP_GAP = 0.25       # slip where the tracker was lost / relocated / resynced, or tiles came in together


def _lik(players: list, ev: list, s: str) -> float:
    n = len(players)
    ll = 0.0
    for colour, w in ev:
        if colour not in players:
            continue
        ll += math.log(w if colour == s else (1.0 - w) / max(n - 1, 1))
    return ll


def infer_placers(players: list, steps: list, first: str | None = None, first_w: float = P_FROM,
                  with_score: bool = False):
    """steps: [{"slip": p, "ev": [(colour, p_right), ...], "free": bool}, ...] in log order.
    `slip` is the chance the alternation breaks between the previous chained tile and this
    one.  Returns the placer of each step (and, with_score, the log-likelihood of the best
    assignment, for comparing where a step of unknown position fits best)."""
    n = len(players)
    if not steps or n == 0:
        return []
    if n == 1:
        return [players[0]] * len(steps)
    nxt = {p: players[(i + 1) % n] for i, p in enumerate(players)}
    prior = {p: math.log(first_w if p == first else (1.0 - first_w) / (n - 1)) if first in players
             else -math.log(n) for p in players}
    chain = [i for i, s in enumerate(steps) if not s.get("free")]
    out: list = [None] * len(steps)
    total = 0.0
    if chain:
        score = {p: prior[p] + _lik(players, steps[chain[0]]["ev"], p) for p in players}
        back = []
        for i in chain[1:]:
            st = steps[i]
            slip = min(max(float(st.get("slip", SLIP)), 1e-6), 0.5)
            new, bp = {}, {}
            for s in players:
                best, arg = -1e18, None
                for r in players:      # stable order: ties keep the earlier player in seating order
                    tr = math.log(1.0 - slip) if nxt[r] == s else math.log(slip / (n - 1))
                    v = score[r] + tr
                    if v > best + 1e-9:
                        best, arg = v, r
                new[s] = best + _lik(players, st["ev"], s)
                bp[s] = arg
            back.append(bp)
            score = new
        s = max(players, key=lambda p: score[p])
        total = score[s]
        path = [s]
        for bp in reversed(back):
            s = bp[s]
            path.append(s)
        path.reverse()
        for i, p in zip(chain, path):
            out[i] = p
    # free tiles: their own evidence, else what the chain says at that point
    prev = None
    for i, st in enumerate(steps):
        if not st.get("free"):
            prev = out[i]
            continue
        ll = {p: _lik(players, st["ev"], p) for p in players}
        best = max(players, key=lambda p: ll[p])
        if st["ev"] and ll[best] > max(v for p, v in ll.items() if p != best) + 1e-9:
            out[i] = best
        else:
            out[i] = nxt[prev] if prev is not None else (first if first in players else players[0])
    return (out, total) if with_score else out

