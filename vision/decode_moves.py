"""Whole-game move decoder: who laid which tile where, and what they did with a meeple.

    python -m vision.decode_moves RUN.json [--clock CLOCK.json] [--at T] [--out moves.json] [--explain]

The tracker's move log holds what it happened to see.  This decoder works the other way
round: a game is the start tile plus one move per tile on the table, by alternating
players, and every move is decoded - from what was read where it was read, and from what
must be true where it was not.  Nothing deduced is passed off as read: each turn says
where its tile comes from (`source`: read / read late / deduced / unknown), `why` for
anything deduced, and `candidates` where the deduction is not unique.

How many moves
--------------
Moves never outnumber tiles: at time T the moves decoded are the tiles on the table at T
minus the start tile.  That count is evidence in its own right, and is built from

    tiles read (live, or read late) + `hidden` events (a tile known to be down, unread)
      + clock turns in which no tile was seen (a stretch of one side's clock with no tile)

A `hidden` event the tracker later withdrew (`hidden_withdrawn`: the cell showed bare table
again - a drawn tile parked on the cloth, a hand) is no evidence and is not counted; the
output's notes list those cells.

When the run shows the game ended (a `final` timeline event at or before T) the count is
the whole box, 72 tiles (71 moves), and the output says so; if the clock then implies a
different number, or ever implies more turns than the box holds, `count_conflict` says
so - no tile is invented to make the numbers meet.  Without a clock and without a `final`
event, only tiles with direct evidence are counted.

The model (one search over the whole game, not a chain of patches)
------------------------------------------------------------------
Hard constraints
  * strict alternation: turn n belongs to the players in seating order from the first one
  * every tile laid live (and every hidden event) is one turn, in time order, sampled on
    the clock 1.5 s before the tracker first read it
  * a tile keeps the date of its live read unless there is positive evidence it was laid
    earlier.  Only a long outage of the tracker (>= LONG_OUTAGE s lost; the tile read in it
    or within ADOPT_SECS after) frees a tile to float back to any turn with no tile of its
    own (after a neighbour was down).  A `hidden` event at a cell whose tile was read later is
    a second candidate date, not a replacement (an edge flicker can raise it long before
    the tile is laid): such a tile floats between its two dates.  A tracker `read_late`
    flag without a long outage is weak: the live date stays, up to WEAK_SPAN s earlier
    costs C_SHIFT.  A clock pause is no evidence (players lay tiles while it is paused).
    When a floating tile could equally fill several turns, `candidates` lists them
  * the number of moves is the count above (a finished game: 71); a clock still running
    or paused at the end (not closed by a press) is the turn in progress, not a move
  * the types of unread tiles are the box minus what was read; a tile at a known cell
    (hidden move) must match its neighbours' edges; a tile seen in hand / set aside that
    is not the next tile read is the tile of the unseen turn in which it was held
  * meeples: the tracker's reading stands unless a rule of the game makes it impossible
    (see rules_pass): the mover's colour on the new tile; a meeple seen leaving for good while
    its feature was not complete was never placed; a meeple read on a feature its own tile
    completes but still seen there after the turn sits on another feature
Weighted preferences (negative log-likelihoods, summed; the cheapest assignment wins)
  * the clock: each stretch of one side's clock is one turn of that side's player.
    A turn whose stretch runs for the other side costs -log(1 - P_CLOCK); a second turn
    in one stretch (a missed press) costs -log(1/70); a stretch with no turn costs
    C_EMPTY unless it is short (a press reversed within a few seconds) or follows such
    a one (the turn it interrupted), which costs C_REV.  A pause does not split a stretch.
  * a meeple seen placed on the newest tile has the mover's colour (P_NEW); one found
    later on an older tile (P_RETRO); the side the hand came from (P_FROM, weak)
  * a turn with no tile seen costs C_UNSEEN, and C_INVIEW more while the whole board was
    in the picture (no edge reached, tracker not lost) - a tile laid then would have been
    read; a tile seen in hand that is not the next one read, with no unseen turn where it
    was held, costs C_ASIDE
  * where no clock runs: the time between tiles (Poisson count of turns in each gap, mean
    turn length = the run's span / the turns), so unseen turns go into long gaps
Guard: where the decoded placer contradicts a tile's direct evidence (a meeple seen placed
on it in its turn, or else the clock side when it was laid, first turn of its stretch) and
the tracker's own placer agrees with that evidence, the evidence wins for that tile
(alternation is broken there and said so); contradictions the tracker does not back are
listed but kept.  All rows are in the output's `guard`.
Ties: the side->player mapping of the clock and the first player are each tried both
ways; equal costs keep the run's own seating order.  Inside the search, equal costs keep
the first path found.

The search is a dynamic programme over a token stream (clock stretch begin, the events
sampled in it in time order, stretch end) with state (turns so far, late tiles used (a bitmask),
turns in this stretch, unseen turns in this gap, previous stretch a reversal).  At most
72 turns, a few hundred tokens; a beam keeps, per number of turns, the states within
BEAM_MARGIN of the best (at most BEAM_WIDTH), and a clock stretch holds at most two turns.
A game takes a few seconds.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import Counter

from carcassonne import tiles as T
from carcassonne.engine import Game
from .jsonio import load_json

P_CLOCK = 0.9
P_NEW = 0.95
P_RETRO = 0.85
P_FROM = 0.6
C_MISS = -math.log(1 / 70)        # a missed press: one stretch holds a second turn
C_EMPTY = 6.0                     # a long stretch with no turn in it
C_REV = 1.5                       # each half of a reversed press (quick stretch + the turn it interrupted)
C_UNSEEN = 2.0                    # a turn whose tile was never seen
C_SHIFT = 3.0                     # a tile read live moved to an earlier turn on a weak "read late" flag
LONG_OUTAGE = 10.0                # the tracker lost the board this long: turns may have gone unseen
WEAK_SPAN = 60.0                  # how much earlier a weakly flagged tile may have been laid
ADOPT_SECS = 30.0                 # tiles read this soon after such an outage may have been laid during it
C_INVIEW = 4.0                    # ... while the whole board was in view (no edge reached, no outage)
C_ASIDE = 4.0                     # a tile seen in hand / set aside that is not the next tile read, and no
                                  # unseen turn where it was held
REV_MAX = 6.0                     # a stretch shorter than this, with no tile, may be a reversed press
LAY_AFTER_FIRST = 1.25            # the tracker first reads a tile ~1.25 s after it is laid
SAMPLE_BEFORE_FIRST = 1.5         # sample the clock this long before the first read
TURN_MEAN = 22.0                  # mean seconds per turn where no clock runs (set from the run: its span / turns)
BEAM_MARGIN = 25.0                # search beam: states this much worse than the best with as many turns are dropped
BEAM_WIDTH = 48
GMAX = 8                          # most unseen turns in one gap between two events
INF = float("inf")


def _nll(p: float) -> float:
    return -math.log(max(p, 1e-9))


def _dur_cost(d: float, k: int, mean: float = TURN_MEAN, trailing: bool = False) -> float:
    """Where no clock runs: cost of a gap of d seconds between two laid tiles holding k unseen
    turns, i.e. k + 1 turn intervals - Poisson with rate d / mean (turn lengths vary a lot, so
    nothing sharper is justified).  After the last tile (trailing) the gap holds k intervals and
    time that is no turn's: cost relative to k = 0, at most a fair share of the gap."""
    lam = max(d, 0.5) / mean
    n = k if trailing else k + 1
    c = -(n * math.log(lam) - lam - math.lgamma(n + 1))
    if trailing:
        c -= lam                                           # relative to no unseen turn (n = 0 costs lam)
    return c


# --------------------------------------------------------------------------- evidence
def _cell(e):
    return (int(e["x"]), int(e["y"]))


def gather(run: dict, at: float | None = None) -> dict:
    """What the run knows at time `at` (default: the end of the run)."""
    tl = [e for e in run["timeline"] if at is None or e.get("t", 0.0) <= at]
    start = next((e for e in tl if e["ev"] == "start"), None)
    t_start = start["t"] if start else (tl[0]["t"] if tl else 0.0)
    t_end = max((e.get("t", 0.0) for e in tl), default=t_start) if at is None else at
    final = next((e for e in tl if e["ev"] == "final"), None)
    tiles: dict = {}
    hidden: dict = {}
    meeples: dict = {}
    sightings: list = []
    withdrawn: list = []
    for e in tl:
        ev = e["ev"]
        if ev == "tile":
            c = _cell(e)
            if c == (0, 0):
                continue
            tiles[c] = {"cell": c, "type": e["type"], "rot": int(e["rot"]) % 4, "read_t": e["t"],
                        "first": e.get("first", e["t"]), "filled": bool(e.get("filled")),
                        "dated": e.get("dated"), "from": e.get("from"), "bootstrap": bool(e.get("bootstrap"))}
        elif ev == "correct" and _cell(e) in tiles:
            tiles[_cell(e)].update(type=e["type"], rot=int(e["rot"]) % 4)
        elif ev == "retract":
            c = _cell(e)
            tiles.pop(c, None)
            meeples.pop(c, None)
        elif ev == "hidden":
            c = _cell(e)
            hidden[c] = {"cell": c, "t0": e.get("t0", e.get("t_lo", e["t"])), "seen_t": e["t"]}
        elif ev == "hidden_withdrawn":
            # the tracker took the hidden move back: its cell showed bare table again (a drawn
            # tile parked there, a hand, a box) - no evidence of a move
            if hidden.pop(_cell(e), None) is not None:
                withdrawn.append(_cell(e))
        elif ev == "meeple":
            c = _cell(e)
            lst = meeples.setdefault(c, [])
            if any(m["colour"] == e["player"] and m["seen"] for m in lst):
                continue                                   # one meeple re-found after a flicker
            lst.append({"colour": e["player"], "feature": e.get("feature"), "ftype": e.get("ftype"),
                        "uv": [e["u"], e["v"]] if "u" in e else None, "retro": bool(e.get("retro")),
                        "seen": True, "t": e["t"]})
        elif ev in ("meeple_gone", "meeple_back", "meeple_ignored"):
            sightings.append((ev, _cell(e), e.get("player"), e["t"], e.get("why")))
        elif ev == "refine":
            for m in meeples.get(_cell(e), []):
                if m["colour"] == e["player"] and m["seen"]:
                    m.update(feature=e["feature"], ftype=e["ftype"])
        elif ev == "claim":
            c = _cell(e)
            lst = meeples.setdefault(c, [])
            if any(m["colour"] == e["player"] and not m["seen"] for m in lst):
                continue                                   # kept beside a seen meeple: a rule may need it
            lst.append({"colour": e["player"], "feature": e.get("feature"), "ftype": e.get("ftype"),
                        "uv": None, "retro": False, "seen": False, "t": e["t"]})
    if at is None and run.get("engine_log"):
        meeples = _final_meeples(run, tiles, meeples)
    flags = {tuple(m["cell"]): set(m.get("flags", [])) for m in run.get("moves", []) if "cell" in m}
    players = [p["id"] for p in run["final_state"]["players"]]
    seats = {p["id"]: p.get("seat") for p in run["final_state"]["players"]}
    withdrawn = [c for c in withdrawn if c not in hidden]  # (raised again later: it stands)
    return {"tiles": tiles, "hidden": hidden, "withdrawn": withdrawn, "meeples": meeples, "flags": flags,
            "players": players,
            "seats": seats, "t_start": t_start, "t_end": t_end, "final": final,
            "start": (start["type"], int(start.get("rot", 0))) if start else (T.START, 0),
            "roi": run.get("roi"), "pitch": (run.get("lattice") or {}).get("pitch"), "timeline": tl,
            "asides": [(e["t"], e["type"]) for e in tl if e["ev"] == "aside" and e.get("type")],
            "edges": [(e["t"], bool(e.get("edge"))) for e in tl if e["ev"] == "tile" and "edge" in e],
            "outages": _outages(tl, t_end),
            "found_again": [e["t"] for e in tl if e["ev"] in ("relocate", "verify")],
            "sightings": sightings,
            "meeple_seen": [(_cell(e), e["player"], e["t"]) for e in tl
                            if e["ev"] in ("meeple", "meeple_back", "meeple_ignored") and e.get("player")]}


def _outages(tl, t_end):
    """Spans in which the tracker had lost the board (a tile laid then cannot be seen)."""
    out, lost = [], None
    for e in tl:
        if e["ev"] == "lost" and lost is None:
            lost = e["t"]
        elif e["ev"] in ("relocate", "verify") and lost is not None:
            out.append((lost, e["t"]))
            lost = None
    if lost is not None:
        out.append((lost, t_end))
    return out


def can_hide(K, lo, hi) -> bool:
    """Could a tile laid between lo and hi have gone unseen?  Only where the board reached the
    edge of the picture (a tile laid beyond it) or while the tracker had lost the board."""
    if any(a < hi and lo < b for a, b in K["outages"]):
        return True
    state = False
    for t, e in K["edges"]:
        if t <= lo:
            state = e
        elif t <= hi and e:
            return True
    return state


def orphan_asides(K, events) -> list:
    """Tiles seen in hand / set aside whose next tile read is of another type: the turn that
    laid them was not seen.  [(t, type)]"""
    seen = sorted((((e["first"] if e.get("first") is not None else e["t"]), e) for e in events),
                  key=lambda p: p[0])                    # by time only: tiles first seen in one frame tie
    out = []
    for ta, typ in K["asides"]:
        nxt = next((e for ts, e in seen if ts >= ta - 1.0), None)
        if nxt is None or (nxt["type"] is not None and nxt["type"] != typ):
            out.append((ta, typ))
    return out


def _final_meeples(run, tiles, seen_tl):
    """The tracker's final meeple decision per tile, from its engine log (what it kept after
    withdrawing claims, refining features, ignoring second meeples), in the same terms as
    the timeline readings: seen meeples (uv, found later or not, from the timeline) and
    claims inferred from the score (instant).  This is the reading the decoder starts from."""
    claims = {(e["x"], e["y"], e.get("feature")) for e in run["timeline"] if e["ev"] == "claim"}
    out = {}
    for e in run["engine_log"]:
        if e.get("op") != "meeple" or not e.get("feature"):
            continue
        c = (int(e["x"]), int(e["y"]))
        tile = tiles.get(c)
        if tile is None:
            continue
        ftype = T.feature_type(tile["type"], e["feature"])
        inferred = (c[0], c[1], e["feature"]) in claims
        lst = out.setdefault(c, [])
        if any(m["colour"] == e["player"] and m["seen"] == (not inferred) for m in lst):
            continue                                       # one meeple re-found after a flicker is one meeple
        tl = next((m for m in seen_tl.get(c, []) if m["colour"] == e["player"] and m["seen"] != inferred), None)
        lst.append({"colour": e["player"], "feature": e["feature"], "ftype": ftype,
                    "uv": tl["uv"] if tl and not inferred else None, "retro": bool(tl and tl["retro"]),
                    "seen": not inferred, "t": e.get("t", 0.0)})
    for c, lst in seen_tl.items():                         # claims the engine log folded into a seen meeple
        for m in lst:
            if not m["seen"] and c in out and not any(not x["seen"] and x["colour"] == m["colour"] for x in out[c]):
                if any(x["seen"] and x["colour"] == m["colour"] for x in out[c]):
                    out[c].append(dict(m))
    return out


def clock_stretches(clock: dict, at: float | None = None) -> list:
    """Stretches in which one side's clock runs: [{side, start, end, pause}].  A pause
    inside a stretch (resumed on the same side) does not split it."""
    evs = sorted((e for e in clock.get("events", []) if at is None or e["t"] <= at), key=lambda e: e["t"])
    out, cur, paused = [], None, None
    for e in evs:
        f = e.get("flags", [])
        if cur is None:
            if e.get("to"):
                cur = {"side": e["to"], "start": e["t"], "end": None, "pause": 0.0}
            continue
        if "pause" in f or e.get("to") is None:
            paused = e["t"]
            continue
        if paused is not None:                             # resumed
            if e["to"] == cur["side"]:
                cur["pause"] += e["t"] - paused
            else:
                cur["end"] = paused
                out.append(cur)
                cur = {"side": e["to"], "start": e["t"], "end": None, "pause": 0.0}
            paused = None
            continue
        cur["end"] = e["t"]
        out.append(cur)
        cur = {"side": e["to"], "start": e["t"], "end": None, "pause": 0.0}
    if cur is not None:
        last = max([float(x["t"]) for x in clock.get("timeline", [])] + [float(clock.get("end") or cur["start"])])
        cur["end"] = paused if paused is not None else (min(at, last) if at is not None else last)
        cur["open"] = True                                 # never closed by a press: the turn in progress
        #   (still running, or paused - a board rebuild or the end - with no press to say a move was made)
        out.append(cur)
    return out


def clock_pauses(clock: dict, at: float | None = None) -> list:
    """[(start, end)] spans in which the clock was paused (no turn is played)."""
    out, p0 = [], None
    for e in sorted(clock.get("events", []), key=lambda e: e["t"]):
        if at is not None and e["t"] > at:
            break
        if "pause" in e.get("flags", []) or (e.get("to") is None and e.get("from") is not None):
            p0 = e["t"]
        elif p0 is not None:
            out.append((p0, e["t"]))
            p0 = None
    if p0 is not None:
        out.append((p0, float("inf") if at is None else at))
    return out


# --------------------------------------------------------------------------- the model
def build_events(K: dict) -> tuple[list, list]:
    """Timed events (one turn each, at a date of their own) and floating tiles (one turn each,
    whose date is in doubt: each has `windows` [(lo, hi, cost, label)] of times it may have
    been laid, and the search picks one).

    A tile keeps the date of its live read unless there is positive evidence it was laid
    earlier.  Positive evidence: the tracker had lost the board long enough for turns to be
    played unseen (LONG_OUTAGE) and read it then or soon after.  A `hidden` event at the
    cell is a second candidate date, not a replacement: an edge flicker can raise one long
    before the tile is laid, so a hidden move whose tile was read later floats between its
    two dates.  A tracker `read_late` flag without a long outage is weak: the live date
    stays preferred, an earlier one costs C_SHIFT."""
    events, undated = [], []
    seat_of = K["seats"]
    long_out = [(a, b) for a, b in K["outages"] if b - a >= LONG_OUTAGE]
    for c, h in K["hidden"].items():
        tile = K["tiles"].get(c)
        if tile is not None:                               # hidden move, tile read later: two dates
            t0, f = h["t0"], tile["first"]
            wins = [(t0 - 2.0, t0 + 2.0, 0.0, "hidden")]
            adopted = any(a - 1.0 <= f <= b + ADOPT_SECS for a, b in long_out)
            if f - LAY_AFTER_FIRST > t0 + 2.0 and not adopted:     # a read soon after a long outage is no live date
                wins.append((f - 3.0, f + 0.5, 0.0, "read"))
            undated.append({"cell": c, "kind": "hidden-read", "type": tile["type"], "rot": tile["rot"],
                            "windows": wins, "first": f, "t0": t0, "source": "read late", "ev": [],
                            "read_t": tile["read_t"],
                            "why": [f"hidden move at t={t0:.1f}, a tile read there at t={tile['read_t']:.1f}"]})
            continue
        events.append({"cell": c, "kind": "hidden", "t": h["t0"], "first": h["t0"], "sample": h["t0"] - 0.5,
                       "type": None, "rot": None, "source": "unknown", "ev": [], "why": []})
    for c, tile in K["tiles"].items():
        if c in K["hidden"]:
            continue
        fl = K["flags"].get(c, set())
        f = tile["first"]
        if tile.get("dated") is not None:
            t = float(tile["dated"])
            events.append({"cell": c, "kind": "tile", "t": t, "first": t, "sample": t - 0.5, "type": tile["type"],
                           "rot": tile["rot"], "source": "read late", "ev": [], "read_t": tile["read_t"],
                           "why": [f"cell seen to flip at t={t:.1f}, tile read at t={tile['read_t']:.1f}"]})
            continue
        strong = None
        if tile.get("bootstrap"):
            strong = "on the table when tracking began"
        elif any(a <= f <= b for a, b in long_out):
            strong = "first read while the tracker had lost the board"
        elif any(0 <= f - b <= ADOPT_SECS for a, b in long_out):
            strong = "read just after the board was found again, after a long outage"
        weak = "flagged read late by the tracker" if "read_late" in fl and not strong else None
        if strong or weak:
            wins = ([(-INF, f + 0.5, 0.0, "late")] if strong else
                    [(f - 3.0, f + 0.5, 0.0, "read"), (f - WEAK_SPAN, f - 3.0, C_SHIFT, "late")])
            undated.append({"cell": c, "kind": "late", "type": tile["type"], "rot": tile["rot"], "windows": wins,
                            "first": f, "source": "read late", "ev": [], "read_t": tile["read_t"], "strong": bool(strong),
                            "why": [f"read at t={tile['read_t']:.1f} ({strong or weak})"]})
            continue
        t = f - LAY_AFTER_FIRST
        e = {"cell": c, "kind": "tile", "t": t, "first": f, "sample": f - SAMPLE_BEFORE_FIRST,
             "type": tile["type"], "rot": tile["rot"], "source": "read", "ev": [], "read_t": tile["read_t"],
             "why": []}
        events.append(e)
    for e in events + undated:
        tile = K["tiles"].get(e["cell"])
        if tile and tile.get("from") in seat_of.values() and e["kind"] in ("tile", "late"):
            p = next(q for q, s_ in seat_of.items() if s_ == tile["from"])
            e["ev"].append((p, P_FROM, f"hand from {tile['from']}"))
    for e in events + undated:
        for m in K["meeples"].get(e["cell"], []):
            if not m["seen"]:
                continue                                   # inferred claims follow the placer: not evidence
            w = P_RETRO if m["retro"] else P_NEW
            e["ev"].append((m["colour"], w, f"{m['colour']} meeple {'found later' if m['retro'] else 'seen placed'}"))
    events.sort(key=lambda e: (e["t"], e["cell"][1], e["cell"][0]))
    # undated tiles: not before a neighbour was down
    lay = {e["cell"]: e["t"] for e in events}
    lay[(0, 0)] = K["t_start"]
    lo = {u["cell"]: INF for u in undated}
    for _ in range(len(undated) + 1):                     # a neighbour read late may be the support too
        for u in undated:
            c = u["cell"]
            nb = [lay.get(n, lo.get(n, INF)) for n in ((c[0], c[1] - 1), (c[0] + 1, c[1]), (c[0], c[1] + 1), (c[0] - 1, c[1]))]
            lo[c] = min(nb + [lo[c]])
    undated.sort(key=lambda u: (u["first"], u["cell"][1], u["cell"][0]))
    for u in undated:
        u["lo"] = lo[u["cell"]] if lo[u["cell"]] < INF else K["t_start"]
        u["hi"] = max(w[1] for w in u["windows"])
    # the board grows connected: what may hold an undated tile up when it is laid
    idx = {u["cell"]: k for k, u in enumerate(undated)}
    for u in undated:
        c = u["cell"]
        nbs = [(c[0], c[1] - 1), (c[0] + 1, c[1]), (c[0], c[1] + 1), (c[0] - 1, c[1])]
        u["nb_t"] = [lay[n] for n in nbs if n in lay]
        u["nb_ud"] = [idx[n] for n in nbs if n in idx]
    return events, undated


def window_cost(u, lo, hi):
    """Cheapest window of a floating tile that meets the gap [lo, hi] (None: none does)."""
    best = None
    for a, b, c, lab in u["windows"]:
        if a <= hi and lo <= b and max(a, u["lo"]) <= hi:
            if best is None or c < best[0]:
                best = (c, lab)
    return best


def _segments(K: dict, events: list, stretches: list | None) -> list:
    """The time line cut into segments, each one clock stretch (side known) or a span
    with no clock (side None); every event is put into the segment holding its sample."""
    t0, t1 = K["t_start"], K["t_end"]
    segs = []
    if stretches:
        if stretches[0]["start"] > t0:
            segs.append({"side": None, "start": t0, "end": stretches[0]["start"], "events": []})
        for s in stretches:
            segs.append({"side": s["side"], "start": s["start"], "end": s["end"], "events": [],
                         "pause": s.get("pause", 0.0), "open": bool(s.get("open"))})
        if stretches[-1]["end"] < t1:
            segs.append({"side": None, "start": stretches[-1]["end"], "end": t1, "events": []})
    else:
        segs.append({"side": None, "start": t0, "end": t1, "events": []})
    for i, e in enumerate(events):
        k = 0
        for j, s in enumerate(segs):
            if s["start"] <= e["sample"]:
                k = j
        segs[k]["events"].append(i)
    for s in segs:
        s["dur"] = s["end"] - s["start"] - s.get("pause", 0.0)
    return segs


def _decode(K, events, undated, segs, players, first, side_map, n_moves, game_over):
    """One hypothesis (first player, clock side -> player).  n_moves None = free count."""
    order = [first] + [p for p in players if p != first]
    n_ud = len(undated)

    def player(j):                                        # j: 1-based turn number
        return order[(j - 1) % len(order)]

    def _evc(ev, p):
        return sum(_nll(w) if c == p else _nll((1 - w) / max(len(players) - 1, 1)) for c, w, _ in ev)

    def ev_cost(i, p):
        return _evc(events[i]["ev"], p)

    def ud_cost(d, p):
        return _evc(undated[d]["ev"], p)

    def turn_cost(seg, r, p):
        side = seg["side"]
        if side is None:
            return 0.0
        if r == 0:
            return _nll(P_CLOCK) if side_map.get(side) == p else _nll(1 - P_CLOCK)
        return C_MISS

    def unseen_ok(seg):
        if seg.get("open") and not game_over:
            return False                                   # a clock still running: the turn is not over
        return game_over or seg["side"] is not None

    orphans = orphan_asides(K, events)

    def unseen_cost(lo, hi):
        return C_UNSEEN + (0.0 if can_hide(K, lo, hi) else C_INVIEW)

    def aside_cost(lo, hi, g):
        return C_ASIDE * sum(1 for ta, _ in orphans if lo <= ta < hi) if g == 0 else 0.0

    cap = n_moves if n_moves is not None else T.TOTAL + 8      # free count: let a clock over the box show itself
    ts = [e["t"] for e in events]
    n_int = (n_moves if n_moves is not None else len(events) + n_ud) - 1
    mean = (max(ts) - min(ts)) / n_int if len(ts) > 1 and n_int > 0 else TURN_MEAN
    mean = max(mean, 5.0)
    # state: (j turns, u bitmask of undated tiles used, r turns in this stretch, g unseen in this gap, q reversal)
    #   -> (cost, node); node = (parent node, action) - a linked list of the choices made
    states = {(0, 0, 0, 0, 0): (0.0, None)}

    def prune(d):
        """Beam: per number of turns so far, the states within BEAM_MARGIN of the best, at most
        BEAM_WIDTH of them (exact unless more than that many near-ties)."""
        best = {}
        for (j, *_), (c, _) in d.items():
            if c < best.get(j, INF):
                best[j] = c
        keep = {}
        for k, v in sorted(d.items(), key=lambda kv: kv[1][0]):
            if v[0] <= best[k[0]] + BEAM_MARGIN:
                n = keep.setdefault(k[0], [])
                if len(n) < BEAM_WIDTH:
                    n.append((k, v))
        return {k: v for lst in keep.values() for k, v in lst}

    def put(d, key, v, node):
        if v < d.get(key, (INF,))[0] - 1e-12:
            d[key] = (v, node)

    pl_cost = {(i, p): ev_cost(i, p) for i in range(len(events)) for p in players}
    ud_pc = {(d, p): ud_cost(d, p) for d in range(n_ud) for p in players}
    budget = (n_moves - len(events) - n_ud) if n_moves is not None else INF   # unseen turns in all

    def expand(states, seg, gap_lo, gap_hi, ev_done):
        """Insert unseen / undated turns into the current gap."""
        out = dict(states)
        frontier = states
        uc = unseen_cost(gap_lo, gap_hi)
        u_ok = unseen_ok(seg)
        cands = [(d, w[0]) for d in range(n_ud) for w in [window_cost(undated[d], gap_lo, gap_hi)] if w is not None]
        cands = [(d, wc, undated[d]) for d, wc in cands
                 if any(t <= gap_hi for t in undated[d]["nb_t"]) or undated[d]["nb_ud"]]
        if not cands and not u_ok:
            return out
        for _ in range(GMAX if seg["side"] is None else 2):   # a clock stretch holds at most a few turns
            nxt = {}
            for (j, u, r, g, q), (c, node) in frontier.items():
                if j >= cap or (seg["side"] is not None and r >= 2):
                    continue
                p = player(j + 1)
                base = c + turn_cost(seg, r, p)
                nr, ng = min(r + 1, 2), min(g + 1, GMAX)
                # a floating tile: any one not yet used whose window meets this gap
                for d, wc, ud in cands:
                    if u >> d & 1:
                        continue
                    if not (any(t <= gap_hi for t in ud["nb_t"]) or any(u >> k & 1 for k in ud["nb_ud"])):
                        continue                            # nothing beside it yet
                    put(nxt, (j + 1, u | 1 << d, nr, ng, q), base + wc + ud_pc[(d, p)], (node, ("D", d, gap_lo, gap_hi)))
                if u_ok and j - ev_done - bin(u).count("1") < budget:
                    put(nxt, (j + 1, u, nr, ng, q), base + uc, (node, ("U", gap_lo, gap_hi)))
            nxt = {k: v for k, v in nxt.items() if v[0] < out.get(k, (INF,))[0] - 1e-12}
            if not nxt:
                break
            out.update(nxt)
            frontier = nxt
        return out

    ev_done = 0
    for si, seg in enumerate(segs):
        new = {}
        for (j, u, r, g, q), (c, node) in states.items():   # stretch begins: r = 0, g = 0 (q carried)
            put(new, (j, u, 0, 0, q), c, (node, ("S", si)))
        states = prune(new)
        gap_lo = seg["start"]
        for i in seg["events"]:
            e = events[i]
            states = prune(expand(states, seg, gap_lo, e["t"], ev_done))
            new = {}
            for (j, u, r, g, q), (c, node) in states.items():
                if j >= cap:
                    continue
                p = player(j + 1)
                v = c + turn_cost(seg, r, p) + pl_cost[(i, p)] + aside_cost(gap_lo, e["t"], g)
                if seg["side"] is None:
                    v += _dur_cost(e["t"] - gap_lo, g, mean)
                put(new, (j + 1, u, min(r + 1, 2), 0, q), v, (node, ("E", i)))
            states = prune(new)
            ev_done += 1
            gap_lo = e["t"]
        states = prune(expand(states, seg, gap_lo, seg["end"], ev_done))
        new = {}
        last = si == len(segs) - 1
        for (j, u, r, g, q), (c, node) in states.items():
            v, nq = c + aside_cost(gap_lo, seg["end"], g), 0
            if seg["side"] is None and g:                   # unseen turns after the last event of a span
                d = seg["end"] - gap_lo                     # (the time after the last turn is no turn's)
                v += _dur_cost(d, g, mean, trailing=last) - (0.0 if last else _dur_cost(d, 0, mean))
            elif r == 0 and seg.get("open"):
                pass                                        # the turn in progress, no tile yet
            elif r == 0:
                if seg["dur"] < REV_MAX:
                    v, nq = v + C_REV, 1
                elif q:
                    v += C_REV
                else:
                    v += C_EMPTY
            put(new, (j, u, 0, 0, nq), v, (node, ("X", si)))
        states = prune(new)
    ends = [(c, k) for k, (c, _) in states.items() if k[1] == (1 << n_ud) - 1 and (n_moves is None or k[0] == n_moves)]
    if not ends:
        return None
    cost, key = min(ends, key=lambda x: (x[0], -x[1][0]))
    acts, node = [], states[key][1]
    while node is not None:
        node, act = node
        acts.append(act)
    acts.reverse()
    turns, si = [], None
    for a in acts:
        if a[0] == "S":
            si = a[1]
        elif a[0] in ("E", "U", "D"):
            turns.append({"act": a, "seg": si, "player": player(len(turns) + 1)})
    return {"cost": cost, "turns": turns, "first": first, "side_map": side_map, "order": order}


def solve(K, events, undated, stretches, n_moves, game_over):
    players = K["players"]
    segs = _segments(K, events, stretches)
    sides = sorted({s["side"] for s in segs if s["side"]})
    maps = [dict(zip(sides, perm)) for perm in itertools.permutations(players, len(sides))] if sides else [{}]
    best = None
    for side_map in maps:
        for first in players:
            r = _decode(K, events, undated, segs, players, first, side_map, n_moves, game_over)
            if r is None:
                continue
            # ties keep the run's own seating order (players[0] first) and the clock's
            # seat mapping (a = north)
            seat_ok = all(K["seats"].get(p) == {"a": "north", "b": "south"}.get(s) for s, p in side_map.items())
            rank = (round(r["cost"], 6), first != players[0], not seat_ok)
            if best is None or rank < best[0]:
                best = (rank, r)
    if best is None:
        return None, segs
    return best[1], segs


# --------------------------------------------------------------------------- tiles
def _neighbours(c):
    return [((c[0] + dx, c[1] + dy), s) for s, (dx, dy) in T.DELTA.items()]


def _pattern(board, c):
    out = []
    for (n, s) in _neighbours(c):
        t = board.get(n)
        out.append(T.rot_edges(t[0], t[1])[T.opposite(s)] if t else "?")
    return "".join(out)


def _fits(board, c, types):
    pat = _pattern(board, c)
    return [(t, r) for t, r in T.fitting(pat) if t in types]


def _cam_model(K):
    """Affine cell -> camera pixel from the last tiles read (after the last relocation)."""
    tl = K["timeline"]
    t_reloc = max((e["t"] for e in tl if e["ev"] in ("relocate", "verify", "lost")), default=-1)
    pts = [(e["x"], e["y"], e["cam"][0], e["cam"][1]) for e in tl
           if e["ev"] == "tile" and e.get("cam") and e["t"] > t_reloc]
    if len(pts) < 4:
        pts = [(e["x"], e["y"], e["cam"][0], e["cam"][1]) for e in tl if e["ev"] == "tile" and e.get("cam")][-12:]
    if len(pts) < 4:
        return None
    import numpy as np
    A = np.array([[x, y, 1.0] for x, y, _, _ in pts])
    U = np.array([[u, v] for _, _, u, v in pts])
    M, *_ = np.linalg.lstsq(A, U, rcond=None)
    return lambda c: (float(c[0] * M[0, 0] + c[1] * M[1, 0] + M[2, 0]),
                      float(c[0] * M[0, 1] + c[1] * M[1, 1] + M[2, 1]))


def _out_of_view(K, cam, c):
    roi, pitch = K.get("roi"), K.get("pitch") or 60.0
    if cam is None or not roi:
        return True
    u, v = cam(c)
    h = 0.5 * pitch
    return u - h < roi[0] or u + h > roi[2] or v - h < roi[1] or v + h > roi[3]


def assign_tiles(K, turns, events, undated, game_over):
    """Types of the tiles not read, solved jointly: the box minus what was read; a tile at a
    known cell (hidden move) must fit its neighbours; a tile seen in hand / set aside just
    before a turn whose tile was not read is that turn's tile.  Unknown cells: candidate
    cells out of the camera's view."""
    board = {(0, 0): K["start"]}
    for e in events:
        if e["type"] is not None:
            board[e["cell"]] = (e["type"], e["rot"])
    for u in undated:
        board[u["cell"]] = (u["type"], u["rot"])
    left = Counter(T.COUNTS)
    for t, _ in board.values():                            # the start tile included
        left[t] -= 1
    over = {t: -n for t, n in left.items() if n < 0}
    left = +left
    slots_cell = [x for x in turns if x["act"][0] == "E" and events[x["act"][1]]["type"] is None]
    slots_free = [x for x in turns if x["act"][0] == "U"]
    notes = []
    if over:
        notes.append("more tiles read than the box holds: " + ", ".join(f"{t} x{n}" for t, n in over.items()))
    n_unread = len(slots_cell) + len(slots_free)
    if game_over and sum(left.values()) != n_unread:
        notes.append(f"box remainder {sum(left.values())} tiles for {n_unread} unread turns")
    # tiles seen in hand: pin the unread turn they belong to
    seen = sorted(((e["first"] if e.get("first") is not None else e["t"]), i) for i, e in enumerate(events))
    for ta, typ in K["asides"]:
        nxt = next((i for ts, i in seen if ts >= ta - 1.0), None)
        if nxt is not None and events[nxt]["type"] is None:
            for x in slots_cell:
                if x["act"][1] == nxt:
                    x["pin"] = (typ, ta)
        elif nxt is None or events[nxt]["type"] != typ:
            for x in slots_free:
                lo, hi = x["act"][1], x["act"][2]
                if lo <= ta < hi and "pin" not in x:
                    x["pin"] = (typ, ta)
                    break
    opts = []
    for x in slots_cell:
        c = events[x["act"][1]]["cell"]
        f = sorted({t for t, _ in _fits(board, c, set(left))})
        if x.get("pin") and x["pin"][0] in f:
            f = [x["pin"][0]]
        opts.append(f)
    pins = Counter(x["pin"][0] for x in slots_free if x.get("pin"))

    def solutions(pins):
        out = []
        for combo in itertools.product(*opts) if opts else [()]:
            need = Counter(combo) + pins
            if any(left[t] < n for t, n in need.items()):
                continue
            rest = left - need
            if game_over and sum(rest.values()) < len(slots_free) - sum(pins.values()):
                continue
            out.append((combo, rest))
        return out

    sols = solutions(pins)
    if not sols and pins:
        notes.append("tiles seen in hand do not fit the box: ignored")
        for x in slots_free:
            x.pop("pin", None)
        pins = Counter()
        sols = solutions(pins)
    for k, x in enumerate(slots_cell):
        c = events[x["act"][1]]["cell"]
        types = sorted({s[0][k] for s in sols})
        x["tile_candidates"] = types
        x["fit"] = [(t, r) for t, r in _fits(board, c, set(types))]
    # free slots: the remainder (if every known-cell slot is decided, it is exact)
    rest_union = Counter()
    for _, rest in sols:
        rest_union |= rest
    cam = _cam_model(K)
    known = set(board) | {events[x["act"][1]]["cell"] for x in slots_cell}
    ring, frontier = set(), set()
    for c in known:
        for n, _ in _neighbours(c):
            if n not in known:
                frontier.add(n)
    for c in frontier:
        if _out_of_view(K, cam, c) and _fits(board, c, set(rest_union)):
            ring.add(c)
    ring2 = set()
    for c in ring:
        for n, _ in _neighbours(c):
            if n not in known and n not in ring and _out_of_view(K, cam, n):
                ring2.add(n)
    cells = sorted(ring, key=lambda c: (c[1], c[0])) + sorted(ring2, key=lambda c: (c[1], c[0]))
    for x in slots_free:
        x["tile_candidates"] = [x["pin"][0]] if x.get("pin") else sorted(rest_union)
        x["cell_candidates"] = cells
    return notes, len(ring), len(ring2)


# --------------------------------------------------------------------------- output
def _meeple_cands(K, cell):
    """What the tracker read on this tile, in the tracker's own order of trust: a meeple seen
    placed in its turn, one found later, then a claim inferred from the score."""
    ms = K["meeples"].get(cell, [])
    return [m for m in ms if m["seen"] and not m["retro"]] + [m for m in ms if m["seen"] and m["retro"]] \
        + [m for m in ms if not m["seen"]]


def _meeple_out(m, mover, why):
    if m is None:
        return None
    colour = m["colour"]
    if not m["retro"] and colour != mover:
        why.append(f"meeple {'seen as' if m['seen'] else 'claim credited to'} {colour}, "
                   f"but only the mover may place on the new tile: {mover}")
        colour = mover
    out = {"colour": colour, "feature_type": m["ftype"]}
    if m.get("uv"):
        out["uv"] = [round(float(m["uv"][0]), 2), round(float(m["uv"][1]), 2)]
    if m.get("feature"):
        out["feature_id"] = m["feature"]
    if not m["seen"]:
        out["instant"] = True
    return out


def decode(run: dict, clock: dict | None = None, at: float | None = None) -> dict:
    K = gather(run, at)
    stretches = clock_stretches(clock, at) if clock else None
    K["clock_pauses"] = clock_pauses(clock, at) if clock else []
    events, undated = build_events(K)
    game_over = K["final"] is not None
    n_ev = len(events) + len(undated)
    # free count: what the evidence alone supports (clock turns with no tile seen)
    free, segs = solve(K, events, undated, stretches, None, False)
    n_free = len(free["turns"]) if free else n_ev
    conflict = []
    if game_over:
        n_moves = T.TOTAL - 1
        basis = "game ended (final event at t=%.1f): the whole box, %d tiles" % (K["final"]["t"], T.TOTAL)
        if n_free > n_moves:
            conflict.append(f"the evidence (clock turns included) implies {n_free} moves, the box allows {n_moves}")
        if n_ev > n_moves:
            conflict.append(f"{n_ev} tiles evidenced, more than the box allows")
    else:
        n_moves = min(n_free, T.TOTAL - 1)
        basis = "evidence only: tiles read + hidden events + clock turns with no tile"
        if n_free > T.TOTAL - 1:
            conflict.append(f"clock implies {n_free} moves, more than the box holds")
    best, segs = solve(K, events, undated, stretches, n_moves, game_over)
    if best is None:                                       # cannot place every event: fall back to the evidence count
        conflict.append(f"no consistent assignment with {n_moves} moves; using {n_free}")
        n_moves = n_free
        best = free
    turns = best["turns"]
    guard = direct_evidence_guard(run, K, turns, events, undated, segs, best["side_map"])
    notes, _, _ = assign_tiles(K, turns, events, undated, game_over)
    if K["withdrawn"]:
        notes.append("hidden moves the tracker withdrew (bare table again), not counted: "
                     + ", ".join(f"({x}, {y})" for x, y in K["withdrawn"]))
    n_hidden_unread = sum(1 for e in events if e["kind"] == "hidden" and e["type"] is None)
    n_read = sum(1 for e in events if e["type"] is not None and e["kind"] == "tile" and e["source"] == "read")
    n_late = sum(1 for e in events if e["source"] == "read late") + len(undated)
    clock_unseen_free = (n_free - n_ev) if stretches else 0
    out_turns = []
    in_seg = Counter()
    for n, x in enumerate(turns, 1):
        in_seg[x["seg"]] += 1
        sg = segs[x["seg"]] if x["seg"] is not None else None
        clock_why = []
        if sg is not None and sg["side"] is not None:
            if in_seg[x["seg"]] > 1:
                clock_why.append("a second turn in one clock stretch: a press was missed")
            elif best["side_map"].get(sg["side"]) != x["player"]:
                clock_why.append(f"the clock ran for {best['side_map'].get(sg['side'])}, but alternation says "
                                 f"{x['player']}")
        seg = segs[x["seg"]] if x["seg"] is not None else None
        a = x["act"]
        why = []
        ent = {"n": n, "player": x["player"]}
        evid = []
        if seg is not None and seg["side"] is not None:
            evid.append(f"clock {seg['side']} ({best['side_map'].get(seg['side'])}) {seg['start']:.1f}-{seg['end']:.1f}")
        if a[0] in ("E", "D"):
            e = events[a[1]] if a[0] == "E" else undated[a[1]]
            ent["cell"] = list(e["cell"])
            evid += [lab + f" ({c})" for c, _, lab in e["ev"]]
            why += e["why"]
            if a[0] == "E":
                ent["t"] = round(e["t"], 2)
            if e["type"] is not None:
                ent["type"], ent["rot"], ent["source"] = e["type"], e["rot"], e["source"]
            if a[0] == "D":
                wc = window_cost(e, a[2], a[3])
                lab = wc[1] if wc else "late"
                if lab == "hidden":
                    ent["t"] = round(e["t0"], 2)
                    why.append("laid at the hidden move's date")
                elif lab == "read":
                    ent["t"] = round(e["first"] - LAY_AFTER_FIRST, 2)
                    ent["source"] = "read"
                    why.append("laid when it was read" + (" (the hidden event there was not its turn)"
                                                        if e["kind"] == "hidden-read" else ""))
                else:
                    ent["t"] = round(min(e["first"], a[3]), 2)
                    why.append(f"placed in a turn with no tile of its own (gap {a[2]:.1f}-{a[3]:.1f})")
                at_turn = {y["act"][1]: m for m, y in enumerate(turns, 1) if y["act"][0] == "D"}
                my_cost = wc[0] if wc else 0.0

                def fits(tile, m, where, ceiling):          # tile in turn m, other floating tiles at `where`
                    lo_, hi_ = turns[m - 1]["act"][-2], turns[m - 1]["act"][-1]
                    w = window_cost(tile, lo_, hi_)
                    return (w is not None and w[0] <= ceiling
                            and (any(t <= hi_ for t in tile["nb_t"])
                                 or any(where.get(k, 999) < m for k in tile["nb_ud"])))

                alt = []
                for m, y in enumerate(turns, 1):           # swap with another turn with no tile of its own
                    if m == n or y["act"][0] not in ("D", "U"):
                        continue
                    where = dict(at_turn)
                    where[a[1]] = m
                    if y["act"][0] == "D":
                        where[y["act"][1]] = n
                        oc = window_cost(undated[y["act"][1]], y["act"][2], y["act"][3])
                        if not fits(undated[y["act"][1]], n, where, oc[0] if oc else 0.0):
                            continue
                    if fits(e, m, where, my_cost):
                        alt.append(m)
                if alt:
                    ent["candidates"] = {"turns": sorted(alt + [n]),
                                         "players": sorted({turns[m - 1]["player"] for m in alt + [n]})}
                    why.append("its turn is not unique: it could equally fill turn(s) " + ", ".join(map(str, alt))
                               + (" (so the placer is not certain)" if len(ent["candidates"]["players"]) > 1 else ""))
            if e["type"] is not None:
                pass
            else:                                          # hidden, never read
                fit = x.get("fit", [])
                types = sorted({t for t, _ in fit})
                if len(fit) == 1:                          # fitting() lists rotations up to symmetry
                    ent["type"], ent["rot"], ent["source"] = fit[0][0], fit[0][1], "deduced"
                    why.append(f"hidden move at t={e['t']:.1f}; "
                               + (f"tile seen in hand at t={x['pin'][1]:.1f}, " if x.get("pin") else "")
                               + f"box minus tiles read, fitting the neighbours: only {fit[0][0]} rot {fit[0][1]}")
                else:
                    ent["type"], ent["rot"], ent["source"] = None, None, "unknown"
                    if len(types) == 1:
                        ent["type"] = types[0]
                        why.append(f"hidden move; type {types[0]} is the only fit but its rotation is not unique")
                    else:
                        why.append(f"hidden move; tile not read, {len(fit)} type/rotations from the box fit")
                    ent["candidates"] = [{"type": t, "rot": r} for t, r in fit]
            ent["_mc"] = _meeple_cands(K, e["cell"])
            ent["meeple"] = _meeple_out(ent["_mc"][0] if ent["_mc"] else None, x["player"], why)
            if ent["meeple"] is None and e["type"] is None:
                ent["meeple_source"] = "unknown"
        else:                                              # a turn with no tile seen
            lo, hi = a[1], a[2]
            ent["t"] = round(hi - 1.75 if seg and seg["side"] else (lo + hi) / 2, 2)
            ent["cell"] = None
            types = x.get("tile_candidates", [])
            cells = x.get("cell_candidates", [])
            ent["type"] = types[0] if len(types) == 1 else None
            ent["rot"] = None
            ent["source"] = "unknown"
            ent["meeple"] = None
            ent["meeple_source"] = "unknown"
            if seg is not None and seg["side"] is not None:
                why.append(f"clock ran for {best['side_map'].get(seg['side'])} {seg['start']:.1f}-{seg['end']:.1f} "
                           "with no tile seen")
            elif game_over:
                why.append("the game ended with all 72 tiles down; this turn's tile was never seen")
            if x.get("pin"):
                why.append(f"tile type {x['pin'][0]}: seen in hand / set aside at t={x['pin'][1]:.1f} and not the "
                           "next tile read; cell not seen")
            else:
                why.append("tile type " + (types[0] if len(types) == 1 else "one of " + "/".join(types))
                           + " (box minus tiles read); cell not seen")
            ent["candidates"] = {"types": types, "cells": [list(c) for c in cells[:40]],
                                 "cells_total": len(cells)}
        why += clock_why
        if x.get("guard"):
            why.append(x["guard"])
        if why:
            ent["why"] = "; ".join(why)
        ent["evidence"] = evid
        out_turns.append(ent)
    res = {
        "start_tile": {"cell": [0, 0], "type": K["start"][0], "rot": K["start"][1]},
        "at": at if at is not None else round(K["t_end"], 2),
        "count": {"moves": len(out_turns), "tiles_on_table": len(out_turns) + 1, "basis": basis,
                  "tiles_read_live": n_read, "tiles_read_late": n_late, "hidden_unread": n_hidden_unread,
                  "clock_turns_no_tile": clock_unseen_free, "evidence_moves": n_free,
                  "moves_from_game_end_only": max(len(out_turns) - n_free, 0),
                  "game_ended": game_over, "count_conflict": conflict or None},
        "model": {"first": best["first"], "order": best["order"],
                  "clock_sides": best["side_map"] or None, "cost": round(best["cost"], 3),
                  "clock": bool(stretches)},
        "sources": dict(Counter(t["source"] for t in out_turns)),
        "notes": notes,
        "guard": guard,
        "turns": out_turns,
    }
    res["checks"] = rules_pass(K, out_turns)
    return res


def direct_evidence_guard(run, K, turns, events, undated, segs, side_map) -> list:
    """The decoder must not do worse than the tracker's own order where its evidence is weak.
    A tile's direct evidence is the colour of a meeple seen placed on it in its own turn, or
    else the side of the clock in the stretch where it was laid (only when it is the first
    turn of that stretch: a second one is a missed press).  Where the decoded placer
    contradicts that evidence and the tracker's own placer agrees with it, the evidence wins:
    the turn gets the evidence's player (strict alternation is broken there, and said so).
    Returns one row per such tile.  Changes the turns in place."""
    tracker = {(b["x"], b["y"]): b.get("player") for b in run.get("board", [])}
    first_in_seg = {}
    rows = []
    for n, x in enumerate(turns, 1):
        a = x["act"]
        if x["seg"] is not None and x["seg"] not in first_in_seg:
            first_in_seg[x["seg"]] = n
        if a[0] not in ("E", "D"):
            continue
        e = events[a[1]] if a[0] == "E" else undated[a[1]]
        own = [c for c, w, lab in e["ev"] if w == P_NEW]
        direct, how = None, None
        if own and len(set(own)) == 1:
            direct, how = own[0], "own-turn meeple colour"
        else:
            sg = segs[x["seg"]] if x["seg"] is not None else None
            if sg is not None and sg["side"] is not None and first_in_seg.get(x["seg"]) == n:
                direct, how = side_map.get(sg["side"]), "clock side when it was laid"
        tr = tracker.get(tuple(e["cell"]))
        if direct and direct != x["player"] and tr != direct:
            rows.append({"n": n, "cell": list(e["cell"]), "decoded": x["player"], "tracker": tr,
                         "evidence": how, "kept": x["player"], "note": "evidence contradicted; tracker does not back it"})
        if direct and direct != x["player"] and tr == direct:
            rows.append({"n": n, "cell": list(e["cell"]), "decoded": x["player"], "tracker": tr,
                         "evidence": how, "kept": direct})
            x["player"] = direct
            x["guard"] = f"alternation said {rows[-1]['decoded']}, but the {how} and the tracker say {direct}: kept {direct}"
    return rows


def _removals(K, last_tile_t):
    """(cell, colour) -> time the tracker saw a meeple leave the tile for good, before the last
    tile was laid (meeples cleared at the end of the game do not count)."""
    out = {}
    for ev, c, col, t, why in K["sightings"]:
        if ev == "meeple_gone" and t < last_tile_t and why in ("absent", "young"):
            # seen gone on clear looks ("absent": the tile's own art where it stood; "young":
            # missing on looks that could see it).  Not "eighth": that is the tracker's own
            # bookkeeping (an eighth meeple out), not a sighting.
            out[(c, col)] = t
        elif ev == "meeple_back":
            out.pop((c, col), None)
    return out


def _replay(K, turns, check=False):
    """Replay the decoded moves; returns (engine, notes, {turn index: time its meeple went back})."""
    g = Game(K["players"], start_rot=K["start"][1])
    notes, back, placed = [], {}, {}
    done_at: dict = {}                                    # (cell, feature id) -> turn index when completed
    for k, t in enumerate(turns):
        if t.get("cell") is None or t.get("type") is None or t.get("rot") is None:
            continue
        c = tuple(t["cell"])
        if check:
            prob = g.check_placement(c[0], c[1], t["type"], t["rot"])
            if prob == ["no_neighbour"]:
                notes.append(f"turn {t['n']} {c}: no neighbour down yet (an unseen tile must lie beside it)")
            elif prob:
                notes.append(f"turn {t['n']} {c}: {', '.join(prob)}")
        g.place_tile(c[0], c[1], t["type"], t["rot"], player=t["player"], strict=False)
        t["_complete"] = {f["id"]: bool(g.groups[g.group_of(c[0], c[1], f["id"])]["complete"])
                          for f in T.features(t["type"], t["rot"])}
        t["_open"] = [f for f in T.features(t["type"], t["rot"])
                      if not (f["type"] != "field" and t["_complete"][f["id"]])
                      and not g.group_meeples(g.group_of(c[0], c[1], f["id"]))]
        m = t.get("meeple")
        if m and m.get("feature_id"):
            if check and g.meeples_left(m["colour"]) <= 0:
                notes.append(f"turn {t['n']}: {m['colour']} has no meeple left")
            g.place_meeple(c[0], c[1], m["colour"], feature=m["feature_id"], strict=False)
            placed[k] = (c, m["colour"])
        g.end_turn()
        for (x, y), tl_ in g.board.items():
            for f in T.features(tl_["type"], tl_["rot"]):
                if f["type"] != "field" and ((x, y), f["id"]) not in done_at \
                        and g.groups[g.group_of(x, y, f["id"])]["complete"]:
                    done_at[((x, y), f["id"])] = k
        t["_done_at"] = done_at
        on = {(mp["x"], mp["y"], mp["player"]) for mp in g.meeples}
        for kk, (cc, col) in list(placed.items()):
            if (cc[0], cc[1], col) not in on:
                back[kk] = t.get("t")
                del placed[kk]
    return g, notes, back


def rules_pass(K, turns) -> list:
    """The meeple rules.  The tracker's own reading of each tile stands unless a rule of the
    game makes it impossible - never because of a size or duration threshold:
      * only the mover places a meeple on the new tile (its colour is the mover's);
      * a meeple leaves the board only when its feature is completed and scored (or at the
        end of the game).  So (a) a meeple the tracker saw leave for good while its feature
        was not complete was never placed there: the next reading of that tile (a claim
        inferred from the score) stands instead, or none; and (b) a meeple read on a feature
        its own tile completes, which the tracker still sees on the tile after the turn, is
        on another feature of that tile (the open one nearest to where it was seen);
      * edges must match, the board grows connected, seven meeples each.
    Changes the turns in place; returns the notes."""
    last_tile = max((t["t"] for t in turns if t.get("t") is not None and t.get("cell")), default=INF)
    gone = _removals(K, last_tile)
    for _ in range(3):                                    # a dropped meeple can change what follows
        _, _, back = _replay(K, turns)
        changed = False
        for k, t in enumerate(turns):
            m, cands = t.get("meeple"), t.get("_mc") or []
            if not m or m.get("instant") or not cands:
                continue
            c = tuple(t["cell"])
            t_rm = gone.get((c, m["colour"]))
            if t_rm is None:
                continue
            t_back = back.get(k)
            if t_back is not None and t_back <= t_rm + 5.0:
                continue                                  # it went back with its scored feature
            # it left when another feature of this tile was scored: it stood on that feature
            done_at = turns[-1].get("_done_at", {})
            times = [u.get("t") for u in turns]

            def left_with(kk):                            # completed by turn kk; taken off by the turn after next
                if kk is None or kk < k or times[kk] is None or times[kk] > t_rm + 5.0:
                    return False
                nxt2 = next((times[j] for j in range(kk + 2, len(turns)) if times[j] is not None), INF)
                return nxt2 > t_rm
            alts = [f for f in T.features(t["type"], t["rot"])
                    if f["type"] != "field" and f["id"] != m.get("feature_id")
                    and left_with(done_at.get((c, f["id"]))) and done_at.get((c, f["id"])) != k]
            if alts:
                uv = m.get("uv")
                anc = T.anchors(t["type"], t["rot"])
                f = min(alts, key=lambda f: min((a_[0] - uv[0]) ** 2 + (a_[1] - uv[1]) ** 2 for a_ in anc[f["id"]])
                        if uv else 0.0)
                why = [f"the tracker read a {m['colour']} {m['feature_type']} meeple here; it left for good at "
                       f"t={t_rm:.0f}, just after {f['type']} {f['id']} of this tile was completed and scored, while "
                       f"{m['feature_id']} was not complete - a meeple leaves only with its scored feature, so it "
                       f"stood on {f['type']} {f['id']}"]
                m["feature_id"], m["feature_type"] = f["id"], f["type"]
                t["meeple_source"] = "deduced"
                t["why"] = "; ".join(([t["why"]] if t.get("why") else []) + why)
                changed = True
                continue
            rest = [x for x in cands if not (x["seen"] and x["colour"] == m["colour"] and x["feature"] == m.get("feature_id"))]
            nxt = rest[0] if rest else None
            why = [f"the tracker read a {m['colour']} {m['feature_type']} meeple here but saw it leave for good at "
                   f"t={t_rm:.0f} while no feature of this tile was being scored - a meeple leaves only when its "
                   f"feature is scored, so it was never placed: "
                   + ("the claim inferred from the score stands" if nxt else "no meeple")]
            t["meeple"] = _meeple_out(nxt, t["player"], why)
            t["_mc"] = rest
            t["meeple_source"] = "deduced"
            t["why"] = "; ".join(([t["why"]] if t.get("why") else []) + why)
            changed = True
        if not changed:
            break
    _replay(K, turns)
    for k, t in enumerate(turns):                         # (b): read on a feature its own tile completes
        m = t.get("meeple")
        if not m or m.get("instant") or not m.get("feature_id") or not t.get("_complete", {}).get(m["feature_id"]):
            continue
        if m["feature_type"] == "field":
            continue
        c = tuple(t["cell"])
        t_end = next((u["t"] for u in turns[k + 1:] if u.get("t") is not None), INF)
        later = [ts for cc, col, ts in K["meeple_seen"] if cc == c and col == m["colour"] and ts > t_end]
        cand = t.get("_open") or []
        if not later or not cand:
            continue
        uv = m.get("uv")
        if uv:
            anc = T.anchors(t["type"], t["rot"])
            f = min(cand, key=lambda f: min((a[0] - uv[0]) ** 2 + (a[1] - uv[1]) ** 2 for a in anc[f["id"]]))
        elif len({x["type"] for x in cand}) == 1:
            f = cand[0]
        else:
            continue
        why = (f"meeple read on {m['feature_type']} {m['feature_id']}, which this tile completes (it would go back "
               f"at the end of the turn), but the tracker still saw it on the tile at t={later[0]:.0f}: it is on "
               f"{f['type']} {f['id']}, the open feature nearest to where it stood")
        m["feature_id"], m["feature_type"] = f["id"], f["type"]
        t["meeple_source"] = "deduced"
        t["why"] = "; ".join(([t["why"]] if t.get("why") else []) + [why])
    _, notes, _ = _replay(K, turns, check=True)
    for t in turns:
        for k in ("_mc", "_complete", "_open", "_done_at"):
            t.pop(k, None)
    return notes


def explain(res: dict) -> str:
    lines = []
    c = res["count"]
    lines.append(f"moves {c['moves']} ({c['basis']}); read live {c['tiles_read_live']}, read late "
                 f"{c['tiles_read_late']}, hidden unread {c['hidden_unread']}, clock turns with no tile "
                 f"{c['clock_turns_no_tile']}; evidence alone: {c['evidence_moves']}"
                 + (f"; CONFLICT: {c['count_conflict']}" if c["count_conflict"] else ""))
    m = res["model"]
    lines.append(f"first {m['first']}, clock sides {m['clock_sides']}, cost {m['cost']}")
    for t in res["turns"]:
        tile = f"{t['type'] or '?'}{'' if t['rot'] is None else t['rot']}"
        mp = t.get("meeple")
        ms = (f" meeple {mp['colour']} {mp['feature_type']}" + (" (claim)" if mp.get("instant") else "")) if mp else ""
        lines.append(f"#{t['n']:>2} t={t['t']:7.1f} {str(tuple(t['cell'])) if t['cell'] else '(?)':10s} {tile:4s} "
                     f"{t['player']:7s} {t['source']:9s}{ms}")
        if t["evidence"]:
            lines.append("      evidence: " + "; ".join(t["evidence"]))
        if t.get("why"):
            lines.append("      why: " + t["why"])
        if t.get("candidates"):
            lines.append("      candidates: " + json.dumps(t["candidates"])[:200])
    for n in res["notes"] + res["checks"]:
        lines.append("note: " + n)
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--clock")
    ap.add_argument("--at", type=float)
    ap.add_argument("--out")
    ap.add_argument("--explain", action="store_true")
    a = ap.parse_args(argv)
    run = load_json(a.run)
    clock = load_json(a.clock) if a.clock else None
    res = decode(run, clock, a.at)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)
    if a.explain:
        print(explain(res))
    c = res["count"]
    print(f"{c['moves']} moves; sources {res['sources']}; count: {c['basis']}"
          + (f"; CONFLICT {c['count_conflict']}" if c["count_conflict"] else ""))
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
