"""Compare a tracker run turn by turn with a hand-made list of placements.

    python -m vision.compare_turns data/runs/g_m1.json data/gt/wc2026_g_turns.json
    python -m vision.compare_turns moves.json data/gt/wc2026_g_turns.json     # a decoded move list

The answer key lists every placement: n, t, cell, type, rot, player (who laid it) and
meeple (None or {colour, role, feature_type, instant}); `instant: true` marks a meeple
taken back within seconds (a claim the camera can hardly see).

A move is right when its tile (cell, type, rotation), its placer and its meeple decision
(none / kept meeple / instant claim) all agree with the key; the summary says why the
others failed.

The run side is its final engine log, replayed: who the engine has as the placer of each
tile, the meeples placed on it, and which of those were inferred instant claims (the
run's "claim" events).  Run cells are moved onto answer-key cells by the translation
that makes most tile labels agree (or compare_run's, given a final board as a third argument).  Per turn:

    placer    right / wrong / (tile not in the run)
    meeple    right / wrong (other colour or feature) / missed / extra
    instant   right (claim or meeple of that colour) / wrong (claim where none was made,
              or by the other colour) / missed
"""
from __future__ import annotations

import sys
from collections import Counter

from carcassonne.engine import Game

from .compare_run import compare
from .det_common import best_offset
from .templates import canon
from .jsonio import load_json

FT = {"c": "city", "r": "road", "m": "monastery", "f": "field"}
ROLE = {"knight": "city", "thief": "road", "highwayman": "road", "monk": "monastery", "farmer": "field"}


def _turns(path: str) -> list:
    d = load_json(path)
    rows = d if isinstance(d, list) else d.get("turns") or d.get("placements") or []
    return sorted(rows, key=lambda r: r.get("n", 0))


def _gt_meeple(m):
    if not m:
        return None
    colour = m.get("colour") or m.get("color") or m.get("player")
    ftype = m.get("feature_type") or ROLE.get(m.get("role", ""))
    return {"colour": colour, "ftype": ftype, "instant": bool(m.get("instant"))}


def run_turns(run: dict) -> dict:
    """cell -> {player, t, meeples: [(colour, ftype, inferred)]} from the run's final engine log."""
    players = [p["id"] for p in run["final_state"]["players"]]
    log = [dict(e) for e in run["engine_log"] if e["op"] != "final"]
    g = Game.from_log(players, log)
    claims = {(e["x"], e["y"], e["feature"]) for e in run["timeline"] if e["ev"] == "claim"}
    tile_t = {}
    for e in log:
        if e["op"] == "tile":
            tile_t[(e["x"], e["y"])] = e.get("t")
    out = {c: {"player": t["player"], "t": tile_t.get(c), "meeples": [], "label": canon(t["type"], t["rot"])}
           for c, t in g.board.items() if c != (0, 0)}
    for c, h in getattr(g, "hidden", {}).items():           # hidden moves: a turn counted, its tile unread
        out[c] = {"player": h["player"], "t": None, "meeples": [], "label": None}
    for e in log:
        if e["op"] == "meeple" and (e["x"], e["y"]) in out and e.get("feature"):
            inferred = (e["x"], e["y"], e["feature"]) in claims
            m = (e["player"], FT.get(e["feature"][0], e["feature"]), inferred)
            if m not in out[(e["x"], e["y"])]["meeples"]:     # one meeple re-found after a flicker is one meeple
                out[(e["x"], e["y"])]["meeples"].append(m)
    return out


def _score(gt: list, ours: dict):
    """Judge every answer-key turn against `ours` (cell -> {player, label, meeples}): the one
    definition of a right move, shared by runs and decoded move lists."""
    c = Counter()
    rows = []
    seen = set()
    for r in gt:
        cell = tuple(r["cell"])
        seen.add(cell)
        o = ours.get(cell)
        m = _gt_meeple(r.get("meeple"))
        note = []
        if o is None:
            c["placer_absent"] += 1
            note.append("tile not in run")
            if m and not m["instant"]:
                c["meeple_missed"] += 1
            if m and m["instant"]:
                c["instant_missed"] += 1
            rows.append((r, None, note))
            continue
        if o["label"] is None:
            note.append("hidden move (tile not read)")
        elif "type" in r and o["label"] != canon(r["type"], r["rot"]):
            note.append(f"tile {o['label'][0]}{o['label'][1]} (truth {r['type']}{r['rot']})")
        if o["player"] == r["player"]:
            c["placer_right"] += 1
        else:
            c["placer_wrong"] += 1
            note.append(f"placer {o['player']}")
        real = [x for x in o["meeples"] if not x[2]]
        # a claim beside a real meeple of the same player stands for a meeple we never saw
        # (one meeple per turn), not for an instant claim
        inf = [x for x in o["meeples"] if x[2] and not any(y[0] == x[0] for y in real)]
        if m and not m["instant"]:
            if any(x[0] == m["colour"] and x[1] == m["ftype"] for x in real):
                c["meeple_right"] += 1
            elif real:
                c["meeple_wrong"] += 1
                note.append(f"meeple {real[0][0]} {real[0][1]} (truth {m['colour']} {m['ftype']})")
            else:
                c["meeple_missed"] += 1
                note.append(f"missed {m['colour']} {m['ftype']}" + (" (claim inferred)" if inf else ""))
            extra_real = real[1:] if any(x[0] == m["colour"] for x in real) else []
        else:
            extra_real = real
        if m and m["instant"]:
            if any(x[0] == m["colour"] for x in inf + real):
                c["instant_right"] += 1
            elif inf:
                c["instant_wrong"] += 1
                note.append(f"claim by {inf[0][0]} (truth {m['colour']})")
            else:
                c["instant_missed"] += 1
                note.append(f"instant {m['colour']} {m['ftype']} missed")
        elif inf:
            c["instant_wrong"] += 1
            note.append(f"claim {inf[0][0]} {inf[0][1]} where none was made")
        for x in extra_real if not (m and m["instant"]) else [x for x in real if x[0] != m["colour"]]:
            c["meeple_extra"] += 1
            note.append(f"extra {x[0]} {x[1]}")
        rows.append((r, o, note))
    # whole moves: tile (cell, type, rotation), placer and the meeple decision all right
    why = Counter()
    for r, o, note in rows:
        if o is None:
            why["tile never read"] += 1
        elif any(n.startswith("hidden move") for n in note):
            why["hidden move, tile not read" + (" (placer wrong)" if any(n.startswith("placer") for n in note)
                                                 else "")] += 1
        elif any(n.startswith("tile ") for n in note):
            why["wrong tile"] += 1
        elif any(n.startswith("placer") for n in note):
            why["wrong player"] += 1
        elif note:
            why["meeple or claim"] += 1
        else:
            why["right"] += 1
    c["moves_right"] = why["right"]
    for cell, o in ours.items():
        if cell not in seen:
            c["tile_phantom"] += 1
            for x in o["meeples"]:
                c["instant_wrong" if x[2] else "meeple_extra"] += 1
    return c, rows, why


def compare_turns(run_path: str, turns_path: str, final_gt: str | None = None, verbose: bool = True,
                  until: float | None = None) -> dict:
    run = load_json(run_path)
    gt = _turns(turns_path)
    if until is not None:                         # a run over part of the game: score the turns laid by then
        gt = [r for r in gt if r.get("t", 0) <= until]
    if final_gt:
        dx, dy = compare(run_path, final_gt, verbose=False)["offset"]
    else:                                         # align on the answer key's own cells and labels
        key = {tuple(r["cell"]): canon(r["type"], r["rot"]) for r in gt if "type" in r}
        board = {(b["x"], b["y"]): canon(b["type"], b["rot"]) for b in run["board"]}
        dx, dy = best_offset(board, key, min_match=1)[0] or (0, 0)
    ours = {(x + dx, y + dy): v for (x, y), v in run_turns(run).items()}
    c, rows, why = _score(gt, ours)
    n_gt_meeple = sum(1 for r in gt if (_gt_meeple(r.get("meeple")) or {}).get("instant") is False)
    n_gt_inst = sum(1 for r in gt if (_gt_meeple(r.get("meeple")) or {}).get("instant"))
    if verbose:
        for r, o, note in rows:
            if note:
                print(f"  #{r.get('n', '?'):>2} t={r.get('t') or 0:7.1f} {str(tuple(r['cell'])):9s} {r['player']:6s}: "
                      + "; ".join(note))
        placed = c["placer_right"] + c["placer_wrong"]
        print(f"turns {len(gt)}: placer right {c['placer_right']} / {placed} tracked "
              f"({c['placer_absent']} tiles not in the run, {c['tile_phantom']} run tiles not in the key)")
        print(f"meeples ({n_gt_meeple} kept on the board): right {c['meeple_right']}, wrong {c['meeple_wrong']}, "
              f"missed {c['meeple_missed']}, extra {c['meeple_extra']}")
        print(f"instant claims ({n_gt_inst} in the key): right {c['instant_right']}, wrong {c['instant_wrong']}, "
              f"missed {c['instant_missed']}")
        print(f"WHOLE MOVES RIGHT {why['right']} of {len(gt)}  (" + ", ".join(
            f"{k} {v}" for k, v in why.items() if k != "right") + ")")
    return {"counts": dict(c), "rows": rows, "moves": dict(why)}


def decoded_turns(dec: dict) -> dict:
    """cell -> {player, t, label, meeples, n, source} from a decoded move list
    (vision.decode_moves).  A tile whose type or rotation was not decided has no label,
    as a run's hidden move has none; a meeple claim marked `instant` counts as a run's
    inferred claim does."""
    out = {}
    for r in dec["turns"]:
        if r.get("cell") is None:
            continue
        label = canon(r["type"], r["rot"]) if r.get("type") is not None and r.get("rot") is not None else None
        m = r.get("meeple")
        ms = [(m["colour"], m.get("feature_type"), bool(m.get("instant")))] if m else []
        out[tuple(r["cell"])] = {"player": r["player"], "t": r.get("t"), "label": label, "meeples": ms,
                                 "n": r["n"], "source": r.get("source")}
    return out


def _meeple_note(n: str) -> bool:
    return n.startswith(("missed", "meeple", "instant", "claim", "extra"))


def compare_decoded(dec_path: str, turns_path: str, verbose: bool = True) -> dict:
    """Score a decoded move list (python -m vision.decode_moves) against an answer key with
    the same definition of a whole move as for runs, plus three separate counts (tile right:
    cell, type and rotation; player right; meeple decision right) and how many turns are
    read / read late / deduced / unknown, and how many deduced ones are right.  A decoded
    turn with no cell is judged by its turn number for the player (its tile and meeple
    cannot be right)."""
    dec = load_json(dec_path)
    gt = _turns(turns_path)
    key = {tuple(r["cell"]): canon(r["type"], r["rot"]) for r in gt if "type" in r}
    mine = decoded_turns(dec)
    board = {c: v["label"] for c, v in mine.items() if v["label"] is not None}
    dx, dy = best_offset(board, key, min_match=1)[0] or (0, 0)
    ours = {(x + dx, y + dy): v for (x, y), v in mine.items()}
    c, rows, why = _score(gt, ours)
    by_n = {r["n"]: r for r in dec["turns"]}
    sep = Counter()
    for r, o, note in rows:
        if o is not None:
            sep["tile_right"] += not any(n.startswith(("tile ", "hidden move")) for n in note)
            sep["player_right"] += not any(n.startswith("placer") for n in note)
            sep["meeple_right"] += not any(_meeple_note(n) for n in note)
            sep["order_right"] += o["n"] == r.get("n")
        else:                                         # no decoded tile at this cell: its turn by number
            d = by_n.get(r.get("n"))
            if d is not None and d.get("cell") is None:
                sep["player_right"] += d["player"] == r["player"]
                sep["cellless_type_right"] += d.get("type") is not None and d["type"] == r.get("type")
    src = Counter(t.get("source") for t in dec["turns"])
    ded_right = 0
    for cell, o in ours.items():
        if o["source"] == "deduced":
            ded_right += key.get(cell) == o["label"]
    res = {"counts": dict(c), "rows": rows, "moves": dict(why), "separate": dict(sep), "sources": dict(src),
           "deduced_right": ded_right, "n_decoded": len(dec["turns"])}
    if verbose:
        for r, o, note in rows:
            if note:
                print(f"  #{r.get('n', '?'):>2} t={r.get('t') or 0:7.1f} {str(tuple(r['cell'])):9s} {r['player']:6s}: "
                      + "; ".join(note))
        print(f"decoded {len(dec['turns'])} moves for {len(gt)} in the key"
              + (f"; count: {dec['count']['basis']}" if dec.get("count") else ""))
        print(f"tile right {sep['tile_right']}, player right {sep['player_right']}, meeple decision right "
              f"{sep['meeple_right']}  (of {len(gt)}; turn number right {sep['order_right']}; "
              f"type right on {sep['cellless_type_right']} turns with no cell)")
        print("sources: " + ", ".join(f"{k} {src.get(k, 0)}" for k in ("read", "read late", "deduced", "unknown"))
              + f"; deduced right {ded_right} of {src.get('deduced', 0)}")
        print(f"WHOLE MOVES RIGHT {why['right']} of {len(gt)}  (" + ", ".join(
            f"{k} {v}" for k, v in why.items() if k != "right") + ")")
    return res


if __name__ == "__main__":
    until = next((float(a.split("=", 1)[1]) for a in sys.argv[1:] if a.startswith("--until=")), None)
    args = [a for a in sys.argv[1:] if not a.startswith("--until=")]
    if len(args) < 2 or args[0] in ("-h", "--help"):
        sys.exit("usage: python -m vision.compare_turns RUN.json TURNS.json [FINAL_BOARD.json] [--until=SECONDS]\n"
                 "  e.g. data/runs/g_m2.json data/gt/wc2026_g_turns.json data/gt/wc2026_g_final.json")
    if "start_tile" in load_json(args[0]):    # a decoded move list (vision.decode_moves)
        compare_decoded(args[0], args[1])
    else:
        compare_turns(args[0], args[1], args[2] if len(args) > 2 else None, until=until)
