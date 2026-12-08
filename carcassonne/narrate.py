"""All human-readable wording lives here: event texts and narrator insights.

Kept in one module so it can be translated or handed to an LLM for polish.
"""
from __future__ import annotations

from . import tiles as T

ROLE = {"city": "knight", "road": "highwayman", "monastery": "monk", "field": "farmer"}
FEATURE_WORD = {"city": "city", "road": "road", "monastery": "monastery", "field": "field"}
TILE_PHRASE = {
    "A": "a monastery with a road", "B": "a monastery", "C": "the four-sided city with a shield",
    "D": "a city edge with a straight road", "E": "a city edge", "F": "a city band with a shield",
    "G": "a city band", "H": "two separate city edges", "I": "two city edges at a corner",
    "J": "a city edge with a bending road", "K": "a city edge with a bending road",
    "L": "a city edge with a junction", "M": "a city corner with a shield", "N": "a city corner",
    "O": "a city corner with a road and a shield", "P": "a city corner with a road",
    "Q": "a three-sided city with a shield", "R": "a three-sided city",
    "S": "a three-sided city gate with a shield", "T": "a three-sided city gate",
    "U": "a straight road", "V": "a road curve", "W": "a three-way junction", "X": "the crossroads",
}


def cell(x, y) -> str:
    return f"({x},{y})"


def plural(n, word, suffix="s") -> str:
    return f"{n} {word}{'' if n == 1 else suffix}"


def join_names(names) -> str:
    names = list(names)
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def describe_group(ftype, tiles, shields=0) -> str:
    if ftype == "monastery":
        return "monastery"
    if ftype == "field":
        return "field"
    s = f"{tiles}-tile {FEATURE_WORD[ftype]}"
    if ftype == "city" and shields:
        s += " with " + ("a shield" if shields == 1 else f"{shields} shields")
    return s


# ---------------------------------------------------------------- events
def event_text(game, ev: dict, data: dict) -> str:
    kind = ev["kind"]
    who = game.name(ev["player"]) if ev["player"] else "Someone"
    if kind == "tile":
        x, y = data["x"], data["y"]
        return f"{who} lays {TILE_PHRASE.get(data['ttype'], data['ttype'])} at {cell(x, y)}."
    if kind == "meeple":
        ftype = data["ftype"]
        g = game.groups.get(data["root"])
        size = ""
        if g and ftype in ("city", "road") and len(g["cells"]) > 1:
            size = f" — {plural(len(g['cells']), 'tile')} so far"
        if ftype == "monastery":
            return f"{who} puts a monk in the monastery at {cell(data['x'], data['y'])}."
        if ftype == "field":
            return f"{who} lies down a farmer in the field at {cell(data['x'], data['y'])}."
        return f"{who} sends a {ROLE[ftype]} onto the {FEATURE_WORD[ftype]} at {cell(data['x'], data['y'])}{size}."
    if kind == "score":
        ftype, pts = data["ftype"], ev["points"]
        owners = data.get("owners", [])
        if data.get("endgame"):
            if ftype == "field":
                n = data.get("cities", 0)
                cities = "1 completed city" if n == 1 else f"{n} completed cities"
                return f"Final farm count: {who}'s farmers feed {cities} for {pts} points."
            what = describe_group(ftype, data["tiles"], data["shields"])
            tail = " (shared)" if len(owners) > 1 else ""
            return f"End of game: {who}'s unfinished {what} is worth {plural(pts, 'point')}{tail}."
        what = describe_group(ftype, data["tiles"], data["shields"])
        if ftype == "monastery":
            base = f"{who}'s monastery is surrounded — 9 points!"
        else:
            base = f"{who} completes the {what} for {plural(pts, 'point')}."
        if len(owners) > 1:
            others = [game.name(p) for p in owners if p != ev["player"]]
            base = f"Shared spoils: {who} and {join_names(others)} tie on the {what} — {pts} points each."
        losers = [p for p in data.get("counts", {}) if p not in owners]
        if losers:
            base += f" {join_names(game.name(p) for p in losers)} get nothing for being outnumbered."
        return base
    if kind == "return":
        n = data.get("count", 1)
        left = game.meeples_left(ev["player"])
        if data.get("manual"):
            return f"{who} takes a meeple back off the board ({left} in hand)."
        return f"{who} gets {plural(n, 'meeple')} back ({left} in hand)."
    if kind == "discard":
        return (f"Nowhere to put {TILE_PHRASE.get(data['ttype'], data['ttype'])} — "
                f"it's discarded and {who} draws again.")
    if kind == "final":
        winners = data.get("winners", [])
        scores = data.get("scores", {})
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        if len(winners) > 1:
            return f"Game over! A dead heat: {join_names(game.name(p) for p in winners)} share the win on {ev['points']}."
        rest = ", ".join(f"{game.name(p)} {s}" for p, s in ranked[1:])
        return f"Game over! {game.name(winners[0])} wins with {ev['points']} points" + (f" — {rest}." if rest else ".")
    if kind == "info":
        return info_text(game, ev, data)
    return ""


def info_text(game, ev, data) -> str:
    code = data.get("code")
    who = game.name(ev["player"]) if ev.get("player") else "Someone"
    c = ev["cells"][0] if ev["cells"] else None
    at = f" at {cell(*c)}" if c else ""
    msgs = {
        "duplicate_tile": f"Seen again: the tile{at} was already recorded.",
        "occupied": (f"Vision reports a {data.get('ttype')} tile{at}, but a {data.get('existing')} is already there "
                     f"— ignored; correct it with replace_tile if needed."),
        "wrong_player": f"Turn order looks off: {who} is playing although it was "
                        f"{game.name(data.get('expected'))}'s turn.",
        "after_game_over": f"A tile was added{at} after the game ended.",
        "hidden_move": f"{who} laid a tile{at} where the camera cannot read it; it is filled in once it can be seen.",
        "none_left": f"Odd: no {data.get('ttype')} tiles should be left, yet one appeared{at}.",
        "no_neighbour": f"The tile{at} doesn't touch the rest of the map.",
        "mismatch": f"The tile{at} doesn't match its neighbour on the "
                    f"{'/'.join(data.get('sides', []))} side — accepted anyway.",
        "meeple_no_tile": f"{who} meeple seen{at}, but there is no tile there.",
        "meeple_bad_feature": f"{who} meeple{at} doesn't sit on a known feature.",
        "meeple_not_this_turn": f"{who}'s meeple{at} is on a tile from an earlier turn.",
        "meeple_wrong_player": f"{who} placed a meeple{at} out of turn.",
        "meeple_second_meeple": f"{who} placed a second meeple this turn{at}.",
        "meeple_occupied_feature": f"{who}'s meeple{at} joins a feature that was already claimed.",
        "meeple_no_meeples": f"{who} has no meeples left, yet one appeared{at}.",
        "meeple_already_complete": f"{who}'s meeple{at} stands on a feature that was already scored.",
        "remove_missing": f"No {who} meeple found{at} to remove.",
        "aside_none_left": f"A {data.get('ttype')} was seen beside the board, but none should be left in the bag.",
        "discard_none_left": f"A {data.get('ttype')} was discarded, but none should be left in the bag.",
        "corrected": f"Correction: the tile{at} is really {TILE_PHRASE.get(data.get('ttype'), data.get('ttype'))} "
                     f"(was read as {data.get('old')}). Scores recalculated.",
    }
    return msgs.get(code, f"Note: {code}{at}.")


# -------------------------------------------------------------- insights
def insights(game, limit: int = 8) -> list[dict]:
    items = []   # (priority, dict)
    if game.phase == "over":
        return []
    left = game.bag_left()
    remaining = sum(max(0, v) for v in left.values())
    frontier = {(f["x"], f["y"]): f for f in game.frontier_info()}
    dead_cells = {c for c, f in frontier.items() if f["dead"]}
    flagged_dead = set()

    held_roots = sorted({game.find(m["nid"]) for m in game.meeples})
    for r in held_roots:
        g = game.groups[r]
        if g["type"] == "field" or g["complete"]:
            continue
        counts = game.group_meeples(r)
        owners = game.owners_of(counts)
        owner_names = join_names(game.name(p) for p in owners)
        what = describe_group(g["type"], len(g["cells"]), len(g["shield_cells"]))
        value = game.group_value(r, complete=True)
        oc = game.open_cells(r)
        cells_list = [list(c) for c in sorted(oc)]
        trapped = oc & dead_cells
        possessive = f"{owner_names}'s" if len(owners) == 1 else f"{owner_names}'s shared"
        if trapped:
            c = sorted(trapped)[0]
            flagged_dead.add(c)
            items.append((60 + value, {
                "kind": "dead", "player": owners[0] if len(owners) == 1 else None, "cells": [list(c)],
                "text": f"No tile left in the bag fits {cell(*c)}, so {possessive} {what} can never be finished "
                        f"— that {ROLE[g['type']]} is stuck until the end."}))
            continue
        if len(oc) == 1:
            c = next(iter(oc))
            n, types = game.completing_tiles(r, c)
            if n == 0:
                items.append((55 + value, {
                    "kind": "dead", "player": owners[0] if len(owners) == 1 else None, "cells": [list(c)],
                    "text": f"{possessive} {what} needs "
                            f"{cell(*c)}, but none of the {remaining} tiles left can close it."}))
            else:
                items.append((70 + value + (10 if remaining and n / remaining > 0.1 else 0), {
                    "kind": "threat", "player": owners[0] if len(owners) == 1 else None, "cells": [list(c)],
                    "text": f"{possessive} {value}-point {FEATURE_WORD[g['type']]} needs one more tile at "
                            f"{cell(*c)}: {n} of the {remaining} tiles left " + ("fits." if n == 1 else "fit.")}))
        if len(counts) >= 2:
            parts = " v ".join(str(counts[p]) for p in sorted(counts, key=lambda p: -counts[p]))
            players = join_names(game.name(p) for p in sorted(counts, key=lambda p: -counts[p]))
            lead = f"{owner_names} leads" if len(owners) == 1 else "dead level"
            items.append((50 + value, {
                "kind": "race", "player": owners[0] if len(owners) == 1 else None, "cells": cells_list[:4] or
                [list(c) for c in sorted(g["cells"])][:4],
                "text": f"{players} are fighting over a {what} ({parts}) — {lead}."}))

    # contested fields
    for r in held_roots:
        g = game.groups[r]
        if g["type"] != "field":
            continue
        counts = game.group_meeples(r)
        if len(counts) >= 2:
            owners = game.owners_of(counts)
            pts = game.group_value(r, complete=False)
            items.append((40 + pts, {
                "kind": "race", "player": owners[0] if len(owners) == 1 else None, "cells": [],
                "text": f"Farm war: {join_names(game.name(p) for p in counts)} share a field worth {pts} right now "
                        f"— {join_names(game.name(p) for p in owners)} "
                        + ("hold the majority." if len(owners) == 1 else "are level.")}))

    # bag facts
    if remaining <= 10:
        items.append((65 if remaining <= 5 else 45, {
            "kind": "bag", "player": None, "cells": [],
            "text": ("Last tile in the bag!" if remaining == 1 else
                     "The bag is empty." if remaining == 0 else f"Only {remaining} tiles left in the bag.")}))
    mon = left["A"] + left["B"]
    if mon == 0:
        items.append((25, {"kind": "bag", "player": None, "cells": [], "text": "All the monasteries are gone."}))
    elif mon == 1:
        items.append((22, {"kind": "bag", "player": None, "cells": [], "text": "Just one monastery left in the bag."}))
    if left["C"] == 0 and T.COUNTS["C"]:
        pass  # rarely interesting
    curves = left["V"]
    if remaining > 10 and curves == 0:
        items.append((20, {"kind": "bag", "player": None, "cells": [], "text": "No road curves left in the bag."}))
    if remaining > 0:
        items.append((10, {"kind": "bag", "player": None, "cells": [],
                           "text": f"{remaining} of {T.TOTAL} tiles left in the bag."}))

    # dead cells not yet mentioned
    for c in sorted(dead_cells - flagged_dead)[:2]:
        items.append((30, {"kind": "dead", "player": None, "cells": [list(c)],
                           "text": f"{cell(*c)} is now a hole: nothing left in the bag fits there."}))

    # score lead
    if len(game.players) >= 2:
        proj = game.projected()
        by_score = sorted(game.players, key=lambda p: -game.scores[p])
        a, b = by_score[0], by_score[1]
        gap = game.scores[a] - game.scores[b]
        by_proj = sorted(game.players, key=lambda p: -proj[p])
        pa, pb = by_proj[0], by_proj[1]
        pgap = proj[pa] - proj[pb]
        if gap > 0:
            text = f"{game.name(a)} leads {game.name(b)} by {gap} on the scoreboard ({game.scores[a]}–{game.scores[b]})"
            if pa != a and pgap > 0:
                text += f", but counting unfinished features {game.name(pa)} is ahead by {pgap}."
            else:
                text += f"; projected gap {pgap}."
            items.append((35 + min(gap, 20) + (15 if pa != a else 0), {"kind": "lead", "player": a, "cells": [],
                                                                       "text": text}))
        elif game.scores[a] > 0 or pgap > 0:
            text = f"Level on the scoreboard at {game.scores[a]}"
            text += (f", but {game.name(pa)} is {pgap} ahead on projected points." if pgap > 0 else ".")
            items.append((38, {"kind": "lead", "player": pa if pgap > 0 else None, "cells": [], "text": text}))

    # meeple shortage
    for p in game.players:
        n = game.meeples_left(p)
        if n <= 1:
            items.append((48 if n == 0 else 42, {
                "kind": "meeples", "player": p, "cells": [],
                "text": (f"{game.name(p)} is out of meeples!" if n == 0 else
                         f"{game.name(p)} is down to the last meeple.")}))

    items.sort(key=lambda it: -it[0])
    return [d for _, d in items[:limit]]
