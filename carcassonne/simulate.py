"""Self-playing heuristic bots, for demoing the UI and stress-testing the engine."""
from __future__ import annotations

import random
from collections.abc import Iterator

from . import tiles as T
from .engine import Game


def _placement_score(game: Game, me: str, x, y, ttype, rot, rng) -> float:
    score = rng.random() * 0.5
    meeples_left = game.meeples_left(me)
    for c in game.preview(x, y, ttype, rot):
        owners = Game.owners_of(c["meeples"])
        if c["type"] == "monastery":
            val = 9 if c["complete"] else 1
        elif c["type"] == "city":
            val = 2 * (c["tiles"] + c["shields"]) if c["complete"] else 1.2
        else:
            val = c["tiles"] if c["complete"] else 0.6
        if me in owners:
            score += val * (1.5 if c["complete"] else 1.0)
        elif owners:
            score -= val * (0.8 if c["complete"] else 0.3)
        elif meeples_left > 0 and c["local"]:
            # an unclaimed feature on the new tile we could grab
            if c["complete"]:
                score += val * 0.9
            elif c["type"] == "monastery":
                score += 0.8 + 0.3 * c["tiles"]
            elif c["type"] == "city":
                score += 0.4 * c["tiles"]
    return score


def _choose_meeple(game: Game, me: str, x, y, rng, remaining):
    left = game.meeples_left(me)
    if left <= 0:
        return None
    tile = game.board[(x, y)]
    best, best_v = None, 0.0
    for f in T.features(tile["type"], tile["rot"]):
        r = game.group_of(x, y, f["id"])
        if game.group_meeples(r):
            continue
        g = game.groups[r]
        if g["type"] == "field":
            if left < 2 or remaining > 45:
                continue
            v = 3 * len(game.field_cities(r)) + 1.0 * len(game.field_cities(r, completed_only=False))
            v *= 0.6 if rng.random() < 0.5 else 0.0
        elif g["complete"]:
            v = game.group_value(r, complete=True) + 3   # free points, meeple comes straight back
        elif g["type"] == "monastery":
            v = 2 + game.monastery_neighbours(x, y) * 0.6
        elif g["type"] == "city":
            v = 1.5 * len(g["cells"]) + len(g["shield_cells"]) + (1 if remaining > 15 else -2)
        else:
            v = 0.8 * len(g["cells"]) + (0.5 if remaining > 15 else -1)
        if v > best_v:
            best, best_v = f["id"], v
    threshold = {1: 6, 2: 4, 3: 3}.get(left, 1.8)
    if best is not None and best_v >= threshold:
        return best
    return None


def play(seed: int = 0, players=("red", "blue"), names: dict | None = None, seats: dict | None = None,
         meeple_states: bool = True, dt: float = 1.5) -> Iterator[dict]:
    """Play a full legal game; yield a to_state() dict after every phase."""
    rng = random.Random(seed)
    game = Game(list(players), names=names, seats=seats)
    bag = []
    for t in T.TYPES:
        bag += [t] * (T.COUNTS[t] - (1 if t == T.START else 0))
    rng.shuffle(bag)
    frame = 0

    def snap():
        nonlocal frame
        frame += 1
        game.t = round(frame * dt, 3)
        return game.to_state({"frame": frame, "t": game.t, "source": "replay", "status": "stable"})

    yield snap()
    while bag:
        ttype = bag.pop()
        me = game.current_player
        game.set_aside(ttype)
        yield snap()
        options = game.legal_placements(ttype)
        if not options:
            game.discard(ttype)
            yield snap()
            continue
        best = max(options, key=lambda o: _placement_score(game, me, o[0], o[1], ttype, o[2], rng))
        x, y, rot = best
        game.place_tile(x, y, ttype, rot)
        yield snap()
        fid = _choose_meeple(game, me, x, y, rng, len(bag))
        if fid is not None:
            u, v = T.primary_anchor(ttype, rot, fid)
            game.place_meeple(x, y, me, uv=(u, v))
            if meeple_states:
                yield snap()
        game.end_turn()
        yield snap()
    game.final_scoring()
    yield snap()
