"""Game state engine: board, union-find feature tracking, scoring, state export.

Typical vision-driven call order per turn:
    set_aside(type)            # optional, tile seen in a hand / next to the board
    place_tile(x, y, type, rot, strict=False)
    place_meeple(x, y, player, uv=(u, v), strict=False)   # optional
    end_turn()                 # optional: the next place_tile ends the turn implicitly
and finally final_scoring() when the bag is empty.
"""
from __future__ import annotations

import copy
from collections import Counter

from . import tiles as T
from . import narrate

COLORS = {"red": "#d0312d", "blue": "#1f5fbf", "yellow": "#e8b81e",
          "green": "#2e8b3e", "black": "#2b2b2b"}


class IllegalMove(Exception):
    pass


class Game:
    # ------------------------------------------------------------------ setup
    def __init__(self, players: list[str], names: dict | None = None, seats: dict | None = None,
                 start_rot: int = 0):
        self.players = list(players)
        self.names = {p: (names or {}).get(p, p.capitalize()) for p in self.players}
        self.seats = {p: (seats or {}).get(p) for p in self.players}
        self.t = 0.0                     # caller-maintained clock (seconds), stamped on events
        self.activity = None             # optional vision hint, copied to turn.activity
        self.board: dict[tuple, dict] = {}
        self.node_of: dict[tuple, int] = {}
        self.nodes: list[dict] = []
        self.parent: list[int] = []
        self.groups: dict[int, dict] = {}
        self.meeples: list[dict] = []
        self.scores = dict.fromkeys(self.players, 0)
        self.cat_scores = {p: Counter() for p in self.players}
        self.events: list[dict] = []
        self.log: list[dict] = []
        self.aside: list[dict] = []      # {"type","conf","status"}
        self.discarded: list[str] = []
        self.hidden: dict[tuple, dict] = {}  # cell -> {"turn", "player"}: tiles laid where the camera cannot read them
        self.turn_no = 1
        self.cur = 0
        self.phase = "draw"
        self.last_cell = None
        self.meeple_this_turn = False
        self.final = None
        # The physical start tile can lie in any orientation relative to the camera.
        self.start_rot = int(start_rot) % 4
        self._add_tile(0, 0, T.START, self.start_rot, conf=1.0, turn=0, player=None)

    # ---------------------------------------------------------- union-find
    def find(self, n: int) -> int:
        root = n
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[n] != root:
            self.parent[n], n = root, self.parent[n]
        return root

    def _union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        lo, hi = min(ra, rb), max(ra, rb)
        g, h = self.groups[lo], self.groups.pop(hi)
        self.parent[hi] = lo
        g["cells"] |= h["cells"]
        g["shield_cells"] |= h["shield_cells"]
        g["open"] += h["open"]
        g["members"] += h["members"]
        g["cities"] |= h["cities"]
        g["complete"] = g["complete"] or h["complete"]
        return lo

    # -------------------------------------------------------------- helpers
    @property
    def current_player(self):
        return self.players[self.cur] if self.players else None

    def name(self, p):
        return self.names.get(p, str(p)) if p else "Nobody"

    def _neighbours(self, x, y):
        for s in range(4):
            dx, dy = T.DELTA[s]
            yield s, (x + dx, y + dy)

    def pattern(self, x, y) -> str:
        out = []
        for s, c in self._neighbours(x, y):
            n = self.board.get(c)
            out.append(T.rot_edges(n["type"], n["rot"])[T.opposite(s)] if n else "?")
        return "".join(out)

    def _node_on_side(self, x, y, side, ftype):
        tile = self.board[(x, y)]
        for f in T.features(tile["type"], tile["rot"]):
            if f["type"] == ftype and side in f["sides"]:
                return self.node_of[(x, y, f["id"])]
        return None

    def _field_node_with_half(self, x, y, h):
        tile = self.board[(x, y)]
        for f in T.features(tile["type"], tile["rot"]):
            if f["type"] == "field" and h in f["halves"]:
                return self.node_of[(x, y, f["id"])]
        return None

    def group_of(self, x, y, fid):
        nid = self.node_of.get((x, y, fid))
        return None if nid is None else self.find(nid)

    def bag_left(self) -> dict:
        used = Counter(t["type"] for t in self.board.values())
        used.update(a["type"] for a in self.aside if a["status"] == "drawn")
        used.update(self.discarded)
        return {t: T.COUNTS[t] - used[t] for t in T.TYPES}

    def drawn(self):
        for a in self.aside:
            if a["status"] == "drawn":
                return a
        return None

    def meeples_left(self, p) -> int:
        return T.MEEPLES_PER_PLAYER - sum(1 for m in self.meeples if m["player"] == p)

    def group_meeples(self, root) -> Counter:
        c = Counter()
        for m in self.meeples:
            if self.find(m["nid"]) == root:
                c[m["player"]] += 1
        return c

    @staticmethod
    def owners_of(counts: Counter) -> list:
        if not counts:
            return []
        top = max(counts.values())
        return sorted(p for p, n in counts.items() if n == top)

    def monastery_neighbours(self, x, y) -> int:
        return sum(1 for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                   if (dx or dy) and (x + dx, y + dy) in self.board)

    # ------------------------------------------------------- group geometry
    def group_cells(self, root) -> list:
        g = self.groups[root]
        if g["type"] == "monastery":
            (x, y) = next(iter(g["cells"]))
            return [[x + dx, y + dy] for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                    if (x + dx, y + dy) in self.board]
        return sorted([list(c) for c in g["cells"]])

    def open_cells(self, root) -> set:
        """Empty cells that an open edge of this group (or a monastery's ring) faces."""
        g = self.groups[root]
        out = set()
        if g["type"] == "monastery":
            (x, y) = next(iter(g["cells"]))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if (dx or dy) and (x + dx, y + dy) not in self.board:
                        out.add((x + dx, y + dy))
            return out
        for nid in g["members"]:
            n = self.nodes[nid]
            for s in n["sides"]:
                dx, dy = T.DELTA[s]
                c = (n["x"] + dx, n["y"] + dy)
                if c not in self.board:
                    out.add(c)
        return out

    def group_value(self, root, complete: bool | None = None) -> int:
        """Points for the group: as completed if complete=True, end-game value if False."""
        g = self.groups[root]
        if complete is None:
            complete = g["complete"]
        tiles = len(g["cells"])
        shields = len(g["shield_cells"])
        if g["type"] == "city":
            return 2 * (tiles + shields) if complete else tiles + shields
        if g["type"] == "road":
            return tiles
        if g["type"] == "monastery":
            if complete:
                return 9
            (x, y) = next(iter(g["cells"]))
            return 1 + self.monastery_neighbours(x, y)
        if g["type"] == "field":
            return 3 * len(self.field_cities(root, completed_only=True))
        return 0

    def field_cities(self, root, completed_only=True) -> set:
        out = set()
        for c in self.groups[root]["cities"]:
            r = self.find(c)
            if not completed_only or self.groups[r]["complete"]:
                out.add(r)
        return out

    # ---------------------------------------------------------- tile adding
    def _add_tile(self, x, y, ttype, rot, conf, turn, player) -> list:
        """Low-level placement: creates nodes and merges. Returns list of mismatched sides."""
        self.board[(x, y)] = {"type": ttype, "rot": rot % 4, "conf": conf, "turn": turn, "player": player}
        rot = rot % 4
        for f in T.features(ttype, rot):
            nid = len(self.nodes)
            self.nodes.append({"x": x, "y": y, "fid": f["id"], "type": f["type"], "sides": f["sides"],
                               "halves": f["halves"]})
            self.parent.append(nid)
            self.node_of[(x, y, f["id"])] = nid
            self.groups[nid] = {
                "type": f["type"], "cells": {(x, y)},
                "shield_cells": {(x, y)} if f["shield"] else set(),
                "open": len(f["sides"]) if f["type"] in ("city", "road") else 0,
                "members": [nid], "cities": set(), "complete": False, "scored": False,
            }
        for f in T.features(ttype, rot):
            if f["type"] == "field" and f["cities"]:
                g = self.groups[self.node_of[(x, y, f["id"])]]
                g["cities"] = {self.node_of[(x, y, c)] for c in f["cities"]}
        mine = T.rot_edges(ttype, rot)
        mismatched = []
        for s, c in self._neighbours(x, y):
            nb = self.board.get(c)
            if not nb:
                continue
            theirs = T.rot_edges(nb["type"], nb["rot"])[T.opposite(s)]
            if mine[s] != theirs:
                mismatched.append(s)
                continue
            if mine[s] in "CR":
                ftype = "city" if mine[s] == "C" else "road"
                a = self._node_on_side(x, y, s, ftype)
                b = self._node_on_side(c[0], c[1], T.opposite(s), ftype)
                if a is not None and b is not None:
                    r = self._union(a, b)
                    self.groups[r]["open"] -= 2
            if mine[s] in "FR":
                for h in (2 * s, 2 * s + 1):
                    a = self._field_node_with_half(x, y, h)
                    b = self._field_node_with_half(c[0], c[1], T.half_partner(h))
                    if a is not None and b is not None:
                        self._union(a, b)
        for f in T.features(ttype, rot):
            if f["type"] in ("city", "road"):
                r = self.find(self.node_of[(x, y, f["id"])])
                if self.groups[r]["open"] == 0:
                    self.groups[r]["complete"] = True
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                c = (x + dx, y + dy)
                if c in self.board:
                    t = self.board[c]
                    for f in T.features(t["type"], t["rot"]):
                        if f["type"] == "monastery" and self.monastery_neighbours(*c) == 8:
                            self.groups[self.find(self.node_of[(c[0], c[1], f["id"])])]["complete"] = True
        return mismatched

    def check_placement(self, x, y, ttype, rot) -> list[str]:
        """Return a list of problems ([] = legal). Ignores bag availability."""
        if ttype not in T.TILES:
            return ["unknown_type"]
        if (x, y) in self.board:
            return ["occupied"]
        pat = self.pattern(x, y)
        if pat == "????":
            return ["no_neighbour"]
        mine = T.rot_edges(ttype, rot % 4)
        bad = [T.SIDES[i] for i in range(4) if pat[i] != "?" and pat[i] != mine[i]]
        return [f"mismatch:{''.join(bad)}"] if bad else []

    # --------------------------------------------------------------- events
    def _emit(self, kind, player=None, points=0, cells=None, **data) -> dict:
        ev = {"id": len(self.events) + 1, "turn": self.turn_no if kind != "final" else self.turn_no,
              "t": round(float(self.t), 3), "kind": kind, "player": player, "points": int(points),
              "cells": [list(c) for c in (cells or [])], "text": ""}
        ev["text"] = narrate.event_text(self, ev, data)
        if data.get("manual"):
            ev["manual"] = True                            # taken off by hand, not returned by the rules
        self.events.append(ev)
        return ev

    def _info(self, code, cells=None, player=None, **data) -> dict:
        return self._emit("info", player=player, cells=cells, code=code, **data)

    def _record(self, entry: dict):
        entry = dict(entry)
        entry["t"] = self.t
        self.log.append(entry)

    # ------------------------------------------------------------ public API
    def place_tile(self, x, y, type, rot, player=None, conf=1.0, strict=True) -> list:
        ttype, rot = type, int(rot) % 4
        x, y = int(x), int(y)
        if self.phase == "over":
            if strict:
                raise IllegalMove("game is over")
        problems = self.check_placement(x, y, ttype, rot)
        if "unknown_type" in problems:
            raise IllegalMove(f"unknown tile type {ttype!r}")
        d = self.drawn()
        available = self.bag_left()[ttype] + (1 if d and d["type"] == ttype else 0)
        if available <= 0:
            problems.append("none_left")
        if strict and problems:
            raise IllegalMove(f"cannot place {ttype} rot {rot} at ({x},{y}): {', '.join(problems)}")

        start = len(self.events)
        if "occupied" in problems:
            ex = self.board[(x, y)]
            self._record({"op": "tile", "x": x, "y": y, "type": ttype, "rot": rot, "player": player,
                          "conf": conf})
            if ex["type"] == ttype and ex["rot"] == rot:
                self._info("duplicate_tile", cells=[(x, y)], x=x, y=y, ttype=ttype)
            else:
                self._info("occupied", cells=[(x, y)], x=x, y=y, ttype=ttype, existing=ex["type"])
            return self.events[start:]

        if self.phase == "meeple":
            self.end_turn()
            start_after_end = len(self.events)
        else:
            start_after_end = start
        self._record({"op": "tile", "x": x, "y": y, "type": ttype, "rot": rot, "player": player, "conf": conf})
        if player is not None and player in self.players and player != self.current_player:
            self._info("wrong_player", player=player, expected=self.current_player)
            self.cur = self.players.index(player)
        if self.phase == "over":
            self._info("after_game_over", cells=[(x, y)])
        if d is not None:
            self.aside.remove(d)
        who = self.current_player
        mismatched = self._add_tile(x, y, ttype, rot, conf=conf, turn=self.turn_no, player=who)
        self.last_cell = (x, y)
        self.meeple_this_turn = False
        if self.phase != "over":
            self.phase = "meeple"
        self._emit("tile", player=who, cells=[(x, y)], x=x, y=y, ttype=ttype, rot=rot)
        for p in problems:
            if p == "none_left":
                self._info("none_left", cells=[(x, y)], ttype=ttype)
            elif p == "no_neighbour":
                self._info("no_neighbour", cells=[(x, y)], x=x, y=y)
            elif p.startswith("mismatch"):
                self._info("mismatch", cells=[(x, y)], x=x, y=y,
                           sides=[T.SIDES[s] for s in mismatched])
        return self.events[min(start, start_after_end):]

    def place_meeple(self, x, y, player, feature: str | None = None, uv: tuple | None = None,
                     strict=True) -> list:
        x, y = int(x), int(y)
        start = len(self.events)
        tile = self.board.get((x, y))
        if tile is None:
            if strict:
                raise IllegalMove(f"no tile at ({x},{y})")
            self._record({"op": "meeple", "x": x, "y": y, "player": player, "feature": feature,
                          "uv": list(uv) if uv is not None else None})
            self._info("meeple_no_tile", cells=[(x, y)], player=player, x=x, y=y)
            return self.events[start:]
        if feature is None:
            if uv is None:
                raise IllegalMove("place_meeple needs feature or uv")
            feature = T.feature_at(tile["type"], tile["rot"], float(uv[0]), float(uv[1]))
        nid = self.node_of.get((x, y, feature))
        problems = []
        if nid is None:
            problems.append("no_feature")
        else:
            root = self.find(nid)
            if (x, y) != self.last_cell or self.phase != "meeple":
                problems.append("not_this_turn")
            if player != self.current_player:
                problems.append("wrong_player")
            if self.meeple_this_turn and player == self.current_player:
                problems.append("second_meeple")
            if self.group_meeples(root):
                problems.append("occupied_feature")
            if self.meeples_left(player) <= 0:
                problems.append("no_meeples")
            if self.groups[root]["scored"]:
                problems.append("already_complete")
        if strict and problems:
            raise IllegalMove(f"cannot place {player} meeple on {feature} at ({x},{y}): {', '.join(problems)}")
        self._record({"op": "meeple", "x": x, "y": y, "player": player, "feature": feature if uv is None else None,
                      "uv": list(uv) if uv is not None else None})
        if nid is None:
            self._info("meeple_bad_feature", cells=[(x, y)], player=player, feature=feature)
            return self.events[start:]
        u, v = (float(uv[0]), float(uv[1])) if uv is not None else T.primary_anchor(tile["type"], tile["rot"], feature)
        self.meeples.append({"x": x, "y": y, "fid": feature, "nid": nid, "player": player,
                             "u": round(u, 3), "v": round(v, 3)})
        if player == self.current_player and (x, y) == self.last_cell:
            self.meeple_this_turn = True
        root = self.find(nid)
        self._emit("meeple", player=player, cells=[(x, y)], x=x, y=y,
                   ftype=self.groups[root]["type"], root=root)
        for p in problems:
            self._info("meeple_" + p, cells=[(x, y)], player=player, x=x, y=y)
        return self.events[start:]

    def hidden_move(self, x, y, player=None) -> list:
        """A turn whose tile was laid at (x, y) where it cannot be read (the edge of the
        picture, under an overlay).  The turn passes - the next player is up - but the
        board is unchanged until the tile is read (`fill_hidden`)."""
        x, y = int(x), int(y)
        start = len(self.events)
        if self.phase == "meeple":
            self.end_turn()
        self._record({"op": "hidden", "x": x, "y": y, "player": player})
        if player is not None and player in self.players and player != self.current_player:
            self.cur = self.players.index(player)
        self.hidden[(x, y)] = {"turn": self.turn_no, "player": self.current_player}
        self._info("hidden_move", cells=[(x, y)], player=self.current_player, x=x, y=y)
        if self.players:
            self.cur = (self.cur + 1) % len(self.players)
        self.turn_no += 1
        self.phase = "draw" if self.phase != "over" else self.phase
        self.last_cell = None
        self.meeple_this_turn = False
        return self.events[start:]

    def fill_hidden(self, x, y, type, rot) -> Game:
        """The tile of a hidden move has been read: put it into the log at its own turn
        (the hidden op becomes the tile op, its turn closed at once) and replay."""
        log = [dict(e) for e in self.log]
        i = next(k for k, e in enumerate(log) if e["op"] == "hidden" and (e["x"], e["y"]) == (int(x), int(y)))
        e = log[i]
        log[i:i + 1] = [{"op": "tile", "x": e["x"], "y": e["y"], "type": type, "rot": int(rot) % 4,
                         "player": e.get("player") or self.hidden[(int(x), int(y))]["player"], "conf": 0.5,
                         "t": e.get("t", 0.0)},
                        {"op": "end_turn", "t": e.get("t", 0.0)}]
        g = Game.from_log(self.players, log, names=self.names, seats=self.seats, start_rot=self.start_rot)
        g.t, g.activity = self.t, self.activity
        return g

    def remove_meeple(self, x, y, player, feature=None) -> list:
        x, y = int(x), int(y)
        start = len(self.events)
        self._record({"op": "remove_meeple", "x": x, "y": y, "player": player, "feature": feature})
        for m in self.meeples:
            if m["x"] == x and m["y"] == y and m["player"] == player and (feature is None or m["fid"] == feature):
                self.meeples.remove(m)
                self._emit("return", player=player, cells=[(x, y)], count=1, manual=True,
                           ftype=self.nodes[m["nid"]]["type"])
                return self.events[start:]
        self._info("remove_missing", cells=[(x, y)], player=player, x=x, y=y)
        return self.events[start:]

    def _score_group(self, root, endgame=False):
        g = self.groups[root]
        counts = self.group_meeples(root)
        owners = self.owners_of(counts)
        pts = self.group_value(root, complete=not endgame)
        cells = self.group_cells(root)
        if owners and pts > 0:
            for p in owners:
                self.scores[p] += pts
                self.cat_scores[p][g["type"]] += pts
                self._emit("score", player=p, points=pts, cells=cells, ftype=g["type"], root=root,
                           tiles=len(g["cells"]), shields=len(g["shield_cells"]), owners=owners,
                           endgame=endgame, counts=dict(counts),
                           cities=len(self.field_cities(root)) if g["type"] == "field" else 0)
        return counts

    def end_turn(self) -> list:
        start = len(self.events)
        if self.phase != "meeple":
            return []
        self._record({"op": "end_turn"})
        x, y = self.last_cell
        roots = set()
        tile = self.board[(x, y)]
        for f in T.features(tile["type"], tile["rot"]):
            if f["type"] in ("city", "road"):
                roots.add(self.find(self.node_of[(x, y, f["id"])]))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                c = (x + dx, y + dy)
                t = self.board.get(c)
                if t:
                    for f in T.features(t["type"], t["rot"]):
                        if f["type"] == "monastery":
                            roots.add(self.find(self.node_of[(c[0], c[1], f["id"])]))
        for root in sorted(roots):
            g = self.groups[root]
            if not g["complete"] or g["scored"]:
                continue
            g["scored"] = True
            counts = self._score_group(root)
            if counts:
                back = [m for m in self.meeples if self.find(m["nid"]) == root]
                for m in back:
                    self.meeples.remove(m)
                for p in sorted(counts):
                    self._emit("return", player=p, cells=[[m["x"], m["y"]] for m in back if m["player"] == p],
                               count=counts[p], ftype=g["type"])
        self.aside = [a for a in self.aside if a["status"] == "drawn"]
        if self.players:
            self.cur = (self.cur + 1) % len(self.players)
        self.turn_no += 1
        self.phase = "draw"
        self.meeple_this_turn = False
        return self.events[start:]

    def set_aside(self, type, status="drawn", conf=1.0) -> list:
        if status == "discarded":
            return self.discard(type, conf=conf)
        start = len(self.events)
        self._record({"op": "aside", "type": type, "conf": conf})
        d = self.drawn()
        if d is not None:
            self.aside.remove(d)
        if type not in T.TILES or self.bag_left()[type] <= 0:
            if d is not None:
                self.aside.append(d)
            self._info("aside_none_left", ttype=type)
            return self.events[start:]
        self.aside.append({"type": type, "conf": conf, "status": "drawn"})
        return self.events[start:]

    def clear_aside(self) -> list:
        self._record({"op": "clear_aside"})
        self.aside = [a for a in self.aside if a["status"] != "drawn"]
        return []

    def discard(self, type, conf=1.0) -> list:
        start = len(self.events)
        self._record({"op": "discard", "type": type, "conf": conf})
        d = self.drawn()
        if d is not None and d["type"] == type:
            self.aside.remove(d)
        elif type not in T.TILES or self.bag_left()[type] <= 0:
            self._info("discard_none_left", ttype=type)
            return self.events[start:]
        self.discarded.append(type)
        self.aside.append({"type": type, "conf": conf, "status": "discarded"})
        self._emit("discard", player=self.current_player, ttype=type)
        return self.events[start:]

    # ------------------------------------------------------- placement search
    def frontier(self) -> list[tuple]:
        cells = set()
        for (x, y) in self.board:
            for _, c in self._neighbours(x, y):
                if c not in self.board:
                    cells.add(c)
        return sorted(cells, key=lambda c: (c[1], c[0]))

    def legal_placements(self, type) -> list[tuple]:
        out = []
        for (x, y) in self.frontier():
            for t, r in T.fitting(self.pattern(x, y)):
                if t == type:
                    out.append((x, y, r))
        return out

    def preview(self, x, y, ttype, rot) -> list[dict]:
        """What placing (ttype, rot) at the empty cell (x, y) would do, without mutating.
        Returns one entry per resulting city/road cluster and per affected monastery:
        {type, roots (existing groups joined), local (tile feature ids), open_after, complete,
         tiles, shields, meeples (Counter)}"""
        rot %= 4
        feats = [f for f in T.features(ttype, rot) if f["type"] in ("city", "road")]
        info = []
        for f in feats:
            roots, matched = set(), 0
            for s in f["sides"]:
                dx, dy = T.DELTA[s]
                c = (x + dx, y + dy)
                nb = self.board.get(c)
                if nb and T.rot_edges(nb["type"], nb["rot"])[T.opposite(s)] == ("C" if f["type"] == "city" else "R"):
                    n = self._node_on_side(c[0], c[1], T.opposite(s), f["type"])
                    if n is not None:
                        roots.add(self.find(n))
                        matched += 1
            info.append([f, roots, matched])
        # cluster tile features that share an existing root
        clusters = []
        for item in info:
            merged = [c for c in clusters if c["roots"] & item[1]]
            new = {"type": item[0]["type"], "roots": set(item[1]), "local": [item[0]["id"]],
                   "edges": len(item[0]["sides"]), "matched": item[2], "shield": item[0]["shield"]}
            for c in merged:
                clusters.remove(c)
                new["roots"] |= c["roots"]
                new["local"] += c["local"]
                new["edges"] += c["edges"]
                new["matched"] += c["matched"]
                new["shield"] = new["shield"] or c["shield"]
            clusters.append(new)
        out = []
        for c in clusters:
            open_after = sum(self.groups[r]["open"] for r in c["roots"]) + c["edges"] - 2 * c["matched"]
            cells = {(x, y)}
            shields = {(x, y)} if c["shield"] else set()
            meeples = Counter()
            for r in c["roots"]:
                cells |= self.groups[r]["cells"]
                shields |= self.groups[r]["shield_cells"]
                meeples += self.group_meeples(r)
            out.append({"type": c["type"], "roots": c["roots"], "local": c["local"], "open_after": open_after,
                        "complete": open_after == 0, "tiles": len(cells), "shields": len(shields),
                        "meeples": meeples})
        tile_has_monastery = any(f["type"] == "monastery" for f in T.features(ttype, rot))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                c = (x + dx, y + dy)
                if (dx or dy) and c in self.board:
                    t = self.board[c]
                    for f in T.features(t["type"], t["rot"]):
                        if f["type"] == "monastery":
                            r = self.find(self.node_of[(c[0], c[1], f["id"])])
                            n = self.monastery_neighbours(*c) + 1
                            out.append({"type": "monastery", "roots": {r}, "local": [], "open_after": 8 - n,
                                        "complete": n == 8, "tiles": n + 1, "shields": 0,
                                        "meeples": self.group_meeples(r)})
        if tile_has_monastery:
            n = self.monastery_neighbours(x, y)
            fid = next(f["id"] for f in T.features(ttype, rot) if f["type"] == "monastery")
            out.append({"type": "monastery", "roots": set(), "local": [fid], "open_after": 8 - n,
                        "complete": n == 8, "tiles": n + 1, "shields": 0, "meeples": Counter()})
        return out

    def completing_tiles(self, root, cell) -> tuple[int, list]:
        """(number of physical bag tiles, [types]) that fit `cell` and would complete `root`."""
        left = self.bag_left()
        types = set()
        for t, r in T.fitting(self.pattern(*cell)):
            if t in types or left[t] <= 0:
                continue
            for c in self.preview(cell[0], cell[1], t, r):
                if root in c["roots"] and c["complete"]:
                    types.add(t)
                    break
        return sum(left[t] for t in types), sorted(types)

    def frontier_info(self) -> list[dict]:
        left = self.bag_left()
        out = []
        for (x, y) in self.frontier():
            fits = sorted({t for t, _ in T.fitting(self.pattern(x, y)) if left[t] > 0})
            cnt = sum(left[t] for t in fits)
            out.append({"x": x, "y": y, "fits": fits, "fit_count": cnt, "dead": cnt == 0})
        return out

    # -------------------------------------------------------------- scoring
    def endgame_awards(self) -> list[dict]:
        """End-of-game awards if the game ended now: [{root, type, points, owners, counts}]."""
        out = []
        roots = sorted({self.find(m["nid"]) for m in self.meeples})
        for r in roots:
            g = self.groups[r]
            if g["type"] != "field" and g["complete"]:
                continue   # completed but not yet scored (turn not ended) handled by projected()
            counts = self.group_meeples(r)
            pts = self.group_value(r, complete=False)
            out.append({"root": r, "type": g["type"], "points": pts, "owners": self.owners_of(counts),
                        "counts": counts})
        return out

    def projected(self) -> dict:
        proj = dict(self.scores)
        if self.phase == "over":
            return proj        # final scoring already paid every meeple still on the board
        for a in self.endgame_awards():
            for p in a["owners"]:
                proj[p] = proj.get(p, 0) + a["points"]
        # completed-but-unscored groups (tile placed, turn not yet ended)
        seen = set()
        for m in self.meeples:
            r = self.find(m["nid"])
            g = self.groups[r]
            if r in seen or g["type"] == "field" or not g["complete"] or g["scored"]:
                continue
            seen.add(r)
            for p in self.owners_of(self.group_meeples(r)):
                proj[p] += self.group_value(r, complete=True)
        return proj

    def carry_scores(self, scores: dict) -> None:
        """Add points banked elsewhere (a game rebuilt after the camera lost track of it:
        what was already scored must not be lost or recomputed)."""
        self._record({"op": "carry", "scores": {p: int(v) for p, v in scores.items()}})
        for p, v in scores.items():
            if p in self.scores:
                self.scores[p] += int(v)

    def final_scoring(self) -> list:
        if self.phase == "over":
            return []
        start = len(self.events)
        if self.phase == "meeple":
            self.end_turn()
        self._record({"op": "final"})
        for a in self.endgame_awards():
            self._score_group(a["root"], endgame=True)
        self.phase = "over"
        top = max(self.scores.values()) if self.scores else 0
        winners = sorted(p for p, s in self.scores.items() if s == top)
        breakdown = {p: {"city": self.cat_scores[p]["city"], "road": self.cat_scores[p]["road"],
                         "monastery": self.cat_scores[p]["monastery"], "field": self.cat_scores[p]["field"],
                         "total": self.scores[p]} for p in self.players}
        self.final = {"scores": dict(self.scores), "breakdown": breakdown, "winner": winners}
        self._emit("final", player=winners[0] if len(winners) == 1 else None, points=top,
                   winners=winners, scores=dict(self.scores))
        return self.events[start:]

    # ------------------------------------------------------------ replay
    @classmethod
    def from_log(cls, players, log, names=None, seats=None, start_rot=0) -> Game:
        g = cls(players, names=names, seats=seats, start_rot=start_rot)
        for e in log:
            g.t = e.get("t", 0.0)
            op = e["op"]
            if op == "tile":
                g.place_tile(e["x"], e["y"], e["type"], e["rot"], player=e.get("player"),
                             conf=e.get("conf", 1.0), strict=False)
            elif op == "meeple":
                uv = tuple(e["uv"]) if e.get("uv") is not None else None
                g.place_meeple(e["x"], e["y"], e["player"], feature=e.get("feature") if uv is None else None,
                               uv=uv, strict=False)
            elif op == "remove_meeple":
                g.remove_meeple(e["x"], e["y"], e["player"], feature=e.get("feature"))
            elif op == "end_turn":
                g.end_turn()
            elif op == "hidden":
                g.hidden_move(e["x"], e["y"], player=e.get("player"))
            elif op == "aside":
                g.set_aside(e["type"], conf=e.get("conf", 1.0))
            elif op == "clear_aside":
                g.clear_aside()
            elif op == "discard":
                g.discard(e["type"], conf=e.get("conf", 1.0))
            elif op == "final":
                g.final_scoring()
            elif op == "carry":
                g.carry_scores(e["scores"])
            elif op == "note":
                g._record(dict(e))
                g._info(e["code"], cells=[(e["x"], e["y"])], **{k: v for k, v in e.items()
                                                               if k not in ("op", "code", "t")})
        return g

    def replace_tile(self, x, y, type, rot) -> list:
        """Correct an earlier misread: rewrite the log entry for (x, y) and replay."""
        idx = None
        for i, e in enumerate(self.log):
            if e["op"] == "tile" and e["x"] == x and e["y"] == y:
                idx = i
        if idx is None:
            raise ValueError(f"no logged tile at ({x},{y}) to replace")
        old = self.log[idx]
        new_log = copy.deepcopy(self.log)
        new_log[idx] = dict(old, type=type, rot=int(rot) % 4)
        now, activity = self.t, self.activity
        g = Game.from_log(self.players, new_log, names=self.names, seats=self.seats, start_rot=self.start_rot)
        g.t, g.activity = now, activity
        start = len(g.events)
        g._record({"op": "note", "code": "corrected", "x": x, "y": y, "old": old["type"], "ttype": type,
                   "rot": int(rot) % 4})
        g._info("corrected", cells=[(x, y)], x=x, y=y, old=old["type"], ttype=type, rot=int(rot) % 4)
        self.__dict__ = g.__dict__
        return self.events[start:]

    # ------------------------------------------------------------ export
    def features_state(self) -> list[dict]:
        out = []
        held = {self.find(m["nid"]) for m in self.meeples}
        for r in sorted(self.groups):
            g = self.groups[r]
            if g["type"] == "field" and r not in held:
                continue
            counts = self.group_meeples(r)
            if g["type"] == "monastery":
                (mx, my) = next(iter(g["cells"]))
                open_edges = 8 - self.monastery_neighbours(mx, my)
            elif g["type"] == "field":
                open_edges = len(self.open_cells_field(r))
            else:
                open_edges = g["open"]
            cells = self.group_cells(r)
            if g["type"] == "field":
                pic = 3 * len(self.field_cities(r, completed_only=False))
            else:
                pic = self.group_value(r, complete=True)
            out.append({"id": r, "type": g["type"], "cells": cells, "tiles": len(cells),
                        "shields": len(g["shield_cells"]), "open_edges": open_edges,
                        "complete": bool(g["complete"]) if g["type"] != "field" else False,
                        "meeples": dict(sorted(counts.items())), "owners": self.owners_of(counts),
                        "points_if_completed": pic, "points_now": self.group_value(r, complete=False)})
        return out

    def open_cells_field(self, root) -> set:
        out = set()
        for nid in self.groups[root]["members"]:
            n = self.nodes[nid]
            for h in n["halves"]:
                dx, dy = T.DELTA[h // 2]
                c = (n["x"] + dx, n["y"] + dy)
                if c not in self.board:
                    out.add((c, h))
        return out

    def to_state(self, meta: dict | None = None) -> dict:
        meta = dict(meta or {})
        activity = meta.pop("activity", self.activity)
        m = {"frame": 0, "t": round(float(self.t), 3), "source": "replay", "status": "stable"}
        m.update(meta)
        phase = self.phase
        if phase == "draw" and self.drawn() is not None:
            phase = "place"
        left = self.bag_left()
        proj = self.projected()
        on_board = Counter(mp["player"] for mp in self.meeples)
        xs = [c[0] for c in self.board]
        ys = [c[1] for c in self.board]
        tiles_out = []
        for (x, y), t in sorted(self.board.items(), key=lambda kv: (kv[1]["turn"], kv[0][1], kv[0][0])):
            tiles_out.append({"x": x, "y": y, "type": t["type"], "rot": t["rot"], "conf": t["conf"],
                              "turn": t["turn"], "player": t["player"], "last": (x, y) == self.last_cell})
        meeples_out = []
        for mp in self.meeples:
            meeples_out.append({"x": mp["x"], "y": mp["y"], "u": mp["u"], "v": mp["v"], "player": mp["player"],
                                "feature_id": self.find(mp["nid"]), "feature_type": self.nodes[mp["nid"]]["type"]})
        aside_out = []
        for a in self.aside:
            pl = [{"x": x, "y": y, "rot": r} for (x, y, r) in self.legal_placements(a["type"])] \
                if a["status"] == "drawn" else []
            aside_out.append({"type": a["type"], "conf": a["conf"], "status": a["status"], "placements": pl})
        state = {
            "meta": m,
            "turn": {"number": self.turn_no, "player": self.current_player, "phase": phase, "activity": activity},
            "players": [{"id": p, "name": self.names[p], "color": COLORS.get(p, "#888888"), "seat": self.seats[p],
                         "score": self.scores[p], "projected": proj[p],
                         "meeples_left": T.MEEPLES_PER_PLAYER - on_board[p], "meeples_on_board": on_board[p]}
                        for p in self.players],
            "board": {"bounds": {"min_x": min(xs), "max_x": max(xs), "min_y": min(ys), "max_y": max(ys)},
                      "tiles": tiles_out, "meeples": meeples_out, "frontier": self.frontier_info()},
            "aside": aside_out,
            "bag": {"remaining": sum(max(0, v) for v in left.values()), "total": T.TOTAL,
                    "by_type": {t: {"left": max(0, left[t]), "total": T.COUNTS[t]} for t in T.TYPES}},
            "features": self.features_state(),
            "events": [dict(e) for e in self.events],
            "insights": narrate.insights(self),
            "final": copy.deepcopy(self.final),
        }
        return state
