"""Reading cells and placing, correcting and taking back tiles."""
from __future__ import annotations

import cv2
import numpy as np

from carcassonne.engine import Game

from ..classify import CAND_INDEX, CANDS, PAD, S
from ..grid import Lattice, occupancy, table_mask
from ..solve import BIG, TYPE_OF, legal_mask, rebalance, solve_board
from ..templates import TYPES, UNIQUE_ROTS, canon
from .common import NEIGH


def past_match_ok(c: np.ndarray, legal: np.ndarray, max_cost: float) -> bool:
    """A cell read beyond the play area counts only if some tile may lie there (legal: by
    the rules and the bag), the best such match costs at most max_cost, and the picture's
    own best match is such a tile too (G: the "Results" graphic below the board reads as a
    city tile C0, cost 265, that cannot lie there)."""
    best = float(c[legal].min()) if legal.any() else float("inf")
    return best <= max_cost and bool(legal[int(np.argmin(c))])


def legal_margin(c: np.ndarray, legal: np.ndarray) -> float:
    """How much the second-best legal candidate costs more than the best (inf: only one is legal)."""
    two = np.sort(c[legal])[:2]
    return float(two[1] - two[0]) if len(two) == 2 else float("inf")


def partial_match_ok(c: np.ndarray, legal: np.ndarray, max_cost: float, margin: float) -> bool:
    """A cell read from its visible part only (read_partial): as past_match_ok, and the best
    legal candidate must beat the second-best legal one by at least `margin` - the visible
    part has to single out one tile and turn, or the cell stays unread."""
    return past_match_ok(c, legal, max_cost) and legal_margin(c, legal) >= margin


class TileMixin:
    """Part of vision.tracker.GameTracker: works on its state (self.game, self.lat, ...)."""

    def _insert_tile_at(self, g: tuple, t_at: float, t_: str, r_: int) -> bool:
        """Write a tile into the log as the turn after the last turn laid before `t_at`
        (its cell's last look showing table), then replay.  False if it would be the
        newest turn anyway (then it is placed as usual)."""
        game = self.game
        log = [dict(e) for e in game.log]
        turns = [k for k, e in enumerate(log) if e["op"] in ("tile", "hidden") and (e["x"], e["y"]) != (0, 0)]
        later = [k for k in turns if float(log[k].get("t", 0.0)) > t_at]
        if not later:
            return False
        j = later[0]
        log[j:j] = [{"op": "tile", "x": g[0], "y": g[1], "type": t_, "rot": r_, "player": None, "conf": 0.5, "t": t_at},
                    {"op": "end_turn", "t": t_at}]
        self._replay(log)
        return True

    def _hidden_move(self, c: tuple, t_first: float, t_lo: float | None) -> None:
        """Count a hidden move at the turn where it happened: after the last tile laid
        before the cell first stopped looking like table."""
        game = self.game
        log = [dict(e) for e in game.log]
        turns = [k for k, e in enumerate(log) if e["op"] in ("tile", "hidden") and (e["x"], e["y"]) != (0, 0)]
        before = [k for k in turns if float(log[k].get("t", 0.0)) < t_first]
        k = before[-1] if before else None
        end = None if k is None else next((i for i in range(k + 1, len(log)) if log[i]["op"] == "end_turn"), None)
        if k is not None and end is not None and any(i > end for i in turns):
            # it goes in before later turns: into the log at its own turn, replay
            log.insert(end + 1, {"op": "hidden", "x": c[0], "y": c[1], "player": None, "t": t_first})
            self._replay(log)                              # later tiles keep their placers until _reorder decides
        else:
            self._commit("next tile")                      # the turn before it is over
            game = self.game
            game.t = t_first
            game.hidden_move(c[0], c[1])
            game.t = self.t
            self.last_place_t = self.t
        self._reorder()
        self.timeline.append({"t": self.t, "ev": "hidden", "x": c[0], "y": c[1], "t0": t_first, "t_lo": t_lo,
                              "player": self.game.hidden[c]["player"], "turn": self.game.hidden[c]["turn"]})
        self.dirty = True

    def _late_claim(self, g: tuple) -> None:
        """A tile read late that went into the log at its own turn (filled hidden move, dated
        tile).  Off (default): its turn was not watched, so no inferred claim.  claim_filled_tiles:
        its claim is decided like a deferred one - at its own turn in the log, once the tile has
        stayed claim_confirm_secs, so a meeple of its placer seen on it by then rules it out
        (G (-5,4): W laid 1189 s, read 1231 s, completes blue's 2-point road; the key has it
        claimed at once).  A tile read late as a new turn now keeps no claim either way: its
        place in the log is not its turn."""
        if self.cfg.claim_filled_tiles and self.cfg.assume_instant_claims:
            self.deferred.append({"cell": g, "t": self.t})
        else:
            self.unwatched.add(g)

    def _recent(self) -> set:
        """Tiles that may still be taken back: the last few placed, and only for a while."""
        game = self.game
        when = self._placed_at()
        turns = sorted(((t["turn"], g) for g, t in game.board.items() if g != (0, 0)), reverse=True)
        return {g for _, g in turns[:self.cfg.retract_turns] if self.t - when.get(g, -1e9) <= self.cfg.retract_secs}

    def _read(self, frame: np.ndarray) -> None:
        cfg = self.cfg
        self._is_table, self.table_lab = table_mask(frame, cfg.roi, colour=self.table_lab)
        self._frame = frame
        self.past.readable = set()
        self._tick("table")
        x0, y0, x1, y1 = cfg.roi or (0, 0, frame.shape[1], frame.shape[0])
        if self._is_table[y0:y1:4, x0:x1:4].mean() < 0.2:
            # this is not our table (camera cut away, something covering the lens)
            self.status = "lost"
            g = self.game
            if g is not None and g.final is None and len(g.board) >= self.cfg.end_min_tiles + 8 \
                    and self.t - self.last_place_t >= 120.0:
                # a nearly full board, quiet for minutes, and then the picture goes: the
                # game is over (provisionally - withdrawn if play shows up again)
                self._game_over("quiet, picture gone")
            if self.game is None:
                self.table_lab = None
            return
        if self.game is None:
            self._bootstrap(frame)
            return
        over = self.game.final is not None                 # provisional: watched for play going on (see _place)
        if self.relocating and not over:
            self.status = "lost"
            r = self.relocating
            if len(self.game.board) >= cfg.end_min_tiles and self.t - r["since"] >= cfg.end_lost_secs \
                    and not self._tiles_on_table(r):
                self._game_over("board cleared")           # late in the game and gone a while: clean-up (provisional)
                return
            # (not only on calm frames: during a rebuild the table is never calm, and the
            #  detector is not fooled by hands - the acceptance counts decide)
            if cfg.det_locate and self.t - r.get("det_last", -1e9) >= 1.0:
                r["det_last"] = self.t
                if self._det_relocate(frame):
                    return
            if self.t - r["last"] >= cfg.relocate_interval:
                r["last"] = self.t
                r["tries"] += 1
                if self._relocate(frame):
                    return
            if self.t - r["since"] >= cfg.resync_after and self.t - r.get("resync_last", -1e9) >= 10.0:
                r["resync_last"] = self.t
                self._resync(frame)                        # relocation does not work: read the board afresh
            return
        if self.relocating and over:
            self.relocating = None
        if not over and len(self.game.board) < cfg.small_board and self.reads % 2 == 0:
            self._small_refit(frame)                       # K1: small boards are re-read statelessly
        lat = self.lat = self._lattice(frame.shape)
        occ = occupancy(lat, frame, cfg.roi, is_table=self._is_table)
        if cfg.read_past_roi:
            occ.update(self._past_roi(frame, lat))         # cells beside the board reaching beyond the play area
        self._tick("occupancy")
        self.hands = self._find_intruders(frame, lat)
        self._occ = occ
        if self.hands or self.calm < cfg.calm_frames:
            self.clear_since = None
        elif self.clear_since is None:
            self.clear_since = self.t
        self._tick("intruders")
        if len(self.game.board) == 1 and not self._blocked(lat, (0, 0)) and (0, 0) not in occ:
            # start tile not where we left it, or turned: it gets squared up before play begins
            self._bootstrap(frame)
            return
        self.status = "motion" if self.hands or self.calm < cfg.calm_frames else "stable"
        board = lat.warp(frame)
        self._tick("warp")
        self._recalibrate(board, lat)
        lat = self.lat = self._lattice(frame.shape)
        game = self.game
        self._tick("recalibrate")

        # ---- the board moved: several older tiles are no longer where they were
        chk = getattr(self, "check", {"good": 0, "bad": 0, "strong": 0})
        if (chk["bad"] >= cfg.move_min_bad and chk["bad"] >= cfg.move_bad_share * (chk["good"] + chk["bad"])) \
                or chk.get("strong", 0) >= 1:
            self.move_reads += 1
        else:
            self.move_reads = 0
        if over:
            self.move_reads = 0                            # after the final, the clean-up moves everything
            if chk.get("strong", 0) >= 1:
                self.cleanup = True                        # settled tiles going bare: the table is being cleared
        if self.move_reads >= cfg.move_reads:
            self._lose_board(chk)
            return
        # ---- watchdog, measured in the image (it must not depend on the lattice being
        # right): tile-coloured islands that no known cell explains, two-plus tiles' worth
        if self.reads % 2 == 0:
            self._unexp = self._unexplained_area(frame, lat)
        if getattr(self, "_unexp", 0.0) > cfg.watch_area and not over:
            self.unacc_since = self.unacc_since if self.unacc_since is not None else self.t
            if self.t - self.unacc_since >= cfg.watch_secs:
                self.unacc_since = None
                self._lose_board(dict(chk, why="unexplained", area=round(self._unexp, 1)))
                return
        else:
            self.unacc_since = None
        if chk["bad"] == 0 and chk["good"] >= 5 and self.t - self.colour_ok[0] >= 5.0:
            import copy  # colour map known to work: remember it
            self.colour_ok = (self.t, self.clf.gain.copy(), self.clf.bias.copy(), copy.deepcopy(self.clf.colour))
        # Play area full on a side: the next cell outward from the board is cut by the edge
        # of the play area, so no further tile can be read there.  Those cells are watched
        # for hidden moves (_watch_edge).
        # (beside a hidden move's cell too: a tile laid against an unread one is unread as well)
        outward = {(g[0] + dx, g[1] + dy) for g in list(game.board) + list(game.hidden) for dx, dy in NEIGH} \
            - set(game.board) - set(game.hidden)
        cut = {n: self._edge_sides(lat, n) for n in outward}
        self.edge_sides = set().union(*cut.values()) if cut else set()
        if not over:
            # every empty cell beside the board is watched: a move is dated by when its cell
            # stopped showing table, never by when its tile could be read
            self._update_table_any(lat)
            self._watch_edge(lat, list(cut))
            self._watch_hidden(lat)
            game = self.game                               # a hidden move may have rebuilt the game

        # ---- tiles that are gone again: players try a spot, think, and move the tile.
        # Only the tile(s) just placed are ever taken back.  An older tile that seems to
        # be gone is hidden, or the board has moved - never a reason to delete it.
        if game.phase != "over":
            # A tile goes only on positive evidence: its cell shows bare table with nothing
            # over it.  Skin, sleeves, drawings, glare prove nothing.  A settled tile (two
            # or more committed after it) needs far longer, and several settled cells
            # going bare together is a board move or the clean-up, not withdrawals.
            recent = self._recent()
            turn_of = {h: t_["turn"] for h, t_ in game.board.items()}
            tent = game.last_cell if game.phase == "meeple" else None
            bare, settled = [], {}
            for g in list(game.board):
                if g not in recent or self._blocked(lat, g, strict=True) or not self._readable(lat, g) \
                        or self._table_share(lat, g) <= 0.8:
                    self.empty.pop(g, None)
                    continue
                later = sum(1 for h, tn in turn_of.items() if tn > turn_of[g] and h != tent)
                settled[g] = later >= 2
                bare.append(g)
            many = sum(1 for g in bare if settled[g]) >= 2
            for g in bare:
                if settled[g] and many:
                    self.empty.pop(g, None)
                    continue
                self.empty[g] = self.empty.get(g, 0) + 1
                if self.empty[g] >= (cfg.retract_reads_settled if settled[g] else cfg.retract_reads):
                    self._retract(g)
            game = self.game
        # ---- rule 2b: a placed tile whose cell keeps showing much bare table on clear looks
        # was never there (a phantom): withdrawn after 20 such looks.  Several at once is a
        # lattice that is off or a board being moved - then nothing is withdrawn.
        if game.phase != "over" and not self.move_reads:
            showing = [g for g in game.board if g != (0, 0) and g not in self.empty and self._readable(lat, g)
                       and not self._blocked(lat, g, strict=True) and self._still(lat, g)
                       and self._table_share(lat, g) > 0.4]
            for g in list(self.phantom_n):
                if g not in showing:
                    self.phantom_n.pop(g)
            if len(showing) <= 2:
                for g in showing:
                    self.phantom_n[g] = self.phantom_n.get(g, 0) + 1
                    if self.phantom_n[g] >= 20:
                        self.phantom_n.pop(g)
                        self._retract(g, why="phantom")
                game = self.game
        # ---- new tiles: occupied cells next to the board that the engine does not know
        # (a cell reaching over the edge of the play area cannot be read: never a tile)
        fresh = [g for g in occ if g not in game.board and any((g[0] + dx, g[1] + dy) in game.board for dx, dy in NEIGH)
                 and self._readable(lat, g)]
        # A tile laid against one that is still being confirmed (two placed in quick
        # succession) may start collecting evidence too, as long as that neighbour is
        # itself in plain view.  Arms cannot form such chains: they are cut out by
        # _blocked.  It is placed only once its neighbour is in the engine.
        grow_from = [g for g in fresh if g in self.pending and not self._blocked(lat, g, strict=True)]
        for _ in range(2):
            more = [g for g in occ if g not in game.board and g not in fresh and self._readable(lat, g)
                    and any((g[0] + dx, g[1] + dy) in grow_from for dx, dy in NEIGH)]
            if not more:
                break
            fresh += more
            grow_from = [g for g in more if g in self.pending and not self._blocked(lat, g, strict=True)]
        for g in list(self.pending):
            if g not in fresh and not self._blocked(lat, g):
                del self.pending[g]                        # seen clearly, and it is not there (any more)
        for g in fresh:
            if self._blocked(lat, g, strict=True):
                continue                                   # an arm is on it (even one resting there for long)
            crop = self.clf.crop(board, lat, *g)
            if crop is None:
                continue
            part = self._beyond(lat, g) and g in self.past.partial
            if part:
                c, sh = self._partial_costs(lat, g, crop)  # its visible part only (read_partial)
            else:
                c, sh = self.clf.costs(crop)
                if cfg.det_snap:
                    c, sh = self._snap(board, lat, g, c, sh)
            if float(c.min()) > cfg.not_tile_cost:         # a tile back, a stray object
                self.pending.pop(g, None)
                continue
            if self._beyond(lat, g) and not (self._partial_ok(g, c) if part else self._past_ok(g, c)):
                self.pending.pop(g, None)                  # beyond the play area: legal and confident only
                continue
            p = self.pending.setdefault(g, {"sum": np.zeros_like(c), "n": 0, "t": self.t})
            if p.get("partial", part) != part:             # read whole on one look, in part on another:
                p.update(sum=np.zeros_like(c), n=0)        # the two cost scales do not add up
            p["sum"] += c
            p["n"] += 1
            p["shift"], p["tpl"], p["partial"] = sh, self.clf.last_tpl.copy(), part
        # ---- more evidence for tiles placed recently (the first look is not always the best)
        for g, ev in self.evidence.items():
            if ev["n"] >= cfg.evidence_reads or g not in game.board or g not in occ or self._blocked(lat, g) \
                    or self.move_reads:
                continue
            part = g in self.past.part_read
            if part and not (self._beyond(lat, g) and g in self.past.partial):
                continue                                   # read in part: only its visible part is evidence
            crop = self.clf.crop(board, lat, *g)
            if crop is None:
                continue
            c, sh = self._partial_costs(lat, g, crop) if part else self.clf.costs(crop)
            ev["sum"] += c
            ev["n"] += 1
            self.cost[g] = ev["sum"] / ev["n"]
            self.resolve_due = True
        self._tick("tiles")
        # older tiles not where they were (a move may be starting): place nothing yet
        ready = [] if self.move_reads else [g for g, p in self.pending.items() if p["n"] >= cfg.confirm_reads]
        # Rules 1-2: never place (or fill) a tile under a hand, nor on a cell showing much bare
        # table - decided on this look (B: skin over (4,12) read as a city tile; (-1,12) half
        # bare table where the lattice was half a tile off)
        kept = []
        for g in ready:
            why = "hand" if not self._still(lat, g) or self._blocked(lat, g, strict=True) else \
                "table" if self._table_share(lat, g) > cfg.place_max_table else None
            if why is None:
                kept.append(g)
            elif self.gate_seen.get((g, why), -1e9) < self.t - 60.0:
                self.gate_seen[(g, why)] = self.t
                self.timeline.append({"t": self.t, "ev": "gate", "x": g[0], "y": g[1], "why": why})
        ready = kept
        # Step 1 (det_gate): a tile is placed or filled only if the trained detector finds a
        # tile centred on the cell; its label is kept beside the classical read (see _place)
        if cfg.det_gate and ready:
            kept = []
            for g in ready:
                if self.pending[g].get("partial"):
                    # read in part (read_partial): the detector was trained on whole tiles, and
                    # its label must not overrule the rules-checked read (_det_label)
                    kept.append(g)
                    continue
                cx, cy = self._cam_point(g)
                hit = self._detector().tile_at(self._frame, cx, cy, tol=lat.pitch / 3.0, roi=self._det_box(lat, g))
                if hit is None:
                    if self.gate_seen.get((g, "det"), -1e9) < self.t - 60.0:
                        self.gate_seen[(g, "det")] = self.t
                        self.timeline.append({"t": self.t, "ev": "gate", "x": g[0], "y": g[1], "why": "det"})
                    continue
                self.pending[g]["det"] = (hit["type"], int(hit["rot"]), round(float(hit["conf"]), 3))
                kept.append(g)
            ready = kept
        # R-a: no new tile while the board is not whole.  A committed tile cannot leave its
        # cell by rule, so after a relocation that left several of them failing in place the
        # board is still being handled: hold new tiles until (nearly) all check out again.
        if self.hold_new:
            if chk["bad"] <= 1 and chk["good"] >= 5:
                self.hold_ok += 1
            else:
                self.hold_ok = 0
            if self.hold_ok >= 4:
                self.hold_new = False
                self.timeline.append({"t": self.t, "ev": "board_whole"})
            else:
                ready = []
        # R-b: three or more new cells at once are not three turns (measured over A-E, G, H:
        # every such burst outside an outage held at most one real turn).  Away from an
        # outage it means the board changed: lose it and find it again.
        recent_tiles = [e for e in self.timeline[-40:] if e["ev"] == "tile" and self.t - e["t"] <= 3.0]
        since_out = min((self.t - e["t"] for e in self.timeline[-200:] if e["ev"] in ("relocate", "resync")), default=1e9)
        if ready and len(ready) + len(recent_tiles) >= 3 and since_out > 30.0:
            self._lose_board(dict(chk, why="burst", cells=[list(g) for g in ready]))
            return
        if ready:
            hints = self._meeple_hints(board, lat, ready)
            while ready:
                # a meeple on a new tile tells whose tile it is: keep turn order consistent with it
                want = self.game.current_player
                connected = [g for g in ready if any((g[0] + dx, g[1] + dy) in self.game.board for dx, dy in NEIGH)]
                if not connected:
                    break
                pick = next((g for g in connected if hints.get(g) == want), None) \
                    or next((g for g in connected if g not in hints), None) or connected[0]
                ready.remove(pick)
                self._place(pick)
            self._refit_colour(board, lat)
            self.resolve_due = True
        self._tick("place")
        self._confirm_deferred(lat, occ)
        if self.resolve_due and not self.move_reads:
            self._resolve()
            self.resolve_due = False
        self._tick("resolve")
        self._meeples(board, lat, occ)
        self._tick("meeples")
        if self.game.phase != "meeple":
            self._aside(frame, lat)
        self._tick("aside")

    def _past_ok(self, g: tuple, c: np.ndarray) -> bool:
        """May the tile read in cell g beyond the play area (read_past_roi) be taken?  See
        past_match_ok; the verdict goes to the timeline."""
        legal = self._legal_here(g)
        good = past_match_ok(c, legal, self.cfg.past_roi_cost)
        self._log_past(g, c, legal, good)
        return good

    def _partial_ok(self, g: tuple, c: np.ndarray) -> bool:
        """May the tile read from the visible part of cell g (read_partial) be taken?  See
        partial_match_ok; the verdict goes to the timeline."""
        legal = self._legal_here(g)
        good = partial_match_ok(c, legal, self.cfg.past_roi_cost, self.cfg.partial_margin)
        self._log_past(g, c, legal, good, {"share": round(self.past.partial[g], 2),
                                           "margin": round(min(legal_margin(c, legal), 1e4), 1)})
        return good

    def _partial_costs(self, lat: Lattice, g: tuple, crop: np.ndarray):
        """Template costs of cell g over its visible pixels only (read_partial)."""
        return self.clf.masked_costs(crop, self.clf.crop_weights(self.past.vis, lat, *g))

    def _legal_here(self, g: tuple) -> np.ndarray:
        """Candidates that may lie in cell g: edges agree with the neighbours, type left in the bag."""
        return legal_mask(g, self._fixed()) & (self._bag_left()[TYPE_OF] > 0)

    def _log_past(self, g: tuple, c: np.ndarray, legal: np.ndarray, good: bool, extra: dict | None = None) -> None:
        """A past_roi timeline entry: when the verdict for g changes, else every 10 s at most."""
        last = self.past.logged.get(g)
        if last is not None and last[0] >= self.t - 10.0 and last[1] == good:
            return
        self.past.logged[g] = (self.t, good)
        best = float(c[legal].min()) if legal.any() else float("inf")
        k = int(np.argmin(np.where(legal, c, np.inf))) if legal.any() else int(np.argmin(c))
        self.timeline.append({"t": self.t, "ev": "past_roi", "x": g[0], "y": g[1], "cost": round(best, 1),
                              "best": "%s%d" % CANDS[k], "raw": "%s%d" % CANDS[int(np.argmin(c))],
                              "raw_cost": round(float(c.min()), 1), "ok": good, **(extra or {})})

    def _remember(self, g: tuple, lab: dict) -> None:
        self.info[g] = {"cand": int(lab["cand"]), "shift": np.asarray(lab["shift"], np.float64).copy(), "tpl": int(lab["tpl"])}
        self.cost[g] = np.asarray(lab["cost"], np.float32).copy()

    def _fixed(self) -> dict:
        return {g: CAND_INDEX[(t["type"], t["rot"] % UNIQUE_ROTS[t["type"]])] for g, t in self.game.board.items()}

    def _bag_left(self) -> np.ndarray:
        left = self.game.bag_left()
        return np.array([left[t] for t in TYPES])

    def _det_label(self, g: tuple, p: dict) -> bool:
        """Detector and classical read agree -> place.  They differ -> wait for more looks
        (4x the usual); then the rules decide: the detector's label if it is legal here and
        the classical read is not confident (margin under count_max_delta), else classical."""
        mean = p["sum"] / p["n"]
        c = mean.astype(np.float64).copy()
        ok = legal_mask(g, self._fixed()) & (self._bag_left()[TYPE_OF] > 0)
        if ok.any():
            c[~ok] += BIG
        order = np.argsort(c)
        k = int(order[0])
        dt, dr, _ = p["det"]
        if canon(*CANDS[k]) == canon(dt, dr):
            return True
        kd = CAND_INDEX.get(canon(dt, dr))
        det_ok = kd is not None and bool(ok[kd])
        if p["n"] < 4 * self.cfg.confirm_reads:
            return False
        # Only one of the two left possible by the rules and counts: take it.  Both possible:
        # keep collecting looks (the classical read may change its mind); after 10 s of looks
        # take the detector's (G (-5,1): detector Q1 right, classical R1 wrong).
        if det_ok and not ok[k]:
            p["force"] = kd
        elif det_ok and p["n"] < 40:
            return False
        elif det_ok:
            p["force"] = kd
        self.timeline.append({"t": self.t, "ev": "det_disagree", "x": g[0], "y": g[1], "det": "%s%d" % (dt, dr),
                              "classical": "%s%d" % CANDS[k], "took": "det" if "force" in p else "classical"})
        return True

    def _snap(self, board: np.ndarray, lat: Lattice, g: tuple, c: np.ndarray, sh):
        """Step 3 (det_snap): a detected tile within half a tile of the cell centre - cut the
        crop at the tile's own centre (and turn), and keep that reading if it fits better
        than the lattice's.  This is what reads a board pushed out of line."""
        p = lat.pitch
        cx, cy = self._cam_point(g)
        key = (g, int(self.t))                             # at most one detector call per cell and second
        if self.snap_cache.get(g, (None,))[0] != key:
            hit = self._detector().tile_at(self._frame, cx, cy, tol=0.5 * p, roi=self._det_box(lat, g))
            self.snap_cache[g] = (key, hit)
        hit = self.snap_cache[g][1]
        if hit is None or hit["dist"] < 0.08 * p:
            return c, sh                                   # none, or already on the lattice
        bx, by, turn = lat.board_turn(hit["cam"][0], hit["cam"][1], hit["angle"])
        b = (float(bx), float(by))
        best = (float(c.min()), c, sh)
        # cut square to the lattice, and at the tile's own turn in the board frame: the
        # detector's angle is in radians and in the camera frame (G's snapped tiles:
        # -0.144..0.005 rad, median -0.089 = -5.1 deg, under a lattice turned -2.74 deg)
        for ang in {0.0, turn}:
            if abs(ang) > 15.0:
                continue
            crop = self.clf.crop_at(board, b[0], b[1], p, ang)
            if crop is None:
                continue
            c2, sh2 = self.clf.costs(crop)
            if float(c2.min()) < best[0]:
                # shifts are kept relative to the lattice cell (later crops are cut there)
                x0, y0 = lat.cell_xy(*g)
                off = (np.array([b[0] - x0 - p / 2, b[1] - y0 - p / 2]) * S / p)
                best = (float(c2.min()), c2, np.clip(np.asarray(sh2, np.float64) + off, -PAD, PAD))
        if best[1] is not c:
            if self.snap_logged.get(g, -1e9) < self.t - 30.0:
                self.snap_logged[g] = self.t
                self.timeline.append({"t": self.t, "ev": "snap", "x": g[0], "y": g[1],
                                      "dist_px": round(float(hit["dist"]), 1), "angle": hit.get("angle")})
        return best[1], best[2]

    def _detector(self):
        if self._det is None:
            from ..det_api import DetReader
            self._det = DetReader()
        return self._det

    def _place(self, g: tuple) -> None:
        p = self.pending[g]
        if self.cfg.det_gate and p.get("det") is not None and not self._det_label(g, p):
            return                                         # detector and classical read disagree: more looks
        self.pending.pop(g)
        if p.get("partial"):
            self.past.part_read.add(g)
        if self.game.phase == "over":
            # a new tile after the final, on a board that verifies in place: play goes on
            # play resuming must look like play: a tile joining an intact board
            chk = getattr(self, "check", {})
            if self.cleanup or len(self.game.board) >= 72 or chk.get("good", 0) < 6 or chk.get("bad", 0) > 0 \
                    or chk.get("strong", 0) > 0:
                return
            self._withdraw_final("new tile")
        mean = p["sum"] / p["n"]
        c = mean.astype(np.float64).copy()
        ok = legal_mask(g, self._fixed()) & (self._bag_left()[TYPE_OF] > 0)
        legal = bool(ok.any())
        if legal:
            c[~ok] += BIG
        order = np.argsort(c)
        k = int(order[0])
        margin = float(c[order[1]] - c[order[0]]) if legal else 0.0
        if p.get("force") is not None:
            k = int(p["force"])                            # the detector's label (see _det_label)
        t_, r_ = CANDS[k]
        if g in self.game.hidden:
            # the tile of a hidden move, readable at last: it goes into the log at its own
            # turn (replay), it is not a new turn now
            old = self.game
            self.game = old.fill_hidden(g[0], g[1], t_, r_)
            self._remember(g, {"cand": k, "shift": p["shift"][k], "tpl": p["tpl"][k], "cost": mean})
            self.evidence[g] = {"sum": p["sum"].copy(), "n": p["n"]}
            self.filled.add(g)
            self._late_claim(g)                            # hidden at its turn
            self._pending_cache = None
            if self.verifies and self.t - self.verifies[-1]["t1"] <= 120.0:
                self.verifies[-1]["hidden_read"] += 1
            self.timeline.append({"t": self.t, "ev": "tile", "x": g[0], "y": g[1], "type": t_, "rot": r_,
                                  "raw": "%s%d" % CANDS[int(np.argmin(mean))], "legal": legal, "margin": round(margin, 1),
                                  "player": self.game.board[g]["player"], "turn": self.game.board[g]["turn"],
                                  "filled": True, "first": p["t"], "cam": self._cam_point(g), "pitch": round(float(self.pitch), 2)})
            self.dirty = True
            return
        ta = self.table_any.get(g)
        flip = self.table_flip.get(g)
        if self._beyond(self.lat, g):
            # read beyond the play area: dated by the last look at the WHOLE cell showing bare
            # cloth (the play-area sliver can be stale - G (5,1) dated 1332 s, laid 1796 s);
            # never inserted back at that date, only flagged read late if it is old
            ta, flip = self.past.cloth_seen.get(g), None
        late = ta is None or self.t - ta > self.cfg.hidden_secs + 5.0
        # read in part (read_partial) a moment after its cell was last seen bare: a tile read
        # meanwhile elsewhere came after it (G (-3,6): bare at 1627 s, the first look under a
        # hand refused, read at 1641 s - after (-7,1), laid at 1633 s)
        dated = (late and flip and flip[1]) or (p.get("partial") and not late)
        if ta is not None and dated and self._insert_tile_at(g, ta, t_, r_):
            # its cell was seen to flip from table to tile long before it could be read:
            # its turn is then, not now
            self._remember(g, {"cand": k, "shift": p["shift"][k], "tpl": p["tpl"][k], "cost": mean})
            self.evidence[g] = {"sum": p["sum"].copy(), "n": p["n"]}
            self.filled.add(g)
            self._late_claim(g)                            # not watched at its turn
            self._reorder()
            self.timeline.append({"t": self.t, "ev": "tile", "x": g[0], "y": g[1], "type": t_, "rot": r_,
                                  "player": self.game.board[g]["player"], "turn": self.game.board[g]["turn"],
                                  "dated": ta, "first": p["t"], "cam": self._cam_point(g),
                                  "pitch": round(float(self.pitch), 2)})
            self.resolve_due = True
            self.dirty = True
            return
        # Otherwise (date not certain) it is a new turn now - m2's behaviour - flagged read_late
        # when it was read late, and never given an inferred claim (its turn was not watched).
        read_late = bool(late and (ta is not None or self._adoption_open(g)))
        if read_late:
            self.filled.add(g)
            self.unwatched.add(g)
        # The previous tile, if still tentative: gone from its cell -> it was only tried
        # there (drop it, nothing was banked); still in place -> its move is over.
        prev = self.game.last_cell if self.game.phase == "meeple" else None
        if prev is not None and prev != g and prev in self.game.board and prev != (0, 0) \
                and prev not in self._occ and self.lat is not None and not self._blocked(self.lat, prev):
            self._retract(prev, why="tried")
        self._commit("next tile")                          # the previous turn is over (scores it, incl. inferred claims)
        self._guess_first_player(g)
        game = self.game                                   # the order guess may have rebuilt the game
        game.t = self.t
        game.activity = self._activity()
        game.place_tile(g[0], g[1], t_, r_, conf=round(float(np.clip(margin / 60.0, 0.2, 1.0)), 2), strict=False)
        self._remember(g, {"cand": k, "shift": p["shift"][k], "tpl": p["tpl"][k], "cost": mean})
        self.evidence[g] = {"sum": p["sum"].copy(), "n": p["n"]}
        self.last_place_t = self.t
        adopted = bool(self.verifies and self.t - self.verifies[-1]["t1"] <= 30.0 and p["t"] <= self.verifies[-1]["t1"] + 3.0)
        clock_who = self._clock_sample(g, p) if self.cfg.clock and not read_late and not adopted else None
        if adopted:
            self.verifies[-1]["new"] += 1                  # already down when the board was found again
        elif self.verifies:
            self.verifies[-1]["live"] = True               # a live turn: tiles read from now on are new turns
        self.edge_at[g] = sorted(self.edge_sides)
        self._reorder()                                    # an outage / a bulk adoption may change who laid what
        game = self.game
        self.timeline.append({"t": self.t, "ev": "tile", "x": g[0], "y": g[1], "type": t_, "rot": r_,
                              "raw": "%s%d" % CANDS[int(np.argmin(mean))], "legal": legal, "margin": round(margin, 1),
                              "player": game.board[g]["player"], "turn": game.board[g]["turn"],
                              "from": (game.activity or {}).get("from"), "edge": self.edge_at.get(g),
                              "table": round(self._table_share(self.lat, g), 2) if self.lat is not None else None,
                              "first": p["t"], "cam": self._cam_point(g), "pitch": round(float(self.pitch), 2)})
        if clock_who is not None:
            self.timeline[-1]["clock"] = clock_who
        self.dirty = True

    def _retract(self, g: tuple, why: str = "empty") -> None:
        """Take back a tile that is no longer on the table (and anything that stood on it)."""
        game = self.game
        rest = set(game.board) - {g}
        reach, stack = {(0, 0)}, [(0, 0)]
        while stack:                                       # never split the board in two
            x, y = stack.pop()
            for dx, dy in NEIGH:
                n = (x + dx, y + dy)
                if n in rest and n not in reach:
                    reach.add(n)
                    stack.append(n)
        self.empty.pop(g, None)
        if reach != rest:
            return
        tile = game.board[g]
        log = [e for e in game.log if not (e.get("x") == g[0] and e.get("y") == g[1])]
        now, act = self.t, game.activity
        g2 = Game.from_log(game.players, log, names=game.names, seats=game.seats, start_rot=game.start_rot)
        g2.t, g2.activity = now, act
        self.game = g2
        for d in (self.info, self.cost, self.evidence, self.clock_at):
            d.pop(g, None)
        for key in [k for k in self.m_uv if k[:2] == g]:
            self.m_uv.pop(key, None)
        tentative = game.phase == "meeple" and game.last_cell == g
        if tentative:
            self.commit_at = None
        self.deferred = [d for d in self.deferred if d["cell"] != g]
        self.timeline.append({"t": self.t, "ev": "retract", "x": g[0], "y": g[1], "type": tile["type"], "rot": tile["rot"],
                              "tentative": tentative, "why": why})
        self.resolve_due = True
        self.dirty = True

    def _resolve(self) -> None:
        """Re-decode the whole board jointly and apply any corrections to the engine."""
        game = self.game
        costs = {g: self.cost[g] for g in game.board if g in self.cost and g != (0, 0)}
        if not costs:
            return
        res = solve_board(costs, fixed={(0, 0): self._fixed()[(0, 0)]})
        before, relabelled = [dict(e) for e in game.log], set()
        for g, r in res.items():
            tile = self.game.board[g]
            cur = CAND_INDEX[(tile["type"], tile["rot"] % UNIQUE_ROTS[tile["type"]])]
            k = r["cand"]
            if k == cur or not r["legal"]:
                continue
            fixed = self._fixed()
            fixed.pop(g, None)
            if self.cost[g][k] > self.cost[g][cur] + 40 and legal_mask(g, fixed)[cur]:
                continue                                   # current label is legal and clearly the better picture match
            if self._flipflop(g, k, cur):
                continue
            t_, r_ = CANDS[k]
            self.game.t = self.t
            self.game.replace_tile(g[0], g[1], t_, r_)
            self.info[g]["cand"] = k
            self._refeature(g)
            self.timeline.append({"t": self.t, "ev": "correct", "x": g[0], "y": g[1], "type": t_, "rot": r_,
                                  "was": f"{tile['type']}{tile['rot']}"})
            relabelled.add(g)
            self.dirty = True
        # the bag has a fixed number of each tile: too many of one type means a misread
        # the count rule changes the least certain tile, never a confident one (B (5,11): read
        # T1 with margin 715, changed twice by count because phantoms had used up the counts)
        for g, old_k, new_k in rebalance(self._fixed(), self.cost, locked=frozenset({(0, 0)}),
                                         max_delta=self.cfg.count_max_delta):
            if self._flipflop(g, new_k, old_k):
                continue
            t_, r_ = CANDS[new_k]
            self.game.t = self.t
            self.game.replace_tile(g[0], g[1], t_, r_)
            self.info[g]["cand"] = new_k
            self._refeature(g)
            self.timeline.append({"t": self.t, "ev": "correct", "x": g[0], "y": g[1], "type": t_, "rot": r_,
                                  "was": "%s%d" % CANDS[old_k], "why": "count"})
            relabelled.add(g)
            self.dirty = True
        if relabelled and self.cfg.rejudge_claims and self.cfg.assume_instant_claims:
            self._rejudge_claims(relabelled, before)       # labels changed after their turns: claims follow
        over = [t for t, v in self.game.bag_left().items() if v < 0]
        if over and over != getattr(self, "count_flag", None):
            self.count_flag = over                         # counts exceeded, only confident tiles left: flag it
            self.timeline.append({"t": self.t, "ev": "count_exceeded", "types": over})

    def _adoption_open(self, g: tuple) -> bool:
        """Right after a real board move (not a nudge), before any live turn: a tile read now
        may have been laid while the board could not be read."""
        v = self.verifies[-1] if self.verifies else None
        return v is not None and self.t - v["t1"] <= 30.0 and not v.get("live")

    def _flipflop(self, g: tuple, new_k: int, old_k: int) -> bool:
        """A correction that takes a cell back to a label it had a moment ago is being fed a
        wrong board (tiles misplaced, a board in pieces): stop correcting that cell for a
        while and say so.  True = do not apply."""
        hist = [h for h in self.corr_hist.get(g, []) if self.t - h[0] <= 60.0]
        if self.t < self.corr_frozen.get(g, -1e9):
            return True
        if sum(1 for _, k in hist if k == new_k) >= 2:     # back to the same label a third time
            # (one or two returns happen on sound boards: measured up to 1-2 in A, C, G, H)
            self.corr_frozen[g] = self.t + 120.0
            self.timeline.append({"t": self.t, "ev": "correct_flipflop", "x": g[0], "y": g[1],
                                  "labels": ["%s%d" % CANDS[k] for _, k in hist] + ["%s%d" % CANDS[new_k]]})
            return True
        hist.append((self.t, old_k))
        self.corr_hist[g] = hist
        return False

    def _aside(self, frame: np.ndarray, lat: Lattice) -> None:
        """A single face-up tile lying apart from the board is the tile just drawn."""
        game, cfg = self.game, self.cfg
        if game.phase == "over":
            return
        islands = self._islands(frame)
        if islands is None:
            self.aside_seen = None
            return
        p = lat.pitch
        for g in game.board:                               # blank out the board itself (grown a little)
            x, y = lat.cell_xy(*g)
            quad = lat.to_camera(np.array([[x - 0.25 * p, y - 0.25 * p], [x + 1.25 * p, y - 0.25 * p],
                                           [x + 1.25 * p, y + 1.25 * p], [x - 0.25 * p, y + 1.25 * p]]))
            cv2.fillConvexPoly(islands, quad.astype(np.int32), 0)
        n, lbl, st, _ = cv2.connectedComponentsWithStats(islands, connectivity=8)
        left = self._bag_left()
        best = None
        for k in range(1, n):
            area = st[k, cv2.CC_STAT_AREA]
            if not 0.7 * p * p <= area <= 1.45 * p * p:
                continue
            pts = cv2.findNonZero((lbl == k).astype(np.uint8))
            rect = cv2.minAreaRect(pts)
            rw, rh = rect[1]
            if min(rw, rh) < 0.85 * p or max(rw, rh) > 1.3 * p or area < 0.85 * rw * rh:
                continue
            box = cv2.boxPoints(rect).astype(np.float32)
            side = S + 2 * PAD
            m = PAD * max(rw, rh) / S
            a, b, c3 = box[1], box[2], box[0]              # one corner and its two neighbours
            ex, ey = (b - a) / max(np.linalg.norm(b - a), 1), (c3 - a) / max(np.linalg.norm(c3 - a), 1)
            src = np.float32([a - m * ex - m * ey, b + m * ex - m * ey, c3 - m * ex + m * ey])
            A = cv2.getAffineTransform(src, np.float32([[0, 0], [side, 0], [0, side]]))
            patch = cv2.warpAffine(frame, A, (side, side), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
            c, _ = self.clf.costs(cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32), radius=3)
            c = c + np.where(left[TYPE_OF] > 0, 0, BIG)
            kb = int(np.argmin(c))
            if c[kb] < 0.75 * cfg.not_tile_cost and (best is None or c[kb] < best[0]):
                best = (float(c[kb]), CANDS[kb][0])
        if best is None:
            self.aside_seen = None
            return
        if self.aside_seen and self.aside_seen["type"] == best[1]:
            self.aside_seen["n"] += 1
        else:
            self.aside_seen = {"type": best[1], "n": 1}
        drawn = game.drawn()
        if self.aside_seen["n"] >= cfg.confirm_reads and (drawn is None or drawn["type"] != best[1]):
            game.t = self.t
            if drawn is not None:
                game.clear_aside()
            game.set_aside(best[1], conf=0.8)
            self.timeline.append({"t": self.t, "ev": "aside", "type": best[1]})
            self.dirty = True
