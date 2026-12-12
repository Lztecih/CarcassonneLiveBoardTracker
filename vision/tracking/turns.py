"""When a move is over, scoring and claims, and who laid each tile (turn order, chess clock)."""
from __future__ import annotations

import numpy as np

from carcassonne.engine import Game

from .. import turn_order
from ..grid import Lattice
from ..templates import TILES
from .common import CLOCK_SIDE, SEAT_DIR


# ============================================================ chess clock (optional, --clock)
# Pure decisions over the clock reader's switch events ({"t", "from", "to", "confirmed_at",
# "short"/"flags"}; t = first evidence), so they can be tested without video.
def clock_events(events: list) -> list:
    """The switches to believe: confirmed, not a short blip."""
    return [e for e in events if e.get("confirmed_at") is not None and not e.get("short")
            and "short" not in (e.get("flags") or ())]


def clock_side_at(events: list, t: float):
    """Display running at time t ("a", "b" or None = paused / nothing known yet)."""
    side = None
    for e in clock_events(events):                         # in the order they were confirmed
        if e["t"] <= t:
            side = e["to"]
    return side


def clock_players(players: list, seats: dict) -> tuple:
    """({display: player}, None) when the seats give one player to each display, else (None, why)."""
    if len(players) != 2:
        return None, "needs exactly two players, got %d" % len(players)
    m = {}
    for p in players:
        d = CLOCK_SIDE.get((seats or {}).get(p))
        if d is None:
            return None, "no usable seat for %s" % p
        if d in m:
            return None, "%s and %s sit on the same display side (%s)" % (m[d], p, d)
        m[d] = p
    return m, None


# ============================================================ the players' score track (optional, --score-track)
TRACK_EVERY = 1.0     # s between two reads of the track
TRACK_SETTLE = 3.0    # s a marker must show the same points before they count (a hand moving it passes others)
TRACK_QUIET = 10.0    # s after the tracker banked points before the track is compared: the marker follows late
P_TRACK = 0.9         # a claim the track shows was made by the player it paid (as sure as the chess clock)
TRACK_PATIENCE = 90.0  # s after an assumed claim was made before the track may take it back: a marker follows its
                       # points within 10 s as a rule and was 63 s late at most in nine games
TRACK_ABSORB = 180.0   # s a difference that nothing explains must stand before the comparison goes on from it


def explain_base(base: dict, candidates: list) -> list | None:
    """The points each player had on the score track before the camera came (`base`), as claims
    made and taken back in turns nobody watched.  `candidates` = [(cell, feature id, value,
    placer)]: every city or road that was complete, with nobody on it, when the camera came and
    whose last tile is known.  Returns the candidates that were claimed when exactly one choice
    of them pays every player exactly their base; None when none or several do."""
    fits = []
    for mask in range(1 << len(candidates)):
        chosen = [c for i, c in enumerate(candidates) if mask >> i & 1]
        paid = {p: 0 for p in base}
        for _, _, value, who in chosen:
            if who in paid:
                paid[who] += value
        if paid == base:
            fits.append(chosen)
    return fits[0] if len(fits) == 1 else None


class TurnMixin:
    """Part of vision.tracker.GameTracker: works on its state (self.game, self.lat, ...)."""

    # ---- the players' own score track beside the board
    def _feed_track(self, frame: np.ndarray, t: float) -> None:
        """Read the players' score track once a second.  track_at[colour] = the points its marker
        shows; once they have stood TRACK_SETTLE seconds they are what the players booked
        (timeline `track`).  An unreadable frame (a hand, a marker in the air) changes nothing."""
        if t - self.track_read_t < TRACK_EVERY:
            return
        self.track_read_t = t
        if self.track_reader is None:
            from ..scoretrack import ScoreTrack
            self.track_reader = ScoreTrack(self.cfg.score_track, list(self.cfg.players),
                                           lab={**(self.cfg.figure_lab or {}), **self.learner.learned})
        for colour, r in self.track_reader.read(frame).items():
            if r is None:
                continue
            points = int(r["square"]) + (50 if r.get("lying") else 0)
            cur = self.track_at.get(colour)
            if cur is None or cur["points"] != points:
                self.track_at[colour] = {"points": points, "since": t, "last": t, "settled": False}
            else:
                cur["last"] = t
                if not cur["settled"] and t - cur["since"] >= TRACK_SETTLE:
                    cur["settled"] = True
                    self.timeline.append({"t": t, "ev": "track", "player": colour, "points": points, "since": cur["since"]})
        g = self.game
        if g is None:
            return
        if dict(g.scores) != self._banked:
            if self._banked is not None:
                self.banked_t = self.t
            self._banked = dict(g.scores)
        if g.final is None and not self.relocating:
            self._base_from_track()
            self._claims_against_track()

    def _track_quiet(self) -> dict | None:
        """The points both markers show, at a quiet moment: both settled and seen just now, no claim
        still to be decided, no points waiting on the open turn, nothing banked in the last
        TRACK_QUIET seconds (a marker is moved a few seconds after the points fall).  None otherwise."""
        shown = {c: v["points"] for c, v in self.track_at.items() if v["settled"] and self.t - v["last"] <= 2 * TRACK_EVERY}
        if set(shown) != set(self.game.players) or self.deferred or any(self._pending_points().values()) \
                or self.t - self.banked_t < TRACK_QUIET:
            return None
        return shown

    def _base_from_track(self) -> None:
        """A game joined in progress (game J: three moves in): what was scored before the camera
        came is what the players' track shows beyond what the tracker has banked itself.  Taken
        once, at the first quiet moment: both markers settled and seen just now, no claim still
        to be decided, no points waiting on the open turn, nothing banked in the last TRACK_QUIET
        seconds (a marker is moved a few seconds after the points fall).  A track showing less
        than the tracker has banked is not believed yet.

        Where the board explains those points (explain_base) they become claims in the turns
        nobody watched, so the move list has them; otherwise they are carried into the scores."""
        g = self.game
        if self.score_base is not None or not self.joined_after:
            return
        shown = self._track_quiet()
        if shown is None:
            return
        base = {p: shown[p] - g.scores[p] for p in g.players}
        if min(base.values()) < 0:
            return
        claims = (explain_base(base, self._claimable_before_camera()) or []) if any(base.values()) else []
        if claims:
            log = [dict(e) for e in g.log]
            for c, fid, _, who in claims:
                k = next(i for i, e in enumerate(log) if e["op"] == "tile" and (e["x"], e["y"]) == c)
                j = next((i for i in range(k + 1, len(log)) if log[i]["op"] in ("end_turn", "tile", "hidden")), len(log))
                log.insert(j, {"op": "meeple", "x": c[0], "y": c[1], "player": who, "feature": fid, "uv": None,
                               "t": log[k].get("t", self.t)})
                self.claims.add((c[0], c[1], fid))
                self.place_ev.setdefault(c, []).append((who, P_TRACK))     # the track paid them: they laid it
            self._replay(log)
            self._pending_cache = None
            g = self.game
        carried = {p: shown[p] - g.scores[p] for p in g.players}
        if any(carried.values()):
            g.carry_scores(carried)
        self._banked = dict(g.scores)
        self.score_base, self.track_ok_t = base, self.t
        self.timeline.append({"t": self.t, "ev": "score_base", "track": shown, "base": base, "carried": carried,
                              "claims": [{"x": c[0], "y": c[1], "feature": fid, "player": who, "points": value}
                                         for c, fid, value, who in claims]})
        self.dirty = True

    def _claims_against_track(self) -> None:
        """The assumed claims against the players' own score track, while the game runs.  At every
        quiet moment the track is compared with the banked scores: modulo one lap of the track (a
        lying marker's +50 is not trusted) and beyond any difference accepted earlier (track_off).

        - They agree: every claim made so far is booked.
        - One player lacks exactly the points of the one assumed claim made since they last
          agreed, and still does TRACK_PATIENCE seconds after that claim was made: it was not
          made.  It is taken back, and its turn gets no claim again (track_denied).  (B 1809 s: a
          4-point city assumed for the tile at (1,9), credited to blue and later to yellow;
          neither marker ever moved for it.)
        - One player has exactly the points of a claim taken back this way too many on the track,
          for TRACK_PATIENCE seconds: the marker was moved late after all, the claim is restored.
        - Any other difference that stands TRACK_ABSORB seconds is accepted (timeline
          `track_differs`), so that one unexplained point does not blind the check for the rest
          of the game."""
        g = self.game
        if self.joined_after and self.score_base is None:
            return                                         # the starting score is not taken yet
        shown = self._track_quiet()
        if shown is None:
            return
        lap = lambda v: (v + 25) % 50 - 25
        if not any(lap(shown[p] - g.scores[p]) for p in g.players):
            self.track_ok_t, self.track_doubt, self.track_off = self.t, None, {}   # (a difference accepted earlier is gone)
            return
        gap = {p: lap(shown[p] - g.scores[p] - self.track_off.get(p, 0)) for p in g.players}
        if not any(gap.values()):
            self.track_ok_t, self.track_doubt = self.t, None
            return
        what, claim, log = self._explain_gap(gap)
        d = self.track_doubt
        if d is None or (d["what"], d["claim"]) != (what, claim) or (what == "differs" and d["gap"] != gap):
            self.track_doubt = d = {"what": what, "claim": claim, "gap": gap, "since": self.t}
        waited = self.t - d["since"]
        if what == "differs":
            if waited >= TRACK_ABSORB:
                for p, v in gap.items():
                    self.track_off[p] = self.track_off.get(p, 0) + v
                self.timeline.append({"t": self.t, "ev": "track_differs", "gap": gap, "since": d["since"]})
                self.track_ok_t, self.track_doubt = self.t, None
            return
        who = next(p for p, v in gap.items() if v)
        cell = (claim[0], claim[1])
        if what == "withdraw":
            made = self._claim_made_at(cell)
            if self.t - made < TRACK_PATIENCE or waited < TRACK_QUIET:
                return
            self.claims.discard(claim)
            self.claims_unseen.discard(claim)
            self.track_denied[cell] = {"feature": claim[2], "player": who, "points": -gap[who]}
            self.timeline.append({"t": self.t, "ev": "claim_withdrawn", "x": cell[0], "y": cell[1], "player": who,
                                  "feature": claim[2], "points": -gap[who], "why": "not booked on the score track",
                                  "after": round(self.t - made, 1)})
        else:
            if waited < TRACK_PATIENCE:
                return
            del self.track_denied[cell]
            self.claims.add(claim)
            self.timeline.append({"t": self.t, "ev": "claim", "x": cell[0], "y": cell[1], "player": who, "feature": claim[2],
                                  "points": gap[who], "inferred": True, "why": "booked late on the score track"})
        self._replay(log)
        self._pending_cache = None
        self._banked = dict(self.game.scores)              # the scores now equal the track: no wait for a marker
        self.track_ok_t, self.track_doubt = self.t, None
        self.dirty = True

    def _explain_gap(self, gap: dict) -> tuple:
        """What explains the track differing from the scores by `gap` (per player, track minus
        scores): ("withdraw", claim, log without it), ("restore", claim, log with it) or
        ("differs", None, None).  A claim is (x, y, feature).  Only a difference for one player, and
        only one claim that accounts for it exactly, is an explanation."""
        g = self.game
        off = [p for p, v in gap.items() if v]
        if len(off) == 1:
            who, v = off[0], gap[off[0]]
            fits = []
            if v < 0:                                      # points banked that the players did not book
                for claim in self.claims:
                    if self._claim_made_at((claim[0], claim[1])) < self.track_ok_t:
                        continue                           # the track agreed after it was made: it is booked
                    log = [dict(e) for e in g.log if not (e["op"] == "meeple" and e.get("uv") is None
                                                          and (e.get("x"), e.get("y"), e.get("feature")) == claim)]
                    if self._score_change(log) == {who: v}:
                        fits.append(("withdraw", claim, log))
            else:                                          # points booked that a claim taken back would explain
                for cell, den in self.track_denied.items():
                    log = [dict(e) for e in g.log]
                    k = next((i for i, e in enumerate(log) if e["op"] == "tile" and (e["x"], e["y"]) == cell), None)
                    if k is None or cell not in g.board or g.board[cell]["player"] is None:
                        continue
                    j = next((i for i in range(k + 1, len(log)) if log[i]["op"] in ("end_turn", "tile", "hidden")), len(log))
                    log.insert(j, {"op": "meeple", "x": cell[0], "y": cell[1], "player": g.board[cell]["player"],
                                   "feature": den["feature"], "uv": None, "t": log[k].get("t", self.t)})
                    if self._score_change(log) == {who: v}:
                        fits.append(("restore", (cell[0], cell[1], den["feature"]), log))
            if len(fits) == 1:
                return fits[0]
        return "differs", None, None

    def _score_change(self, log: list) -> dict:
        """{player: points} that replaying `log` changes in the banked scores (nothing for no change)."""
        g = self.game
        try:
            probe = Game.from_log(g.players, log, names=g.names, seats=g.seats, start_rot=g.start_rot)
        except Exception:
            return {}
        return {p: int(probe.scores[p] - g.scores[p]) for p in g.players if probe.scores[p] != g.scores[p]}

    def _claim_made_at(self, cell: tuple) -> float:
        """When the assumed claim of the tile at `cell` was (last) made; long ago if nothing says."""
        return max((ev["t"] for ev in self.timeline if ev["ev"] == "claim" and ev.get("inferred")
                    and (ev["x"], ev["y"]) == cell), default=-1e9)

    def _claimable_before_camera(self) -> list:
        """[(cell, feature id, value, placer)]: the cities and roads that were complete with nobody
        on them when the camera came, and whose last tile is known - all but one of their tiles
        the start tile.  (With two tiles laid unwatched the order between them is not known.)"""
        g, out, seen = self.game, [], set()
        for c in sorted(self.pre_join):
            tile = g.board.get(c)
            if tile is None:
                continue
            for f in TILES[tile["type"]]["features"]:
                if f["type"] not in ("city", "road"):
                    continue
                root = g.group_of(c[0], c[1], f["id"])
                if root is None or root in seen or g.open_cells(root) or g.group_meeples(root):
                    continue
                seen.add(root)
                cells = {tuple(x) for x in g.group_cells(root)}
                if cells - {(0, 0)} == {c} and (c[0], c[1], f["id"]) not in self.claims:
                    out.append((c, f["id"], int(g.group_value(root)), tile["player"]))
        return out

    def _feed_clock(self, frame: np.ndarray, t: float) -> None:
        if self.clock_reader is None and self.clock_map is None:
            m, why = clock_players(list(self.cfg.players), self.cfg.seats)
            if m is None:
                self.clock_map = {}                        # ignored for the whole run
                self.timeline.append({"t": t, "ev": "clock_off", "why": why})
                return
            from ..clock import ClockReader
            self.clock_map = m
            self.clock_reader = ClockReader(fps=4, roi=self.cfg.clock_roi)
        if self.clock_reader is not None:
            self.clock_reader.update(frame, t)

    def _clock_events(self) -> list:
        r = self.clock_reader
        return [] if r is None or r.geo is None else r.events

    def clock_side_at(self, t: float):
        """Display ("a" / "b") whose clock ran at time t, from the switches known so far; None
        when paused, before the first switch, or with no clock (off, not found)."""
        return clock_side_at(self._clock_events(), t)

    def _clock_sample(self, g: tuple, p: dict) -> str | None:
        """Sample the clock for a tile placed live at g; remember it.  Returns the player."""
        if not self.clock_map:
            return None
        ts = p["t"] - self.cfg.clock_back
        side = self.clock_side_at(ts)
        who = self.clock_map.get(side)
        if who is None:
            return None
        self.clock_at[g] = {"side": side, "player": who, "ts": ts}
        return who

    # The newest tile is TENTATIVE while the engine is in its "meeple" phase for it:
    # players put a tile down, look, and move it.  Nothing is banked for it (no turn
    # end, no inferred claim) until there is real evidence the move is over.
    def _maybe_commit(self) -> None:
        cfg, t = self.cfg, self.t
        if self.commit_at is not None and t >= self.commit_at:
            self._commit("meeple")
            return
        if self.clear_since is not None and t - max(self.clear_since, self.last_place_t) >= cfg.commit_clear_secs:
            self._commit("hands clear")
        elif self.calm >= cfg.calm_frames and t - self.last_place_t >= cfg.commit_max_secs:
            self._commit("timeout")

    def _commit(self, why: str) -> None:
        g = self.game
        if g is None or g.phase != "meeple":
            return
        cell = g.last_cell
        self.timeline.append({"t": self.t, "ev": "commit", "x": cell[0] if cell else None, "y": cell[1] if cell else None,
                              "why": why, "after": round(self.t - self.last_place_t, 2)})
        evidence = self.commit_at is not None
        self.commit_at = None
        if why == "next tile" and not evidence and cell is not None and self.cfg.assume_instant_claims:
            # Only the next tile says this move is over.  A pre-drawn tile parked against
            # the board looks just like that, so its inferred claim waits until it has
            # stayed put a while (see _confirm_deferred).
            self._end_turn(infer=False)
            self.deferred.append({"cell": cell, "t": self.t})
            return
        self._end_turn()

    def _confirm_deferred(self, lat: Lattice, occ: dict) -> None:
        for d in list(self.deferred):
            if d["cell"] not in self.game.board:
                self.deferred.remove(d)
            elif self.t - d["t"] >= self.cfg.claim_confirm_secs and d["cell"] in occ and not self._blocked(lat, d["cell"]):
                self.deferred.remove(d)
                self._apply_claim(d["cell"])

    def _undo_drop_in_group(self, cell: tuple, fid: str) -> bool:
        """The feature that this tile completes had a meeple on it that we took off a little
        earlier ("young", "absent", "eighth" - unseen, not gone): its completion belongs to
        that meeple.  Strike the removal from the log so the rules score the feature through
        it, and infer no claim.  An inferred claim is only for a completed feature that no
        meeple we ever saw stood on.  (D 803-845 s: blue's thief dropped as young 12 s before
        blue completed its road; the 6 points went to an inferred claim, which the farmer
        seen on the new tile later replaced - and the points were lost.)"""
        game = self.game
        try:
            root = game.group_of(cell[0], cell[1], fid)
        except Exception:
            return False
        if root is None:
            return False
        log = game.log
        for i in range(len(log) - 1, -1, -1):
            e = log[i]
            if e["op"] != "remove_meeple" or self.t - float(e.get("t", self.t)) > 90.0:
                continue
            key = (e["x"], e["y"], e["player"])
            if self.drop_why.get(key, ("young",))[0] == "absent":
                continue                                   # removed on positive evidence: it was gone
            placed = [f for f in log[:i] if f["op"] == "meeple" and (f.get("x"), f.get("y"), f.get("player")) == key
                      and f.get("feature")]
            if not placed or any(f["op"] == "meeple" and (f.get("x"), f.get("y"), f.get("player")) == key
                                 for f in log[i + 1:]):
                continue
            try:
                if game.group_of(key[0], key[1], placed[-1]["feature"]) != root:
                    continue
            except Exception:
                continue
            self._replay([dict(f) for k, f in enumerate(log) if k != i])
            self.timeline.append({"t": self.t, "ev": "meeple_back", "x": key[0], "y": key[1], "player": key[2],
                                  "why": "its feature was completed"})
            return True
        return False

    def _apply_claim(self, cell: tuple) -> None:
        g = self.game
        log = [dict(e) for e in g.log]
        idx = max(i for i, e in enumerate(log) if e["op"] == "tile" and (e["x"], e["y"]) == cell)
        j = next((i for i in range(idx + 1, len(log)) if log[i]["op"] in ("end_turn", "tile")), len(log))
        probe = Game.from_log(g.players, log[:j], names=g.names, seats=g.seats, start_rot=g.start_rot)
        best = self._best_claim(probe)
        if best is None or best[0] in self.unwatched:      # a turn we did not watch: nothing to infer
            return
        if self._undo_drop_in_group(best[0], best[2][1]):
            return
        c, who, (value, fid, ftype) = best
        log.insert(j, {"op": "meeple", "x": c[0], "y": c[1], "player": who, "feature": fid, "uv": None, "t": log[idx].get("t", self.t)})
        self._replay(log)
        self.claims.add((c[0], c[1], fid))
        self.timeline.append({"t": self.t, "ev": "claim", "x": c[0], "y": c[1], "player": who,
                              "feature": fid, "ftype": ftype, "points": value, "inferred": True, "deferred": True})
        self.timeline.append({"t": self.t, "ev": "score", "player": who, "points": value, "text": "inferred claim (deferred)"})

    def _rejudge_claims(self, cells: set, before: list) -> None:
        """Tiles at `cells` were re-labelled after the turn they were laid in was closed
        (rejudge_claims): decide again the inferred instant claims of every closed turn
        from the first of them on whose city or road reaches one of those cells, on the
        board as it is now.  `before` is the log as it was before the correction.

        A claim the corrected board makes due is added at that turn, under the conditions
        _best_claim judges there (the tile's placer, no meeple of theirs that turn, one
        left, the feature complete and unowned); one whose feature the corrected board no
        longer completes at that turn is taken back.  A claim that still holds is left as
        it is.  (I (4,4) 1877.5 s: laid as B0 at 1677.5 s, corrected to E0 once its
        neighbour (4,3) was turned I0 -> I3; that closes yellow's 4-point city, which the
        key has claimed at once.)"""
        game = self.game
        log = [dict(e) for e in game.log]
        turns = self._closed_turns(log)
        first = min((k for k, (c, _, _) in enumerate(turns) if c in cells), default=None)
        if first is None:
            return
        old_turns = {c: j for c, _, j in self._closed_turns(before)}
        pending = {d["cell"] for d in self.deferred}
        added, taken = [], []
        for c, _, _ in turns[first:]:
            if c in self.unwatched or c in pending or c in self.track_denied:
                continue
            k = next(k for k, e in enumerate(log) if e["op"] == "tile" and (e["x"], e["y"]) == c)
            j = next(i for i in range(k + 1, len(log)) if log[i]["op"] in ("end_turn", "tile", "hidden"))
            mine = [i for i in range(k + 1, j) if log[i]["op"] == "meeple" and (log[i].get("x"), log[i].get("y")) == c
                    and (c[0], c[1], log[i].get("feature")) in self.claims]
            bare = [e for i, e in enumerate(log[:j]) if i not in mine]
            probe = Game.from_log(game.players, bare, names=game.names, seats=game.seats, start_rot=game.start_rot)
            reach = self._claim_reach(probe, c)
            if c in old_turns:
                old = Game.from_log(game.players, before[:old_turns[c]], names=game.names, seats=game.seats,
                                    start_rot=game.start_rot)
                reach |= self._claim_reach(old, c)
            if c not in cells and not (reach & cells):
                continue                                   # the correction does not touch this turn's features
            stale = []
            for i in mine:
                root = probe.group_of(c[0], c[1], log[i].get("feature"))
                if root is None or probe.open_cells(root):
                    stale.append(i)                        # the corrected board no longer completes it
            for i in sorted(stale, reverse=True):
                taken.append((c, log.pop(i)))
                j -= 1
            if len(stale) < len(mine):
                continue                                   # a claim that still holds stands as it is
            best = self._best_claim(probe)
            if best is None:
                continue
            _, who, (value, fid, ftype) = best
            log.insert(j, {"op": "meeple", "x": c[0], "y": c[1], "player": who, "feature": fid, "uv": None,
                           "t": log[k].get("t", self.t)})
            added.append((c, who, fid, ftype, value))
        if not added and not taken:
            return
        self._replay(log)
        self._pending_cache = None
        for c, e in taken:
            self.claims.discard((c[0], c[1], e.get("feature")))
            self.claims_unseen.discard((c[0], c[1], e.get("feature")))
            self.timeline.append({"t": self.t, "ev": "claim_withdrawn", "x": c[0], "y": c[1], "player": e["player"],
                                  "feature": e.get("feature"), "why": "re-labelled: no longer completed"})
        for c, who, fid, ftype, value in added:
            self.claims.add((c[0], c[1], fid))
            self.timeline.append({"t": self.t, "ev": "claim", "x": c[0], "y": c[1], "player": who, "feature": fid,
                                  "ftype": ftype, "points": value, "inferred": True, "rejudged": True})
            self.timeline.append({"t": self.t, "ev": "score", "player": who, "points": value,
                                  "text": "inferred claim (re-judged)"})

    @staticmethod
    def _closed_turns(log: list) -> list:
        """[(cell, tile index, end index)] of the turns in `log` that were closed (end_turn)."""
        out = []
        for k, e in enumerate(log):
            if e["op"] != "tile" or (e["x"], e["y"]) == (0, 0):
                continue
            j = next((i for i in range(k + 1, len(log)) if log[i]["op"] in ("end_turn", "tile", "hidden")), None)
            if j is not None and log[j]["op"] == "end_turn":
                out.append(((e["x"], e["y"]), k, j))
        return out

    @staticmethod
    def _claim_reach(g, c: tuple) -> set:
        """Cells of the cities and roads of the tile at c on game g."""
        out = set()
        tile = g.board.get(c)
        if tile is None:
            return out
        for f in TILES[tile["type"]]["features"]:
            if f["type"] not in ("city", "road"):
                continue
            root = g.group_of(c[0], c[1], f["id"])
            if root is not None:
                out |= {tuple(x) for x in g.group_cells(root)}
        return out

    def _game_over(self, why: str) -> None:
        """Final scoring.  Meeples taken off in the clean-up (every removal after the last
        tile was placed) are put back: farmers never leave during play, so they were still
        there when the game ended."""
        g = self.game
        if g is None or g.final is not None:
            return
        for d in self.deferred:                            # the game ended: those tiles were not parked
            if d["cell"] in self.game.board:
                self._apply_claim(d["cell"])
        self.deferred = []
        # The game as it stood when the last tile's turn ended: nothing legitimately
        # leaves the board after the last turn except through final scoring, so every
        # meeple removal after the last tile is undone - and nothing before it.
        g = self.game
        tiles = [i for i, e in enumerate(g.log) if e["op"] == "tile"]
        last = tiles[-1] if tiles else 0
        removed = [e for e in g.log[last + 1:] if e["op"] == "remove_meeple"]
        log = g.log[:last + 1] + [e for e in g.log[last + 1:] if e["op"] != "remove_meeple"]
        if removed:
            self._replay(log)
        self.game.t = self.t
        if self.game.phase == "meeple":
            self._end_turn()
        self.game.final_scoring()
        self.timeline.append({"t": self.t, "ev": "final", "scores": dict(self.game.scores), "why": why,
                              "tiles": len(self.game.board), "restored": len(removed)})
        self.final_watch = {"t": self.t, "why": why,
                            "missing": {k for k, m in self.m_missing.items() if m["n"] >= self.cfg.meeple_gone_reads}}

    def _withdraw_final(self, why: str) -> None:
        """Play visibly goes on after a final: take the final back and carry on."""
        if self.cleanup:
            return
        log = [dict(e) for e in self.game.log if e["op"] != "final"]
        self._replay(log)
        self.m_missing.clear()
        self.final_watch = None
        self.timeline.append({"t": self.t, "ev": "final_withdrawn", "why": why, "tiles": len(self.game.board)})
        self.status = "stable"
        self.dirty = True

    def _pending_points(self) -> dict:
        """Points that will be banked for each player when the tentative tile commits."""
        g = self.game
        if g is None or g.phase != "meeple":
            return {}
        key = (len(g.log), g.t)
        if self._pending_cache and self._pending_cache[0] == key:
            return self._pending_cache[1]
        probe = Game.from_log(g.players, [dict(e) for e in g.log], names=g.names, seats=g.seats, start_rot=g.start_rot)
        if self.cfg.assume_instant_claims:
            best = self._best_claim(probe)
            if best is not None and best[0] not in self.unwatched:
                cell, who, (value, fid, ftype) = best
                probe.place_meeple(cell[0], cell[1], who, feature=fid, strict=False)
        before = dict(probe.scores)
        probe.end_turn()
        out = {p: int(probe.scores[p] - before[p]) for p in probe.scores}
        self._pending_cache = (key, out)
        return out

    def _end_turn(self, infer: bool = True) -> None:
        """Close the turn in progress and let the rules score it."""
        g = self.game
        if g is None or g.phase != "meeple":
            return
        g.t = self.t
        if self.cfg.assume_instant_claims and infer:
            self._instant_claim()
            g = self.game
        for e in g.end_turn():
            if e["kind"] == "score":
                self.timeline.append({"t": self.t, "ev": "score", "player": e["player"], "points": e["points"], "text": e["text"]})
        mv = self.moves()
        if mv:
            self.timeline.append({"t": self.t, "ev": "cut", "move": mv[-1] if mv[-1]["t1"] is not None else None})
        self.dirty = True

    def _instant_claim(self) -> None:
        """Completing an unclaimed city or road and taking it at once.

        The meeple is on the table for a second or two, under the player's hand, and
        is gone before the camera gets a clear look.  Competitive players all but
        always do this, so when the tile just placed completed a feature nobody
        owned, and its player put no meeple anywhere else this turn, the best such
        feature is credited to them.  The event is marked as inferred.
        """
        best = self._best_claim(self.game)
        if best is None or best[0] in self.unwatched:      # a turn we did not watch: nothing to infer
            return
        if self._undo_drop_in_group(best[0], best[2][1]):
            return                                         # the feature had a meeple we dropped: it scores
        g = self.game
        cell, who, best = best
        g.place_meeple(cell[0], cell[1], who, feature=best[1], strict=False)
        self.claims.add((cell[0], cell[1], best[1]))
        self.timeline.append({"t": self.t, "ev": "claim", "x": cell[0], "y": cell[1], "player": who,
                              "feature": best[1], "ftype": best[2], "points": best[0], "inferred": True})

    @staticmethod
    def _best_claim(g):
        """(cell, player, (value, feature, type)) of the instant claim to infer on game g, or None."""
        cell = g.last_cell
        if cell is None or g.meeple_this_turn:
            return None
        tile = g.board[cell]
        who = tile["player"]
        if who is None or g.meeples_left(who) <= 0:
            return None
        best = None
        for f in TILES[tile["type"]]["features"]:
            if f["type"] not in ("city", "road"):
                continue
            try:
                root = g.group_of(cell[0], cell[1], f["id"])
                if sum(g.group_meeples(root).values()) > 0 or g.open_cells(root):
                    continue
                value = g.group_value(root, complete=True)
            except Exception:
                continue
            if best is None or value > best[0]:
                best = (value, f["id"], f["type"])
        if best is None:
            return None
        return cell, who, best

    def _activity(self) -> dict | None:
        if self.last_burst is None or self.origin_cam is None or not self.pitch:
            return {"motion": round(self.motion, 4), "from": None}
        v = self.last_burst - self.origin_cam
        side = None if np.hypot(*v) < 0.5 * self.pitch else max(SEAT_DIR, key=lambda s: float(np.dot(SEAT_DIR[s], v)))
        return {"motion": round(self.motion, 4), "from": side}

    def _guess_first_player(self, g: tuple) -> None:
        """Before any meeple has settled the order, use the side the hand came from."""
        game, cfg = self.game, self.cfg
        if self.place_ev or not cfg.seats or self.last_burst is None or len(game.board) > 1:
            return
        cx, cy = self.lat.cell_xy(*g)
        tile_cam = self.lat.to_camera(np.array([[cx + self.pitch / 2, cy + self.pitch / 2]]))[0]
        v = self.last_burst - tile_cam
        if np.hypot(*v) < 0.8 * self.pitch:
            return
        scores = {p: float(np.dot(SEAT_DIR[s], v)) for p, s in cfg.seats.items() if s in SEAT_DIR and p in cfg.players}
        if scores:
            self.first_guess = max(scores, key=scores.get)
            self._set_first(self.first_guess)

    def _set_first(self, first: str) -> None:
        """Make `first` the player of turn 1 (keeping seating order) and replay the game."""
        game = self.game
        if game.players[0] == first:
            return
        i = self.cfg.players.index(first)
        order = self.cfg.players[i:] + self.cfg.players[:i]
        log = [dict(e, player=None) if e["op"] == "tile" else dict(e) for e in game.log]
        now, act = game.t, game.activity
        if self.claims:
            # An inferred claim belongs to whoever placed that tile - and that has just
            # changed.  Replay once without them to learn the new owners, then put each
            # claim back under its tile's new owner.
            is_claim = lambda e: e["op"] == "meeple" and (e.get("x"), e.get("y"), e.get("feature")) in self.claims
            probe = Game.from_log(order, [e for e in log if not is_claim(e)], names=game.names, seats=game.seats,
                                  start_rot=game.start_rot)
            for e in log:
                if is_claim(e) and (e["x"], e["y"]) in probe.board:
                    e["player"] = probe.board[(e["x"], e["y"])]["player"] or e["player"]
            for ev in self.timeline:
                if ev["ev"] == "claim" and (ev["x"], ev["y"]) in probe.board:
                    ev["player"] = probe.board[(ev["x"], ev["y"])]["player"] or ev["player"]
        g2 = Game.from_log(order, log, names=game.names, seats=game.seats, start_rot=game.start_rot)
        g2.t, g2.activity = now, act
        self.game = g2
        self.timeline.append({"t": self.t, "ev": "order", "players": order})

    def _order_steps(self) -> tuple[list, list]:
        """The tiles in the order the engine has them, with what is known about each
        for turn_order.infer_placers: the chance the alternation slips before it, whether
        it was adopted after an outage, and the meeples that say who laid it."""
        game = self.game
        cells, times, seen = [], [], set()
        for e in game.log:
            if e["op"] not in ("tile", "hidden"):
                continue
            c = (e["x"], e["y"])
            # a hidden move (tile laid where it cannot be read) is a turn like any other:
            # it advances the alternation, it simply has no evidence of its own
            if c == (0, 0) or c in seen or (c not in game.board and c not in game.hidden):
                continue
            seen.add(c)
            cells.append(c)
            times.append(float(e.get("t", 0.0)))
        outages = [e["t"] for e in self.timeline if e["ev"] in ("lost", "relocate", "resync")]
        found = [e["t"] for e in self.timeline if e["ev"] in ("relocate", "resync")]
        steps = []
        for i, (c, t) in enumerate(zip(cells, times)):
            slip = turn_order.SLIP
            if i:
                gap = t - times[i - 1]
                # a tile missed in between costs a turn's time: long gaps hide slips a little more often
                slip *= min(max(gap / 30.0, 0.5), 3.0)
                if any(times[i - 1] < o <= t for o in outages) or gap < 1.0:
                    slip = turn_order.SLIP_GAP             # lost / relocated / resynced, or tiles adopted together
            # (a full play area is no slip by itself - measured: it cost G four placers;
            #  a tile laid there unseen is counted as a hidden move instead, see _watch_edge)
            if i + 1 < len(times) and times[i + 1] - t < 1.0:
                slip = max(slip, turn_order.SLIP_GAP)
            # adopted together just after the board was found again: laid some time before,
            # outside the alternation of the tiles laid live
            close = (i and t - times[i - 1] < 5.0) or (i + 1 < len(times) and times[i + 1] - t < 5.0)
            free = bool(close) and any(0.0 <= t - o <= 30.0 for o in found)
            ev = list(self.place_ev.get(c, []))
            if "placer" in self.cfg.clock and c in self.clock_at:
                ev.append((self.clock_at[c]["player"], turn_order.P_CLOCK))   # whose clock ran as it was laid
            steps.append({"slip": slip, "free": free, "ev": ev})
        return cells, steps

    def _placer(self, c: tuple):
        g = self.game
        return g.board[c]["player"] if c in g.board else g.hidden.get(c, {}).get("player")

    def _rehome_claims(self) -> None:
        """An inferred instant claim belongs to whoever laid its tile.  A turn inserted into
        the past (hidden move, dated tile) shifts the alternation of every later tile in the
        replay without any re-ordering, so the claims must follow (G gseg8: two claims kept
        the old placer after the hidden move at turn 29 went in)."""
        game = self.game
        log, changed = [dict(e) for e in game.log], False
        for e in log:
            c = (e.get("x"), e.get("y"))
            if e["op"] == "meeple" and (c[0], c[1], e.get("feature")) in self.claims and c in game.board:
                who = game.board[c]["player"]
                if who is not None and e["player"] != who:
                    e["player"], changed = who, True
        if changed:
            self._replay(log)
            for ev in self.timeline:
                if ev["ev"] == "claim" and (ev["x"], ev["y"]) in self.game.board:
                    ev["player"] = self.game.board[(ev["x"], ev["y"])]["player"] or ev["player"]

    def _reorder(self) -> None:
        """Re-decide who laid every tile (turn_order.infer_placers) and, if that changed,
        replay the game with the placer written on each tile and every inferred instant
        claim moved to its tile's new placer."""
        game = self.game
        if game is None or game.final is not None:
            return
        self._rehome_claims()
        game = self.game
        cells, steps = self._order_steps()
        if not cells:
            return
        players = list(self.cfg.players)
        out = turn_order.infer_placers(players, steps, first=self.first_guess or game.players[0])
        new = dict(zip(cells, out))
        changed = [c for c in cells if self._placer(c) != new[c]]
        if not changed:
            return
        log = [dict(e) for e in game.log]
        # meeples put on a tile in that tile's own turn (between its tile op and the end of
        # the turn): only those can stand for its placer's move; one found later on the old
        # tile (often a stray or seam sighting) says nothing about what was done in that turn
        mine, turn_cell = set(), None
        for e in log:
            if e["op"] == "tile":
                turn_cell = (e["x"], e["y"])
            elif e["op"] == "end_turn":
                turn_cell = None
            elif e["op"] == "meeple" and (e.get("x"), e.get("y")) == turn_cell \
                    and (e.get("x"), e.get("y"), e.get("feature")) not in self.claims:
                mine.add((e["x"], e["y"], e["player"]))
        # (reorder_keeps_claims) only where the placer changed: a claim kept beside its own
        # placer's meeple was kept on purpose (claims_unseen, see MeepleMixin), and an order
        # change elsewhere says nothing new about it
        may_drop = set(changed) if self.cfg.reorder_keeps_claims else set(new)
        drop = set()
        for e in log:
            c = (e.get("x"), e.get("y"))
            if e["op"] in ("tile", "hidden") and c in new:
                e["player"] = new[c]
            elif e["op"] == "meeple" and (c[0], c[1], e.get("feature")) in self.claims and c in new:
                e["player"] = new[c]
                if c in may_drop and (c[0], c[1], new[c]) in mine:   # the placer has a meeple of its own there: no instant claim
                    drop.add((c[0], c[1], e.get("feature")))
        if drop:
            log = [e for e in log if not (e["op"] == "meeple" and (e.get("x"), e.get("y"), e.get("feature")) in drop)]
            self.claims -= drop
        for ev in self.timeline:
            if ev["ev"] == "claim" and (ev["x"], ev["y"]) in new and (ev["x"], ev["y"], ev["feature"]) in self.claims:
                ev["player"] = new[(ev["x"], ev["y"])]
        i = players.index(out[0])
        order = players[i:] + players[:i]
        now, act = game.t, game.activity
        g2 = Game.from_log(order, log, names=game.names, seats=game.seats, start_rot=game.start_rot)
        g2.t, g2.activity = now, act
        self.game = g2
        self._pending_cache = None
        self.timeline.append({"t": self.t, "ev": "order", "players": order, "changed": [list(c) for c in changed],
                              "dropped_claims": [list(d) for d in drop]})
        self.dirty = True

    def _replay(self, log: list) -> None:
        """Rebuild the engine from a corrected log (scores are recomputed retroactively)."""
        game = self.game
        now, act = self.t, game.activity
        g2 = Game.from_log(game.players, log, names=game.names, seats=game.seats, start_rot=game.start_rot)
        g2.t, g2.activity = now, act
        self.game = g2
        self.dirty = True

    def _placed_at(self) -> dict:
        """Engine time each cell's tile was (last) placed."""
        out = {}
        for e in self.game.log:
            if e["op"] == "tile":
                out[(e["x"], e["y"])] = e.get("t", 0.0)
        return out
