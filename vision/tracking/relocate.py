"""The board was moved: notice it, find the saved layout again and check it tile by tile."""
from __future__ import annotations

import cv2
import numpy as np

from carcassonne.engine import Game

from ..classify import CAND_INDEX, CANDS, PAD
from ..grid import Lattice, fit_lattice, occupancy
from ..templates import UNIQUE_ROTS


class RelocateMixin:
    """Part of vision.tracker.GameTracker: works on its state (self.game, self.lat, ...)."""

    def _lose_board(self, chk: dict) -> None:
        """Older tiles are not where they were: the board has been moved (or pushed apart).

        Everything that depends on knowing where the cells are is frozen until the
        board is found again (see _relocate): no new tiles or meeples, no meeples
        counted missing, no tiles taken back, no turn ends.
        """
        self.relocating = {"since": self.t, "tries": 0, "last": -1e9, "resync_last": -1e9,
                           "origin": None if self.origin_cam is None else np.array(self.origin_cam, np.float64),
                           "pitch": self.ref_pitch or self.pitch,
                           "angle": self.ref_angle if self.ref_angle is not None else self.angle}
        self.reverify = set(self.game.board)               # every tile must be seen in place again before its
        self.m_missing.clear()                             # meeples can count as missing ...
        self.seen_colours = set()                          # ... and a colour must be seen again at all (after a
                                                           # zoom or a light change the detector may not work)
        if self.colour_ok[1] is not None:                  # the move may have spoilt the colour map: last good one
            _, gain, bias, colour = self.colour_ok
            import copy
            self.clf.gain, self.clf.bias, self.clf.colour = gain.copy(), bias.copy(), copy.deepcopy(colour)
        self.move_reads = 0
        self.pending.clear()
        self.m_pending.clear()
        self.empty.clear()
        self.own_seen.clear()
        self.aside_seen = None
        self.status = "lost"
        self.timeline.append({"t": self.t, "ev": "lost", "good": chk["good"], "bad": chk["bad"], "strong": chk.get("strong", 0),
                              "why": chk.get("why", "moved"), "tiles": len(self.game.board)})
        self.dirty = True

    def _relocate(self, frame: np.ndarray) -> bool:
        """Find the known board again after it was moved.

        The lattice is estimated afresh from what lies on the table (angle, pitch,
        phase), the known layout is slid over the occupied cells to the offsets with
        most overlap, and each such offset is checked tile by tile: the known tiles
        must show their own artwork there.  Cells that cannot be read (outside the play
        area, moving, covered by something that is not a tile) do not count either way;
        a cell showing bare table or a different tile counts against.  If the board was
        pushed apart, no single offset explains it and we keep waiting.
        """
        cfg, game = self.cfg, self.game
        r = self.relocating
        known = [g for g in game.board if g in self.info]
        masks = []
        islands = self._islands(frame)
        if islands is not None:
            masks.append(islands)
        x0, y0, x1, y1 = cfg.roi or (0, 0, frame.shape[1], frame.shape[0])
        thing = np.zeros(frame.shape[:2], np.uint8)
        thing[y0:y1, x0:x1] = 1 - self._is_table[y0:y1, x0:x1]
        masks.append(thing)
        # Search near the lattice the board had before (a push does not rescale it); on
        # each attempt also try one other scale, in case the camera zoomed.
        h, w = frame.shape[:2]
        M0 = cv2.getRotationMatrix2D((w / 2, h / 2), r["angle"], 1.0)
        scales = (1.1, 0.91, 1.21, 0.83, 1.33, 0.75, 1.46)
        pitches = [r["pitch"], r["pitch"] * scales[r["tries"] % len(scales)]]

        def ok(b):
            # A known tile is in the play area and something lies still over most of
            # them; nearly all that can be read show their own artwork, and they are a
            # good part of everything that should be visible.  Arms and overlays do not
            # count against - but a board still being handled is not accepted.
            _, m, n, inside, still, _, _, _ = b
            # with only a few tiles down, every one of them must be found again
            return still >= 0.8 * inside and m >= cfg.relocate_match * n \
                and m >= max(min(4, len(known)), cfg.relocate_min * inside)

        best = None
        tried = set()
        for pitch0, mask in [(pp, mk) for pp in pitches for mk in masks]:
            if best is not None and ok(best):
                break
            prior = Lattice(r["angle"], pitch0, 0.0, 0.0, M0, (w, h))
            lat0 = fit_lattice(frame, cfg.roi, prior=prior, mask=mask)
            if lat0 is None or abs(lat0.pitch / pitch0 - 1) > 0.05:
                continue
            occ = occupancy(lat0, frame, cfg.roi, is_table=self._is_table)
            votes: dict = {}
            for (i, j) in occ:
                for g in known:
                    o = (i - g[0], j - g[1])
                    votes[o] = votes.get(o, 0) + 1
            tops = sorted(votes.items(), key=lambda kv: -kv[1])[:4]
            board = lat0.warp(frame)
            for off, nv in tops:
                key = (round((lat0.ox + off[0] * lat0.pitch) / 4), round((lat0.oy + off[1] * lat0.pitch) / 4))
                if nv < min(3, len(known)) or key in tried:
                    continue
                tried.add(key)
                m, n, inside, still, shifts = self._verify(board, lat0, off, known)
                b = (2 * m - n, m, n, inside, still, off, lat0, shifts)
                if best is None or b[0] > best[0]:
                    best = b
        if (best is None or not ok(best)) and r["tries"] % 3 == 0:
            # K4: also read from scratch - no prior angle - in case the lattice we had is wrong
            b2 = self._stateless_fit(frame, r["pitch"])
            if b2 is not None and (best is None or b2[0] > best[0]):
                best = b2
        r["best"] = None if best is None else best[1:5]
        if best is None or not ok(best):
            return False
        _, m, n, inside, still, off, lat0, shifts = best
        old_origin = None if self.origin_cam is None else np.array(self.origin_cam, np.float64)
        pieces = self._in_pieces(frame, lat0, off, known, shifts)
        if pieces:
            # the known tiles that do not show at this offset show at another one: the board
            # was moved in parts and is not whole yet (or is being rebuilt) - keep waiting
            if not r.get("pieces"):
                self.timeline.append({"t": self.t, "ev": "relocate_rejected", "why": "board in pieces",
                                      "matched": m, "readable": n, "elsewhere": pieces})
            r["pieces"] = pieces
            return False
        p = lat0.pitch
        cx, cy = lat0.cell_xy(*off)
        self.origin_cam = lat0.to_camera(np.array([[cx + p / 2, cy + p / 2]]))[0].astype(np.float64)
        if len(known) >= 6:
            self.angle, self.pitch = float(lat0.angle), float(p)
        else:
            # A handful of tiles fixes where the board is; how it is turned is read from
            # the outline of just those tiles (the whole-table fit is unreliable then).
            cells = [lat0.to_camera(np.array([[lat0.cell_xy(g[0] + off[0], g[1] + off[1])[0] + p / 2,
                                               lat0.cell_xy(g[0] + off[0], g[1] + off[1])[1] + p / 2]]))[0]
                     for g in shifts]
            a = self._outline_angle(frame, cells, r["pitch"])
            self.angle = float(a if a is not None else lat0.angle)
            self.pitch = float(r["pitch"])
        for g, (dx, dy, tpl) in shifts.items():
            self.info[g]["shift"] = np.array([dx, dy], np.float64)
            self.info[g]["tpl"] = tpl
            self.reverify.discard(g)
        self.ref_pitch, self.ref_angle = self.pitch, self.angle       # verified by tile identities
        self.lat = self._lattice(frame.shape)
        self._board_moved()
        # known tiles whose cell shows bare table although the rest was found in place:
        # taken away (a withdrawn tile), not a sign the board moved
        self.empty_ok = {g for g in known if g not in shifts and self._table_share(self.lat, g) > 0.7}
        self.timeline.append({"t": self.t, "ev": "relocate", "since": r["since"], "tries": r["tries"],
                              "matched": m, "readable": n, "inside": inside, "tiles": len(known)})
        self._verified(r["since"], len(known), m, n, "relocate")
        if old_origin is not None and self.t - r["since"] < 2.0 \
                and np.hypot(*(self.origin_cam - old_origin)) < 0.3 * self.pitch:
            # lost for under 2 s and found where it was: a nudge, not a move - no tile can
            # have been laid unseen, so no adoption window
            self.verifies[-1]["nudge"] = True
            self.verifies[-1]["live"] = True
        self.relocating = None
        self.move_reads = 0
        self.pending.clear(); self.m_pending.clear(); self.m_missing.clear(); self.empty.clear(); self.own_seen.clear()
        self.status = "stable"
        self.dirty = True
        return True

    def _verified(self, since: float, known: int, matched: int, readable: int, how: str) -> None:
        """The board was found again: record what the check of the saved layout found
        (shown as meta.verify and as a board_moved entry in the move list).  Hidden moves
        read and tiles new to us are added as they are read in the next two minutes."""
        lat = self.lat
        hid = [list(c) for c in self.game.hidden if lat is not None and self._inside(lat, c)]
        v = {"t0": round(float(since), 2), "t1": round(float(self.t), 2), "how": how, "tiles": known,
             "confirmed": matched, "differ": readable - matched, "unchecked": known - readable,
             "hidden_readable": hid, "hidden_read": 0, "new": 0}
        self.verifies.append(v)
        self.hold_new, self.hold_ok = v["differ"] > 1, 0
        self.timeline.append(dict(v, t=self.t, ev="verify"))

    def _tiles_on_table(self, r: dict) -> bool:
        """Does the play area still hold most of the saved board's worth of tiles (non-table
        area)?  Then it is being moved or rebuilt, not cleared."""
        x0, y0, x1, y1 = self.cfg.roi or (0, 0, self._is_table.shape[1], self._is_table.shape[0])
        p = r.get("pitch") or self.pitch
        if not p:
            return False
        area = float((self._is_table[y0:y1:2, x0:x1:2] == 0).sum()) * 4.0
        return area >= 0.5 * len(self.game.board) * p * p

    def _det_relocate(self, frame: np.ndarray) -> bool:
        """Step 2 (det_locate): find the saved board with the trained detector.  Accepted when
        it confirms most of the saved tiles in place (det_confirm of them, at least 6) and at
        most det_max_differ show something else; the lattice is then fitted to the confirmed
        tiles' centres.  Otherwise the classical find-and-verify carries on as fallback."""
        cfg, game, r = self.cfg, self.game, self.relocating
        known = {g: (t["type"], t["rot"]) for g, t in game.board.items()}
        loc = self._detector().locate(frame, cfg.roi, known)
        conf, differ = loc["confirmed"], loc["differ"]
        self.timeline.append({"t": self.t, "ev": "locate", "agree": loc["agree"], "second": loc["second"],
                              "offset": loc["offset"], "confirmed": len(conf), "differ": len(differ),
                              "new": len(loc["new"]), "missing": len(loc["missing"]), "tiles": len(known)})
        if loc["offset"] is None or len(conf) < max(6, cfg.det_confirm * len(known)) or len(differ) > cfg.det_max_differ:
            r["det_ok"] = 0
            return False
        # a board still being laid changes between calls, a finished one does not: two in a row
        r["det_ok"] = r.get("det_ok", 0) + 1
        if r["det_ok"] < 2:
            return False
        A, B = [], []
        for c in conf:
            x, y = loc["cam"][c]
            A += [[c[0], c[1], 1, 0], [c[1], -c[0], 0, 1]]
            B += [x, y]
        a, b, cx, cy = np.linalg.lstsq(np.array(A, float), np.array(B, float), rcond=None)[0]
        pitch = float(np.hypot(a, b))
        th = float(np.degrees(np.arctan2(b, a)))
        best = None
        for ang in (th, -th):                              # whichever sign matches the lattice convention
            self.angle, self.pitch, self.origin_cam = ang, pitch, np.array([cx, cy], np.float64)
            lat = self._lattice(frame.shape)
            pts = np.array([[lat.cell_xy(*c)[0] + pitch / 2, lat.cell_xy(*c)[1] + pitch / 2] for c in conf])
            err = float(np.abs(lat.to_camera(pts) - np.array([loc["cam"][c] for c in conf])).mean())
            if best is None or err < best[0]:
                best = (err, ang)
        self.angle = best[1]
        # locate says WHERE the saved board is and that it is whole; the in-place check at
        # that place (as the classical relocation does) sets the tile positions the tracker
        # will compare against afterwards - so nothing disagrees and nothing flickers
        lat0 = self._lattice(frame.shape)
        known_l = [g for g in game.board if g in self.info]
        m, n, inside, still, shifts = self._verify(lat0.warp(frame), lat0, (0, 0), known_l)
        if n == 0 or m < cfg.relocate_match * n or m < max(min(4, len(known_l)), cfg.relocate_min * inside):
            self.timeline.append({"t": self.t, "ev": "det_verify_failed", "located": len(conf), "differ": len(differ),
                                  "matched": m, "readable": n, "inside": inside, "still": still})
            r["det_ok"] = 0
            return False
        old_origin = r.get("origin")
        for g, (dx, dy, tpl) in shifts.items():
            self.info[g]["shift"] = np.array([dx, dy], np.float64)
            self.info[g]["tpl"] = tpl
            self.reverify.discard(g)
        self.ref_pitch, self.ref_angle = self.pitch, self.angle
        self.lat = self._lattice(frame.shape)
        self._board_moved()
        self.empty_ok = {g for g in known_l if g not in shifts and self._table_share(self.lat, g) > 0.7}
        self.timeline.append({"t": self.t, "ev": "relocate", "since": r["since"], "how": "det_locate",
                              "located": len(conf), "matched": m, "readable": n, "inside": inside,
                              "tiles": len(known), "fit_px": round(best[0], 1)})
        self._verified(r["since"], len(known), m, n, "det_locate")
        self.verifies[-1]["located"] = len(conf)
        self.verifies[-1]["new_seen"] = len(loc["new"])
        if self.t - r["since"] < 2.0 and old_origin is not None \
                and np.hypot(*(self.origin_cam - old_origin)) < 0.3 * self.pitch:
            self.verifies[-1]["nudge"] = self.verifies[-1]["live"] = True
        self.relocating = None
        self.move_reads = 0
        self.pending.clear(); self.m_pending.clear(); self.m_missing.clear(); self.empty.clear(); self.own_seen.clear()
        self.status = "stable"
        self.dirty = True
        return True

    def _in_pieces(self, frame: np.ndarray, lat0: Lattice, off: tuple, known: list, shifts: dict) -> int:
        """Is the board in pieces at offset `off`?  Either three or more known tiles show
        bare table where they should be (lifted), or the known tiles that fail there show
        their artwork at one other offset (a second piece).  Returns how many tiles say so
        (0: whole - tiles merely covered, in glare or one withdrawn do not count)."""
        board = lat0.warp(frame)
        failed = []
        for g in known:
            if g in shifts:
                continue
            t = (g[0] + off[0], g[1] + off[1])
            if not self._inside(lat0, t) or not self._still(lat0, t):
                continue
            crop = self.clf.crop(board, lat0, *t)
            if crop is not None and self._judge(lat0, crop, t, self.info[g]["cand"])[0] == "other":
                failed.append(g)
        # known tiles whose place shows bare table: lifted off (a withdrawn newest tile
        # explains one, not three) - part of the board is in the air
        lifted = sum(1 for g in failed if self._table_share(lat0, (g[0] + off[0], g[1] + off[1])) > 0.7)
        if lifted >= 3:
            return lifted
        if len(failed) < 3:
            return 0
        occ = occupancy(lat0, frame, self.cfg.roi, is_table=self._is_table)
        votes: dict = {}
        for (i, j) in occ:
            for g in failed:
                o = (i - g[0], j - g[1])
                if o != off:
                    votes[o] = votes.get(o, 0) + 1
        best = 0
        for o, nv in sorted(votes.items(), key=lambda kv: -kv[1])[:4]:
            if nv < 3:
                break
            hit = 0
            for g in failed:
                t = (g[0] + o[0], g[1] + o[1])
                if not self._inside(lat0, t):
                    continue
                crop = self.clf.crop(board, lat0, *t)
                if crop is not None and self._judge(lat0, crop, t, self.info[g]["cand"])[0] == "own":
                    hit += 1
            best = max(best, hit)
        return best if best >= 3 and best >= 0.5 * len(failed) else 0

    def _resync(self, frame: np.ndarray) -> bool:
        """Last resort when the board cannot be re-found: read it afresh from this frame.

        The whole board is read with no history (vision.snapshot.read_board), aligned
        with the board we had by the translation under which most tiles agree, and the
        game is rebuilt: every tile that agrees is kept, the rest come from the reading.
        Points banked so far are carried over unchanged; tiles that arrive this way have
        no known player and score nothing retroactively.  Meeples still standing on kept
        tiles stay; others are re-detected as usual.
        """
        import copy

        from ..snapshot import read_board
        cfg, old = self.cfg, self.game
        r = self.relocating or {}
        cnn, self.clf.cnn = self.clf.cnn, None
        clf2 = copy.deepcopy(self.clf)
        self.clf.cnn = clf2.cnn = cnn
        try:
            res = read_board(frame, cfg.roi, clf=clf2, prior=None)   # from scratch: no prior angle
        except Exception:
            res = None
        if res is None or len(res["cells"]) < max(2, 0.5 * len(old.board)):
            self.timeline.append({"t": self.t, "ev": "resync_failed", "read": 0 if res is None else len(res["cells"])})
            return False
        lat = res["lattice"]
        snap = {c: int(v["cand"]) for c, v in res["cells"].items()}
        oldfix = self._fixed()
        votes: dict = {}
        for g, k in oldfix.items():
            for c, k2 in snap.items():
                if k == k2:
                    o = (c[0] - g[0], c[1] - g[1])
                    votes[o] = votes.get(o, 0) + 1
        off = max(votes, key=votes.get) if votes else min(snap, key=lambda c: abs(c[0]) + abs(c[1]))
        new = {(c[0] - off[0], c[1] - off[1]): k for c, k in snap.items()}
        kept = [g for g in oldfix if new.get(g) == oldfix[g]]
        # Adopt only a self-consistent reading: tiles that fit their neighbours, and most
        # of the board we had found again - otherwise the fit is wrong, not the table.
        bad = int(res.get("conflicts", 0) or 0)
        # tiles arrive one per turn: a reading with far more tiles than could have been
        # played while we were lost is reading something else (arms, the box, a heap)
        lost_for = self.t - (self.relocating or {}).get("since", self.t)
        too_many = len(snap) > len(oldfix) + 3 + lost_for / 8.0
        if bad > max(2, 0.08 * len(snap)) or too_many or \
                (len(oldfix) >= cfg.small_board and len(kept) < 0.5 * len(oldfix)):
            self.timeline.append({"t": self.t, "ev": "resync_rejected", "read": len(snap), "kept": len(kept),
                                  "conflicts": bad})
            return False
        # rebuild: banked points, then every tile (kept ones first, in their old order), no meeples
        order = [e for e in old.log if e["op"] == "tile" and (e["x"], e["y"]) in kept]
        seen, tiles = set(), []
        for e in order:
            if (e["x"], e["y"]) not in seen:
                seen.add((e["x"], e["y"]))
                tiles.append(((e["x"], e["y"]), CANDS[oldfix[(e["x"], e["y"])]], e.get("player")))
        rest = [g for g in new if g not in seen]
        rest.sort(key=lambda g: abs(g[0]) + abs(g[1]))
        tiles += [(g, CANDS[new[g]], None) for g in rest]
        g2 = Game(old.players, names=old.names, seats=old.seats, start_rot=old.start_rot)
        g2.t = self.t
        g2.carry_scores(dict(old.scores))
        for g, (t_, r_), pl in tiles:
            if g == (0, 0):
                continue                                   # the start tile is there already
            g2.place_tile(g[0], g[1], t_, r_, player=pl, conf=0.5, strict=False)
            g2.end_turn()
        for mp in old.meeples:                             # meeples still standing on kept tiles
            if (mp["x"], mp["y"]) in seen:
                g2.place_meeple(mp["x"], mp["y"], mp["player"], feature=mp["fid"], strict=False)
        g2.activity = old.activity
        self.game = g2
        # lattice: game cell (0,0) is snapshot cell `off`
        p = lat.pitch
        cx, cy = lat.cell_xy(*off)
        self.origin_cam = lat.to_camera(np.array([[cx + p / 2, cy + p / 2]]))[0].astype(np.float64)
        self.angle = self.ref_angle = float(lat.angle)
        self.pitch = self.ref_pitch = float(p)
        self.clf.gain, self.clf.bias, self.clf.colour = clf2.gain.copy(), clf2.bias.copy(), copy.deepcopy(clf2.colour)
        self.clf.edition = clf2.edition
        self.lat = self._lattice(frame.shape)
        self._board_moved()
        board = self.lat.warp(frame)
        for g in list(self.info):
            if g not in g2.board:
                self.info.pop(g, None); self.cost.pop(g, None)
        for g in g2.board:
            k = CAND_INDEX[(g2.board[g]["type"], g2.board[g]["rot"] % UNIQUE_ROTS[g2.board[g]["type"]])]
            crop = self.clf.crop(board, self.lat, *g)
            c = self.clf.costs(crop)[0] if crop is not None else np.zeros(len(CANDS), np.float32)
            self.info[g] = {"cand": k, "shift": np.zeros(2), "tpl": int(self.clf.first_tpl[k])}
            self.cost[g] = np.asarray(c, np.float32)
        self.evidence.clear(); self.pending.clear(); self.m_pending.clear(); self.m_missing.clear()
        self.empty.clear(); self.own_seen.clear(); self.deferred = []; self.commit_at = None
        self.claims = {c for c in self.claims if (c[0], c[1]) in seen}
        self.reverify, self.empty_ok, self.seen_colours = set(), set(), set()
        self.relocating = None
        self.move_reads = 0
        self.resyncs += 1
        self.timeline.append({"t": self.t, "ev": "resync", "kept": len(kept), "from_snapshot": len(rest),
                              "dropped": len(oldfix) - len(kept), "offset": list(off), "scores": dict(g2.scores)})
        self._verified(r.get("since", self.t), len(oldfix), len(kept), len(oldfix), "resync")
        self.verifies[-1]["new"] = len(rest)
        self.status = "stable"
        self.dirty = True
        return True

    def _stateless_fit(self, frame: np.ndarray, pitch: float):
        """Read the board with no history: each tile-sized island blob (not touching an
        arm) gives its own lattice - angle from its straight edges, phase from the blob -
        and the known layout is matched onto its cells by tile identity, at any offset.
        -> (score, m, n, inside, still, off, lat0, shifts) of the best, or None."""
        cfg = self.cfg
        islands = self._islands(frame)
        if islands is None:
            return None
        known = [g for g in self.game.board if g in self.info]
        n, lbl, st, _ = cv2.connectedComponentsWithStats(islands, connectivity=8)
        comps = sorted([k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 0.6 * pitch * pitch],
                       key=lambda k: -st[k, cv2.CC_STAT_AREA])[:3]
        best = None
        for k in comps:
            mask = (lbl == k).astype(np.uint8)
            lat0 = fit_lattice(frame, cfg.roi, mask=mask, pitch_range=(0.85 * pitch, 1.15 * pitch))
            if lat0 is None:
                continue
            isl_w = lat0.warp(mask * 255, cv2.INTER_NEAREST) > 127
            occ = [c for c in occupancy(lat0, frame, cfg.roi, is_table=self._is_table)
                   if self._island_share(isl_w, lat0, c) >= 0.5]
            votes: dict = {}
            for (i, j) in occ:
                for g in known:
                    o = (i - g[0], j - g[1])
                    votes[o] = votes.get(o, 0) + 1
            board = lat0.warp(frame)
            for off, _nv in sorted(votes.items(), key=lambda kv: -kv[1])[:4]:
                m, nn, inside, still, shifts = self._verify(board, lat0, off, known)
                b = (2 * m - nn, m, nn, inside, still, off, lat0, shifts)
                if best is None or b[0] > best[0]:
                    best = b
        return best

    def _small_refit(self, frame: np.ndarray) -> None:
        """K1: while the board is small, re-read it statelessly and adopt the reading when
        the known tiles (the start tile among them) are found by identity.  A small board
        that is slid, straightened or turned needs no "lost" state at all."""
        known = [g for g in self.game.board if g in self.info]
        best = self._stateless_fit(frame, self.ref_pitch or self.pitch)
        if best is None:
            return
        _, m, n, inside, still, off, lat0, shifts = best
        need = len(known) if len(known) < 4 else len(known) - 1
        if (0, 0) not in shifts or m < need or m < 0.8 * n:
            return
        p = lat0.pitch
        cx, cy = lat0.cell_xy(*off)
        origin = lat0.to_camera(np.array([[cx + p / 2, cy + p / 2]]))[0].astype(np.float64)
        moved = float(np.hypot(*(origin - self.origin_cam))) > 0.2 * p
        turned = abs((lat0.angle - self.angle + 45.0) % 90.0 - 45.0) > 1.5
        if not (moved or turned or abs(p / self.pitch - 1) > 0.03):
            self.ref_angle, self.ref_pitch = self.angle, self.pitch
            return
        self.origin_cam = origin
        self.angle = self.ref_angle = float(lat0.angle)
        self.pitch = self.ref_pitch = float(p)
        for g, (dx, dy, tpl) in shifts.items():
            self.info[g]["shift"] = np.array([dx, dy], np.float64)
            self.info[g]["tpl"] = tpl
        if moved:
            self.pending.clear(); self.empty.clear()      # cells have shifted under the evidence
            self._board_moved()
        self.move_reads = 0
        self.lat = self._lattice(frame.shape)
        self.timeline.append({"t": self.t, "ev": "refit", "tiles": len(known), "matched": m,
                              "angle": round(self.angle, 2), "moved": moved, "turned": turned})
        self.dirty = True

    def _unexplained_area(self, frame: np.ndarray, lat: Lattice) -> float:
        """K3: tile-coloured island area (in tiles) that no known cell explains."""
        islands = self._islands(frame)
        if islands is None:
            return 0.0
        p = lat.pitch
        m = islands.copy()
        for g in self.game.board:
            x, y = lat.cell_xy(*g)
            e = 0.15 * p
            q = lat.to_camera(np.array([[x - e, y - e], [x + p + e, y - e], [x + p + e, y + p + e], [x - e, y + p + e]]))
            cv2.fillConvexPoly(m, q.astype(np.int32), 0)
        n, lbl, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        area = sum(int(st[k, cv2.CC_STAT_AREA]) for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 0.5 * p * p)
        return area / (p * p)

    def _verify(self, board: np.ndarray, lat: Lattice, off: tuple, known: list) -> tuple:
        """Known tiles shifted by `off` on lattice `lat` -> (m, n, inside, still, shifts):
        how many show their own artwork there (m), how many could be read (n), how many
        fall inside the play area, and how many of those lie still."""
        clf, cfg = self.clf, self.cfg
        m = n = inside = still = 0
        shifts = {}
        budget = (1 - cfg.relocate_match) * len(known) + 2
        for g in known:
            t = (g[0] + off[0], g[1] + off[1])
            if not self._inside(lat, t):
                continue
            inside += 1
            if not self._still(lat, t):
                continue
            still += 1
            crop = clf.crop(board, lat, *t)
            if crop is None:
                continue
            kind, sh = self._judge(lat, crop, t, self.info[g]["cand"])
            if kind == "own":
                m += 1
                n += 1
                shifts[g] = sh
            elif kind == "other":
                n += 1
                if n - m > budget:
                    return m, n, inside + len(known), still, shifts      # cannot reach the share needed
        return m, n, inside, still, shifts

    def _judge(self, lat: Lattice, crop: np.ndarray, g: tuple, cand: int):
        """What does cell g show, compared with the known tile `cand`?

        -> ("own", (dx, dy, tpl))  that tile (a meeple on it may spoil the plain alignment,
                                   so the robust per-candidate costs decide);
           ("other", None)         bare table, or a different tile;
           ("hidden", None)        something that is not a tile (an overlay, a sleeve).
        """
        dx, dy, cost, tpl = self.clf.align(crop, cand)
        if cost <= self.cfg.relocate_cost and max(abs(dx), abs(dy)) < PAD:
            return "own", (dx, dy, tpl)
        if self._table_share(lat, g) > 0.7:
            return "other", None
        c, sh = self.clf.costs(crop)
        best = float(c.min())
        if c[cand] <= best + 25.0 and c[cand] <= self.cfg.not_tile_cost:
            return "own", (int(sh[cand][0]), int(sh[cand][1]), int(self.clf.last_tpl[cand]))
        if best <= self.cfg.not_tile_cost:
            return "other", None
        return "hidden", None

    def _displaced(self, lat: Lattice, crop: np.ndarray, g: tuple) -> bool:
        """A known tile does not align at its place: is that because the board moved?

        Yes if the cell now shows bare table, or a different tile.  No if it still
        shows this tile (a meeple on it spoils the plain alignment) or something that
        is not a tile at all - an overlay, a sleeve: then the tile is only hidden.
        """
        if self.t - self.own_seen.get(g, -1e9) < 5.0:
            return False                                   # recently confirmed in place despite poor alignment
        kind, _ = self._judge(lat, crop, g, self.info[g]["cand"])
        if kind == "own":
            self.own_seen[g] = self.t
        return kind == "other"
