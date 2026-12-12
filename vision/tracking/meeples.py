"""Meeples: seeing them, which feature they claim, and correcting that later."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from carcassonne.engine import Game

from .. import turn_order
from ..classify import PAD, S
from ..features import claim
from ..grid import Lattice
from ..figure_colour import AFTER_TILES, STRONG
from ..meeples import TOLERANCE, TileBox, from_tile, lab_hue, tile_frame
from ..templates import TILES


def unlike_art(res: np.ndarray, seen: np.ndarray | None, share: float) -> bool:
    """Does a tile disagree STRONGLY (residual > 30) with its art over more than `share` of its
    face - an arm over it?  Given seen (meeple_fixes: a tile only partly in the picture), over
    the part the picture shows: what lies under a graphic or off the picture is not an arm."""
    strong = res > 30
    if seen is None:
        return bool(strong.mean() > share)
    return bool(strong[seen].mean() > share) if seen.any() else True


# (refuse_orange_figures) Broadcast graphics draw flat orange discs over the board, and yellow's
# colour test takes them in.  Paint of one flat colour, they are clearly redder than a yellow
# figure, whose median hue stays well above this even where it is shaded.
# The broadcast's yellow has hue 31 and its discs a median hue under 25: 6 redder.  Kept as a
# distance, so a footage whose yellow figures are themselves amber (figure_lab; K: hue 25) keeps them.
ORANGE_REDDER = 6.0                                        # OpenCV hue (0-180) below the yellow figures' own


def orange_disc(colour: str, hues: list, yellow_hue: float) -> bool:
    """Is a yellow figure, by the median hue of its looks so far, a drawn orange disc?
    `yellow_hue`: the hue of the footage's yellow figures (lab_hue of the detector's colour)."""
    vals = [h for h in hues if h is not None]
    return colour == "yellow" and bool(vals) and float(np.median(vals)) < yellow_hue - ORANGE_REDDER


# Two blobs of one colour on neighbouring tiles closer than this on the board (in tiles, each
# through its own tile's frame) are one figure seen across the seam (_same_meeple, _across_seam).
SAME_FIGURE = 0.45
# (seam_figure_new) A new figure read on a neighbour of its player's newest tile, at most this far
# (in tiles, in that tile's frame) outside it, is on that tile (_onto_newest); its spot there is
# kept at least SEAM_IN inside the tile.  A figure first seen on that neighbour more than
# SEAM_SLACK seconds before the tile was placed is an older figure, left where it is.
SEAM_NEAR, SEAM_IN, SEAM_SLACK = 0.2, 0.05, 30.0
# (unseen_not_gone) A blob of a meeple's colour too small to count as a figure (MeepleDetector.faint)
# this close to where the meeple stood (in tiles, on the board) means it is still there, seen faint;
# a meeple standing this close to a seam (in tiles: half a figure) reaches over onto the tile beyond.
FAINT_NEAR, SEAM_REACH = 0.3, 0.2
# A figure first seen this long (s) after a feature on its tile was completed came after that completion,
# which returns the figures on it at once: it is not one of them (_reattach).
STOOD_AFTER = 15.0


def _spot_window(n: int, uv: tuple) -> tuple:
    """The patch of an n x n tile image around a meeple's spot (u, v): an eighth of a tile each way."""
    cx, cy = int(np.clip(uv[0] * n, 0, n - 1)), int(np.clip(uv[1] * n, 0, n - 1))
    r = max(2, n // 8)
    return slice(max(cy - r, 0), cy + r + 1), slice(max(cx - r, 0), cx + r + 1)


class MeepleMixin:
    """Part of vision.tracker.GameTracker: works on its state (self.game, self.lat, ...)."""

    def _meeple_hints(self, board: np.ndarray, lat: Lattice, cells: list) -> dict:
        """Colour of the meeple (if any) on each not-yet-placed tile."""
        found = self.det.detect(board, lat, dict.fromkeys(cells, (0.0, 0.0)))
        return {m.cell: m.colour for m in found}

    def _meeples(self, board: np.ndarray, lat: Lattice, occ: dict) -> None:
        game, cfg = self.game, self.cfg
        self._recent_set = self._recent()               # tiles of the last few turns: a meeple there is expected
        px = lat.pitch / S
        cells, differs, hidden = {}, {}, set()
        self._shown = {}                                   # (meeple_fixes) the part of a partly shown tile in view
        self._res = {}                                     # (learn_colours) each tile's distance to its art, this look
        unlike = {}                                        # set aside only for looking unlike their art (logging)
        if cfg.meeple_det_box:
            self._det_boxes(lat)
        for g, inf in self.info.items():
            if g not in game.board:
                continue
            # a tile reaching out of the play area (or the picture) cannot be read: its
            # meeples are neither seen nor missing
            crop = self.clf.crop(board, lat, *g) if g in occ and self._readable(lat, g) else None
            if crop is None:
                hidden.add(g)
                continue
            part = cfg.meeple_fixes and g in self.past.partial
            box = self._box_crop(board, lat, g, inf) if cfg.meeple_det_box and not part else None
            if box is not None:                            # (meeple_det_box) the tile detector's box
                crop, sh, tpl, frame = box
            else:
                sh, tpl = self._tile_fit(crop, inf, fresh=cfg.meeple_fixes and not part)
                frame = None
            if frame is None:
                self.m_frames.pop(g, None)
            else:
                self.m_frames[g] = self.dbox_med[g]       # the camera reading the box was cut by
            res = self.clf.residual(crop, inf["cand"], sh, tpl=tpl)
            d = res > 20
            if cfg.learn_colours:
                self._res[g] = res
            seen = self._seen_part(lat, g, sh) if part else None
            if seen is not None:
                self._shown[g] = seen
            # a tile under a hand disagrees STRONGLY with its artwork over a large part of
            # its face; print-vs-camera differences are mild, a meeple is small
            if self._blocked(lat, g, grow=0.3):
                hidden.add(g)                              # arm over the tile: no evidence either way
                continue
            off = frame if frame is not None else (float(sh[0]) * px, float(sh[1]) * px)
            if unlike_art(res, seen, cfg.occluded_fraction):
                hidden.add(g)
                unlike[g] = (off, d)
                continue
            cells[g] = off
            # (meeple_fixes) what the picture does not show of a tile cannot be a meeple
            differs[g] = d if seen is None else d & seen
        self.det.table_lab = self.table_lab
        have_now = {(mp["x"], mp["y"], mp["player"]) for mp in game.meeples}
        found = self.det.detect(board, lat, cells, differs)
        self.last_meeples = [(m.cell, m) for m in found]
        if cfg.learn_colours:
            self._learn_colours(board, lat, cells)
        for c_, colour_, area_ in self.det.near:           # statistics: blobs a lower size minimum would admit
            nb = self.near_blobs.setdefault((c_[0], c_[1], colour_), {"n": 0, "area": 0.0, "t0": self.t, "t1": self.t})
            nb["n"] += 1
            nb["area"] += area_
            nb["t1"] = self.t
        for m in found:
            if (m.cell[0], m.cell[1], m.colour) in have_now:
                self.m_areas.setdefault(m.colour, []).append(round(float(m.area), 4))
        self._log_unseen(board, lat, unlike)
        if self.game.final is not None:
            # Game scored, provisionally.  Meeples it held reappearing where they stood
            # means play goes on (they were only hidden): withdraw the final.
            fw = self.final_watch
            if fw and fw["missing"]:
                back = {(g[0], g[1], m.colour) for g, m in self.last_meeples} & fw["missing"]
                if len(back) >= max(2, 0.5 * len(fw["missing"])):
                    self._withdraw_final("meeples back")
            if self.game.final is not None:
                return
        have = {(mp["x"], mp["y"], mp["player"]) for mp in game.meeples}
        # Meeples in hand, straight from the picture: seven minus those visible on the
        # board (plus any we know stand on a tile that is covered right now).
        for colour in cfg.players:
            n = sum(1 for g, m in self.last_meeples if m.colour == colour) \
                + sum(1 for k in have if k[2] == colour and (k[0], k[1]) in hidden)
            hist = self.m_seen.setdefault(colour, [])
            hist.append(n)
            del hist[:-5]
        now = set()
        if getattr(self, "seen_colours", None) is not None:
            self.seen_colours |= {m.colour for _, m in self.last_meeples}
        own_newest = self._newest_of() if cfg.seam_figure_new else {}
        for g, m in self.last_meeples:
            if m.colour in own_newest:
                m = self._onto_newest(m, own_newest[m.colour], have)
                g = m.cell
            key = (g[0], g[1], m.colour)
            now.add(key)
            self.m_uv[key] = (m.u, m.v)
            if key in have:
                self._refine_meeple(key, m, board)
                self._firm_evidence(key)
                continue
            q = self.m_pending.setdefault(key, {"n": 0, "u": [], "v": [], "lying": [], "pts": [], "t0": self.t,
                                                "pose": [], "miss": 0, "hue": []})
            q["n"] += 1
            q["u"].append(m.u); q["v"].append(m.v); q["lying"].append(m.lying); q["hue"].append(m.hue)
            q["pose"].append(self._pose_look(board, m))
            if m.pts is not None:
                q["pts"].append(m.pts)
            # On the newest tile a meeple is expected: two clean looks confirm it.  On an
            # older tile it must have been missed in its own turn (or it is something
            # else): it must be seen steadily first, as steadily as an established one.
            # (a meeple we had before and dropped is not new: a re-sighting confirms as usual)
            known_before = key in self.m_born
            newest = (g[0], g[1]) == self.game.last_cell or (g[0], g[1]) in self._recent_set or known_before
            if (newest and q["n"] >= cfg.confirm_reads) or \
                    (not newest and q["n"] >= 16 and self.t - q["t0"] >= 10.0 and q["n"] >= q.get("miss", 0)):
                if cfg.refuse_orange_figures and orange_disc(key[2], q["hue"], lab_hue(self.det.lab[key[2]])):
                    self._note_drop(key, "orange disc")    # a drawn graphic: stays a candidate, never placed
                    continue
                self._place_meeple(key, q)
                del self.m_pending[key]
        for key in list(self.m_pending):
            if key not in now and (key[0], key[1]) not in hidden:
                q = self.m_pending[key]
                q["miss"] = q.get("miss", 0) + 1
                if (key[0], key[1]) == self.game.last_cell or (key[0], key[1]) in self._recent_set \
                        or key in self.m_born or q["miss"] > max(6, 2 * q["n"]):
                    del self.m_pending[key]
                    self._note_drop(key, "not seen again")
        # Meeples the engine believes in but the camera no longer shows.  Almost always
        # that means its feature was just completed and the player took it back - often
        # before we have even confirmed the tile that completed it.  So a vanished
        # meeple is first a reason to close the turn and let the rules score; it is
        # only struck off as a mistake if the rules had their chance and kept it.
        gone = False
        for key in {(mp["x"], mp["y"], mp["player"]) for mp in self.game.meeples}:
            st = self.m_stats.setdefault(key, {"looks": 0, "hits": 0, "since": self.t, "absent": 0})
            if (key[0], key[1]) not in hidden:
                st["looks"] += 1
            if key in now or (self.cfg.seam_figure_stays and (key[0], key[1]) not in hidden and self._across_seam(key)):
                st["hits"] += 1
                st["absent"] = 0
                self.m_missing.pop(key, None)
                continue
            if (key[0], key[1]) in hidden:
                continue                                   # cannot see that tile right now
            if cfg.unseen_not_gone:
                if self._spot_hidden(key, hidden):
                    continue                               # nor the whole of its spot: neither seen nor missing
                if self._faint_at(key):
                    st["hits"] += 1                        # seen, faint: still there
                    st["absent"] = 0
                    self.m_missing.pop(key, None)
                    continue
            # positive absence: the spot shows the tile's own art, clearly, for a while
            clean = self._clean_spot(key, differs)
            st["absent"] = st["absent"] + 1 if clean else 0
            if st["absent"] >= cfg.absent_reads and not self.pending:
                miss = self.m_missing.get(key) or {"n": st["absent"], "turn": self.game.turn_no, "t": self.t}
                if self._reattach(key, miss):              # a completed feature on its tile explains it
                    self.m_missing.pop(key, None)
                    self.m_stats.pop(key, None)
                    continue
                self._drop_meeple(key, "absent")           # gone, and no rule explains it: quietly, no points
                continue
            if getattr(self, "seen_colours", None) is not None and key[2] not in self.seen_colours:
                continue                                   # this colour not seen since the outage: cannot tell
            if (key[0], key[1]) in self.reverify:
                # after an outage: not missing until its tile is seen in place again
                crop = self.clf.crop(board, lat, key[0], key[1])
                if crop is None or self._judge(lat, crop, (key[0], key[1]), self.info[(key[0], key[1])]["cand"])[0] != "own":
                    continue
                self.reverify.discard((key[0], key[1]))
                continue
            miss = self.m_missing.setdefault(key, {"n": 0, "turn": self.game.turn_no, "t": self.t})
            miss["n"] += 1
            if miss["n"] >= cfg.meeple_gone_reads and self._completed_by_newest(key):
                gone = True                                # its feature was just completed: the player is scoring it
            waited = self.game.turn_no >= miss["turn"] + 2 or self.t - miss["t"] > 90
            if miss["n"] >= cfg.meeple_miss_reads and waited and not self.pending:
                self.game.t = self.t
                if self._reattach(key, miss):
                    self.m_missing.pop(key, None)
                    continue
                if self._established(key) or self._seen_often(key):
                    continue                               # established / seen often: unseen means hidden, it stays
                self._drop_meeple(key, "young")
        if gone and self.game.phase == "meeple" and not self.pending:
            self._commit("meeple scored")
        # End of game: farmers never leave during play, so several meeples, farmers
        # among them, vanishing together late in the game is the clean-up.
        # clean-up takes them off together: only meeples that went missing lately count
        # (those already taken off as positively absent in that time count too)
        out = [k for k, m in self.m_missing.items() if m["n"] >= cfg.end_missing_reads and self.t - m["t"] <= 40.0]
        self.recent_gone = [r for r in getattr(self, "recent_gone", []) if self.t - r[0] <= 40.0]
        out += [r[1] for r in self.recent_gone if r[1] not in out]
        total = len(self.game.meeples) + sum(1 for r in self.recent_gone)
        if len(self.game.board) >= cfg.end_min_tiles and len(out) >= max(cfg.end_missing, 0.6 * total):
            ftype = {(mp["x"], mp["y"], mp["player"]): self.game.nodes[mp["nid"]]["type"] for mp in self.game.meeples}
            ftype.update({r[1]: r[2] for r in self.recent_gone})
            # both players clear their meeples; one colour alone fading is the detector
            # (a camera change, a light change), not the end of the game
            owners = {mp["player"] for mp in self.game.meeples} | {r[1][2] for r in self.recent_gone}
            if any(ftype.get(k) == "field" for k in out) and len({k[2] for k in out}) >= min(2, len(owners)):
                self._game_over("meeples cleared")

    def _tile_fit(self, crop: np.ndarray, inf: dict, fresh: bool) -> tuple[np.ndarray, int]:
        """Shift (template px) and template of a known tile, to compare its crop with its art.
        Stored: the shift and template remembered for it (kept up by _recalibrate for a sample of
        tiles only; the template is not changed when the tile is relabelled).  Fresh
        (meeple_fixes): measured now, among the templates of its current label."""
        if not fresh:
            return np.clip(np.round(inf["shift"]), -PAD, PAD).astype(int), inf["tpl"]
        dx, dy, _, tpl = self.clf.align(crop, inf["cand"])
        return np.array([dx, dy]), tpl

    # ------------------------------------------------------------------ meeple_det_box
    # The tile's frame for its meeples from the trained tile detector's box (its centre and
    # turn) instead of the lattice cell.  Tiles do not move once laid, so the boxes are read
    # from one detector pass over the play area, kept per cell and pooled (median of the last
    # DBOX_POOL readings); a cell is read on every look while its tile is new and seldom after.

    DBOX_POOL = 5                                          # readings pooled per cell (median)
    DBOX_TRUST = 3                                         # readings a cell needs before its box is used
    DBOX_NEW = 120.0                                       # seconds a tile counts as new (read on every look)
    DBOX_SLOW = 30.0                                       # otherwise the play area is read this seldom
    DBOX_NEAR = 0.3                                        # detection centre within this many tiles of the cell centre

    def _det_boxes(self, lat: Lattice) -> None:
        """(meeple_det_box) Keep self.dbox: cell -> recent detector readings (x, y, angle) in the
        camera frame: the tile's centre (px) and its x-axis (rad, folded to -pi/4..pi/4: a tile's
        turn is defined only up to quarter turns); and self.dbox_med: their median, for the
        cells with DBOX_TRUST readings.  Kept in the camera frame, they survive a refit that
        only re-estimates the lattice's turn or pitch from the same picture (_tile_box)."""
        # a tile is read from the moment it is a candidate (pending): its meeple is usually
        # confirmed within 0.2-3 s of the tile itself, too soon for readings begun only then
        board = set(self.game.board) | set(self.pending)
        for g in board:
            self.dbox_first.setdefault(g, self.t)
        hungry = any(len(self.dbox.get(g, ())) < self.DBOX_POOL and self.t - self.dbox_first[g] <= self.DBOX_NEW
                     for g in board if g not in self.past.partial)
        if not hungry and self.t - self.dbox_t < self.DBOX_SLOW:
            return
        self.dbox_t = self.t
        frame = getattr(self, "_frame", None)
        if frame is None:
            return
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = self.past.ext or self.cfg.roi or (0, 0, W, H)
        x0, y0, x1, y1 = max(int(x0), 0), max(int(y0), 0), min(int(x1), W), min(int(y1), H)
        self._tick("meeples")
        dets = self._detector().det.detect(frame[y0:y1, x0:x1], 0.5)
        self._tick("meeple_det")
        p = lat.pitch
        best = {}
        for d in dets:
            if not 0.85 <= d["size"] / p <= 1.25:
                continue
            cx, cy = d["x"] + x0, d["y"] + y0
            bx, by, _ = lat.board_turn(cx, cy, d["angle"])
            g = lat.cell_of(float(bx), float(by))
            tx, ty = lat.cell_xy(*g)
            dist = float(np.hypot((bx - tx - p / 2) / p, (by - ty - p / 2) / p))
            if dist > self.DBOX_NEAR or g not in board or g in self.past.partial:
                continue
            if g not in best or dist < best[g][0]:
                best[g] = (dist, (float(cx), float(cy), (float(d["angle"]) + np.pi / 4) % (np.pi / 2) - np.pi / 4))
        for g, (_, r) in best.items():
            if self._blocked(lat, g, grow=0.3):
                continue                                   # an arm over the tile: no reading
            q = self.dbox.setdefault(g, [])
            q.append(r)
            del q[:-self.DBOX_POOL]
            if len(q) >= self.DBOX_TRUST:
                self.dbox_med[g] = np.median(np.array(q), axis=0)

    def _board_moved(self) -> None:
        """The board moved in the picture or was rebuilt (relocation, resync, a small board's
        refit that found it slid, the start tile squared up): the detector's readings of it
        and the boxes meeples were measured in are dropped, and read anew.  A refit that only
        re-estimates turn or pitch keeps them (they are in the camera frame); those are the
        many: G 237-322 s refits 41 times, the lattice flipping between -0.8 and -6.0 deg."""
        self.dbox.clear()
        self.dbox_med.clear()
        self.dbox_first.clear()
        self.m_frames.clear()

    @staticmethod
    def _cam_box(lat: Lattice, g: tuple, r) -> TileBox:
        """A camera-frame reading (x, y, angle rad) of the tile at cell g -> its TileBox in lattice lat."""
        bx, by, turn = lat.board_turn(float(r[0]), float(r[1]), float(r[2]))
        tx, ty = lat.cell_xy(*g)
        return TileBox(float(bx) - tx - lat.pitch / 2, float(by) - ty - lat.pitch / 2, turn)

    def _tile_box(self, g: tuple) -> TileBox | None:
        """The detector's box tile g's meeples were last measured in, in the lattice in hand."""
        r = self.m_frames.get(g)
        return None if r is None or self.lat is None else self._cam_box(self.lat, g, r)

    def _box_crop(self, board: np.ndarray, lat: Lattice, g: tuple, inf: dict):
        """(meeple_det_box) Tile g cut in the detector's box -> (crop, art shift, template, TileBox)
        for the meeple pass; None when the cell has no trusted box (the lattice cell is used).
        The art is not aligned again inside the box: the shift is zero (the alignment only
        picks the template)."""
        r = self.dbox_med.get(g)
        if r is None:
            return None
        box = self._cam_box(lat, g, r)
        tx, ty = lat.cell_xy(*g)
        crop = self.clf.crop_at(board, tx + lat.pitch / 2 + box.dx, ty + lat.pitch / 2 + box.dy, lat.pitch, box.angle)
        if crop is None:
            return None
        _, tpl = self._tile_fit(crop, inf, fresh=True)
        return crop, np.array([0, 0]), tpl, box

    def _meeple_cam(self, g: tuple, u: float, v: float) -> list:
        """Camera pixel of (u, v) in tile g, in the frame its meeples were last measured in."""
        fr = self._tile_box(g)
        if fr is None:
            return self._cam_point(g, u, v)
        return self._cam_xy(*from_tile(u, v, tile_frame(self.lat, g, fr), self.lat.pitch))

    def _seen_part(self, lat: Lattice, g: tuple, sh: np.ndarray) -> np.ndarray:
        """SxS: the pixels of tile g (its art window at shift sh) that the picture shows on this
        look (read_partial's visible mask: not off the picture, not under a graphic)."""
        w = self.clf.crop_weights(self.past.vis, lat, *g)
        return w[PAD + sh[1]:PAD + sh[1] + S, PAD + sh[0]:PAD + sh[0] + S] > 0.5

    def _log_unseen(self, board: np.ndarray, lat: Lattice, unlike: dict) -> None:
        """Logging only: figures on tiles set aside on this look because the tile looks unlike
        its art over much of its face (taken for an arm over it) are otherwise dropped without
        a trace.  The detector is run on those tiles alone, its blobs only noted."""
        if not unlike:
            return
        near, faint = self.det.near, self.det.faint        # keep the real pass's statistics and faint blobs
        blobs = self.det.detect(board, lat, {g: o for g, (o, _) in unlike.items()},
                                {g: d for g, (_, d) in unlike.items()})
        self.det.near, self.det.faint = near, faint
        for m in blobs:
            self._note_drop((m.cell[0], m.cell[1], m.colour), "tile unlike its art")

    def _note_drop(self, key: tuple, why: str) -> None:
        """A candidate meeple let go without being placed: say so, once per cell, colour and reason."""
        if (key, why) in self.m_dropped:
            return
        self.m_dropped.add((key, why))
        self.timeline.append({"t": self.t, "ev": "meeple_drop", "x": key[0], "y": key[1], "player": key[2], "why": why})

    def _established(self, key: tuple) -> bool:
        """Seen steadily for a while (not merely stored), and its turn is over."""
        st = self.m_stats.get(key)
        born = self.m_born.get(key)
        if st is None:
            return False
        if born is not None and self.game.turn_no <= born[1]:
            return False
        return self.t - st["since"] >= self.cfg.meeple_settle_secs and st["looks"] >= 20 \
            and st["hits"] >= self.cfg.meeple_settle_share * st["looks"]

    def _seen_often(self, key: tuple) -> bool:
        """Seen on many clear looks since it was first seen (across flickers): a real
        meeple, whose leaving needs positive absence like an established one."""
        st = self.m_stats.get(key)
        return st is not None and st["hits"] >= self.cfg.meeple_often_hits

    def _clean_spot(self, key: tuple, differs: dict) -> bool | None:
        """Does the spot the meeple stood on show the tile's own art?  None: cannot tell."""
        d = differs.get((key[0], key[1]))
        uv = self.m_uv.get(key)
        if d is None or uv is None:
            return None
        return bool(d[_spot_window(d.shape[0], uv)].mean() < 0.15)

    def _spot_hidden(self, key: tuple, hidden: set) -> bool:
        """(unseen_not_gone) Does this look not show the whole of the spot the meeple stood on:
        a tile cut by the edge of the picture or under a graphic (hidden pixels never differ from
        the art, so the spot looks bare), or a seam the meeple reaches over onto a tile set aside on
        this look (an arm over it, a tile unlike its art; the detector looks only at the tiles kept,
        so all it sees of the figure is the sliver on this side)?  A meeple there is neither seen
        nor missing.  B 1896-1917 s: yellow's knight on the seam of (1,14) and (0,14), at the
        bottom edge of the picture, (0,14) set aside on most looks - after two turns unseen the
        knight was put on the road its tile had completed, and taken off with it."""
        uv = self.m_uv.get(key)
        if uv is None:
            return False
        g = (key[0], key[1])
        shown = self._shown.get(g)
        if shown is not None and shown[_spot_window(shown.shape[0], uv)].mean() < 0.5:
            return True
        u, v = uv
        return any(near < SEAM_REACH and (g[0] + di, g[1] + dj) in hidden
                   for (di, dj), near in (((-1, 0), u), ((1, 0), 1 - u), ((0, -1), v), ((0, 1), 1 - v)))

    def _faint_at(self, key: tuple) -> bool:
        """(unseen_not_gone) Is a blob of the meeple's colour, too small to be a figure, lying
        where it stood (on its tile or across a seam)?  E 996-1020 s: yellow's farmer, seen at
        0.024 of a tile for a minute, was struck off as gone and the final lost its points."""
        uv = self.m_uv.get(key)
        if uv is None:
            return False
        a = self._board_tiles(key[:2], *uv)
        for c, colour, u, v in self.det.faint:
            if colour == key[2] and max(abs(c[0] - key[0]), abs(c[1] - key[1])) <= 1:
                b = self._board_tiles(c, u, v)
                if np.hypot(a[0] - b[0], a[1] - b[1]) < FAINT_NEAR:
                    return True
        return False

    def _drop_meeple(self, key: tuple, why: str) -> None:
        ft = next((self.game.nodes[mp["nid"]]["type"] for mp in self.game.meeples
                   if (mp["x"], mp["y"], mp["player"]) == key), None)
        self.recent_gone = getattr(self, "recent_gone", []) + [(self.t, key, ft)]
        self.game.t = self.t
        self.game.remove_meeple(key[0], key[1], key[2])
        self.m_missing.pop(key, None)
        self.drop_why[key] = (why, self.t)
        st = self.m_stats.pop(key, None)
        if why == "young" and st is not None:
            self.m_ghost[key] = dict(st, absent=0)         # not seen is not gone: it may be back at the same spot
        self.timeline.append({"t": self.t, "ev": "meeple_gone", "x": key[0], "y": key[1], "player": key[2], "why": why})
        self.dirty = True

    def _completed_by_newest(self, key: tuple) -> bool:
        """Does the meeple `key` stand on a feature that the newest tile completed?"""
        g = self.game
        cell = g.last_cell
        if cell is None:
            return False
        for mp in g.meeples:
            if (mp["x"], mp["y"], mp["player"]) != key:
                continue
            try:
                root = g.group_of(mp["x"], mp["y"], mp["fid"])
                if root is not None and g.groups[root]["complete"] \
                        and cell in {tuple(c) for c in g.group_cells(root)}:
                    return True
            except Exception:
                continue
        return False

    def _same_meeple(self, key: tuple, u: float, v: float):
        """An engine meeple of the same colour standing (almost) where this one is: one
        blob seen across a tile seam is one meeple."""
        x, y, colour = key
        for mp in self.game.meeples:
            k2 = (mp["x"], mp["y"], mp["player"])
            if k2 == key or mp["player"] != colour or abs(mp["x"] - x) > 1 or abs(mp["y"] - y) > 1:
                continue
            uv = self.m_uv.get(k2)
            if uv is None:
                continue
            a = self._board_tiles((x, y), u, v)          # both points on the board, each through its own tile's frame
            b = self._board_tiles(k2[:2], uv[0], uv[1])
            if np.hypot(a[0] - b[0], a[1] - b[1]) < SAME_FIGURE:
                return k2
        return None

    def _across_seam(self, key: tuple) -> bool:
        """(seam_figure_stays) Is the engine's meeple `key`, not found on its own tile on this look,
        found just across a seam instead: a blob of its colour on a neighbouring tile at (almost)
        the spot of the board where it was last seen - the one-figure test of _same_meeple, from the
        other side?  A figure lying across the border of two tiles is booked to one or the other as
        the picture shakes; it has not left the table.  A blob that is an engine meeple of its own
        explains nothing here."""
        x, y, colour = key
        uv = self.m_uv.get(key)
        if uv is None:
            return False
        held = {(mp["x"], mp["y"], mp["player"]) for mp in self.game.meeples}
        a = self._board_tiles((x, y), uv[0], uv[1])
        for g, m in self.last_meeples:
            if m.colour != colour or (g[0], g[1]) == (x, y) or max(abs(g[0] - x), abs(g[1] - y)) > 1 \
                    or (g[0], g[1], colour) in held:
                continue
            b = self._board_tiles((g[0], g[1]), m.u, m.v)
            if np.hypot(a[0] - b[0], a[1] - b[1]) < SAME_FIGURE:
                return True
        return False

    def _learn_colours(self, board: np.ndarray, lat: Lattice, cells: dict) -> None:
        """(learn_colours) While a player's colour has found none of their figures, steady blobs on
        every player's newest tile that differ strongly from its art and that the colours which work
        do not explain are sampled, and two of the player's that agree, on a colour no other
        player's sample shows, become the colour they are tested with (vision.figure_colour).  A
        colour that found none explains nothing: K's amber figures pass the built-in yellow in
        part, and that part is refused as an orange disc."""
        need = [p for p in self.cfg.players if p not in self.det.given and not any(k[2] == p for k in self.m_born)]
        if not need:
            return
        works = [p for p in self.cfg.players if p not in need]
        for p, g in self._newest_of().items():
            if g in cells and g in self._res:
                strong = (self._res[g] > STRONG) & self._shown.get(g, True)
                self.learner.look(p, g, [b[1:] for b in self.det.unexplained(board, lat, {g: cells[g]}, {g: strong}, works)
                                         if b[0] == g])
        laid = {}
        for g, t in self.game.board.items():
            if g != (0, 0) and t.get("player") is not None:
                laid[t["player"]] = laid.get(t["player"], 0) + 1
        for p in need:
            if laid.get(p, 0) < AFTER_TILES:
                continue
            lab = self.learner.learn(p, self.det.lab, TOLERANCE,
                                     lambda c: self.det.share(board, lat, cells, c, TOLERANCE[p]))
            if lab is not None:
                self.det.set_colour(p, lab)
                if self.track_reader is not None:
                    self.track_reader.set_colour(p, lab)
                self.timeline.append({"t": self.t, "ev": "figure_colour", "player": p,
                                      "lab": [round(float(x), 1) for x in lab]})

    def _newest_of(self) -> dict:
        """Each player's newest tile on the board, while it is one of the recent tiles."""
        best = {}
        for g, t in self.game.board.items():
            p = t.get("player")
            if g != (0, 0) and p is not None and t["turn"] >= best.get(p, (-1, None))[0]:
                best[p] = (t["turn"], g)
        return {p: g for p, (_, g) in best.items() if g in self._recent_set}

    def _onto_newest(self, m, last: tuple, have: set):
        """(seam_figure_new) A figure not in the engine, read on a neighbour of its player's newest
        tile `last` just outside it, is booked to that tile: a player puts a meeple only on the
        tile they just placed, and one lying or standing on its border is read on either side as
        the picture shakes.  J 1183 s: a yellow farmer at v 0.95 of the newest tile (-4,-4) was
        read on (-4,-3) at v 0.05 every other look; the newest tile lost it at each miss and the
        older one took it 26 s later.  K 166 s: yellow's knight at u 0.9 of yellow's newest tile
        (-1,2), first big enough to count after blue's next tile, was read at u 0.09 of (0,2) and
        booked to yellow's turn before.  Not for a figure of a colour that tile already holds, one
        known before, or one first seen there well before that tile came.  Returns the figure,
        moved (its spot and footprint in that tile's frame) or as it was."""
        g, colour = m.cell, m.colour
        if g == last or abs(g[0] - last[0]) + abs(g[1] - last[1]) != 1 \
                or (g[0], g[1], colour) in have or (last[0], last[1], colour) in have \
                or (g[0], g[1], colour) in self.m_born:
            return m
        # how far outside that tile, in its own frame: K's tiles lie loosely, 0.2 tile off the lattice
        bx, by = self._board_tiles(g, m.u, m.v)
        u, v = self._tile_uv(last, bx, by)
        if np.hypot(max(-u, 0.0, u - 1.0), max(-v, 0.0, v - 1.0)) > SEAM_NEAR:
            return m
        q = self.m_pending.get((g[0], g[1], colour))
        if q is not None and q["t0"] < self._placed_at().get(last, self.t) - SEAM_SLACK:
            return m
        pts = m.pts
        if pts is not None:
            pu, pv = self._tile_uv(last, *self._board_tiles(g, pts[:, 0], pts[:, 1]))
            pts = np.stack([pu, pv], axis=1).astype(m.pts.dtype)
        return replace(m, cell=last, u=float(np.clip(u, SEAM_IN, 1 - SEAM_IN)),
                       v=float(np.clip(v, SEAM_IN, 1 - SEAM_IN)), pts=pts)

    def _tile_uv(self, g: tuple, bx, by):
        """Board point (in tiles) as (u, v) of tile g, by its frame: _board_tiles turned round."""
        fr = self._tile_box(g)
        if fr is None:
            return bx - g[0], by - g[1]
        p = self.lat.pitch
        a = np.radians(fr.angle)
        c, s = np.cos(a), np.sin(a)
        x, y = bx - g[0] - 0.5 - fr.dx / p, by - g[1] - 0.5 - fr.dy / p
        return 0.5 + x * c + y * s, 0.5 - x * s + y * c

    def _board_tiles(self, g: tuple, u: float, v: float) -> tuple[float, float]:
        """Point (u, v) of tile g in board coordinates, in tiles (cell g's corner at g), by the
        frame its meeples were last measured in."""
        fr = self._tile_box(g)
        if fr is None:
            return g[0] + u, g[1] + v
        p = self.lat.pitch
        a = np.radians(fr.angle)
        c, s = np.cos(a), np.sin(a)
        return (g[0] + 0.5 + fr.dx / p + (u - 0.5) * c - (v - 0.5) * s,
                g[1] + 0.5 + fr.dy / p + (u - 0.5) * s + (v - 0.5) * c)

    def _cnn_pose(self, colour: str | None) -> bool:
        """Is this colour's pose read by the CNN (cfg.meeple_cnn, cfg.meeple_cnn_colours)?"""
        return self.cfg.meeple_cnn and colour in self.cfg.meeple_cnn_colours

    def _pose_look(self, board: np.ndarray, m) -> float | None:
        """One pose look at a figure: the silhouette score (meeples.pose), or for a colour
        read by the CNN its P(lying) from a crop round the blob."""
        if not self._cnn_pose(m.colour):
            return self.det.pose(board, m)
        if m.centre is None or self.lat is None:
            return None
        if self.pose_cnn is None:
            from ..meeple_cnn import MeeplePoseCNN
            self.pose_cnn = MeeplePoseCNN(self.cfg.meeple_cnn_model)
        return self.pose_cnn.read(board, *m.centre, self.lat.pitch)

    def _pose_readable(self, cell: tuple, colour: str | None = None) -> bool:
        """Silhouettes near the top / bottom of the picture are seen at a slant (the CNN,
        trained on figures all over the picture, reads them anyway)."""
        if self.lat is None or self._cnn_pose(colour):
            return True
        cy = self._cam_point(cell)[1]
        h = self.lat.size[1]
        return 0.12 * h <= cy <= 0.88 * h

    def _place_meeple(self, key: tuple, q: dict) -> None:
        game = self.game
        x, y, colour = key
        tile = game.board[(x, y)]
        u, v = float(np.median(q["u"])), float(np.median(q["v"]))
        if self._same_meeple(key, u, v) is not None:
            self._note_drop(key, "a neighbour's meeple")
            return                                         # already in the game on the neighbouring tile
        lying_votes = float(np.mean(q["lying"]))
        # pose from the silhouette, pooled over the looks so far (refined later, see _refine_meeple)
        lying = self._pose_of(q.get("pose", []), colour) if self._pose_readable((x, y), colour) else None
        pts = np.concatenate(q["pts"][-3:]) if q.get("pts") else None
        self.m_foot[key] = {"pts": pts, "u": u, "v": v, "lying": lying, "t": self.t, "first": q.get("t0", self.t),
                            "hist": list(q["pts"][-3:]), "n": 0, "poses": list(q.get("pose", [])), "late": []}
        taken, done = self._occupied_features(x, y)
        # (feature_fixes) in the turn in progress `taken` is what the board held before this
        # meeple came, so the rule applies as it stands: no meeple onto an occupied feature.
        # (A meeple found later is judged on the board of its own turn in _refine_meeple.)
        in_turn = (x, y) == game.last_cell and game.phase == "meeple"
        fid, ftype, _ = claim(tile["type"], tile["rot"], pts, u, v, lying=lying, taken=taken, exclude=done,
                              pose_decides=self.cfg.farmers_lie_down,
                              taken_hard=self.cfg.feature_fixes and in_turn)
        # A meeple can only be put on the tile its owner has just placed, so every new
        # meeple says who laid its tile: strongly when it appears in that tile's own turn,
        # less so when it is found later on an older tile.  The order is re-decided over
        # the whole sequence (see _reorder).
        if colour in self.cfg.players and tile["turn"] >= 1 and key not in self.ev_keys:
            self.ev_keys.add(key)
            when = self._placed_at()
            order = [c for c, _ in sorted(when.items(), key=lambda kv: kv[1]) if c != (0, 0) and c in game.board]
            fresh = (x, y) in order[-2:] and self.t - when.get((x, y), -1e9) <= 60.0
            self.place_ev.setdefault((x, y), []).append((colour, turn_order.P_NEW if fresh else turn_order.P_RETRO))
            self._reorder()
            tile = self.game.board[(x, y)]
        game = self.game
        # A move's meeple stands on that move's tile and is put there in that turn.  A piece
        # sighted anywhere else is (a) one we had and wrongly dropped: it never left; (b) one
        # missed in its own tile's turn: that move is amended; or (c) nothing new - a piece
        # returned by rule and not yet picked up, a stray, another player's piece on a tile
        # its owner did not lay.  It never becomes a new meeple of the turn in progress.
        open_turn = (x, y) == game.last_cell and game.phase == "meeple"
        if key in self.m_born and self._undo_drop(key):
            self._restore_stats(key, q)
            self.timeline.append({"t": self.t, "ev": "meeple_back", "x": x, "y": y, "player": colour})
            self.dirty = True
            return
        seg = None
        if not open_turn:
            log = [dict(e) for e in game.log]
            idx = max(i for i, e in enumerate(log) if e["op"] == "tile" and (e["x"], e["y"]) == (x, y))
            j = next((i for i in range(idx + 1, len(log)) if log[i]["op"] in ("end_turn", "tile")), len(log))
            mine = [i for i in range(idx + 1, j) if log[i]["op"] == "meeple" and log[i].get("player") == colour
                    and (log[i].get("x"), log[i].get("y")) == (x, y)]
            real = [i for i in mine if (x, y, log[i].get("feature")) not in self.claims]
            # On the newest tile (its turn already cut) a piece of the "wrong" colour says the
            # placer is wrong, not the piece: keep it, as evidence that grows while it is seen.
            stranger = tile.get("player") != colour and (x, y) != game.last_cell
            if stranger or real:
                why = "not its placer" if stranger else "turn has its meeple"
                if self.m_ignored.get(key) != why:         # say it once, not on every look
                    self.m_ignored[key] = why
                    self.timeline.append({"t": self.t, "ev": "meeple_ignored", "x": x, "y": y, "player": colour, "why": why})
                return
            seg = (log, idx, j, mine)
        if game.meeples_left(colour) <= 0:
            # A player cannot have an eighth meeple out: one we still believe in must be
            # gone.  Drop the one that has been out of sight longest, or - if all are in
            # plain view - disbelieve the new sighting.
            # Prefer one whose spot shows clean art, then one never established; never
            # an established meeple that is simply out of sight.
            mine_ = [(mp["x"], mp["y"], mp["player"]) for mp in game.meeples if mp["player"] == colour]
            absent = [k for k in mine_ if self.m_stats.get(k, {}).get("absent", 0) > 0]
            young = [k for k in mine_ if k in self.m_missing and not self._established(k)]
            pick = absent or young
            if not pick:
                self._note_drop(key, "eighth meeple")
                return                                     # all believed in: disbelieve the new sighting
            old_key = max(pick, key=lambda k: self.m_stats.get(k, {}).get("absent", 0))
            self._drop_meeple(old_key, "eighth")
            game = self.game
            if seg is not None:                            # the log changed: find that turn again
                log = [dict(e) for e in game.log]
                idx = max(i for i, e in enumerate(log) if e["op"] == "tile" and (e["x"], e["y"]) == (x, y))
                j = next((i for i in range(idx + 1, len(log)) if log[i]["op"] in ("end_turn", "tile")), len(log))
                mine = [i for i in range(idx + 1, j) if log[i]["op"] == "meeple" and log[i].get("player") == colour
                        and (log[i].get("x"), log[i].get("y")) == (x, y)]
                seg = (log, idx, j, mine)
        game.t = self.t
        retro = False
        if seg is not None:
            # missed in its own tile's turn: replay it into that turn (a claim we inferred
            # there for the same player gives way to the meeple actually seen)
            log, idx, j, mine = seg
            # A claim we inferred there for the same player is NOT replaced: one meeple per
            # turn, so a real meeple on the tile means the completion was scored through a
            # meeple that already stood on that feature and that we never saw (G 2 of 21, H 7
            # of 28 meeple turns score this way; D 823 s).  The points stay, recorded as
            # "scored by a meeple we did not see".
            self.claims_unseen |= {(x, y, log[i].get("feature")) for i in mine}
            log.insert(j, {"op": "meeple", "x": x, "y": y, "player": colour, "feature": fid, "uv": None,
                           "t": log[idx].get("t", self.t)})
            self._replay(log)
            game = self.game
            retro = True
        else:
            game.place_meeple(x, y, colour, feature=fid, strict=False)
        self._restore_stats(key, q)
        self.m_born.setdefault(key, (self.t, game.turn_no))
        self.m_first.setdefault(key, q.get("t0", self.t))
        if (x, y) == game.last_cell and game.phase == "meeple" and self.commit_at is None:
            self.commit_at = self.t + self.cfg.commit_after_meeple   # a meeple on the newest tile: the move is over
        fp = q["pts"][-1] if q.get("pts") else np.zeros((0, 2), np.float32)
        if len(fp) > 150:
            fp = fp[np.linspace(0, len(fp) - 1, 150).astype(int)]
        self.timeline.append({"t": self.t, "ev": "meeple", "x": x, "y": y, "player": colour, "feature": fid, "retro": retro,
                              "ftype": ftype, "u": round(u, 2), "v": round(v, 2), "lying": lying_votes, "pose": lying,
                              "pose_scores": [None if s_ is None else round(s_, 3) for s_ in q.get("pose", [])],
                              "first": q.get("t0", self.t), "cam": self._meeple_cam((x, y), u, v),
                              "pts": [[round(float(a), 3), round(float(b), 3)] for a, b in fp],
                              "type": tile["type"], "rot": tile["rot"]})
        if self.cfg.meeple_det_box:                        # which frame the last look measured it in
            self.timeline[-1]["frame"] = "box" if (x, y) in self.m_frames else "grid"
        self.dirty = True

    def _firm_evidence(self, key: tuple) -> None:
        """A meeple seen steadily is strong evidence of who laid its tile: its weight grows
        with its sightings (40 and 160 looks), so one steadily seen meeple can overturn the
        alternation."""
        st = self.m_stats.get(key)
        evs = self.place_ev.get((key[0], key[1]))
        if st is None or not evs:
            return
        w = 0.999 if st["hits"] >= 160 else 0.99 if st["hits"] >= 40 else None
        if w is None:
            return
        for i, (c, w0) in enumerate(evs):
            if c == key[2] and w0 < w:
                evs[i] = (c, w)
                self._reorder()
                return

    def _restore_stats(self, key: tuple, q: dict) -> None:
        ghost = self.m_ghost.pop(key, None)
        if ghost is not None and key not in self.m_stats:
            # the same meeple back at the same spot: its looks count from when it was first seen
            ghost["looks"] += q["n"] + q.get("miss", 0)
            ghost["hits"] += q["n"]
            self.m_stats[key] = ghost

    def _undo_drop(self, key: tuple) -> bool:
        """A meeple we took off as gone is seen again where it stood: it never left.  Strike
        the removal from the log (scores are recomputed as if it had stayed)."""
        game = self.game
        if game.meeples_left(key[2]) <= 0:
            return False
        log = game.log
        last_m = max((i for i, e in enumerate(log) if e["op"] == "meeple"
                      and (e.get("x"), e.get("y"), e.get("player")) == key), default=None)
        rem = max((i for i, e in enumerate(log) if e["op"] == "remove_meeple"
                   and (e.get("x"), e.get("y"), e.get("player")) == key), default=None)
        if last_m is None or rem is None or rem < last_m:
            return False
        why, t_drop = self.drop_why.get(key, ("young", float(log[rem].get("t", 0.0))))
        if why == "absent":
            return False                                   # removed on positive evidence: a later piece is another one
        # unseen is not gone - unless something on that tile was completed since: then it was
        # most likely scored and picked up (D (7,1): dropped 1316 s, its road completed 1418 s)
        tile = game.board.get((key[0], key[1]))
        if tile is not None:
            when = self._placed_at()
            from ..templates import TILES as _T
            for f in _T[tile["type"]]["features"]:
                if f["type"] == "field":
                    continue
                root = game.group_of(key[0], key[1], f["id"])
                if root is not None and game.groups[root]["complete"] and \
                        max(when.get(tuple(c), 0.0) for c in game.group_cells(root)) > t_drop:
                    return False
        self._replay([dict(e) for k_, e in enumerate(log) if k_ != rem])
        return True

    def _pose_of(self, scores: list, colour: str | None = None) -> bool | None:
        """Pool the pose looks of one figure (silhouette scores, or the CNN's P(lying) for a
        colour it reads): True lying, False standing, None not sure."""
        vals = [s_ for s_ in scores if s_ is not None]
        if len(vals) < 2:
            return None
        med = float(np.median(vals))
        if self._cnn_pose(colour):                         # looks are the CNN's P(lying)
            return True if med > self.cfg.meeple_cnn_lying else False if med < self.cfg.meeple_cnn_standing else None
        if med > self.cfg.pose_lying_above:
            return None if self._table_coloured(colour) else True
        if med < self.cfg.pose_standing_below:
            return False
        return None

    def _table_coloured(self, colour: str | None) -> bool:
        """(meeple_det_box) Is this a colour whose silhouette can say "standing" but not "lying":
        one the table cloth looks like (MeepleDetector.cloth_coloured)?  A knight of that colour
        at a tile's outer edge is outlined together with the cloth and looks like a lying
        figure; measured in the tile's own box more of those looks pass the cut-off test of
        MeepleDetector.silhouette (guide/usage.md has the counts)."""
        if not self.cfg.meeple_det_box or colour is None or self._cnn_pose(colour):
            return False
        return self.det.cloth_coloured(colour, self.table_lab)

    def _refine_meeple(self, key: tuple, m, board: np.ndarray) -> None:
        """More looks at a meeple just placed: the first is often taken while the hand
        is still letting go.  Once meeple_refine_reads looks are in, decide its feature ONCE
        on the pooled footprint and pose and fix the engine (log + replay) if the answer
        differs from the provisional one.

        Pose looks from the first meeple_pose_settle seconds do not count.  Setting them aside
        may only DELAY the decision, never change what it rests on: when those early looks
        carry a pose reading and the settled ones do not have one yet, wait (at most another
        meeple_refine_reads looks) for settled ones; when no look carries a reading, decide at
        the usual time on the footprint, exactly as without the rule (C 233-237 s: every pose
        look of the blue farmer on (0,2) unreadable; deciding 2.5 s later on a shifted
        footprint turned it into a thief)."""
        foot = self.m_foot.get(key)
        if foot is None or m.pts is None:
            return
        if foot.get("done"):
            if self.cfg.feature_fixes:
                self._late_pose(key, m, board, foot)
            return
        foot["n"] += 1
        foot["hist"].append(m.pts)
        del foot["hist"][:-16]                             # all the looks of the move, pooled
        foot["pts"] = np.concatenate(foot["hist"])
        s_ = self._pose_look(board, m)
        foot["poses"].append(s_)
        if self.t - foot.get("first", foot["t"]) >= self.cfg.meeple_pose_settle:
            foot.setdefault("late", []).append(s_)
        readable = self._pose_readable(key[:2], key[2])
        late = [v for v in foot.get("late", []) if v is not None]
        early_says = self._pose_of(foot["poses"], key[2]) if readable else None
        foot["lying"] = (self._pose_of(late, key[2]) if len(late) >= 2 else early_says) if readable else None
        if foot["n"] < self.cfg.meeple_refine_reads:
            return
        if readable and len(late) < 2 and early_says is not None \
                and foot["n"] < 2 * self.cfg.meeple_refine_reads:
            return                                         # only unsettled looks say something: wait for settled ones
        if readable and len(late) < 2:
            foot["lying"] = None                           # nothing settled to go on: the footprint decides
        foot["done"] = True                                # one decision, once the looks are in (no flip-flops)
        vals = late if len(late) >= 2 else []
        self.timeline.append({"t": self.t, "ev": "pose", "x": key[0], "y": key[1], "player": key[2],
                              "pose": foot["lying"], "score": round(float(np.median(vals)), 3) if vals else None,
                              "n": len(vals), "cam": self._meeple_cam((key[0], key[1]), foot["u"], foot["v"])})
        self._decide_feature(key, foot)

    def _late_pose(self, key: tuple, m, board: np.ndarray, foot: dict) -> None:
        """(feature_fixes) The feature was decided without a pose: no look could be read by
        then.  That is the usual fate of a figure put down at the edge of the board, whose
        outline is cut off where the board ends (silhouette) - a blue one above all, on the
        blue cloth (G and H: 15 of 25 blue meeples had no pose when their feature was decided,
        13 of them without one settled look that could be read).  Once it can be read - a
        tile has been laid next to it - 2 x meeple_refine_reads looks are pooled and the kind
        of feature is decided again, ONCE, on the footprint the first decision was made on
        (H 1709 s: the blue knight on (-3,-4) stands on the tile's strip of field, half over
        the edge of the board; read as a farmer, and readable from 1750 s on).

        Only "standing" counts.  A late "lying" is logged and changes nothing: the two met
        on the games used to build this (B 1304 s, D 397 s; -0.089 and -0.086, at the very
        mark of pose_lying_above) were both knights, each picked up when its city was
        finished, while the 13 late "standing" of G, H and B changed one feature, rightly."""
        if foot.get("lying") is not None or foot.get("posed") or not self._pose_readable(key[:2], key[2]):
            return
        s_ = self._pose_look(board, m)
        if s_ is None:
            return
        after = foot.setdefault("after", [])
        after.append(s_)
        if len(after) < 2 * self.cfg.meeple_refine_reads:
            return
        foot["posed"] = True
        pose = self._pose_of(after, key[2])
        self.timeline.append({"t": self.t, "ev": "pose", "x": key[0], "y": key[1], "player": key[2], "late": True,
                              "pose": pose, "score": round(float(np.median(after)), 3), "n": len(after),
                              "cam": self._meeple_cam((key[0], key[1]), foot["u"], foot["v"])})
        if pose is False:
            foot["lying"] = False
            self._decide_feature(key, foot, late=True)

    def _decide_feature(self, key: tuple, foot: dict, late: bool = False) -> None:
        """Decide what the meeple at `key` claims on its pooled footprint and pose, and fix
        the engine (log + replay) if that differs from what it has."""
        game = self.game
        x, y, colour = key
        mine = [mp for mp in game.meeples if (mp["x"], mp["y"], mp["player"]) == key]
        if not mine or (x, y) not in game.board:
            return
        cur = mine[0]["fid"]
        root = game.group_of(x, y, cur)
        if root is not None and game.groups[root]["scored"]:
            return
        idx = None
        for i, e in enumerate(game.log):
            if e["op"] == "meeple" and (e.get("x"), e.get("y"), e.get("player")) == key and e.get("feature") == cur:
                idx = i
        if idx is None:
            return
        tile = game.board[(x, y)]
        # what was occupied / complete before this meeple came: judge without it
        probe_log = game.log[:idx]
        probe = Game.from_log(game.players, probe_log, names=game.names, seats=game.seats, start_rot=game.start_rot)
        keep, self.game = self.game, probe
        try:
            taken, done = self._occupied_features(x, y) if (x, y) in probe.board else (set(), set())
        finally:
            self.game = keep
        fid, ftype, _ = claim(tile["type"], tile["rot"], foot["pts"], foot["u"], foot["v"], lying=foot["lying"],
                              taken=taken, exclude=done, pose_decides=self.cfg.farmers_lie_down,
                              taken_hard=self.cfg.feature_fixes)
        if fid == cur:
            return
        log = [dict(e) for e in game.log]
        log[idx]["feature"] = fid
        self._replay(log)
        self.timeline.append({"t": self.t, "ev": "refine", "x": x, "y": y, "player": colour, "was": cur,
                              "feature": fid, "ftype": ftype, "pose": foot["lying"], **({"late": True} if late else {})})

    def _occupied_features(self, x: int, y: int) -> tuple[set, set]:
        """Features of the tile at (x, y) that already hold a meeple, and those that cannot
        take one any more: completed before now (unless this is the tile just placed,
        whose completed features may still be claimed and scored this turn)."""
        game = self.game
        tile = game.board[(x, y)]
        taken, done = set(), set()
        fresh_tile = (x, y) == game.last_cell and game.phase == "meeple"
        for f in TILES[tile["type"]]["features"]:
            root = game.group_of(x, y, f["id"])
            if root is None:
                continue
            if sum(game.group_meeples(root).values()) > 0:
                taken.add(f["id"])
            if f["type"] != "field" and game.groups[root]["complete"] and not fresh_tile:
                done.add(f["id"])
        return taken, done

    def _refeature(self, cell: tuple) -> None:
        """The tile at `cell` was re-labelled: re-decide what every meeple on it claims.

        Each meeple's feature is recomputed on the new tile from the footprint it was
        seen with; an inferred instant claim moves to the new tile's feature of the
        same kind that touches the most of the same sides.
        """
        game = self.game
        tile = game.board.get(cell)
        if tile is None:
            return
        feats = TILES[tile["type"]]["features"]
        ids = {f["id"] for f in feats}
        log = [dict(e) for e in game.log]
        changed = False
        for e in log:
            if e["op"] != "meeple" or (e.get("x"), e.get("y")) != cell or e.get("feature") is None:
                continue
            old = e["feature"]
            if (cell[0], cell[1], old) in self.claims:
                kind = {"c": "city", "r": "road", "m": "monastery", "f": "field"}.get(old[0])
                # sides the old feature touched: unknown once the label changed, so prefer the same id
                same = [f["id"] for f in feats if f["type"] == kind]
                new = old if old in same else (same[0] if same else None)
                if new != old:
                    self.claims.discard((cell[0], cell[1], old))
                    if new is not None:
                        self.claims.add((cell[0], cell[1], new))
                        e["feature"] = new
                    else:
                        e["op"] = "dropped_claim"
                    changed = True
                continue
            foot = self.m_foot.get((cell[0], cell[1], e["player"]))
            if foot is None:
                if old not in ids:
                    changed = True
                    e["feature"] = next(f["id"] for f in feats if f["type"] == "field") \
                        if any(f["type"] == "field" for f in feats) else feats[0]["id"]
                continue
            new, _, _ = claim(tile["type"], tile["rot"], foot["pts"], foot["u"], foot["v"], lying=foot["lying"],
                              pose_decides=self.cfg.farmers_lie_down)
            if new != old:
                e["feature"] = new
                changed = True
        if changed:
            log = [e for e in log if e["op"] != "dropped_claim"]
            self._replay(log)
            self.timeline.append({"t": self.t, "ev": "refeature", "x": cell[0], "y": cell[1],
                                  "meeples": [(m["player"], m["fid"]) for m in self.game.meeples
                                              if (m["x"], m["y"]) == cell]})

    def _reattach(self, key: tuple, miss: dict) -> bool:
        """A meeple the engine still holds has left the table.  Rules as evidence:

        farmers stay until the game ends, and a knight / thief / monk leaves when its
        feature is completed.  So if a city, road or monastery on the meeple's own
        tile was completed just before it vanished - and that is not what the engine
        has it on - it must have stood there.  Re-attach it in the log and replay:
        the completion is then scored with it (shared, if it comes to that) and it is
        returned by the rules.  An inferred instant claim on the same feature loses
        its premise ("nobody owned it") and is withdrawn.
        """
        game = self.game
        x, y, colour = key
        tile = game.board.get((x, y))
        if tile is None:
            return False
        mine = [m for m in game.meeples if (m["x"], m["y"], m["player"]) == key]
        if not mine:
            return False
        cur = mine[0]["fid"]
        idx = None
        for i, e in enumerate(game.log):
            if e["op"] == "meeple" and (e.get("x"), e.get("y"), e.get("player")) == key and e.get("feature") == cur:
                idx = i
        if idx is None:
            return False
        placed_t = game.log[idx].get("t", 0.0)
        when = self._placed_at()
        foot = self.m_foot.get(key)
        cands = []
        for f in TILES[tile["type"]]["features"]:
            if f["type"] == "field" or f["id"] == cur:
                continue
            root = game.group_of(x, y, f["id"])
            if root is None or not game.groups[root]["complete"]:
                continue
            cells = [tuple(c) for c in game.group_cells(root)]
            tc = max(when.get(c, 0.0) for c in cells)
            # completed after the meeple was put down, and just before it vanished
            if tc < placed_t or not (-20.0 <= miss["t"] - tc <= 60.0):
                continue
            # (unseen_not_gone) not when it was first seen standing well after that completion: B 1917 s,
            # yellow's knight (first seen 1895 s, to the end) put on the road its tile closed at 1873 s
            if self.cfg.unseen_not_gone and self.m_first.get(key, -1e9) > tc + STOOD_AFTER:
                continue
            share = 0.0
            if foot is not None and foot["pts"] is not None:
                from ..features import footprint_shares
                sh, _, _ = footprint_shares(tile["type"], tile["rot"], foot["pts"])
                k = next(i for i, f2 in enumerate(TILES[tile["type"]]["features"]) if f2["id"] == f["id"])
                share = sh.get(k, 0.0)
            cands.append((share, tc, f["id"], f["type"]))
        if not cands:
            return False
        share, tc, fid, ftype = max(cands)
        log = [dict(e) for e in game.log]
        log[idx]["feature"] = fid
        probe = Game.from_log(game.players, log, names=game.names, seats=game.seats, start_rot=game.start_rot)
        root = probe.group_of(x, y, fid)
        withdrawn = []
        for (cx, cy, cf) in list(self.claims):
            if probe.group_of(cx, cy, cf) == root and root is not None:
                withdrawn.append((cx, cy, cf))
        if withdrawn:
            gone = set(withdrawn)
            log = [e for e in log if not (e["op"] == "meeple" and (e.get("x"), e.get("y"), e.get("feature")) in gone)]
            self.claims -= gone
        self._replay(log)
        self.timeline.append({"t": self.t, "ev": "reattach", "x": x, "y": y, "player": colour, "was": cur,
                              "feature": fid, "ftype": ftype, "completed_t": tc, "withdrawn_claims": withdrawn})
        return True
