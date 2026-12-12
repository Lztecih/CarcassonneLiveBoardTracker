"""Follow a game of Carcassonne through video, frame by frame.

The tracker turns camera frames into calls on the rules engine:

    movement at the board ... wait
    board calm .............. read it
        new tile on the lattice  -> classify (legal placements only) -> game.place_tile
        new meeple on a tile     -> which feature is under it        -> game.place_meeple
        meeple gone              -> game.remove_meeple (if the rules did not already return it)
        loose tile off the board -> classify                          -> game.set_aside
    move over ............... game.end_turn()  (scores completed features): a meeple seen on the
                              new tile, hands off the board, a long calm, or the next tile

The lattice is never re-estimated from scratch once the game has started.  It is
pinned to the start tile and kept true by the tiles already identified: every read,
known tiles are re-located against their own artwork, and the common offset / scale
error they show corrects the lattice origin and pitch.  Lattice cell (x, y) is game
cell (x, y).

Everything the narrator sees comes out of `state()`, which is the engine's state with
vision status and detected meeple positions merged in.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from carcassonne.engine import Game

from .classify import S, TileClassifier
from .figure_colour import ColourLearner
from .grid import Lattice
from .meeples import MeepleDetector, tile_frame, tile_square
from .jsonio import load_json
from .tracking.board import BoardMixin, PastRoi
from .tracking.common import changed_px, grey_thumb
from .tracking.meeples import MeepleMixin
from .tracking.relocate import RelocateMixin
from .tracking.tiles import TileMixin
from .tracking.turns import TurnMixin


@dataclass
class TrackerConfig:
    players: list[str]                                   # meeple colours in seating (= turn) order
    names: dict = field(default_factory=dict)
    seats: dict = field(default_factory=dict)            # colour -> north/south/east/west (camera frame)
    figure_lab: dict = field(default_factory=dict)       # colour -> (L, a, b), OpenCV 8-bit Lab: the figures' colour on
                                                         # this footage where the built-in one (meeples.DEFAULT_LAB) does
                                                         # not fit.  K: yellow 143,127,186 against the built-in 200,110,194
                                                         # and its "brighter than L 165" - none of K's 11 yellow figures passed
    roi: tuple | None = None                             # play area x0,y0,x1,y1 in camera pixels
    editions: tuple = ("c3", "c2")
    motion_threshold: float = 0.006                      # share of changed pixels around the board that means "moving"
    calm_frames: int = 2                                 # still frames needed before a cell (or, at the start, the board) is read
    cell_motion: float = 0.03                            # share of changed pixels in / round a cell that means "it is moving"
    confirm_reads: int = 2                               # clean looks a new tile / meeple must survive
    read_interval: float = 0.25                          # seconds between reads
    commit_clear_secs: float = 8.0                       # hands off the board this long: the newest tile is final
    commit_max_secs: float = 30.0                        # ... or the board calm this long after it, hands or not
    commit_after_meeple: float = 1.0                     # a meeple confirmed on the newest tile: final this much later
    claim_confirm_secs: float = 10.0                     # a tile closed only by the next one gets its inferred claim
                                                         # once it has stayed this long (a parked tile does not)
    end_min_tiles: int = 60                              # end-of-game clean-up is only believed this late in the game
    end_missing: int = 5                                 # meeples (at least one farmer) gone together = clean-up ...
    end_missing_reads: int = 12                          # ... each unseen for this many clean looks
    resync_after: float = 45.0                           # lost this long without a verified relocation: read afresh
    small_board: int = 8                                 # below this many tiles the board is re-read statelessly
    watch_area: float = 2.5                              # tiles' worth of unexplained tile colour ...
    watch_secs: float = 15.0                             # ... for this long: we are out of sync
    max_angle_drift: float = 2.0                         # degrees the lattice may turn away from its verified angle
    max_pitch_drift: float = 0.04                        # share the pitch may change without a verified relocation
    end_lost_secs: float = 30.0                          # ... or the board lost this long with end_min_tiles+ tiles down
    meeple_miss_reads: int = 20                          # clean looks a meeple may be unseen before it is removed
    meeple_gone_reads: int = 5                           # clean looks without a meeple before that closes the turn
    retract_reads: int = 12                              # clean looks at an empty cell before its tile is taken back
    retract_turns: int = 4                               # only the last this-many placements can be taken back ...
    retract_secs: float = 90.0                           # ... and only this long after they were placed
    retract_reads_settled: int = 80                      # bare-table looks before a SETTLED tile (2+ committed after it) goes
    meeple_settle_secs: float = 20.0                     # a meeple SEEN steadily this long, its turn over, is established:
    meeple_settle_share: float = 0.6                     # (seen in this share of the clear looks at its tile)
    meeple_often_hits: int = 40                          # sightings (over all clear looks since first seen) that make
                                                         # a meeple real: it then leaves only by rule or positive absence
    absent_reads: int = 12                               # clear looks at clean tile art where a meeple stood = it is gone
    move_min_bad: int = 3                                # older tiles no longer where they were that mean "the board moved"
    move_bad_share: float = 0.5                          # ... and as a share of the older tiles looked at
    move_reads: int = 2                                  # consecutive reads showing that before the board is re-found
    relocate_interval: float = 1.0                       # seconds between attempts to re-find a moved board
    relocate_match: float = 0.7                          # share of the readable known tiles that must match after a move
    relocate_min: float = 0.5                            # ... and share of the known tiles inside the play area (at least 4)
    relocate_cost: float = 450.0                         # alignment cost under which a known tile counts as found
    count_max_delta: float = 300.0                       # count rule: never relabel a tile that would give up more than
                                                         # this (right first reads: 10th percentile margin 283, median 557)
    place_max_table: float = 0.35                        # a cell showing more bare table than this is not placed as a tile
    det_locate: bool = False                             # step 2: re-find a lost board with the detector (classical as fallback)
    det_confirm: float = 0.9                             # ... share of the saved tiles it must confirm in place (G rebuild:
                                                         #     whole board 53-54 of 55; mid-rebuild 32-42 of 55)
    det_max_differ: int = 2                              # ... and at most this many showing another tile
    det_snap: bool = False                               # step 3: cut a candidate's crop at the detected tile's centre
    det_gate: bool = False                               # step 1: place / fill only where the trained detector sees a tile
    hidden_secs: float = 10.0                            # a cell cut by the play-area edge tile-covered this long = a hidden move
    read_past_roi: float = 0.0                           # tiles beside the board may be read this many tile widths beyond the
                                                         # play area (inside the picture, on cloth seen bare before); 0 = off
    past_roi_cost: float = 450.0                         # ... only if the best legal match costs at most this
    read_partial: float = 0.0                            # with read_past_roi: a cell there only partly shown (cut by the edge
                                                         # of the picture, partly under a graphic that never changes) is read
                                                         # from its visible part if at least this share of it shows; 0 = off
    partial_margin: float = 60.0                         # ... only if the best legal tile beats the second-best legal one by this
    meeple_fixes: bool = False                           # with read_partial: meeples on partly shown and relabelled tiles,
                                                         # and shaded yellow figures (see tracking/meeples.py, meeples.py)
    seam_figure_stays: bool = False                      # (set by --meeple-fixes) a meeple not found on its tile but whose
                                                         # colour shows on a neighbouring tile at the same spot of the board
                                                         # (one figure across a seam, MeepleMixin._same_meeple) is seen, not
                                                         # missing: no re-attach, no drop.  J 1444 s: a yellow farmer lying
                                                         # across (-4,-4)/(-4,-3) was re-attached to a road finished 31 s
                                                         # before and yellow's instant claim on it withdrawn.  Of 18 re-attach
                                                         # cases in stored runs of 9 games it is the only one with the figure
                                                         # booked across the seam around then; the pose is no guard: 4 of 4
                                                         # keyed right re-attachments were of figures read lying (G, H, I)
    learn_colours: bool = False                          # (set by --meeple-fixes) a player whose colour finds none of their
                                                         # figures gets the colour of the unexplained figures on their newest
                                                         # tiles (vision.figure_colour): K's amber yellow, untested colours
    unseen_not_gone: bool = False                        # (set by --meeple-fixes) a meeple is neither seen nor missing where
                                                         # the picture does not show all of its spot, is seen while a blob of
                                                         # its colour too small for a figure lies there (_spot_hidden,
                                                         # _faint_at), and is never put on a feature completed well before it
                                                         # was first seen (_reattach): B, E
    seam_figure_new: bool = False                        # (set by --meeple-fixes) a new figure read on a neighbour of its
                                                         # player's newest tile, just outside it, is on that tile
                                                         # (MeepleMixin._onto_newest): J 1183 s, K's knight on move 7
    final_after: float = 15.0                            # calm seconds after the 72nd tile before final scoring
    assume_instant_claims: bool = True                   # a feature completed unclaimed is taken to be claimed and scored
                                                         # on the spot by the player who completed it (never seen on camera)
    not_tile_cost: float = 700.0                         # best-match cost above which a blob is not a tile
    hands_area: float = 0.2                              # arm area near the board (in tiles) reported as "hands over board"
    static_reads: int = 120                              # reads after which an unmoving blob is treated as furniture
    occluded_fraction: float = 0.4                       # share of a tile strongly unlike its artwork before it counts as hidden
    evidence_reads: int = 16                             # clean looks to average for each newly placed tile
    meeple_refine_reads: int = 12                        # further clean looks at a new meeple to re-decide its feature
    meeple_pose_settle: float = 3.0                      # pose looks from the first seconds of a meeple don't count in the
                                                         # re-decision: it is still being put down.  G #8 (blue knight): the
                                                         # first 3 s pooled -0.084 (lying), every look after 333 s -0.15..-0.20
                                                         # (1 s looks at the 34 seen key meeples of G and H: pose wrong for 2 in
                                                         # the first 3 s, for 1 in 3-8 s; H #41 stays borderline, -0.08 pooled)
    farmers_lie_down: bool = True                        # table convention: lying meeple = farmer, standing = anything else
    pose_lying_above: float = -0.09                      # pooled silhouette score above which a meeple lies (meeples.pose)
    pose_standing_below: float = -0.13                   # ... and below which it stands; in between: unknown
    meeple_cnn: bool = False                             # pose looks from the trained CNN (vision/meeple_cnn.py) instead
                                                         # of the silhouette, at every position in the picture
    meeple_cnn_model: str | None = None                  # ... weights (None: models/meeple_cnn.pt)
    meeple_cnn_colours: tuple = ("yellow",)              # ... for these colours only (blue: on G and H every model tried
                                                         # read 3 to 6 of 24 figures confidently wrong, the silhouette 0)
    meeple_cnn_lying: float = 0.7                       # ... pooled (median) P(lying) above which a meeple lies
    meeple_cnn_standing: float = 0.3                     # ... and below which it stands; in between: unknown
    feature_fixes: bool = False                          # which feature a meeple claims: (1) never one that already holds
                                                         # a meeple (the rule, taken at its word); (2) a pose that no look
                                                         # could give when the feature was decided is read later, once
                                                         # (MeepleMixin._late_pose)
    meeple_det_box: bool = False                         # a tile's meeples measured in the trained tile detector's box
                                                         # (its centre and turn, pooled over a few reads; lattice pitch as
                                                         # size) instead of the lattice cell; tiles with no trusted box
                                                         # and partly shown ones keep the lattice (MeepleMixin._det_boxes);
                                                         # a figure of the cloth's own colour is then never read "lying"
                                                         # (MeepleMixin._table_coloured); and a blob mostly outside its
                                                         # tile is no figure (MeepleDetector cut_outside, OUTSIDE_MAX)
    refuse_orange_figures: bool = False                  # a yellow figure as orange as the flat discs broadcast graphics draw
                                                         # over the board is never placed (MeepleMixin._meeples, orange_disc)
    reorder_keeps_claims: bool = False                   # re-deciding who laid the tiles drops an inferred claim only on a
                                                         # tile whose placer changed (and who has a meeple of his own on it);
                                                         # off: on any tile where its placer had one.  H 1281.75 s: an order
                                                         # change elsewhere dropped yellow's 2-point road claim on (1,-1)
                                                         # for a field sighting (321 s) taken off as young 6 s later
    claim_filled_tiles: bool = False                     # a tile read late but written into the log at its own turn (a filled
                                                         # hidden move, a dated tile) may get an inferred instant claim, judged
                                                         # at that turn once it has stayed claim_confirm_secs (as a deferred
                                                         # claim); off: never.  G (-5,4) 1231 s: blue's 2-point road claim
    rejudge_claims: bool = False                         # a tile re-labelled after its turn was closed: the inferred instant
                                                         # claims of the turns it touches are decided again on the corrected
                                                         # board (one now due is added, one no longer completed is taken
                                                         # back); off: only claims on the tile itself follow (_refeature).
                                                         # I (4,4) 1877.5 s: B0 -> E0 closes yellow's 4-point city of turn 55
    clock: frozenset = frozenset()                       # chess-clock uses switched on: placer (empty: no reader)
    clock_roi: tuple | None = None                       # search box for the clock in camera pixels (None: whole frame)
    # Rough box (x0, y0, x1, y1, camera pixels) round the players' own score track beside the board.  Given, the
    # track is read once a second (timeline `track`), and a game joined in progress starts from the points it
    # shows instead of from nothing (game J, joined three moves in: yellow 4, blue 0 - see TurnMixin._base_from_track).
    score_track: tuple | None = None
    clock_back: float = 1.5                              # clock sampled this long before a tile's first read (G: 61/66 right
                                                         # 0.5-3 s before, 44/66 at the first read, 58/66 4 s before)
    source: str = "video"
    cnn: object = None                                  # learned tile scorer: None = models/tile_cnn.pt if present, False = off


class GameTracker(TurnMixin, BoardMixin, RelocateMixin, TileMixin, MeepleMixin):
    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self.clf = TileClassifier(cfg.editions, cnn=cfg.cnn)
        self.det = MeepleDetector(cfg.players, lab=cfg.figure_lab, meeple_fixes=cfg.meeple_fixes, cut_outside=cfg.meeple_det_box)
        self.game: Game | None = None
        # lattice: pinned to the start tile
        self.pitch = 0.0
        self.angle = 0.0
        self.origin_cam: np.ndarray | None = None        # camera pixel of the centre of game cell (0, 0)
        self.lat: Lattice | None = None
        # per-tile memory, keyed by game cell
        self.cost: dict[tuple, np.ndarray] = {}          # mean cost vector
        self.info: dict[tuple, dict] = {}                # {cand, shift, tpl}
        self.evidence: dict[tuple, dict] = {}            # running cost sum while a tile is new
        self.pending: dict[tuple, dict] = {}             # new cells not yet confirmed
        # meeples
        self.m_pending: dict[tuple, dict] = {}
        self.m_missing: dict[tuple, dict] = {}
        self.empty: dict[tuple, int] = {}                # known tile -> clean looks at an empty cell
        self.claims: set[tuple] = set()                  # (x, y, feature) of inferred instant claims
        self.m_seen: dict[str, list] = {}                # colour -> meeples visible on the board, last few reads
        self.m_uv: dict[tuple, tuple] = {}
        self.m_foot: dict[tuple, dict] = {}              # (x, y, player) -> footprint, centre, pose at placement
        self.last_meeples: list = []
        self.m_frames: dict = {}                         # meeple_det_box: cell -> the reading of the box its meeples were
                                                         # last measured in (camera frame; MeepleMixin._tile_box)
        self.dbox: dict = {}                             # meeple_det_box: cell -> the tile detector's recent readings of it
        self.dbox_med: dict = {}                         # ... their median, once there are enough (MeepleMixin._det_boxes)
        self.dbox_first: dict = {}                       # ... when the cell was first looked for
        self.dbox_t = -1e9                               # ... when the detector last read the play area
                                                         # (all but dbox_t dropped by MeepleMixin._board_moved)
        # motion / hands
        self.prev_small: np.ndarray | None = None
        self.diffs: list[np.ndarray] = []                # changed pixels (1/4 scale of the roi), last few frames
        self.calm = 0
        self.motion = 0.0
        self.burst = np.zeros(2)
        self.burst_w = 0.0
        self.last_burst: np.ndarray | None = None        # where the last movement was (camera px)
        self.board_box: tuple | None = None
        self.intruder_age: np.ndarray | None = None
        self.intruders: np.ndarray | None = None
        self.intruder_org = (0, 0)
        self.foreign_area = 0.0
        self.hands = False
        self._is_table: np.ndarray | None = None
        self.table_lab: np.ndarray | None = None         # table colour, learned on the first read
        # bookkeeping
        self.last_read_t = -1e9
        self.last_place_t = -1e9
        self.status = "lost"
        self.frame_no = 0
        self.t = 0.0
        self.reads = 0
        self.first_guess: str | None = None              # who laid tile 1, from the side the hand came from
        self.place_ev: dict = {}                         # cell -> [(colour, p_right)]: meeples saying who laid it
        self.ev_keys: set = set()                        # meeples already counted as such evidence
        self.edge_at: dict = {}                          # cell -> sides of the play area the board ran into when it was placed
        self.resolve_due = False
        self.aside_seen: dict | None = None
        # board moved / hidden: RELOCATING state
        self.relocating: dict | None = None              # {"since", "tries", "last"} while the board is being re-found
        self.move_reads = 0                              # consecutive reads in which older tiles were not where expected
        self.own_seen: dict = {}
        self.commit_at: float | None = None              # the newest tile becomes final at this time (meeple seen on it)
        self.clear_since: float | None = None            # hands off the board and calm since
        self._occ: dict = {}
        self._pending_cache = None
        self.colour_ok = (-1e9, None, None, None)        # (t, gain, bias, colour model) last seen to work
        self.deferred: list = []                         # inferred claims waiting for their tile to prove it is not parked
        self.reverify: set = set()                       # tiles not yet seen again at their place after an outage
        self.seen_colours: set | None = None             # colours detected since the last outage (None: no outage)
        self.ref_angle: float | None = None              # lattice angle / pitch last verified by tile identities
        self.ref_pitch: float | None = None
        self.empty_ok: set = set()                       # known cells allowed to show table (verified so in place)
        self.unacc_since: float | None = None            # since when tiles lie on the table the board does not explain
        self.resyncs = 0
        self.final_watch: dict | None = None             # a final that may still be withdrawn
        self.m_born: dict = {}                           # meeple key -> (time, turn) it was put on the board
        self.m_first: dict = {}                          # meeple key -> time it was first seen
        self._shown: dict = {}                           # (meeple_fixes) the part of a partly shown tile in view, per look
        self._res: dict = {}                             # (learn_colours) each tile's distance to its art, per look
        self.learner = ColourLearner()                   # (learn_colours) samples of figure colours not known yet
        self.m_stats: dict = {}                          # meeple key -> clear looks / sightings / clean-art looks
        self.near_blobs: dict = {}                       # (x, y, colour) -> looks / area sum / first, last time
        self.m_areas: dict = {}                          # colour -> blob areas of meeples the engine holds
        self.snap_cache: dict = {}                       # cell -> ((cell, second), detection) for det_snap
        self.snap_logged: dict = {}
        self._det = None                                 # vision.det_api.DetReader, loaded on first use
        self.gate_seen: dict = {}                        # (cell, why) -> last time a held placement was logged
        self.trace_edge = False                          # debugging: record every look at a watched edge cell
        self.edge_trace: list = []
        self.phantom_n: dict = {}                        # placed tile -> clear looks showing much bare table
        self.hold_new = False                            # R-a: board not whole after a relocation: no new tiles
        self.hold_ok = 0
        self.corr_hist: dict = {}                        # cell -> recent labels it was corrected away from
        self.corr_frozen: dict = {}                      # cell -> no corrections before this time (flip-flop)
        self.table_flip: dict = {}                       # cell -> (first observable non-table look after table_any, certain?)
        self.cell_obs: dict = {}                         # cell -> last observable look
        self.table_any: dict = {}                        # every lattice cell in the play area -> last look showing table
        self.hidden_table: dict = {}                     # hidden move's cell -> looks showing table again
        self.edge_watch: dict = {}                       # cells cut by the play-area edge -> {table looks, tile since}
        self.pose_cnn = None                             # meeple_cnn: the net, loaded at the first look that needs it
        self.past = PastRoi()                            # read_past_roi: cells beside the board beyond the play area
        self.drop_why: dict = {}                         # meeple key -> (why it was taken off, when)
        self.claims_unseen: set = set()                  # inferred claims that stand for a meeple we never saw
        self.unwatched: set = set()                      # tiles whose turn we did not watch: no inferred claims
        self.filled: set = set()                         # hidden moves whose tile was read later
        self.verifies: list = []                         # board moved: what the check of the saved layout found
        self.m_ignored: dict = {}                        # pieces sighted off their move (see _place_meeple) -> why
        self.m_dropped: set = set()                      # ((x, y, colour), why) of candidates let go (see _note_drop)
        self.m_ghost: dict = {}                          # stats of a meeple dropped as "young": it may come back
        self.cleanup = False                             # the table is being cleared: nothing new is played
        self.edge_sides: set = set()                     # sides of the play area the board runs into
        self.pre_join: set = set()                       # tiles already down when the game was first found (see joined_after)
        self.track_reader = None                         # vision.scoretrack.ScoreTrack, made on first use (cfg.score_track)
        self.track_read_t = -1e9
        self.track_at: dict = {}                         # colour -> {points, since, last, settled}: what the score track shows
        self.score_base: dict | None = None              # late join: points per player the track showed from before the camera came
        self._banked, self.banked_t = None, -1e9         # the engine's scores as last seen, and when they last changed
        self.track_ok_t = 0.0                            # when the track last agreed with the scores: claims made before are booked
        self.track_off: dict = {}                        # player -> points the track is ahead of the scores, accepted unexplained
        self.track_doubt: dict | None = None             # the difference standing now: {what, claim, gap, since}
        self.track_denied: dict = {}                     # cell -> {feature, player, points}: assumed claims the track took back
        self.timeline: list[dict] = []                   # what was detected and when (for evaluation)
        self.clock_reader = None                         # vision.clock.ClockReader, made on the first frame if cfg.clock
        self.clock_map: dict | None = None               # display -> player (None: clock off / not set up yet)
        self.clock_at: dict = {}                         # live-placed cell -> {"side", "player", "ts"}: the clock sample
        self.prof: list[dict] = []                       # wall-clock cost of each read, by stage
        self._prof_cur: dict | None = None
        self._prof_t = 0.0
        self.dirty = True

    def process(self, frame: np.ndarray, t: float) -> bool:
        """Feed one frame.  Returns True when the published state would change."""
        self.frame_no += 1
        self.t = t
        if self.cfg.clock:
            self._feed_clock(frame, t)                     # every frame, whatever the tracker does with it
        if self.relocating and self.relocating.get("since") is None:
            self.relocating["since"] = t                   # resumed from a saved state: lost from the first frame
        self._motion(frame)
        before = (self.status, len(self.timeline))
        # Stillness is judged where it matters, not over the whole table: before the game
        # is found, round the tile(s) that might start it (see _bootstrap); after, cell by
        # cell (see _blocked).  Hands moving at the edge of the table must not stall reading.
        if len(self.diffs) < self.cfg.calm_frames:
            pass
        elif t - self.last_read_t >= self.cfg.read_interval:
            self.last_read_t = t
            self.reads += 1
            w0 = time.perf_counter()
            self._prof_cur, self._prof_t = {}, w0
            self._read(frame)
            if self.game is not None:
                self._prof_cur["total"] = time.perf_counter() - w0
                self._prof_cur["tiles"] = len(self.game.board)
                self._prof_cur["t"] = t
                self.prof.append(self._prof_cur)
            self._prof_cur = None
        g = None if self.relocating else self.game          # board being moved: no turn ends, no final scoring
        if g and g.phase == "meeple":
            self._maybe_commit()
            g = self.game
        if g and g.phase == "draw" and g.final is None and len(g.board) >= 72 \
                and t - self.last_place_t >= self.cfg.final_after:
            self._game_over("all tiles down")              # every tile is down: the game is over
        if self.cfg.score_track:
            self._feed_track(frame, t)
        changed = self.dirty or before != (self.status, len(self.timeline))
        self.dirty = False
        return changed

    def _tick(self, name: str) -> None:
        """Book the wall time since the last tick to `name` (profiling only)."""
        if self._prof_cur is None:
            return
        now = time.perf_counter()
        self._prof_cur[name] = self._prof_cur.get(name, 0.0) + now - self._prof_t
        self._prof_t = now

    def _cam_point(self, g: tuple, u: float = 0.5, v: float = 0.5) -> list:
        """Camera pixel of (u, v) inside the tile at game cell g (for evaluation records)."""
        lat = self.lat
        if lat is None:
            return [0.0, 0.0]
        x, y = lat.cell_xy(*g)
        sh = self.info.get(g, {}).get("shift", (0, 0))
        px = lat.pitch / S
        return self._cam_xy(x + float(sh[0]) * px + u * lat.pitch, y + float(sh[1]) * px + v * lat.pitch)

    def _cam_xy(self, x: float, y: float) -> list:
        """Camera pixel of a board point, rounded for the records."""
        q = self.lat.to_camera(np.array([[x, y]]))[0]
        return [round(float(q[0]), 1), round(float(q[1]), 1)]

    def _motion(self, frame: np.ndarray) -> None:
        roi = self.cfg.roi or (0, 0, frame.shape[1], frame.shape[0])
        sub = frame[roi[1]:roi[3], roi[0]:roi[2]]
        small = grey_thumb(sub)
        if self.prev_small is None or self.prev_small.shape != small.shape:
            self.prev_small, self.motion, self.calm = small, 1.0, 0
            self.diffs = []
            return
        diff = changed_px(small, self.prev_small)
        self.prev_small = small
        self.diffs.append(diff)
        del self.diffs[:-self.cfg.calm_frames]
        # Only movement around the board matters: someone sorting tiles or moving a
        # score marker at the far end of the table must not stall the reader.
        local = diff
        if self.board_box is not None:
            x0, y0, x1, y1 = self.board_box
            x0, y0 = max(int(x0 - roi[0]) // 4, 0), max(int(y0 - roi[1]) // 4, 0)
            x1, y1 = max(int(x1 - roi[0]) // 4, x0 + 1), max(int(y1 - roi[1]) // 4, y0 + 1)
            local = diff[y0:y1, x0:x1]
        self.motion = float(local.mean()) if local.size else float(diff.mean())
        if diff.mean() > 0.002:
            ys, xs = np.nonzero(diff)
            w = float(diff.mean())
            self.burst += np.array([xs.mean() * 4 + roi[0], ys.mean() * 4 + roi[1]]) * w
            self.burst_w += w
        if self.motion > self.cfg.motion_threshold:
            self.calm = 0
        else:
            if self.calm == 0 and self.burst_w > 0:
                self.last_burst = self.burst / self.burst_w
                self.burst, self.burst_w = np.zeros(2), 0.0
            self.calm += 1

    @property
    def joined_after(self) -> int:
        """Moves played before the camera came to the table (0: watched from the start tile).
        Those turns were not watched: a meeple placed and taken back in one of them, and the
        points it scored, cannot be seen, so the scores are points since then, not totals -
        unless the players' own score track was read (score_base, cfg.score_track)."""
        board = self.game.board if self.game is not None else {}
        return sum(1 for c in self.pre_join if c in board)

    def state(self) -> dict | None:
        if self.game is None:
            return None
        st = self.game.to_state({"frame": self.frame_no, "t": round(self.t, 2), "source": self.cfg.source,
                                 "status": self.status, "activity": self._activity(), "resyncs": self.resyncs})
        # Engine "info" events are book-keeping about the camera feed (a meeple noticed a
        # turn late, a tile re-read...).  They are not commentary: keep them out of the feed.
        st["events"] = [e for e in st["events"] if e.get("kind") != "info"]
        # what the camera cannot do right now comes first: the narrator must know
        notes = []
        if self.relocating:
            notes.append("The board is being moved: tracking is paused until it lies still and the known "
                         "tiles are found again.")
        if self.edge_sides and not self.relocating:
            sides = " and ".join(sorted(self.edge_sides))
            notes.append(f"The board reaches the {sides} edge of the play area: tiles there cannot be read. "
                         "Shift the board or widen the play area.")
        n = self.joined_after
        if n and self.score_base is not None:
            was = ", ".join(f"{self.game.name(p)} {v}" for p, v in self.score_base.items())
            notes.append(f"The camera joined after {n} move{'s' if n > 1 else ''}: the scores start from the players' own "
                         f"score track as it stood then ({was}).")
        elif n:
            for e in st["events"]:                        # no totals, so the end of the game names no winner
                if e.get("kind") == "final":
                    ranked = sorted(((st.get("final") or {}).get("scores") or {}).items(), key=lambda kv: -kv[1])
                    e["player"], e["text"] = None, (f"Game over. Points since move {n + 1}: "
                                                   + ", ".join(f"{self.game.name(p)} {v}" for p, v in ranked) + ".")
            notes.append(f"The camera joined after {n} move{'s' if n > 1 else ''}: points scored before that are unknown, "
                         f"so the scores count from move {n + 1} and are not totals.")
        st["insights"] = [{"kind": "camera", "player": None, "cells": [], "text": s_} for s_ in notes] + st.get("insights", [])
        for pl in st["players"]:
            hist = self.m_seen.get(pl["id"])
            if hist and len(hist) >= 3:
                seen = int(np.median(hist))
                pl["meeples_on_board"] = seen
                pl["meeples_left"] = max(0, 7 - seen)
        # the newest tile is tentative until its move is over; points that will bank then
        g = self.game
        tent = g.last_cell if g.phase == "meeple" else None
        for tl in st["board"]["tiles"]:
            tl["tentative"] = tent is not None and (tl["x"], tl["y"]) == tuple(tent)
        pend = self._pending_points() if tent is not None else {}
        for pl in st["players"]:
            pl["pending"] = int(pend.get(pl["id"], 0))
        for mp in st["board"]["meeples"]:                  # show meeples where the camera actually saw them
            uv = self.m_uv.get((mp["x"], mp["y"], mp["player"]))
            if uv:
                mp["u"], mp["v"] = round(uv[0], 3), round(uv[1], 3)
            foot = self.m_foot.get((mp["x"], mp["y"], mp["player"]))
            if foot is not None:
                mp["lying"] = foot["lying"]
        st["moves"] = self.moves()
        st.setdefault("meta", {})["verify"] = self.verifies[-1] if self.verifies else None
        # joined_after > 0 with no score_base: the scores are points since move n + 1, not totals
        st["meta"]["joined_after"], st["meta"]["score_base"] = n, self.score_base
        return st

    def moves(self) -> list:
        """The game as a list of moves, one per turn, rebuilt from the engine log (so a
        re-ordering, a corrected tile or a meeple found late amends the move it belongs to).

        n, t0 (tile came to rest), t1 (turn closed, None while open), player, cell, type,
        rot, meeple (None or {colour, feature_type, feature_id, seen}; seen False = inferred
        instant claim), returned (meeples back through this move), points ({player: points}
        through this move), flags (moved / read_late / placer_inferred / before_camera /
        claim_not_booked / open).
        """
        g = self.game
        if g is None:
            return []
        cells, steps = self._order_steps()
        adopted = {c for c, st in zip(cells, steps) if st["free"]}
        reordered = {tuple(c) for e in self.timeline if e["ev"] == "order" for c in e.get("changed", [])}
        tried = [e for e in self.timeline if e["ev"] == "retract" and e.get("why") == "tried"]
        out, cur, seen_cells = [], None, set()
        for e in g.log:
            op = e["op"]
            if op == "tile":
                c = (e["x"], e["y"])
                if c == (0, 0) or c in seen_cells or c not in g.board:
                    cur = None
                    continue
                seen_cells.add(c)
                tile = g.board[c]
                flags = []
                if c in adopted:
                    flags.append("read_late")
                if c in reordered:
                    flags.append("placer_inferred")
                if c in self.pre_join:
                    flags.append("before_camera")         # already down when the camera came: turn not watched
                if c in self.track_denied:
                    flags.append("claim_not_booked")      # a claim was assumed; the players' score track never showed it
                t0 = float(e.get("t", 0.0))
                if any(t0 - 60.0 <= r["t"] <= t0 + 0.01 for r in tried):
                    flags.append("moved")
                cur = {"n": len(out) + 1, "t0": round(t0, 2), "t1": None, "player": tile["player"], "cell": list(c),
                       "type": tile["type"], "rot": tile["rot"], "turn": tile["turn"], "meeple": None,
                       "returned": [], "points": {}, "flags": flags}
                out.append(cur)
            elif op == "hidden" and (e["x"], e["y"]) in g.hidden:
                c = (e["x"], e["y"])
                h = g.hidden[c]
                out.append({"n": len(out) + 1, "t0": round(float(e.get("t", 0.0)), 2),
                            "t1": round(float(e.get("t", 0.0)), 2), "player": h["player"], "cell": list(c),
                            "type": None, "rot": None, "turn": h["turn"], "meeple": None, "returned": [],
                            "points": {}, "flags": ["placer_inferred"] if c in reordered else [], "hidden": True})
                cur = None
            elif op == "end_turn" and cur is not None:
                cur["t1"] = round(float(e.get("t", 0.0)), 2)
                cur = None
        # A move's meeple can only stand on that move's tile: every meeple op on the cell
        # belongs to it (one noticed after the cut too), except one taken off by hand later
        # and never seen again (a false sighting).
        by_cell = {tuple(m["cell"]): m for m in out}
        log = g.log
        for i, e in enumerate(log):
            if e["op"] != "meeple" or not e.get("feature"):
                continue
            m = by_cell.get((e.get("x"), e.get("y")))
            if m is None:
                continue
            if (e["x"], e["y"], e["feature"]) in self.claims_unseen:
                m.setdefault("flags", []).append("scored_by_unseen_meeple")
                continue
            if m["meeple"] is not None and not (m["meeple"]["seen"] is False and
                                                (e["x"], e["y"], e["feature"]) not in self.claims):
                continue
            key = (e["x"], e["y"], e["player"])
            last = None
            for f in log[i + 1:]:
                if (f.get("x"), f.get("y"), f.get("player")) == key and f["op"] in ("meeple", "remove_meeple"):
                    last = f["op"]
            if last == "remove_meeple":
                continue
            nid = g.node_of.get((e["x"], e["y"], e["feature"]))
            m["meeple"] = {"colour": e["player"], "feature_type": g.nodes[nid]["type"] if nid is not None else None,
                           "feature_id": e["feature"], "seen": (e["x"], e["y"], e["feature"]) not in self.claims}
        by_turn = {m["turn"]: m for m in out}
        for ev in g.events:
            m = by_turn.get(ev.get("turn"))
            if m is None or ev.get("kind") not in ("score", "return"):
                continue
            if ev["kind"] == "score" and ev.get("points"):
                m["points"][ev["player"]] = m["points"].get(ev["player"], 0) + int(ev["points"])
            elif ev["kind"] == "return" and not ev.get("manual"):
                for c in ev.get("cells", []):
                    m["returned"].append({"cell": list(c), "colour": ev["player"]})
        for m in out:
            if m["t1"] is None:
                m["flags"].append("open")
            m.pop("turn")
            if (tuple(m["cell"]) in self.filled) and "read_late" not in m["flags"]:
                m["flags"].append("read_late")             # a hidden move, filled in once readable
        # board moves (the table checked again against the saved layout), in time order
        for v in self.verifies:
            k = next((i for i, m in enumerate(out) if m["t0"] > v["t1"]), len(out))
            out.insert(k, dict(v, board_moved=True))
        return out

    def save_state(self, folder: str, frame: np.ndarray | None = None) -> None:
        """Write what has been played to `folder`: state.json (replaced atomically: the
        engine log, players, the move list, the lattice and each known tile's reading)
        and, given the frame, keyframes/turn_NNN.jpg (the straightened board)."""
        import json
        import os
        g = self.game
        if g is None:
            return
        os.makedirs(folder, exist_ok=True)
        key = lambda c: "%d,%d" % c                       # noqa: E731
        data = {"version": 1, "t": self.t, "players": g.players, "cfg_players": list(self.cfg.players),
                "names": g.names, "seats": g.seats, "start_rot": g.start_rot, "log": g.log,
                "moves": self.moves(), "angle": self.angle, "pitch": self.pitch,
                "ref_angle": self.ref_angle, "ref_pitch": self.ref_pitch,
                "origin_cam": None if self.origin_cam is None else [float(v) for v in self.origin_cam],
                "info": {key(c): {"cand": int(v["cand"]), "shift": [float(a) for a in v["shift"]], "tpl": int(v["tpl"])}
                         for c, v in self.info.items()},
                "cost": {key(c): [round(float(a), 2) for a in v] for c, v in self.cost.items()},
                "claims": [list(c) for c in self.claims], "first_guess": self.first_guess,
                "claims_unseen": [list(c) for c in self.claims_unseen],
                "place_ev": {key(c): v for c, v in self.place_ev.items()},
                "filled": [list(c) for c in self.filled], "verifies": self.verifies,
                "pre_join": [list(c) for c in sorted(self.pre_join)], "score_base": self.score_base,
                "track": {"ok_t": self.track_ok_t, "off": self.track_off,
                          "denied": [[list(c), v] for c, v in self.track_denied.items()]},
                "gain": [float(a) for a in self.clf.gain], "bias": [float(a) for a in self.clf.bias]}
        if self.clock_at:
            data["clock_at"] = {key(c): v for c, v in self.clock_at.items()}
        tmp = os.path.join(folder, "state.json.tmp")
        with open(tmp, "w") as f:
            json.dump(data, f, default=float)
        os.replace(tmp, os.path.join(folder, "state.json"))
        if frame is not None:
            view = self.board_view(frame)
            if view is not None:
                os.makedirs(os.path.join(folder, "keyframes"), exist_ok=True)
                n = sum(1 for m in data["moves"] if not m.get("board_moved"))
                cv2.imwrite(os.path.join(folder, "keyframes", "turn_%03d.jpg" % n), view[0])

    @classmethod
    def resume(cls, cfg: TrackerConfig, folder: str) -> GameTracker:
        """Rebuild a tracker from a saved state and start it RELOCATING: the saved board is
        the known layout, and the usual find-and-verify path decides whether the table still
        shows it (tiles laid meanwhile are then read as new / hidden ones)."""
        import os
        d = load_json(os.path.join(folder, "state.json"))
        tr = cls(cfg)
        cell = lambda k: tuple(int(v) for v in k.split(","))   # noqa: E731
        tr.game = Game.from_log(d["players"], d["log"], names=d["names"], seats=d["seats"], start_rot=d["start_rot"])
        tr.game.t = d["t"]
        tr.angle, tr.pitch = float(d["angle"]), float(d["pitch"])
        tr.ref_angle, tr.ref_pitch = d["ref_angle"], d["ref_pitch"]
        tr.origin_cam = None if d["origin_cam"] is None else np.array(d["origin_cam"], np.float64)
        tr.info = {cell(k): {"cand": v["cand"], "shift": np.array(v["shift"], np.float64), "tpl": v["tpl"]}
                   for k, v in d["info"].items()}
        tr.cost = {cell(k): np.array(v, np.float32) for k, v in d["cost"].items()}
        tr.claims = {tuple(c) for c in d["claims"]}
        tr.claims_unseen = {tuple(c) for c in d.get("claims_unseen", [])}
        tr.first_guess = d["first_guess"]
        tr.place_ev = {cell(k): [tuple(e) for e in v] for k, v in d["place_ev"].items()}
        tr.filled = {tuple(c) for c in d["filled"]}
        tr.pre_join = {tuple(c) for c in d.get("pre_join", [])}
        tr.unwatched |= tr.pre_join
        tr.score_base = d.get("score_base")
        track = d.get("track", {})
        tr.track_ok_t, tr.track_off = track.get("ok_t", 0.0), dict(track.get("off", {}))
        tr.track_denied = {tuple(c): v for c, v in track.get("denied", [])}
        tr.verifies = d["verifies"]
        tr.clock_at = {cell(k): dict(v) for k, v in d.get("clock_at", {}).items()}
        tr.clf.gain, tr.clf.bias = np.array(d["gain"], np.float32), np.array(d["bias"], np.float32)
        tr.last_place_t = d["t"]
        tr.relocating = {"since": None, "tries": 0, "last": -1e9, "resync_last": -1e9,
                         "pitch": tr.ref_pitch or tr.pitch, "angle": tr.ref_angle if tr.ref_angle is not None else tr.angle}
        tr.reverify = set(tr.game.board)
        tr.seen_colours = set()
        for mp in tr.game.meeples:                         # restored meeples were seen in the saved game:
            tr.m_stats[(mp["x"], mp["y"], mp["player"])] = {"looks": 1000, "hits": 1000, "since": -1e9, "absent": 0}
        tr.status = "lost"
        tr.timeline.append({"t": d["t"], "ev": "resumed", "tiles": len(tr.game.board), "folder": folder})
        return tr

    def _tile_off(self, g: tuple) -> tuple:
        """Where the tile at cell g lies, for tile_frame: the tile detector's box its meeples
        were last measured in (meeple_det_box), else the lattice cell moved by the art alignment."""
        fr = self._tile_box(g)
        if fr is None:
            sh = self.info.get(g, {}).get("shift", (0, 0))
            px = self.lat.pitch / S
            fr = (float(sh[0]) * px, float(sh[1]) * px)
        return fr

    def board_view(self, frame: np.ndarray, margin: int = 1, max_px: int = 1100) -> tuple[np.ndarray, dict] | None:
        """The camera picture straightened onto the lattice and cropped to the board.

        Covers the board's bounding box plus `margin` cells all round, at a whole
        number of pixels per tile, so it can be laid next to the reconstruction cell
        for cell.  Returns (image, {min_x, min_y, cols, rows, ppt, tiles}); tiles says
        where each tile lies in the picture, for pointing at it: [x, y, cx, cy, angle,
        box] = its cell, its centre in cells (cell (x, y) spans x .. x + 1), its turn
        in degrees, and whether that is the tile detector's box (_tile_off).
        """
        if self.game is None or self.lat is None:
            return None
        xs = [g[0] for g in self.game.board]
        ys = [g[1] for g in self.game.board]
        min_x, min_y = min(xs) - margin, min(ys) - margin
        cols, rows = max(xs) - min(xs) + 1 + 2 * margin, max(ys) - min(ys) + 1 + 2 * margin
        ppt = int(np.clip(max_px // max(cols, rows), 40, 120))
        lat = self.lat
        k = ppt / lat.pitch
        x0, y0 = lat.cell_xy(min_x, min_y)
        A = np.array([[k, 0, -x0 * k], [0, k, -y0 * k]], np.float64)
        M3 = np.vstack([lat.M, [0, 0, 1]])
        total = (np.vstack([A, [0, 0, 1]]) @ M3)[:2]
        view = cv2.warpAffine(frame, total, (cols * ppt, rows * ppt), flags=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(24, 20, 18))
        tiles = []
        for g in self.game.board:
            cx, cy, c, s = tile_frame(lat, g, self._tile_off(g))
            tx, ty = lat.cell_xy(*g)
            tiles.append([int(g[0]), int(g[1]), round(g[0] + (cx - tx) / lat.pitch, 3), round(g[1] + (cy - ty) / lat.pitch, 3),
                          round(float(np.degrees(np.arctan2(s, c))), 2), g in self.m_frames])
        return view, {"min_x": int(min_x), "min_y": int(min_y), "cols": int(cols), "rows": int(rows), "ppt": int(ppt),
                      "tiles": tiles}

    def annotate(self, frame: np.ndarray, width: int = 960) -> np.ndarray:
        """Camera frame with what the tracker sees drawn on it."""
        out = frame.copy()
        if self.game is not None and self.lat is not None:
            lat, p = self.lat, self.lat.pitch
            for g, tile in self.game.board.items():        # each tile where it lies: orange = the tile detector's box
                quad = lat.to_camera(tile_square(tile_frame(lat, g, self._tile_off(g)), p / 2)).astype(np.int32)
                last = g == self.game.last_cell
                colour = (0, 255, 255) if last else (0, 165, 255) if g in self.m_frames else (255, 255, 255)
                cv2.polylines(out, [quad], True, colour, 3 if last else 1, cv2.LINE_AA)
                org = (int(quad[0][0]) + 4, int(quad[0][1]) + 16)
                cv2.putText(out, tile["type"], org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(out, tile["type"], org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            for g, m in self.last_meeples:
                x, y, w, h = m.box
                quad = lat.to_camera(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])).astype(np.int32)
                cv2.polylines(out, [quad], True, (255, 0, 255), 2, cv2.LINE_AA)
        if self.cfg.roi:
            x0, y0, x1, y1 = self.cfg.roi
            cv2.rectangle(out, (x0, y0), (x1, y1), (80, 80, 80), 1)
        h, w = out.shape[:2]
        return cv2.resize(out, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
