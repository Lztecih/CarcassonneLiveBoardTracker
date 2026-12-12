"""Run the tracker over a recorded game as fast as possible and report what it saw.

    python -m vision.run_video data/footage/wc2026/final_4fps.mp4 \
        --roi 640,0,1400,1010 --players blue,yellow --seats blue=north,yellow=south \
        --names "blue=Player 1,yellow=Player 2" --out data/runs/wc2026.json
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from .tracker import GameTracker, TrackerConfig
from .jsonio import save_json

DEFAULT_WEIGHTS = "default"            # --meeple-cnn given without a file: models/meeple_cnn.pt


def parse_map(s: str | None) -> dict:
    return dict(kv.split("=", 1) for kv in s.split(",")) if s else {}


CLOCK_USES = ("placer",)   # commit and gate were tried and archived (archive/README.md)


def build_config(a, source: str | None = None, error=None) -> TrackerConfig:
    """Tracker settings from parsed arguments (add_args); shared by run_video and server.app.

    `error(msg)` is called for a bad flag value (argparse's ap.error); default raises ValueError."""
    uses = frozenset(filter(None, (getattr(a, "clock", "") or "").split(",")))   # --clock placer
    if uses - set(CLOCK_USES):
        msg = "--clock: unknown use(s) %s" % ",".join(sorted(uses - set(CLOCK_USES)))
        if error:
            error(msg)
        raise ValueError(msg)
    cfg = TrackerConfig(players=a.players.split(","), names=parse_map(a.names), seats=parse_map(a.seats),
                        roi=tuple(int(v) for v in a.roi.split(",")) if a.roi else None,
                        cnn=False if getattr(a, "no_cnn", False) else None)
    if source:
        cfg.source = source
    for item in getattr(a, "figure_colour", None) or []:                   # --figure-colour yellow=143,127,186
        colour, _, lab = item.partition("=")
        try:
            vals = tuple(float(v) for v in lab.split(","))
        except ValueError:
            vals = ()
        if colour not in cfg.players or len(vals) != 3 or not all(0 <= v <= 255 for v in vals):
            msg = f"--figure-colour: {item!r} is not PLAYER=L,a,b (a colour of --players, three numbers 0-255)"
            if error:
                error(msg)
            raise ValueError(msg)
        cfg.figure_lab[colour] = vals
    for flag in filter(None, (getattr(a, "det", "") or "").split(",")):    # e.g. --det gate,locate,snap
        setattr(cfg, "det_" + flag, True)
    cfg.clock = uses
    if getattr(a, "meeple_cnn", None):                                      # --meeple-cnn [WEIGHTS]
        cfg.meeple_cnn = True
        cfg.meeple_cnn_model = None if a.meeple_cnn == DEFAULT_WEIGHTS else a.meeple_cnn
    if getattr(a, "clock_roi", None):
        cfg.clock_roi = tuple(int(v) for v in a.clock_roi.split(","))
    if getattr(a, "score_track", None):
        cfg.score_track = tuple(int(v) for v in a.score_track.split(","))
    if getattr(a, "read_past_roi", None):
        cfg.read_past_roi = float(a.read_past_roi)
    if getattr(a, "read_partial", None):
        if not cfg.read_past_roi:
            msg = "--read-partial needs --read-past-roi"
            if error:
                error(msg)
            raise ValueError(msg)
        cfg.read_partial = float(a.read_partial)
    if getattr(a, "meeple_fixes", False):
        if not cfg.read_partial:
            msg = "--meeple-fixes needs --read-partial"     # it judges a tile by the part the picture shows
            if error:
                error(msg)
            raise ValueError(msg)
        cfg.meeple_fixes = cfg.seam_figure_stays = cfg.seam_figure_new = cfg.unseen_not_gone = True
        cfg.learn_colours = True
    if getattr(a, "feature_fixes", False):
        cfg.feature_fixes = True
    if getattr(a, "meeple_det_box", False):
        cfg.meeple_det_box = True
    if getattr(a, "refuse_orange_figures", False):
        cfg.refuse_orange_figures = True
    if getattr(a, "claim_fixes", False):
        cfg.reorder_keeps_claims = cfg.claim_filled_tiles = cfg.rejudge_claims = True
    return cfg


def make_tracker(a, cfg: TrackerConfig) -> GameTracker:
    """A fresh tracker, or the one saved in --resume DIR."""
    return GameTracker.resume(cfg, a.resume) if getattr(a, "resume", None) else GameTracker(cfg)


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--roi", default=None, help="play area in camera pixels: x0,y0,x1,y1")
    ap.add_argument("--players", default="red,blue", help="meeple colours in turn order")
    ap.add_argument("--figure-colour", nargs="+", default=None, metavar="PLAYER=L,a,b",
                    help="the colour of a player's figures on this footage (OpenCV 8-bit Lab), where the built-in "
                         "colour does not fit the camera or the copy of the game: yellow=143,127,186. "
                         "`python -m vision.meeples VIDEO --at SECONDS --xy X,Y` prints it for a figure in a frame")
    ap.add_argument("--names", default=None, help="colour=Name,colour=Name")
    ap.add_argument("--seats", default=None, help="colour=north|south|east|west (side of the camera frame)")
    ap.add_argument("--no-cnn", action="store_true", help="template classifier only (ignore models/tile_cnn.pt)")
    ap.add_argument("--save", default=None, help="folder: rewrite state.json and a keyframe at every turn cut")
    ap.add_argument("--det", default="", help="trained-detector steps to switch on: gate,locate,snap")
    ap.add_argument("--clock", default="", help="chess-clock uses to switch on: placer (two players, seats needed)")
    ap.add_argument("--clock-roi", default=None, help="search box for the chess clock in camera pixels: x0,y0,x1,y1")
    ap.add_argument("--score-track", default=None,
                    help="rough box round the players' own score track in camera pixels: x0,y0,x1,y1. A game joined in "
                         "progress then starts from the points the track shows")
    ap.add_argument("--resume", default=None, help="folder written by --save: start from that game, board to be re-found")
    ap.add_argument("--read-past-roi", type=float, default=0.0,
                    help="read tiles beside the board up to this many tile widths beyond --roi (0 = off; try 1)")
    ap.add_argument("--meeple-cnn", nargs="?", const=DEFAULT_WEIGHTS, default=None, metavar="WEIGHTS",
                    help="read the pose of yellow meeples with the trained CNN instead of the silhouette "
                         "(weights: models/meeple_cnn.pt unless a file is given)")
    ap.add_argument("--read-partial", type=float, default=0.0,
                    help="with --read-past-roi: read a tile there that is only partly shown (picture edge, graphics) "
                         "from its visible part if at least this share shows (0 = off; try 0.4)")
    ap.add_argument("--meeple-fixes", action="store_true",
                    help="with --read-partial: look for meeples on the visible part of partly shown tiles, "
                         "against the current label's art, and take in the shaded parts of yellow figures; "
                         "a figure on its player's newest tile's seam, one the picture does not show in full or "
                         "shows faint is kept; a colour that finds none of its player's figures is measured "
                         "on the footage (see guide/usage.md)")
    ap.add_argument("--feature-fixes", action="store_true",
                    help="which feature a meeple claims: never one that already holds a meeple, and a pose "
                         "that could not be read when the feature was decided is read later")
    ap.add_argument("--meeple-det-box", action="store_true",
                    help="measure meeples in the trained tile detector's box of their tile (centre and turn, pooled "
                         "over a few reads) instead of the lattice cell")
    ap.add_argument("--refuse-orange-figures", action="store_true",
                    help="never place a yellow figure as orange as the flat discs that broadcast graphics draw "
                         "over the board (a drawn disc is not a meeple)")
    ap.add_argument("--claim-fixes", action="store_true",
                    help="inferred instant claims: a tile read late but logged at its own turn may get one, "
                         "re-deciding who laid the tiles drops one only where the placer changed, and a tile "
                         "re-labelled after its turn has the claims of the turns it touches decided again")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    add_args(ap)
    ap.add_argument("--start", type=float, default=0.0, help="seconds into the file")
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--checkpoints", default="", help="comma-separated video times at which to print the scores")
    ap.add_argument("--trace-edge", action="store_true", help="record every look at cells cut by the play-area edge")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 4.0
    if a.start:
        cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
    tr = make_tracker(a, build_config(a, error=ap.error))
    tr.trace_edge = a.trace_edge
    t0 = time.time()
    n = 0
    shown = 0
    saved = 0
    marks = sorted(float(v) for v in a.checkpoints.split(",") if v)
    snapshots = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = a.start + n / fps
        n += 1
        if a.end and t > a.end:
            break
        tr.process(frame, t)
        if a.save and any(e["ev"] == "cut" for e in tr.timeline[saved:]):
            tr.save_state(a.save, frame)
        saved = len(tr.timeline)
        while marks and t >= marks[0]:
            st = tr.state()
            if st:
                g = tr.game
                snap = {"t": marks[0], "tiles": len(st["board"]["tiles"]),
                        "players": {p["id"]: {"score": p["score"], "projected": p["projected"], "meeples_left": p["meeples_left"]}
                                    for p in st["players"]},
                        "meeples": [{"x": m["x"], "y": m["y"], "player": m["player"], "feature": m["fid"],
                                     "feature_type": g.nodes[m["nid"]]["type"]} for m in g.meeples]}
                snapshots.append(snap)
                print(f"== checkpoint {marks[0]:.0f}s: {snap['tiles']} tiles  " + "  ".join(
                    f"{k} {v['score']} ({v['projected']}) meeples left {v['meeples_left']}" for k, v in snap["players"].items()))
            marks.pop(0)
        if not a.quiet:
            for e in tr.timeline[shown:]:
                if e["ev"] in ("start", "tile", "correct", "order", "aside", "score", "retract", "final"):
                    extra = {k: v for k, v in e.items() if k not in ("t", "ev")}
                    print(f"{e['t']:7.1f}s {e['ev']:7s} {extra}")
            shown = len(tr.timeline)
    wall = time.time() - t0
    g = tr.game
    print(f"\nprocessed {n} frames ({n / fps:.0f}s of video) in {wall:.0f}s wall = {n / fps / max(wall, 1e-6):.1f}x real time")
    if g is None:
        print("no game found")
        return
    st = tr.state()
    print(f"tiles on board: {len(g.board)}   bag: {st['bag']['remaining']}   turn {st['turn']['number']}")
    for p in st["players"]:
        print(f"  {p['name']:18s} score {p['score']:3d}  projected {p['projected']:3d}  meeples left {p['meeples_left']}")
    if tr.joined_after and tr.score_base is not None:
        print(f"  the camera joined after move {tr.joined_after}: the scores start from the players' score track as it stood then, {tr.score_base}")
    elif tr.joined_after:
        print(f"  the camera joined after move {tr.joined_after}: these are points since move {tr.joined_after + 1}, not totals")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        board = [{"x": x, "y": y, "type": t["type"], "rot": t["rot"], "turn": t["turn"], "player": t["player"]}
                 for (x, y), t in sorted(g.board.items(), key=lambda kv: kv[1]["turn"])]
        save_json({"video": a.video, "timeline": tr.timeline, "prof": tr.prof, "roi": list(tr.cfg.roi or []), "board": board, "moves": tr.moves(), "edge_trace": tr.edge_trace,
                   "near_blobs": [{"x": k[0], "y": k[1], "colour": k[2], "n": v["n"], "area": round(v["area"] / v["n"], 4),
                                   "t0": v["t0"], "t1": v["t1"]} for k, v in tr.near_blobs.items()],
                   "meeple_areas": {c: v[-4000:] for c, v in tr.m_areas.items()}, "engine_log": g.log, "final_state": st, "checkpoints": snapshots,
                   "origin_cam": tr.origin_cam.tolist(), "lattice": {"angle": tr.angle, "pitch": tr.pitch}}, a.out, indent=1, default=float)
        print("saved", a.out)


if __name__ == "__main__":
    main()
