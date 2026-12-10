"""Build the meeple pose training / validation sets: crops round each keyed figure over time.

    python -m vision.build_meeple_set data/meeple_pose a,b,c,d,e,f,g,h
    python -m vision.build_meeple_set data/meeple_pose b --max-crops 80 --store-side 64 --harvest --seams \
        --window 900 --prefix set2

The first command gives the original sets (set_<game>.npz); the second the newer ones (set2_<game>.npz,
at the footage's own resolution, with more figures and more crops per figure).

Per game, the figures come from that game's p2 run (its meeple events give where and when
each figure was first seen) and the labels from the keys: turn keys for G and H (feature
type; field = lying, the table's convention), end-of-game meeple keys for the others (their
pose field, else the feature type), plus the by-eye pose list of game A.  A frame is sampled
every STEP_S s (at most --max-crops per figure) from START_DELAY_S after the first sighting to the key
time (or the figure's removal / --window s); the figure's colour blob is looked for within
BLOB_MAX_DIST tile of its spot, and the crop - rotated into the board frame, 1 tile = --store-side
px - is centred on it.  Game I is not listed and must not be.

Options:
  --max-crops N    crops per figure at most (default 50)
  --store-side PX  stored px per tile (default SIDE = 48; 64 is the footage's native ~60 px/tile)
  --harvest        add figures the rules took back mid-game (standing)
  --seams          also use end-key figures noted uncertain, and figures on a seam
  --window S       G/H keyed figures: seconds after the first sighting to sample (default 120)
  --prefix NAME    output file prefix (default 'set')

Output: <out>/<prefix>_<game>.npz with X (n, store-side, store-side, 3) uint8, y (0 standing,
1 lying), mid (figure index), colour, t, cam, src, frame, keys.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from .compare_run import compare
from .compare_turns import _gt_meeple
from .meeple_cnn import SIDE
from .meeples import MeepleDetector

# Sampling.
STEP_S = 1.5                  # seconds between sampled frames of one figure
START_DELAY_S = 2.0           # skip the first seconds after the sighting (the hand is still moving it)
RETURN_MARGIN_S = 1.0         # a figure the rules returned is sampled until this long before that move
HARVEST_MIN_SEEN_S = 10.0     # a taken-back figure needs at least this long on the board to be used

# Finding the figure's colour blob inside the window round its expected spot (in tile units).
BLOB_MIN_AREA = 0.035         # smaller blobs are specks
BLOB_MAX_AREA = 0.30          # larger ones are not one figure
BLOB_MAX_DIST = 0.35          # blob centre at most this far from the expected spot
SPECK_KERNEL = np.ones((3, 3), np.uint8)   # opening / closing of the colour mask

FALLBACK_FRAME = (1080, 1920)  # (height, width) stored when no frame could be read

# game -> (run file, board key, end-of-game meeple key or None when turn keys are used)
RUNS = {'a': ('final_p2a', 'wc2026_t27900', 'wc2026_meeples_t2250'),
        'b': ('semi_p2b', 'wc2026_semi_final', 'wc2026_semi_meeples_t1920'),
        'c': ('qf_p2c', 'wc2026_qf_final', 'wc2026_qf_meeples_t1452'),
        'd': ('d_p2d', 'wc2026_d_final', 'wc2026_d_meeples_t1633'),
        'e': ('e_p2e', 'wc2026_e_final', 'wc2026_e_meeples_t1848'),
        'f': ('f_p2f', 'wc2026_f_final', 'wc2026_f_meeples_t1458'),
        'g': ('g_p2g', 'wc2026_g_final', None),
        'h': ('h_p2h', 'wc2026_h_final', None)}

Key = tuple   # (cell x, cell y, colour) of a figure
Item = tuple  # (label 1 = lying, first sighting t0, last time t1, camera (x, y) of the spot, source)


@dataclass
class Options:
    max_crops: int = 50
    store_side: int = SIDE
    harvest: bool = False
    seams: bool = False
    window: float = 120.0
    prefix: str = 'set'


@dataclass
class Sightings:
    """What the run saw of the figures: events per figure, removal times, and rule-returned times."""
    events: dict      # key -> meeple / meeple_back events
    gone: dict        # key -> times of meeple_gone events
    returned: dict    # key -> time just before the move that took it back
    window: float

    def usable(self, key: Key, t_max: float | None = None) -> list:
        """Events of the figure that have a camera position (and happened by t_max if given)."""
        return [e for e in self.events.get(key, []) if 'cam' in e and (t_max is None or e['t'] <= t_max)]

    def seen_by(self, key: Key, t: float) -> bool:
        """Whether the run saw the figure at all up to time t."""
        return any(e['t'] <= t for e in self.events.get(key, []))

    def add(self, items: dict, key: Key, lying: bool, t_hi: float | None = None, src: str = '') -> None:
        """Add the figure to items with its label and the time span to sample, if it was seen."""
        evs = self.usable(key, t_hi)
        if not evs:
            return
        ev = evs[-1] if t_hi is not None else evs[0]
        t0 = ev['first'] if 'first' in ev else ev['t']
        if t_hi is None:
            t_hi = min([g for g in self.gone.get(key, []) if g > t0] + [self.returned.get(key, 1e9), t0 + self.window])
        items[key] = (int(lying), t0, t_hi, ev['cam'], src)


def read_sightings(run: dict, window: float) -> Sightings:
    """Group the run's timeline by figure and find the figures the rules returned in a later move."""
    events, gone = defaultdict(list), defaultdict(list)
    for ev in run['timeline']:
        if ev['ev'] in ('meeple', 'meeple_back'):
            events[(ev['x'], ev['y'], ev['player'])].append(ev)
        elif ev['ev'] == 'meeple_gone':
            gone[(ev['x'], ev['y'], ev['player'])].append(ev['t'])
    return Sightings(events, gone, {}, window)


def find_returned(run: dict) -> dict:
    """Figures the run saw put down and the rules returned in a LATER move (a feature completed).

    Such a figure is never a farmer (farmers stay to the end), so it is standing by the table's
    convention.  Returns key -> time just before the returning move."""
    returned, placed = {}, {}
    for move in run['moves']:
        for back in move.get('returned', []):
            key = (back['cell'][0], back['cell'][1], back['colour'])
            if key in placed and placed[key][0] < move['n'] and placed[key][1] != 'field':
                returned[key] = move['t0'] - RETURN_MARGIN_S
            placed.pop(key, None)
        meeple = move.get('meeple')
        if meeple and meeple.get('seen'):
            placed[(move['cell'][0], move['cell'][1], meeple['colour'])] = (move['n'], meeple['feature_type'])
    return returned


def turn_key_items(game: str, offset: tuple, sight: Sightings, items: dict) -> None:
    """G and H: the figures of the turn key (feature type; field = lying), unless placed instantly."""
    dx, dy = offset
    for turn in json.load(open(f'data/gt/wc2026_{game}_turns.json'))['turns']:
        meeple = _gt_meeple(turn.get('meeple'))
        if meeple and not meeple['instant']:
            sight.add(items, (turn['cell'][0] - dx, turn['cell'][1] - dy, meeple['colour']),
                      meeple['ftype'] == 'field', src='turns')


def seam_neighbour(key: Key, sight: Sightings, end_key: dict, offset: tuple) -> Key | None:
    """A figure on a seam was seen by the run on a neighbouring cell: that cell if it is the only one."""
    dx, dy = offset
    keyed = {(m['i'] - dx, m['j'] - dy, m['player']) for m in end_key['meeples']}
    near = [(key[0] + a, key[1] + b, key[2]) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    near = [k for k in near if sight.seen_by(k, end_key['t']) and k not in keyed]
    return near[0] if len(near) == 1 else None


def end_key_items(end_key_name: str, offset: tuple, sight: Sightings, opts: Options, items: dict) -> None:
    """The figures on the board at the end of the game, labelled by the end-of-game key."""
    dx, dy = offset
    end_key = json.load(open(f'data/gt/{end_key_name}.json'))
    for m in end_key['meeples']:
        if m.get('uncertain') and not opts.seams:
            continue
        # label by the key's feature (field = lying, the table's convention); its notes of
        # uncertainty are about seams or how the pose looked, not the feature, which the
        # score checks back
        if opts.seams:
            lying = m['feature_type'] == 'field'
        else:
            lying = (m.get('pose') or ('lying' if m['feature_type'] == 'field' else 'standing')) == 'lying'
        key = (m['i'] - dx, m['j'] - dy, m['player'])
        if opts.seams and not sight.seen_by(key, end_key['t']):
            key = seam_neighbour(key, sight, end_key, offset)
            if key is None:
                continue
        sight.add(items, key, lying, t_hi=end_key['t'], src='end')


def eye_items(sight: Sightings, items: dict) -> None:
    """Game A: the figures whose pose was read by eye, where the end key did not give one."""
    for m in json.load(open('data/gt/wc2026_meeple_poses.json'))['meeples']:
        key = (m['x'], m['y'], m['player'])
        if key not in items:
            sight.add(items, key, m['pose'] == 'lying', src='eye')


def harvest_items(sight: Sightings, items: dict) -> None:
    """Figures taken back mid-game that stood on the board long enough: standing."""
    for key, t_back in sight.returned.items():
        if key in items:
            continue
        evs = [e for e in sight.events.get(key, []) if 'cam' in e and e['t'] < t_back]
        if evs and t_back - evs[-1].get('first', evs[-1]['t']) >= HARVEST_MIN_SEEN_S:
            sight.add(items, key, False, t_hi=t_back, src='harvest')


def items_for(game: str, opts: Options) -> tuple[dict, dict[Key, Item]]:
    """The run of a game and its figures: key -> (label, t0, t1, camera spot, source)."""
    run_name, board_key, end_key_name = RUNS[game]
    run_path = f'data/runs/{run_name}.json'
    run = json.load(open(run_path))
    offset = tuple(compare(run_path, f'data/gt/{board_key}.json', verbose=False)['offset'])
    sight = read_sightings(run, opts.window)
    sight.returned = find_returned(run)
    items: dict[Key, Item] = {}
    if game in ('g', 'h'):
        turn_key_items(game, offset, sight, items)
    else:
        end_key_items(end_key_name, offset, sight, opts, items)
        if game == 'a':
            eye_items(sight, items)
    if opts.harvest:
        harvest_items(sight, items)
    return run, items


def wanted_frames(items: dict[Key, Item], keys: list, fps: float, max_crops: int) -> dict[int, list[int]]:
    """Frame index -> indices (into keys) of the figures to crop in that frame."""
    wanted = defaultdict(list)
    for index, key in enumerate(keys):
        _, t0, t1, _, _ = items[key]
        times = np.arange(t0 + START_DELAY_S, t1, STEP_S)
        if len(times) > max_crops:
            times = times[np.linspace(0, len(times) - 1, max_crops).astype(int)]
        for t in times:
            wanted[int(round(t * fps))].append(index)
    return wanted


def colour_mask(detector: MeepleDetector, window: np.ndarray, colour: str) -> np.ndarray:
    """The detector's colour mask of a BGR window (uint8, 0 / 1).

    The detector offers no public call for a bare colour mask, and the sets were built with this
    one, so the private `_mask` is used here and nowhere else."""
    lab = cv2.cvtColor(window, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(window, cv2.COLOR_BGR2HSV).astype(np.float32)
    return detector._mask(lab, colour, hsv)


def find_blob(detector: MeepleDetector, frame: np.ndarray, spot: tuple, colour: str, pitch: float):
    """Centre (x, y) in the frame of the figure's colour blob nearest its expected spot, or None."""
    radius = int(pitch)
    x0, y0 = int(spot[0] - radius), int(spot[1] - radius)
    if x0 < 0 or y0 < 0 or x0 + 2 * radius > frame.shape[1] or y0 + 2 * radius > frame.shape[0]:
        return None
    window = frame[y0:y0 + 2 * radius, x0:x0 + 2 * radius]
    mask = colour_mask(detector, window, colour)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, SPECK_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, SPECK_KERNEL)
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = None
    for k in range(1, n):
        area = stats[k, cv2.CC_STAT_AREA] / pitch ** 2
        dist = np.hypot(centres[k][0] - radius, centres[k][1] - radius) / pitch
        if BLOB_MIN_AREA <= area <= BLOB_MAX_AREA and dist < BLOB_MAX_DIST and (best is None or dist < best[0]):
            best = (dist, centres[k])
    if best is None:
        return None
    return best[1][0] + x0, best[1][1] + y0


def board_crop(frame: np.ndarray, centre: tuple, pitch: float, angle: float, side: int) -> np.ndarray:
    """Crop of side x side px centred on `centre`, rotated by the lattice angle, 1 tile = side px."""
    scale = side / pitch
    matrix = cv2.getRotationMatrix2D(centre, angle, scale)
    matrix[0, 2] += side / 2 - centre[0]
    matrix[1, 2] += side / 2 - centre[1]
    return cv2.warpAffine(frame, matrix, (side, side), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def build_game(game: str, out_dir: str, opts: Options, detector: MeepleDetector) -> None:
    """Read the game's video at the wanted frames, crop every figure there, save the .npz."""
    run, items = items_for(game, opts)
    pitch, angle = run['lattice']['pitch'], run['lattice']['angle']
    cap = cv2.VideoCapture(run['video'])
    fps = cap.get(cv2.CAP_PROP_FPS) or 4.0
    keys = sorted(items)
    wanted = wanted_frames(items, keys, fps, opts.max_crops)
    crops, labels, ids, colours, times, spots, sources = [], [], [], [], [], [], []
    per_figure = defaultdict(int)
    position, frame = -1, None
    for want in sorted(wanted):
        while position < want:
            ok = cap.grab()
            position += 1
            if not ok:
                break
        ok, frame = cap.retrieve()
        if not ok:
            break
        for index in wanted[want]:
            label, _, _, spot, source = items[keys[index]]
            colour = keys[index][2]
            blob = find_blob(detector, frame, spot, colour, pitch)
            if blob is None:
                continue
            crops.append(board_crop(frame, blob, pitch, angle, opts.store_side))
            labels.append(label); ids.append(index); colours.append(colour); times.append(want / fps)
            spots.append(blob); sources.append(source)
            per_figure[index] += 1
    for index, key in enumerate(keys):
        label, t0, t1, _, source = items[key]
        print(game, key, 'lying' if label else 'stand', source, f'{t0:.0f}-{t1:.0f}', per_figure[index], flush=True)
    frame_shape = frame.shape[:2] if frame is not None else FALLBACK_FRAME
    np.savez_compressed(f'{out_dir}/{opts.prefix}_{game}.npz', X=np.array(crops), y=np.array(labels), mid=np.array(ids),
                        colour=np.array(colours), t=np.array(times), cam=np.array(spots), src=np.array(sources),
                        frame=np.array(frame_shape), keys=np.array([json.dumps([list(k[:2]), k[2]]) for k in keys]))
    print(game, 'crops', len(crops), 'lying', int(np.sum(labels)), 'meeples', len(items), 'stored px/tile', opts.store_side)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out', help='output directory, e.g. data/meeple_pose')
    ap.add_argument('games', help='comma-separated games, from ' + ','.join(RUNS))
    ap.add_argument('--max-crops', type=int, default=Options.max_crops, help='crops per figure at most')
    ap.add_argument('--store-side', type=int, default=Options.store_side, help='stored px per tile')
    ap.add_argument('--harvest', action='store_true', help='add figures taken back mid-game (standing)')
    ap.add_argument('--seams', action='store_true', help='also use end-key figures noted uncertain')
    ap.add_argument('--window', type=float, default=Options.window,
                    help='G/H keyed figures: seconds after the first sighting')
    ap.add_argument('--prefix', default=Options.prefix, help='output file prefix')
    args = ap.parse_args()
    games = args.games.split(',')
    if 'i' in games or 'j' in games:
        ap.error('games I and J are kept out of every training set and must not be built')
    unknown = [g for g in games if g not in RUNS]
    if unknown:
        ap.error(f'unknown games {unknown}; known: {",".join(RUNS)}')
    opts = Options(args.max_crops, args.store_side, args.harvest, args.seams, args.window, args.prefix)
    detector = MeepleDetector(['blue', 'yellow'])
    for game in games:
        build_game(game, args.out, opts, detector)


if __name__ == '__main__':
    main()
