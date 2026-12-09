# Carcassonne narrator

Watches a physical game of Carcassonne (base game, 72 tiles) through an overhead
camera and keeps a live narrator dashboard: the board, whose turn it is, the move
played each turn (who laid which tile where, with which meeple), scores (banked and
projected), meeples left, the tile just drawn, and what is left in the bag.

The product is the **move log**: one record per turn, closed when the turn changes.
Scores are that log replayed through the rules, and can be hidden on the screen.

```
camera / video ──► vision/ (find tiles, meeples, hands) ──► carcassonne/ (rules, scoring)
                                                              │
                                    server/ (WebSocket) ◄─────┘──► web/ (dashboard)
```

## Run it

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

This repository holds the code, the tests and this README. The footage, the publisher's tile
art, the answer keys, the trained weights and the slides stay local (see [Data](#data)), so
the recorded-game commands below need your own video, and the trained classifier and detector
are skipped until `models/tile_cnn.pt` / `models/tile_det.pt` are trained (see below).

```bash
# 1. Demo: a simulated game, no camera needed
.venv/bin/python -m server.app --mode sim --port 8765

# 2. A recorded game
.venv/bin/python -m server.app --mode video --port 8765 \
    --video data/footage/wc2026/final_4fps.mp4 --start 560 --rate 1 \
    --roi 640,0,1400,1010 --players blue,yellow \
    --seats blue=north,yellow=south --names "blue=Player 1,yellow=Player 2"

# 3. A live camera (index 0)
.venv/bin/python -m server.app --mode camera --camera 0 --port 8765 \
    --players red,blue --names "red=Alice,blue=Bob"
```

Then open http://127.0.0.1:8765.

In `video` and `camera` modes the server also takes the tracker options of
`vision.run_video`: `--det gate,locate,snap` (the trained tile detector), `--clock placer`
(the chess clock), `--save DIR` and `--resume DIR` (saved games), `--no-cnn`.

- `--players` meeple colours in seating order (`red blue yellow green black pink`). Who
  moves first is worked out from the first meeples placed.
- `--roi` the play area in camera pixels (`x0,y0,x1,y1`). Keep score boards, tile stacks
  and boxes outside it.
- `--read-past-roi N` also read tiles laid up to N tile widths beyond the play area (off by
  default; 1 was tested, see "Tiles beyond the play area").
- `--seats` which side of the picture each player sits on; used for the "hand came
  from" hint.

## The screen

- **Stage** (default when a camera is present): the camera, straightened onto the grid,
  beside what the system read, at the same cell size, plus a side panel with the 24 tile
  types left in the bag, scores as `banked (projected)` and meeples in hand. A `?` flag
  marks tiles the system is unsure of. `G` toggles a grid on the camera.
  The newest tile is drawn with a dashed outline and a TENTATIVE tag until its turn is
  really over (players often try a spot and move the tile); points it would score show as
  `+N pending` next to the player's score and are banked when it is confirmed. A banner
  appears while the board cannot be found (someone is moving it, or the camera is covered).
- **Moves**: one row per turn — player, tile, cell, meeple and feature, points. A meeple
  the system inferred but never saw is drawn dashed and tagged "unseen"; a tile laid where
  the camera cannot read it is a "?" row (and a "?" cell on the board) until it can be
  read. When the board is moved, a separator says how many of the saved tiles were
  confirmed in the new place. Click a row to highlight its cell.
- `S` (or the button) hides every score and leaves the meeple counts.
- **Desk** (`D`): the narrator layout with talking points and the event log.

Laid out for a full-screen 16:9 display.

## Camera setup that works

- Straight down over the table, fixed. A phone on a boom arm is fine.
- A plain table cloth in a colour that is not green, brown or a meeple colour.
- At least ~55 pixels per tile once the board is full (a 1080p camera covering about
  1 m of table).
- The start tile face up on the table before anything else; the tool anchors on it.
- The board may be nudged, slid or even rebuilt somewhere else on the table during the
  game: the tool finds it again by the tiles themselves. Keep the whole board inside the
  play area (`--roi`); tiles outside it are not read unless `--read-past-roi` is given.
- For the "drawn tile" panel, lay the drawn tile face up on the table away from the
  board for a moment before placing it. A tile held in the hand cannot be read.

**Why the cloth must be plain.** The classical route takes the most common colour in the play area as
the cloth and cuts everything else out by colour distance, so it assumes one background colour. This
was checked in software only: the cloth pixels of 20 real frames of game I were replaced by a pattern
(`scripts/cloth_test.py`, `scripts/cloth_check.py`, `scripts/cloth_mat.py`). Share of cells read right
(F1), classical route / trained detector: blue cloth as filmed 0.989 / 0.994, diagonal stripes
0.571 / 0.972, red-white checks 0.611 / 0.971, bare wood grain 0.910 / 0.991. A small blue mat on a
wooden table hurts both: with one tile of mat round the board 0.921 / 0.875, with 0.6 tile 0.081 / 0.873.
The detector still finds every tile there (756 of 756), but the reader's "is this lying on the table"
test uses the same colour mask and drops 162 of them. No real footage on a patterned cloth has been
tested, and the simulation has no shadows or folds. Not fixed yet: make that test independent of the
cloth colour, or photograph the empty table first.

### When the board is moved, and saved games

Players move the board when the play area is full. The tracker then looks for the saved
layout elsewhere on the table and checks it tile by tile before it goes on: the move list
gets a `board_moved` entry saying how many tiles were confirmed, differ, or could not be
checked. While tiles are still being shifted (three or more known tiles showing bare
cloth, or three new tiles within three seconds) it waits instead of accepting.

A tile laid where the camera cannot read it (under a broadcast graphic, at the edge of
the picture) is counted as a turn with an unknown tile and filled in once it can be read.

### Tiles beyond the play area (`--read-past-roi`)

The play area keeps score boards, tile stacks and broadcast graphics out, but late in a game
the board often grows past it. With `--read-past-roi 1` a cell up to one tile width beyond
the play area is read too, under stricter conditions than a cell inside it:

- it touches the board and lies wholly inside the picture;
- it was seen as bare cloth all over at some point, or seen to change between two still
  looks (graphics and a score board lying still never do);
- nothing is moving over it on this look;
- the best match is a tile that may lie there by the rules (edges, tiles left in the bag)
  and costs at most 450. This is what kept the broadcast's "Results" box out: it reads as
  a city tile that cannot lie there.

Measured with `--clock placer --det gate,locate,snap`, before -> after switching it on:

| Game | Tiles read (of 72) | Tiles read wrong | Whole moves, decoded (of 71) |
|---|---|---|---|
| G | 67 -> 70 | 0 -> 0 | 64 -> 66 |
| H | 69 -> 70 | 0 -> 0 | 67 -> 68 |
| I (held out, run once at the end) | 71 -> 72 | 0 -> 0 | 66 -> 67 |
| B | 72 -> 72 | 0 -> 0 | no turn list |
| D | 72 -> 72 | 0 -> 0 | no turn list |

Limits: the two tiles still unread in each of G and H lie in the bottom row, cut by the
edge of the picture or under the broadcast's name banner; a tile that is only partly
visible is not read. On H one meeple (turn 54) is now read on the field instead of the
road, and one that was wrong (turn 41) is right. The meeple on G's last tile, now read, is
not found. The cost limit of 450 was set on G and H (correct reads cost 191-426 there,
refused ones 566 and more; I's one read cost 402). Games A and C were not run.

`vision.run_video --save DIR` rewrites `DIR/state.json` and a keyframe picture at every
turn cut; `--resume DIR` starts from that game and re-finds and checks the board first.
The dashboard server takes the same two options in `video` and `camera` modes.

## A table it has never seen

One public video (Board Game Club Puerto Vallarta, "Carcassonne Solo Mode", YouTube, CC BY; 51 min,
1080p, black cloth, wide-angle camera, tiles ~105 px, a score track beside the board) was downloaded to
`data/footage/wip_solo/` and run through the per-frame tile reader only (no meeples, no turns: it is the
solo variant). Nothing was retrained. Tiles found, counted by eye on two frames:

| | 26:00 (42 tiles) | 47:40 (70 tiles) |
|---|---|---|
| classical reader (`classical_read`, frame scaled so a tile is ~60 px) | 4 | 13 |
| detector, project settings (scale 0.64, threshold 0.5) | 25 | 49 |
| detector, scale 0.72 + Lab contrast stretch + threshold 0.3 | 37 | 61 |

The last row's settings were chosen on these same two frames, so it is optimistic. Tile types and
rotations on this video were not checked (no answer key). Misses are mostly at the board's rim and
the frame's edge. Demo clip: `docs/demo/new_table_tile_reader.mp4`, made by `scripts/demo_new_table.py`.
A live dashboard run of game I at 1.5x (every frame processed, final 121-80 as offline) is
`docs/demo/game_i_live_dashboard.mp4`; at 6x the server drops frames and the final came out 92-85.

## Measuring accuracy

```bash
# one still frame against hand-checked labels
.venv/bin/python -m vision.evaluate data/gt/wc2026_t27900.json

# a whole recorded game, then compare with the real final board
.venv/bin/python -m vision.run_video data/footage/wc2026/final_4fps.mp4 --start 365 \
    --roi 640,0,1400,1010 --players blue,yellow --seats blue=north,yellow=south \
    --out data/runs/wc2026.json
.venv/bin/python -m vision.compare_run data/runs/wc2026.json data/gt/wc2026_t27900.json

# live score against the broadcast's score graphic, meeples against hand-checked ones,
# and how long tiles / meeples take to appear (run with --checkpoints, see vision/run_video.py)
.venv/bin/python -m vision.compare_scores data/runs/wc2026.json data/gt/wc2026_scores.json
.venv/bin/python -m vision.compare_meeples data/runs/wc2026.json data/gt/wc2026_meeples_t2250.json data/gt/wc2026_t27900.json
.venv/bin/python -m vision.measure_delay data/runs/wc2026.json

# rules engine
.venv/bin/python -m pytest tests -q
```

### How well it works, honestly

Board reading, moves and scores were measured on eight recorded tournament games. Answer
keys (`data/gt/`) were labelled by eye. For games D, E, G, H and I they were made before
the system ever ran on the game, by a labeller that never used the system, and checked two
ways that do not depend on it (touching edges must agree; no tile type may exceed its
count in the box); game C's key was redone the same way afterwards. Each new game was
run ONCE and then became a development game.

- "Score error" is the mean difference between the live score and the broadcast's score
  box, sampled every 60 s while the game is being played.
- "Moves" counts whole moves right out of 71: tile, cell, rotation, who laid it, and the
  meeple decision must all agree with the turn-by-turn key (games G, H and I have one).

| game | first run, unseen | what happened on the table | now (snapshot `n21`, with `--clock placer`) |
|---|---|---|---|
| A (final) | – | development game from the start | 70 / 70 tiles, score error 0.3, final 98–101 (true 98–98) |
| B (semi-final) | lost mid-game | players pushed the whole board | 72 / 72, score error 5.5, final 95–101 (true 99–83) |
| C (quarter-final) | 69 of 71 tracked | 16-tile board rebuilt by hand | 72 / 72, score error 0.5, final 78–105 (true 73–105) |
| D (round 5) | 1 / 72 | two-tile board slid exactly one cell | 72 / 72, score error 0.2, final 111–79 (true 111–84) |
| E (round 6) | 8 / 71 | start tile lay turned 10°, straightened as the first tile landed | 71 / 71, score error 3.2, final 84–107 (true 91–116) |
| G (round 4) | **67 / 72, none wrong; score error 9.1; final 78–54 (true 75–104)** | 58-tile board rebuilt by hand | 67 / 72, 64 moves, score error 1.3, final 71–77 |
| H (round 2) | **66 / 72, none wrong; 46 moves; score error 1.9; final 108–66 (true 123–79)** | board grew up to the broadcast's left graphics panel | 69 / 72, 63 moves, score error 1.9, final 108–74 |
| I (rounds stream) | **71 / 72, none wrong; 66 moves; score error 0.8; final 121–80 (true 107–96)** | no board move; the last tile was laid outside the play area | 71 / 72, 66 moves, score error 0.8, final 121–80 |

The board has carried over to unseen games since game G. Scores did not on G, for three
reasons found afterwards: the system lost track of whose turn it was (each tile it fails
to count swaps the players from then on; three tiles were half hidden under the
broadcast's graphics); one knight that stood on the board for most of the game was seen
on and off and so never counted; and points scored by a meeple placed and taken back
within a second or two can only be guessed (12 such claims, 41 of the 91 points banked
in that game). The fix (`vision/turn_order.py`): who laid each tile is inferred over the
whole sequence, with the colour of the meeple placed on a tile as evidence, and a meeple
keeps its sighting count across gaps.

After H the measure became the move log (see the top of this file), and the tracker
learned to count a tile it cannot read as a turn, to date a move by when its cell stopped
showing cloth, and to check the saved board after a move. Game I, never touched before,
then came out at 66 of 71 whole moves, every tile it read right, and every placer right
although the first player was passed in wrong on purpose. It is an easier game than G
and H: the board was never moved and never reached the broadcast's graphics.

What still fails on I: four of the five wrong moves are meeples. A blue knight, first
read correctly, was turned into a farmer nine seconds later by the standing / lying
reading; a blue farmer was put on the city because its first sighting was at another spot
on the tile than where the key has it, and the later sighting was ignored (the turn
already had its meeple); another blue farmer was never seen; and one instant claim was
not inferred. The final score is very sensitive
to these: correcting the five moves in the run's log and replaying it gives 107–96, the
true result; the one farmer read as a knight alone is worth 18 points.

Why blue meeples were read worse than yellow ones was measured afterwards on games G and H
(982 looks at the key's meeples, the detector's steps replayed one by one). The blue colour
test was too tight for a shaded figure: it kept 54 % (G) and 69 % (H) of the figure's
pixels, losing the lit top, which is brighter and bluer than the rim; what was left was a
broken ring that the morphological opening broke up, so the blob came out at 0.015–0.03 of
a tile, under the 0.035 minimum. Yellow is tested on hue, which shading does not move.
Widening the blue tolerance from 14 to 20 keeps 85 % and 92 %, and blobs measure
0.055–0.099. With it (and pose looks of a figure's first three seconds no longer used)
G goes from 63 to 64 whole moves and H from 61 to 63, and the meeples right at the end of
H from 8 to 12 of 14. On the games not used for this — A, B, C, D, E and I — nothing
changed, for better or worse: game I's three blue errors are all still there.

Game H's turn list was corrected once, after the tracker reported a blue knight at turn 12
that the key did not have: the frames show it standing from 466 s until turn 20 completes
its city, and the key had explained those four points as an unseen instant claim. The
original is kept as `data/gt/wc2026_h_turns_v1.json`. Under the corrected key every H
result is two moves higher than under the original (the first unseen run: 46 with the
original key).

Game B's score error went up from 1.2 to 5.3 with the newer tracker (5.5 now): it now sees a real
blue knight in a city where yellow's second knight stands beside the yellow name banner
and is not seen, so the city is scored as a tie.

Switching the trained per-tile detector on (`--det gate,locate,snap`) changes none of
these whole-game numbers, on the development games or on I.

`python -m vision.compare_turns RUN TURNS [FINAL]` scores a run turn by turn against
`data/gt/*_turns.json`.

To re-run every development game after a change, and the board-move regression cases:

```bash
scripts/run_dev_games.sh mytag        # writes data/runs/<game>_mytag.{json,log}; DET=gate,locate,snap adds the detector,
                                      # CLOCK=placer reads the chess clock (see below)
```

```bash
scripts/run_shift_tests.sh mytag
```

`vision/shift_test.py` replays game A with the picture shifted, turned or cut at a chosen
moment, to check that the tracker notices and recovers:

```bash
.venv/bin/python -m vision.shift_test --help
```

Start a recorded game BEFORE its first move (`--start 560` for the bundled final: the first
tile goes down at 572 s). Joining later works for the board, but points scored earlier
cannot be recovered.

Meeples: by default a meeple that stands is taken to be on a monastery, road or city and
one lying down to be a farmer (`TrackerConfig.farmers_lie_down`). Turn it off for groups
that do not lay farmers down; position and the rules are then used alone.

The "now" column uses the chess clock as evidence for who laid each tile (see "The chess
clock" below). Without the clock and before the blue-meeple fix the numbers were 59 on G,
59 on H (corrected key) and 66 on I. Read as a whole game (`vision/decode_moves.py`,
below) the same runs give 64, 67 and 66.

## The trained tile classifier (optional)

`models/tile_cnn.pt` is a small CNN (198k parameters, ~2 ms per tile on CPU) that is
blended with template matching when the file exists and PyTorch is installed. Set
`CARC_CNN=0` (or pass `--no-cnn` to `run_video`) to switch it off; everything also runs
without PyTorch.

```bash
# 1. harvest labelled tile crops from a game the tracker follows correctly
.venv/bin/python -m vision.dataset data/footage/wc2026/final_4fps.mp4 --game wc2026_final \
    --start 365 --roi 640,0,1400,1010 --players blue,yellow --seats blue=north,yellow=south
# 2. train (synthetic only, real only, synthetic + real)
.venv/bin/python -m vision.train_cnn --train-game wc2026_final
# 3. score on a game that was never trained on, incl. the glare stress test
.venv/bin/python -m vision.eval_cnn crops
```

Results are in `data/runs/cnn_results.json`, figures in `docs/figures/`.

### A meeple on the shield spot (variants `syn_real_occ`, `syn_real_occ2`, not shipped)

On game B, 246 of the shipped model's 255 wrong crops are one tile: a city corner without a
shield (N) with a blue meeple standing exactly where its twin (M) has the blue shield.
`augment(..., occ=1 | 2)` replaces the old occluder with camera-like figures (standing
tops and lying figures in the six player colours) and, for shield-twin classes, puts half
of them on the shield spot; `occ=2` also puts figures on the strips that show the
neighbouring tiles. The label never changes, so a fully hidden shield teaches the net to
split its answer between the twins.

```bash
.venv/bin/python -u -m vision.train_cnn --train-game wc2026_final --variants syn_real_occ2 \
    --no-ship --report data/runs/cnn_train_occ2.json
.venv/bin/python -u -m vision.eval_games --variants syn_real,syn_real_occ2 --tag occ2
```

Wrong crops, template + CNN, on four games the classifier never trained on (7,460 /
137,885 / 135,151 / 147,173 crops):

| | B | G | H | I |
|---|---|---|---|---|
| shipped `syn_real`, weight 75 | 255 | 650 | 586 | 140 |
| `syn_real_occ2`, weight 250 (chosen on game A) | 10 | 470 | 121 | 116 |
| `syn_real_occ2`, weight 75 | 8 | 295 | 174 | 134 |

The tile on game B goes from 90 to 336 of 336 crops right. Read this with care: game B's
failure is what prompted the change, so B is no longer an unseen test for these variants;
a look at one tile of G prompted `occ=2`; each variant was trained once.

It is not shipped, because whole games do not get better with it (same runs as in "Tiles
beyond the play area", flag on):

| | B, tiles right of 72 | G, whole moves of 71 | H, whole moves of 71 |
|---|---|---|---|
| shipped `syn_real` | 72 | 66 | 68 |
| `syn_real_occ2`, weight 250 | 69 | 66 | 68 |
| `syn_real_occ2`, weight 75 | 71 | 65 (one tile wrong: M read as N) | 68 |

The tracker read no tile wrong on these games before, so there was nothing for the new
model to fix there, and two things got in its way: the tracker's cost thresholds are tuned
for a fusion weight of 75 (at 250, game B is declared over before its last hidden tiles
are filled in), and at 75 a shield that really is hidden under a meeple now leans towards
"no shield". Using it needs thresholds that do not depend on the fusion weight.

## The trained tile detector (optional)

`models/tile_det.pt` finds every face-up tile in one frame (centre, angle, size) without
a lattice: a CenterNet-style network in plain PyTorch, 0.98 M parameters, 0.1–0.26 s per
frame. Each detection is read by the tile classifier above, and tiles get their board
cells from the tiles next to them (`vision/det_grid.py`), so a board that is not on one
straight grid — tiles laid loosely, a part pushed out of line — is still mapped.

```bash
# 1. labelled frames from games the tracker reads correctly (labels = tiles that agree with the answer key)
.venv/bin/python -u -m vision.det_dataset --games a c d e g h
# 2. synthetic boards rendered from random legal games
.venv/bin/python -u -m vision.det_synth --n 1500
# 3. train (real | synth | both), then write the model
.venv/bin/python -u -m vision.det_train --sources both --total-iters 9000 --minutes 30
.venv/bin/python -u -m vision.det_train --sources both --finish
# 4. evaluate against the classical single-frame reader; picks the model on games G and B
.venv/bin/python -u -m vision.det_eval
# read one frame
.venv/bin/python -m vision.det_read data/footage/wc2026_r/game_h_4fps.mp4 --t 1500 --roi 650,0,1800,1010 --out det.jpg
```

Games are split whole: train A, C, D, E; model choice G (and B's pushed-board frames);
test H. Results are in `data/runs/det_results.json`, figures in `docs/figures/det_*`.

Reading the board from single frames, scored against the turn-by-turn keys (cells read
with the right type and rotation / cells read; the same / tiles on the table):

| game | frames | detector precision / recall | classical single-frame precision / recall |
|---|---|---|---|
| H | 195 | 99.7 % / 95.3 % (9 wrong, 11 phantom) | 84.4 % / 84.9 % (701 wrong, 433 phantom) |
| I | 188 | 99.9 % / 99.5 % (2 wrong, 5 phantom) | 98.4 % / 99.0 % (33 wrong, 86 phantom) |

Game I is the clean number: it was never used for training, model choice or debugging
(`scripts/det_frames_game_i.py` → `data/runs/det_frames_i.json`). H was looked at while the grid mapping was debugged, and
the first model version was scored on it before the second was trained. The training
labels are the classical reader's own readings where they agree with the answer keys.
The detector takes 0.17 s per frame, the classical single-frame read 2.4 s.

The tracker uses it only when asked (`run_video --det gate,locate,snap`): `gate` places a
tile only where the detector also sees one, `locate` re-finds a moved board, `snap` cuts
each tile's crop at its detected centre and angle instead of the lattice's.

## The whole game as 71 moves (`vision/decode_moves.py`)

The tracker's own log holds only what it saw as it happened; a move it did not see is
simply missing. `vision/decode_moves.py` reads a finished (or running) run and answers the
other question: who did what in every move. It solves the whole game at once under what
must be true, and marks what it deduced:

- there are never more moves than tiles on the table (one move is one tile; a finished
  game is the start tile and 71 moves);
- players alternate, and with a clock each stretch of one side running is one turn;
- the board grows connected, with matching edges;
- the box has 72 tiles with fixed counts, so the types of unread tiles are what is left;
- a meeple put on a tile in its own turn has the mover's colour, and one still standing
  on a feature its own tile completed must be on another feature.

```bash
.venv/bin/python -m vision.clock VIDEO --start S --end E --out clock.json        # optional
.venv/bin/python -m vision.decode_moves data/runs/RUN.json --clock clock.json --out moves.json --explain
.venv/bin/python -m vision.compare_turns moves.json data/gt/GAME_turns.json data/gt/GAME_final.json
```

Whole moves right of 71, on the runs of snapshot `n21` (H against its corrected key):

| Game | Tracker's log, no clock, before the blue-meeple fix | Tracker's log (`--clock placer`) | Decoded (with or without the clock) |
|---|---|---|---|
| G | 59 | 64 | 64 |
| H | 59 | 63 | 67 |
| I | 66 | 66 | 66 |

The player is right on all 71 moves of each game when decoded with the clock. G and H
were used to build the decoder; game I was never opened while it was built. Two things
did not go straight: the first version, built on G alone, scored 55 on H (worse than the
log) because a rule that held on G ("a move noticed out of sight and read later was laid
when it was noticed") did not hold on H; and its first meeple rules were thresholds on
blob size and duration that made up for blue figures the tracker could not see. Once the
tracker saw them, those rules produced two new errors on game I and were removed: the
decoder now overrides a meeple the tracker read only where a rule of the game makes that
reading impossible. That costs two moves it used to get right on the older runs (65, 67,
67). What it cannot do: say where a tile that was never read lies (it answers "unknown"
and lists the types that fit), and it inherits the tracker's meeple reading.

## The chess clock (optional)

Tournament games are played with a two-sided chess clock, and it is in the picture in all
eight test games. `vision/clock.py` reads it with ordinary image processing (no trained
model, no digit reading) and the tracker can use it as one more piece of evidence. Without
`--clock` nothing is read and a run is exactly what it was before.

```bash
# the clock alone: whose side runs, every switch, and a check against a turn list
.venv/bin/python -m vision.clock data/footage/wc2026_r/game_g_4fps.mp4 --start 200 --end 1960 \
    --out clock.json --turns data/gt/wc2026_g_turns.json
# a tracked game with the clock as evidence for who laid each tile (two players, --seats needed)
.venv/bin/python -m vision.run_video VIDEO --roi ... --players blue,yellow --seats blue=north,yellow=south --clock placer
```

How it is read:

- **The displays.** A lit LED segment is a bright blue pixel that stands out from its
  neighbourhood (a top-hat on the blue channel), which rejects the blue table cloth. The two
  displays are two equal, elongated blocks of such pixels lying end to end on a dark body.
- **Whose side runs.** The running display's last digits change once a second, so its image
  differs from the one a second earlier; a stopped display does not. A small white lamp
  beside the running display is the second cue. Neither display changing means a pause.
- **A hand over the clock** (skin-coloured pixels, or segments missing) holds the last state.
- **A clock that is pushed aside** is followed by template matching every ten seconds.

It costs under 1 ms per frame. Checked against the turn lists (71 moves a game), read
frame by frame as the tracker reads it:

| Game | Clock ran for the mover as the tile was laid | Exactly one switch after the move | None | Two or more |
|---|---|---|---|---|
| G | 70 | 69 | 2 | 0 |
| H | 71 | 71 | 0 | 0 |
| I | 69 | 69 | 2 | 0 |

G was used to build the reader; H and I were read once (69 and 68 moves with the mover's
clock running) and then used to fix one fault: under one minute the display changes to
seconds and tenths, the digit that changes each second moves to the middle, and the reader
took a running clock for a paused one. The numbers above are after that fix.

In these 213 moves no clock was pressed and pressed back within a turn. What does go wrong
is the opposite: one press that did not register (G), a clock paused while the board is
rebuilt (G), and no presses after the last tiles. So the clock is used as evidence and
never as a rule.

What the tracker does with it (`--clock placer`):

- `placer`. The side that was running 1.5 s before a tile was first read is
  evidence, with weight 0.9, for who laid it, and goes into `vision/turn_order.py` beside
  the alternation of turns and the meeple colours. It changes no timing, so the board and
  the meeples read are the same as without it.

Two more uses were tried and taken out of the code again (kept locally under `archive/`):

- `commit`. A move is over when the placer's clock stops and the other one starts; while the
  placer's clock still runs, "hands off for 8 s" and "calm for 30 s" wait.
- `gate`. A next tile is not placed while the previous placer's clock still runs, for at
  most 10 s.

Whole moves right of 71 (tile, cell, rotation, player, meeple decision), measured with the
first version of the reader on snapshot `n18` (H against its corrected key):

| Game | No clock | `placer` | `placer,commit,gate` |
|---|---|---|---|
| G (used to build it) | 59 | 63 | 63 |
| H (test) | 59 | 61 | 59 |
| I (test) | 66 | 66 | 66 |

- `placer` fixes the moves that were wrong only because of who laid them: all four on G, and
  on H four are put right and two that were right go wrong. On game B, which has no turn
  list, nine tiles change player; all nine were checked by eye (the hand comes from the
  north seat) and are right with the clock. Games A, C, D, E and I do not change at all.
- `commit` and `gate` do what they were meant to only in part: tiles declared laid and then
  taken back fall from 11 to 7 over the eight games. But declaring moves over sooner
  disturbs other parts: game B loses three tiles (the end of the game is called two seconds
  earlier, before three tiles that were read late), two blue meeples on H are read as
  farmers, and game D's final score moves 6 points further off. That is why they were
  taken out.

Limits: one clock model in one room, thresholds chosen on game G; `--clock` needs two
players and `--seats`; the tracker results in the table above were measured before the
reader learned the last-minute display and before it found the clock ahead of the first
move (it used to miss the first two tiles of game G); saving and resuming with the clock on
is tested only on the saved data (a unit test), not on a whole game.

## Where things are

| Path | What |
|---|---|
| `carcassonne/tiles.json` | The 24 tile types: edges, features, shields, counts |
| `carcassonne/engine.py` | Rules: placement, scoring, majorities, farmers, bag, replay/correction |
| `carcassonne/narrate.py` | Event wording and narrator talking points (the place to translate) |
| `vision/grid.py` | Table colour, tile lattice, which cells are occupied |
| `vision/classify.py`, `edges.py` | Which tile is in a cell: template match + edge reading + shield detector |
| `vision/solve.py` | Rules as error correction (edges must match, bag counts) |
| `vision/meeples.py`, `features.py` | Meeple detection and which feature a meeple claims |
| `vision/dataset.py`, `augment.py`, `cnn_model.py`, `train_cnn.py`, `eval_cnn.py`, `eval_games.py` | Harvest crops, train and evaluate the CNN; `eval_games` scores variants crop by crop on other games |
| `vision/det_*.py` | The trained per-tile detector: dataset, synthetic boards, model, training, grid mapping, evaluation, tracker API |
| `vision/compare_run.py`, `compare_scores.py`, `compare_turns.py` | Score a tracked game against the real board, the broadcast's scores, and a turn-by-turn answer key |
| `vision/compare_meeples.py`, `compare_pose.py` | Meeples at the end of a game, and standing / lying readings, against answers checked by eye |
| `vision/eval_board_at.py`, `eval_gt_board.py`, `eval_sheets.py` | Helpers for making and checking answer keys: the board at a given time, a proposed final board, contact sheets |
| `vision/tracker.py` | Video → engine calls: settings, the frame loop, the move log, save / resume |
| `vision/tracking/` | The tracker's parts: `board.py` (lattice, table colour, hands), `relocate.py` (board moved), `tiles.py` (read, place, take back), `meeples.py`, `turns.py` (turn end, scoring, who laid each tile, chess clock) |
| `vision/turn_order.py` | Who laid each tile, inferred over the whole sequence (Viterbi) |
| `vision/decode_moves.py` | The whole game as 71 moves: who did what, deduced under the rules from a run (and the clock) |
| `vision/clock.py` | Reads a two-player chess clock beside the board: whose side runs, every switch |
| `server/app.py` | FastAPI + WebSocket; `sim`, `video`, `camera` modes |
| `web/` | Dashboard (no build step) |
| `scripts/` | Re-run the development games and the board-move cases; the table-cloth and new-table experiments |
| `tests/` | Unit tests: rules engine, turn order, chess clock, move decoder, meeple colours |

## Data

None of the folders below is in this repository: footage and tile art are not ours to
publish, and the rest is large or derived from them. `docs/` (slides, figures, demo clips,
`STATE_CONTRACT.md`) is also kept local.

No public labelled dataset of photographed Carcassonne tiles exists, so:

- `data/reference/` — reference tile art (2014 and 2021 editions) used as templates.
  Publisher artwork, here for local recognition only: do not redistribute.
- `data/footage/` — test footage (20th World Championship 2026, top-down, eight games).
  Broadcast footage for local evaluation only: do not redistribute.
- `data/gt/` — hand-made answer keys per game: final board, scores over time, meeples at
  the end, and for games G, H and I every turn (`*_turns.json`).
- `data/det/` — frames and labels for the tile detector (real games and synthetic boards).
- `data/snapshots/` — frozen copies of the code each reported run was made with. `n17` is `n16` with unused
  code removed (all eight games give the same output as before); `n18` adds the chess clock and gives the
  same output as `n17` when `--clock` is not used (checked on game G); `n21`, the current one, adds the
  blue-meeple fix, the clock reader that starts before the first move, and the whole-game decoder (its
  tracker is the one the eight games were last run with, as `n20`).
- `data/tiles/` — tile crops harvested for training (final) and testing (semi-final).
