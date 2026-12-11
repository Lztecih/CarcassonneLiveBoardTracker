# The trained models

[← Back to the README](../README.md)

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

![Training crops and their augmentations](img/augment.jpg)

*Top two rows: one camera crop and its augmentations. Third row: crops rendered from tile art. Bottom row: the glare stress test.*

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

It is not shipped, because whole games do not get better with it (same runs as in
[Tiles beyond the play area](usage.md), flag on):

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

| Detector output: one peak per tile | Tiles found, cut out and read |
|---|---|
| ![Detector heat map](img/step2_detector.jpg) | ![Tiles found](img/step3_tiles.jpg) |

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
#    and wider ones: both arts, white / grey / black / wooden tables, shadows, low-bitrate softness
.venv/bin/python -u -m vision.det_synth --n 3000 --wide --out synth2 --seed 50000
# 3. train (real | synth | both), then write the model
.venv/bin/python -u -m vision.det_train --sources both --total-iters 9000 --minutes 30
.venv/bin/python -u -m vision.det_train --sources both --finish
#    the live model: that one trained on from its own weights with the wider boards too
.venv/bin/python -u -m vision.det_train --sources both --synth synth synth2 --tag _v4 \
    --init models/variants/tile_det_both_v2.pt --lr 5e-4 --total-iters 4000
.venv/bin/python -u -m vision.det_train --sources both --tag _v4 --finish --keep last   # its last step
#    (not the step best on game G alone: the last confirms the old games' tiles as the old model does)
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
(its tile readings are in `data/runs/det_frames_i.json`). H was looked at while the grid mapping was debugged, and
the first model version was scored on it before the second was trained. The training
labels are the classical reader's own readings where they agree with the answer keys.
The detector takes 0.17 s per frame, the classical single-frame read 2.4 s.

The table is the model as first trained. The live one has since been trained on for game K
(white table, 2014 art), from its own weights, with 3000 wider synthetic boards added (step 3
above; [usage.md](usage.md), "Another camera and table"). It finds 69 of K's 71 tiles where the
first found 34, and on G and H it scores as before (`det_eval --quick`: board precision /
recall G 99.7 / 95.5 %, first 99.7 / 95.8 %; H 99.7 / 95.5 %, the same).

The tracker uses it only when asked (`run_video --det gate,locate,snap`): `gate` places a
tile only where the detector also sees one, `locate` re-finds a moved board, `snap` cuts
each tile's crop at its detected centre and angle instead of the lattice's.

## The meeple pose CNN (optional, yellow meeples only)

Whether a meeple stands or lies decides what it claims (lying = farmer). `models/meeple_cnn.pt`
reads that from a crop round the figure: three conv blocks, 51.6k parameters, input the middle
40 px of a patch at 48 px per tile, output P(lying). The colour detector still finds the figures;
with `--meeple-cnn` the net replaces the silhouette test for **yellow** meeples. It is off by
default, and blue meeples always keep the silhouette test (see below).

```bash
# 1. crops of the figures in the answer keys, labelled standing / lying (game I is refused)
.venv/bin/python -m vision.build_meeple_set data/meeple_pose a,b,c,d,e,f,g,h
# 2. train on five games; G, H and E are held out to validate
.venv/bin/python -m vision.train_meeple_cnn --train a,b,c,d,f --val g,h,e --out models/meeple_cnn.pt
# 3. use it
.venv/bin/python -m vision.run_video VIDEO ... --meeple-cnn
```

Whole moves right of 71, decoded, with `--clock placer --det gate,locate,snap`:

| | Game G | Game H | Game I |
|---|---|---|---|
| silhouette test | 64 | 67 | 66 |
| `--meeple-cnn` | 64 | 68 | 66 |
| `--read-past-roi 1` | 66 | 68 | 67 |
| `--read-past-roi 1 --meeple-cnn` | 66 | 68 | 67 |

So it gains one move on H, and nothing once tiles beyond the play area are read: the move it
fixes (H, turn 41) comes out right there anyway. G and H were looked at while it was built;
game I was run once for each row.

### Why not blue

Blue is where the meeple errors are: of the 9 wrong meeple decisions on G, H and I, 7 are blue,
and all 5 with the meeple on the wrong feature. The net does not fix that. Leave-one-game-out
over games A to H (train on seven, judge the figures of the eighth; a figure is called lying
above a median P(lying) of 0.7, standing below 0.3, unsure in between), for the 24 blue figures
of G and H:

| | Right | Unsure | Wrong |
|---|---|---|---|
| silhouette test (in use) | 11 | 13 | 0 |
| v0: the shipped recipe | 17 | 1 | 6 |
| v1: more real figures (58 blue figures became 90) | 18 | 1 | 5 |
| v2: v1 + yellow lying figures recoloured blue | 19 | 2 | 3 |
| v3: v1 + the figure's place in the picture as an input | 18 | 0 | 6 |
| v4: v1 at 64 px per tile | 20 | 0 | 4 |

An unsure figure falls back on where it stands, which is mostly right; a confidently wrong one
overrides that. Three blue figures (G turn 42, H turns 26 and 64) are wrong in every variant: at
about 60 px per tile they look like the other pose from above. The added figures do help
elsewhere (blue lying figures right over all eight games: 14 of 22 with v0, 20 of 22 with v1),
so better pictures of blue figures, not more of the same, are what is missing.

```bash
.venv/bin/python -m vision.build_meeple_set data/meeple_pose a,b,c,d,e,f,g,h \
    --max-crops 80 --store-side 64 --harvest --seams --window 900 --prefix set2
```
