# Using the tracker

[← Back to the README](../README.md)

## Options

In `video` and `camera` modes the server also takes the tracker options of
`vision.run_video`: `--det gate,locate,snap` (the trained tile detector), `--clock placer`
(the chess clock), `--save DIR` and `--resume DIR` (saved games), `--no-cnn`.

- `--players` meeple colours in seating order (`red blue yellow green black pink`). Who
  moves first is worked out from the first meeples placed.
- `--roi` the play area in camera pixels (`x0,y0,x1,y1`). Keep score boards, tile stacks
  and boxes outside it.
- `--read-past-roi N` also read tiles laid up to N tile widths beyond the play area (off by
  default; 1 was tested, see "Tiles beyond the play area").
- `--read-partial SHARE` with `--read-past-roi`: also read a tile there that is only partly
  shown (cut by the picture edge or a broadcast graphic) from its visible part, if at least
  SHARE of it shows (off by default; 0.4 was tested, see "Partly visible tiles").
- `--meeple-cnn` read whether a yellow meeple stands or lies with the trained pose CNN
  instead of its silhouette (off by default; see [models.md](models.md)).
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

![Tiles laid outside the play area in games G, H and I](img/edge_tiles.jpg)

*Yellow frame: the play area (`--roi`). Red: tiles laid outside it, labelled with their turn.*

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
visible is not read without `--read-partial` (below). On H one meeple (turn 54) is now read on the field instead of the
road, and one that was wrong (turn 41) is right. The meeple on G's last tile, now read, is
not found. The cost limit of 450 was set on G and H (correct reads cost 191-426 there,
refused ones 566 and more; I's one read cost 402). Games A and C were not run.

### Partly visible tiles (`--read-partial`, with `--read-past-roi`)

A cell beyond the play area that the picture shows only in part, cut by the edge of the
picture or partly under a broadcast graphic, is read from its visible part:

- **Hidden pixels** are those outside the picture, and those that have never changed since
  the first look and are not cloth-coloured now. A graphic laid over the video never
  changes; the cloth under a tile laid since did. Nothing is set per broadcast.
- The cell must show at least SHARE of itself (0.4 was used) and may reach one tile width
  further than `--read-past-roi`, since its hidden part lies out of the picture.
- It is matched against the templates over its visible pixels only
  (`TileClassifier.masked_costs`). The edge reader, the shield detector, the CNN and the
  detector gate look at the whole crop, so they are left out for such a cell.
- It is taken only if, on top of the rules of the section above, the best tile the rules
  allow beats the second-best one by at least 60 (`partial_margin`). Otherwise the cell
  stays unread.
- A tile read in part a moment after its cell was last seen bare goes into the move list at
  that moment, ahead of a tile read elsewhere in between.

Measured with `--clock placer --det gate,locate,snap --read-past-roi 1`, before -> after
adding `--read-partial 0.4`:

| Game | Tiles read (of 72) | Tiles read wrong | Whole moves, decoded (of 71) |
|---|---|---|---|
| G | 70 -> 72 | 0 -> 0 | 66 -> 66 |
| H | 70 -> 72 | 0 -> 0 | 68 -> 68 |
| I | 72 -> 72 | 0 -> 0 | 67 -> 67 |
| B | 72 -> 72 | 0 -> 0 | no turn list |
| D | 72 -> 72 | 0 -> 0 | no turn list |

The four tiles gained (G turns 64 and 66, H turns 53 and 70) show 51 to 70 % of themselves.
Whole moves do not go up, because three of those moves are still wrong on the meeple: on G
turn 64 the figure lies below the edge of the picture, on H turn 70 half of it is under the
name banner, and on G turn 66 a blue meeple is reported on the part under a graphic where
there is none.

Limits: the share of 0.4 and the margin of 60 were set on G and H, and no other game has a
partly visible tile to test them on (I has none), so these are not held-out numbers. On B
the run changes in other ways too (the board is lost 4 times instead of 62); the final
board is right either way and the cause was not looked into.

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
