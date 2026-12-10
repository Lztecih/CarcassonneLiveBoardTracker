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
- `--meeple-fixes` with `--read-partial`: look for meeples on the visible part of a partly
  shown tile, compare every tile with the art of its current label, and take in the
  washed-out face of a side-lit yellow figure (off by default; see "Meeples that were
  never seen").
- `--feature-fixes` which feature a meeple claims: never one that already holds a meeple,
  and a pose that could not be read when the feature was decided is read again later (off
  by default; see "Which feature a meeple claims").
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
not found (it is with `--meeple-fixes`, below). The cost limit of 450 was set on G and H (correct reads cost 191-426 there,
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
there is none. The next section deals with the last two.

Limits: the share of 0.4 and the margin of 60 were set on G and H, and no other game has a
partly visible tile to test them on (I has none), so these are not held-out numbers. On B
the run changes in other ways too (the board is lost 4 times instead of 62); the final
board is right either way and the cause was not looked into.

### Meeples that were never seen (`--meeple-fixes`, with `--read-partial`)

Four meeples of games G, H and I were never reported at all, and one was reported where
there is none. The causes were found on the footage, and the option changes four things:

- **Each tile is compared with the art of its current label, lined up afresh on every
  look** (`TileClassifier.align`). Before, the shift and the template remembered from the
  first reading were used for the rest of the game, even after the tile's label had been
  corrected. A tile that disagrees strongly with "its" art over more than 40 % of its face
  is taken to be under an arm and not searched, so a figure on such a tile was dropped on
  every look.
- **A tile the picture shows only in part is judged on its visible part.** The arm test and
  the "differs from its art" gate count visible pixels only, and a hidden pixel can never be
  a meeple pixel. Hidden means the same as in the section above.
- **A tile cut by the edge of the picture gets the "differs" gate on the part that shows.**
  Such a tile used to have no gate, so yellow print or lettering on it could pass as a figure.
- **Yellow gets a second chance.** A yellow figure lit from one side shows one face washed
  out and the other in shadow, and the strict colour test keeps only the strip between them.
  Pale yellow pixels (hue 25 to 38, S over 100, L over 200) within 0.07 tile of a core of
  proper yellow now join the blob. The grown blob must reach yellow's usual 0.05 of a tile
  and hold at least 0.015 of proper yellow.

Whatever the option, a candidate meeple that is let go is now logged as a `meeple_drop`
event with the reason (`tile unlike its art`, `not seen again`, `a neighbour's meeple`,
`eighth meeple`), once per cell, colour and reason: 7 to 18 a game. `vision.decode_moves`
ignores it. With the option off, a run of game G is otherwise the same event for event.

Measured with `--clock placer --det gate,locate,snap --read-past-roi 1 --read-partial 0.4`,
before -> after adding `--meeple-fixes`. The final score is the live tracker's, yellow-blue:

| Game | Tiles read (of 72), wrong | Whole moves, decoded (of 71) | Final score (true) |
|---|---|---|---|
| G | 72, 0 -> 72, 0 | 66 -> 67 | 74-90 -> 75-90 (75-104) |
| H | 72, 0 -> 72, 0 | 68 -> 70 | 121-72 -> 121-77 (123-79) |
| I | 72, 0 -> 72, 0 | 67 -> 69 | 121-80 -> 103-92 (107-96) |
| B | 72, 0 -> 72, 0 | no turn list | 103-95 -> 103-95 (99-83) |
| D | 72, 0 -> 72, 0 | no turn list | 111-79 -> 117-79 (111-84) |

Meeples that stay on the board, G, H and I together (37 of each colour in the keys):

| | Right | Wrong feature | Not found | Extra |
|---|---|---|---|---|
| Blue, before -> after | 29 -> 33 | 5 -> 3 | 3 -> 1 | 1 -> 1 (*) |
| Yellow, before -> after | 36 -> 37 | 0 -> 0 | 1 -> 0 | 0 -> 0 |

(*) Before, a figure reported where there is none. After, no figure, but a claim made on the
spot is assumed that never happened (G turn 66, below).

What changed, move by move:

- **I turn 54, blue farmer, now found.** Its tile had been read in the wrong rotation and
  was corrected only near the end of the game; until then more than 40 % of it disagreed
  with the art it was compared with, and after the correction it was still compared with
  the old art. The farmer is logged when the tile is corrected (1877.5 s; it was placed at
  about 1640 s) and goes into turn 54, so on a live screen it shows up four minutes late.
- **H turn 70, blue farmer, now found.** The bottom third of its tile lies under the name
  banner, which made the whole tile look like one under an arm.
- **G turn 71, yellow thief, now found** by the second chance: its strict blob stayed just
  under yellow's minimum of 0.05 of a tile.
- **G turn 66, the extra meeple is gone.** It was the yellow lettering of a broadcast
  graphic on a tile cut by the picture edge. The move is still wrong: the city finished
  there very likely belongs to the knight of turn 64, which lies below the edge of the
  picture and is never seen, so the tracker assumes a claim made on the spot.
- **H turn 54 and I turn 22**, blue meeples that were put on the wrong feature, are right.
  H turn 54 is a narrow case (the fresh line-up moves the figure by 0.02 of a tile); I turn
  22 was not looked into.

Seven moves are still wrong: three blue meeples on the wrong feature (G 42, H 64, I 4), the
unseen knight of G (turns 64 and 66), and two claims made and taken back on the spot (G 54,
I 55). G 42 and H 64 are right with `--feature-fixes` (next section).

Limits:

- The thresholds were set on G and H and on figure crops of games A to H. Game I was run
  once at the end, but the fault behind its turn 54 was tracked down on that game, so that
  move is not a held-out result.
- On B and D the same meeples are found on the same features, some of them earlier. On D
  yellow's final score moves away from the true one, 111 to 117: a yellow knight that used
  to be lost early is now kept until its city is finished, as the footage shows it was, and
  scores 6. So the old 111 seems to have been right by two errors cancelling; the other
  one was not found (D has no turn list).
- The meeple step still places a figure by the lattice cell and a small shift, not by the
  tile detector's box. Measured on G and H the two are 0.04 of a tile apart at the figure
  (0.07 at most), and using the detector's box left the position errors as they were
  (median 0.06 of a tile, three figures over 0.2), so the box was not brought in.

### Which feature a meeple claims (`--feature-fixes`)

Three blue meeples were found but put on the wrong feature. Two of them are on G and H, the
games used to build the system, and were looked at on the footage:

- **G turn 42.** A farmer is laid beside a city that the same player's knight already
  holds; the tile finishes that city. 58 % of the figure shows over the city, so it was
  read as a second knight there, scored with the city and taken off the board at once.
  The engine knew the city was occupied, but that only raised the bar a little.
- **H turn 64.** A knight stands on the tile's strip of field, half over the edge of the
  board. Where it stands says farmer; only the pose says knight, and the pose could not be
  read: the outline of a figure hanging over the edge of the board is cut there, and a
  feature is decided for good about 3 s after the figure appears. On G and H 15 of 25 blue
  figures had no pose at that moment (2 of 24 yellow ones).

The option changes two things:

- **An occupied feature cannot be claimed**, as the rules say, when the tile has another
  feature that can. It applies to a meeple seen in the turn in progress and to every
  re-decision, both judged on the board as it was before the meeple came. In games G, H, B
  and D the old rule had put a meeple on an occupied feature twice: G turn 42, and a yellow
  sighting in game D that was dropped 16 s later.
- **A pose that was missing at the decision is read later.** Once 24 looks can be read,
  they are pooled, and if they say "standing" the feature is decided again, once, on the
  figure's outline from the first decision. A late "lying" is logged (`pose` event with
  `late`) and changes nothing.

Measured with `--clock placer --det gate,locate,snap --read-past-roi 1 --read-partial 0.4
--meeple-fixes`, before -> after adding `--feature-fixes`. The final score is the live
tracker's, yellow-blue:

| Game | Tiles read (of 72), wrong | Whole moves, decoded (of 71) | Final score (true) |
|---|---|---|---|
| G | 72, 0 -> 72, 0 | 67 -> 68 | 75-90 -> 75-102 (75-104) |
| H | 72, 0 -> 72, 0 | 70 -> 71 | 121-77 -> 121-79 (123-79) |
| I | 72, 0 -> 72, 0 | 69 -> 69 | 103-92 -> 103-92 (107-96) |
| B | 72, 0 -> 72, 0 | no turn list | 103-95 -> 103-95 (99-83) |
| D | 72, 0 -> 72, 0 | no turn list | 117-79 -> 117-79 (111-84) |

Meeples that stay on the board, G, H and I together (37 of each colour in the keys):

| | Right | Wrong feature | Not found | Extra |
|---|---|---|---|---|
| Blue, before -> after | 33 -> 35 | 3 -> 1 | 1 -> 1 | 1 -> 1 |
| Yellow, before -> after | 37 -> 37 | 0 -> 0 | 0 -> 0 | 0 -> 0 |

- **G turn 42** is a farmer from the first look, by the rule. It stays to the end and
  scores 12, which takes blue's final score from 90 to 102 (true 104).
- **H turn 64** becomes a knight at 1756.5 s, 48 s after it was put down, when a tile laid
  next to it makes its outline whole. H then has all 71 moves right.
- **Game I, kept out of tuning and run once: nothing changes**, 69 of 71. Its blue meeple
  on the wrong feature (turn 4, a knight read as a farmer) got no late reading.
- **B and D: nothing changes** but the logged late readings (8 and 3); the engine logs are
  the same entry for entry. With the option off, game G is the same event for event.

How good the late readings are, which is why only "standing" counts:

| Late reading | G, H, I (turn lists) | B, D |
|---|---|---|
| standing | 10: 9 right, 1 wrong | 6, none changed a feature |
| lying | 1: wrong | 2: both wrong |
| unsure (changes nothing) | 6 | 3 |

- The three late "lying" readings (-0.084 to -0.089, with the mark at -0.09) were all of
  knights: one by the key of game I, two picked up when their city was finished (B 1304 s,
  D 397 s). A first version acted on them; on B and D the tracker put both back when the
  cities were finished, and the final scores did not move, but they were wrong for
  minutes. So a late "lying" no longer counts.
- The wrong late "standing" is a farmer of game I (turn 22, -0.142, the mark is -0.13). It
  changed nothing because the only other feature of its tile, a city, already held a
  meeple, so the first rule kept it on the field. On a tile with a free road or city it
  would have turned a right farmer into a thief or knight.

Five moves are still wrong: the blue knight of I turn 4, the unseen knight of G (turns 64
and 66), and two claims made and taken back on the spot (G 54, I 55).

Limits:

- Both faults were found on G and H and both gains are on G and H. The held-out game did
  not move, so there is no held-out evidence yet that the option helps.
- The late reading uses the same outline test and the same two marks as the first one, and
  it is wrong more often than the "0 of 24" measured on settled blue figures of G and H
  would suggest: 4 wrong of 13 clear late readings where the truth is known or can be told
  from a figure being picked up. These are the figures that could not be read at first.
- A figure near the top or bottom of the picture is never read for its pose, early or late
  (G turn 42 is one; the rule decided it).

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
