# Using the tracker

[← Back to the README](../README.md)

## Options

In `video` and `camera` modes the server also takes the tracker options of
`vision.run_video`: `--det gate,locate,snap` (the trained tile detector), `--clock placer`
(the chess clock), `--save DIR` and `--resume DIR` (saved games), `--no-cnn`.

- `--players` meeple colours in seating order (`red blue yellow green black pink`). Who
  moves first is worked out from the first meeples placed.
- `--figure-colour PLAYER=L,a,b` the colour of one player's figures on this footage (OpenCV
  8-bit Lab), where another camera or another copy of the game shows them otherwise than the
  built-in colours: `yellow=143,127,186` on game K. Not needed as a rule: with `--meeple-fixes`
  a colour that finds none of its player's figures is measured on the footage (K: 147,127,189
  at 222 s), but figures put down before then are booked late. `python -m vision.meeples VIDEO
  --at SECONDS --xy X,Y` prints it for a figure in a frame (see "Another camera").
- `--roi` the play area in camera pixels (`x0,y0,x1,y1`). Keep score boards, tile stacks
  and boxes outside it, and stop it short of anything a broadcast lays over the picture
  (bars, banners, panels). A tile under a graphic outside the play area is read from the
  part that shows (`--read-past-roi 1 --read-partial 0.4`); inside it, the tile is read
  late and its meeple can be lost (game B, see [results.md](results.md)).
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
- `--meeple-det-box` measure a tile's meeples in the tile detector's box of that tile (its
  centre and turn) instead of the lattice cell, and refuse a blue blob that lies mostly
  beside its tile (off by default; see "Meeples measured on the tile itself").
- `--refuse-orange-figures` never place a yellow figure that is as orange as the flat discs
  a broadcast draws over the board (off by default; see "Drawn graphics are not meeples").
- `--claim-fixes` a claim made and taken back on the spot is also worked out for a tile
  that was read late, is kept when the order of play is re-decided elsewhere, and is
  judged again when a tile is re-labelled after its turn (off by default; see "Claims made
  and taken back on the spot").
- `--score-track` a rough box round the players' own score track (`x0,y0,x1,y1`). A game
  joined in progress then starts from the points the track shows, and a claim that was
  assumed but never booked there is taken back (off by default; see "The players' score
  track").
- `--meeple-cnn` read whether a yellow meeple stands or lies with the trained pose CNN
  instead of its silhouette (off by default; see [models.md](models.md)).
- `--seats` which side of the picture each player sits on; used for the "hand came
  from" hint.

## The screen

- **Stage** (default when a camera is present): the camera, straightened onto the grid,
  beside what the system read, at the same cell size, plus a side panel with the 24 tile
  types left in the bag, scores as `banked (projected)` and meeples in hand. A `?` flag
  marks tiles the system is unsure of. Pointing at a tile outlines it on the camera where
  the tile lies in the picture, not on its grid cell: with `--meeple-det-box` the outline
  is the tile detector's box, without it the cell moved by the fit to the art. `G` toggles
  the grid on the camera, and with it every tile's square (orange: the detector's box,
  white: the moved grid cell).
  The newest tile is drawn with a dashed outline and a TENTATIVE tag until its turn is
  really over (players often try a spot and move the tile); points it would score show as
  `+N pending` next to the player's score and are banked when it is confirmed. A banner
  appears while the board cannot be found (someone is moving it, or the camera is covered).
- **Moves**: one row per turn — player, tile, cell, meeple and feature, points. A meeple
  the system inferred but never saw is drawn dashed and tagged "unseen"; a tile laid where
  the camera cannot read it is a "?" row (and a "?" cell on the board) until it can be
  read. When the board is moved, a separator says how many of the saved tiles were
  confirmed in the new place. Click a row to highlight its cell.
- `S` (or the button) hides every score and leaves the meeple counts. A game joined in
  progress starts with the scores hidden (see "Joining a game in progress").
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
was checked in software only: the cloth pixels of 20 real frames of game I were replaced by a pattern. Share of cells read right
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

### Joining a game in progress

The tool anchors on the start tile and reads whatever else lies on the table when it first
finds the board. In game J the broadcast came to the table three moves in: the three tiles
were read at once, all right.

- **The move list** shows those tiles as moves tagged "before the camera" (flag
  `before_camera`). Who laid each one is worked out from the turn order and from the colour
  of a meeple standing on it. The order among tiles that were already down is not known, so
  the player can be wrong for them (right for all three on J).
- **A meeple still standing** on one of them is found and booked like any other (J move 3).
- **A meeple placed and taken back** in one of those turns cannot be seen, and no claim is
  assumed for a turn nobody watched. J's first move was such a claim, 4 points.
- **Without the score track the scores are not totals.** The state carries
  `meta.joined_after` (the number of moves not watched, 0 for a game watched from its start
  tile). The screen then hides the score numbers and says "no total: joined after 3
  moves". `S` brings them back as `+58`, labelled "since move 4", and the card at the end
  of the game names no winner. `run_video` prints the same note under its final scores.
- **With `--score-track` the game starts from what the players have booked themselves**,
  see the next section. The scores are totals again and the screen shows them as usual.

### The players' score track (`--score-track`)

Players book their points on a printed track beside the board, one marker meeple each.
`--score-track x0,y0,x1,y1` is a rough box round that card in camera pixels, like
`--clock-roi`. The card is found inside the box by its colours, its four quarter turns are
told apart by the print (every fifth square is dark), and each marker is read as the
square it stands on. A marker lying flat counts 50 more, the habit at these tables. A
frame with a hand over the card, or a marker between two squares, gives no reading
rather than a guess. One read takes about 5 ms and is made once a second
(`vision/scoretrack.py`).

**First use: the starting score of a game joined in progress.** At the first
quiet moment after the join (both markers unchanged for 3 s, no claim still to be decided,
nothing banked in the last 10 s, because a marker is moved a few seconds after the
points fall) the points on the track minus the points the tracker has banked itself are
what was scored before the camera came (`meta.score_base`, timeline `score_base`).

- Where the board explains those points in exactly one way, they become claims in the
  turns nobody watched, so the move list has them. Only a city or road that was complete
  with nobody on it and whose last tile is known is considered: all its tiles but one
  are the start tile. J: the track stood at yellow 4, blue 0, and the one such feature is
  the 4-point city closed by the tile at (0,-1), laid by yellow. Move 1 gets yellow's
  claim.
- Otherwise the points are carried into the scores without a move to hang them on.
- A track that shows less than the tracker has banked is not believed yet.

**Second use: checking the assumed claims while the game runs.** A claim made and taken
back on the spot is assumed, never seen ("Claims made and taken back on the spot"). The
track says whether the players booked it. At every quiet moment both markers are compared
with the scores the tracker has banked, modulo 50: a marker lying flat means 50 more, and
that pose is not read reliably.

- They agree: every claim made so far is booked.
- One player lacks exactly the points of the one assumed claim made since they last
  agreed, and still does 90 s after that claim was made: the claim is taken back (timeline
  `claim_withdrawn`, "not booked on the score track"). Its move is tagged "claim not
  booked" on the screen (flag `claim_not_booked`) and gets no claim again.
- If that marker moves after all, the claim is restored after the same wait.
- Any other difference that stands 180 s is accepted, and the comparison goes on from it
  (timeline `track_differs`).

Why 90 s: how long a marker takes to show new points, measured on the games with a
turn-by-turn key (from the turn to the new value standing 3 s; H's blue marker is left
out, its card is lost for minutes). Each row is a game and a marker.

| game, marker | score changes shown | median | latest |
|---|---|---|---|
| G blue / yellow | 9 / 6 | 8 s / 6 s | 9 s / 10 s |
| H yellow | 9 | 8 s | 12 s |
| I blue / yellow | 8 / 12 | 8.5 s / 7 s | 63 s / 28 s |
| J blue / yellow | 5 / 11 | 7 s / 7 s | 10 s / 44 s |

All nine games were replayed with the option:

- **B: one claim taken back, rightly.** At 1809 s a 4-point city was assumed claimed for
  the tile at (1,9), credited to blue and, when the order of play was re-decided 70 s
  later, to yellow. Neither marker moved for it. It was taken back at 1899 s, and the
  final score went from 103–83 to 99–83, the broadcast's own figure.
- **The other eight games: nothing done.** Their runs are the same event for event, apart
  from the readings of the track and the two accepted differences below.
- The 90 s were chosen knowing B's case, where the claim stood unbooked for 118 s until
  play ended, so B is not an independent test. Restoring a claim never happened on
  footage; it is covered by unit tests only.
- **E: one difference accepted, nothing changed.** From 1666 s to the end yellow's
  marker stands on 41 where the tracker and the broadcast's box both have 42 banked.
  No claim is worth 1 point, so after 180 s the comparison goes on from there.
- **I: one difference accepted and dropped again, nothing changed.** From 1685 s yellow's
  marker stood 4 points ahead of the tracker, whose assumed claims came late (53 against
  57, then 57 against 61, then 60 against 64). The difference was accepted at 1865 s and
  dropped when the two agreed again (72 each by 1893 s).
- The track was ahead of the tracker for 30 s or more 10 times in the nine games. In the
  7 cases a turn-by-turn key can judge, the track was right and the tracker late: a
  claim it holds back until the tile has proved it is not parked arrives 30 to 80 s
  after the players booked it. This is not used yet; it would only make the live score
  quicker.

The card on each game, and the share of seconds with a reading (blue / yellow):

| game | box | read |
|---|---|---|
| A | `360,220,680,640` | 91 % / 91 % |
| B | `360,220,700,770` (the card is moved 40 px at 740 s) | 91 % / 90 % |
| C, D, E | `360,375,650,770` | 91–94 % / 91–95 % |
| G, I | `360,375,650,770` | 92 %, 97 % / 97 %, 94 % |
| H | `410,380,685,775` | 44 % / 70 %: blue lost 878–1225 s, the card from 1382 s on |
| J | `410,380,685,775` | 82 % / 92 % |

Share of quiet seconds (reading unchanged for 5 s, no turn closed in the 20 s before) in
which the reading equals the points banked by the turn-by-turn key, per marker (A to E
have no such key):

| game | blue | yellow |
|---|---|---|
| G | 598 of 599 | 586 of 586 |
| H | 326 of 326 | 586 of 586 |
| I | 634 of 674 | 594 of 598 |
| J | 488 of 488 | 485 of 495 |

- The 40 seconds on I and the 10 on J are the players: a marker moved 61 s and about
  35 s after its turn.
- The square positions were calibrated on J. The other eight games were only measured,
  with numbers alone: no picture of their cards was looked at.
- **It corrected J's key.** Blue's readings were 2 above the key from move 30 on. Checked
  by eye on enlarged pictures of the card, the track is right: blue went from 8 to 14 at
  move 30, and the game ends at yellow 99, blue 85. Replayed under the rules, the key
  gives those numbers only with a claim at move 30 and a farmer at move 62, which is what
  the tracker had read on both moves (see [results.md](results.md)).

Limits:

- **Lying against standing** was set on yellow markers. On J's whole run a lying blue
  marker was read as standing both times it lay (73 and 85 in the final scoring, read 23
  and 35), and yellow's lying marker flickered to standing for a few seconds twice (12 for
  62 around 1460 s).
- **A marker left between two squares** is refused on most frames but settled once on the
  neighbour (blue 15 for 14 at 921 s, for a moment).
- Neither touched J's starting score, which is taken once, 33 s after the join, with both
  markers below 50. But it is taken from one settled reading: a marker standing between
  two squares at that moment could put it one point off.
- On H the card is lost from 1382 s on: its colour blob merges with something beside it.
  This was seen in numbers only.
- The table of square positions is for this printed card. Another print needs its own
  table (the module's header says how).
- The check can only take back or restore a claim. It cannot tell which feature a seen
  meeple stands on, and nothing is taken from the track's final count: on B the card is
  not readable after play, on E the final count is not made on the track, on H the card
  is lost. Where it is readable the final count is in [results.md](results.md).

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
there is none. The causes were found on the footage, and the option changes four things
(a fifth was added for game J, a sixth for game K, and the last two below for figures the picture
barely shows and for figure colours other than the broadcast's):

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
- **A figure across a seam has not left the table.** A meeple lying across the border of
  two tiles is booked to one tile or the other as the picture shakes. When it is not found
  on its own tile but a blob of its colour lies on a neighbouring tile at the same spot of
  the board (closer than 0.45 tile, the test that already keeps such a blob from becoming a
  second meeple), it counts as seen: it is neither missing nor re-attached. Game J, 1444 s:
  yellow's farmer lying across (-4,-4) and (-4,-3) went unseen on its own tile 31 s after
  the road on that tile was finished; the tracker took it for that road's thief (a meeple
  that leaves right after a feature is finished stood on it), withdrew yellow's claim of
  the road made on the spot, and then booked the figure again as a new farmer on the tile
  below. The pose would not have told it: of the re-attachments in stored runs that the
  keys of G, H, I can check, all four right ones were of knights or thieves read "lying".
  Replayed on all nine games, only J changes (moves 53 and 67 right, 13 of 13 meeples at
  1490 s); the other eight are the same event for event, their three re-attachments (E
  334 s and 824 s, H 1404 s, a thief by the key) included.
- **A new figure just across the seam of its player's newest tile is on that tile.** A
  player puts a meeple only on the tile they have just laid, so a figure not yet in the
  game, read on a side neighbour of its player's newest tile (while that tile is one of the
  recent ones) and at most 0.2 tile outside it in that tile's own frame, is booked to it, its
  spot kept 0.05 inside. Not when that tile already holds a figure of the colour, for a
  figure known before, or for one first seen on the neighbour more than 30 s before the tile
  was laid (`MeepleMixin._onto_newest`). Game J, 1183 s: yellow's farmer at v 0.95 of the
  newest tile was read every other look at v 0.05 of the tile below; the newest tile lost it
  at each miss and the older one took it 26 s later (with the retrained detector of the
  section on game K this happened; with the old one it did not). Game K, 166 s: yellow's
  knight at the east edge of yellow's newest tile was first big enough to count after blue
  had laid the next tile, read at u 0.09 of the tile beside it and given to yellow's turn
  before.
- **A figure the picture does not show in full is not gone.** A meeple whose spot this look
  does not show all of is neither seen nor missing: on a tile cut by the edge of the picture
  or under a graphic, where the spot's part is hidden (a hidden pixel never differs from the
  art, so the spot looked bare), or within 0.2 tile of a seam with a tile set aside on this
  look (an arm over it, a tile unlike its art: the detector then sees only the sliver of the
  figure on this side). A blob of its colour too small to count as a figure (0.02 of a tile
  up to the minimum) within 0.3 tile of its spot is a sighting. And a meeple first seen more
  than 15 s after a feature on its tile was completed is never re-attached to that feature: a
  completion returns the figures on it at once (`MeepleMixin._spot_hidden`, `_faint_at`,
  `_reattach`). Game E, 996–1020 s: yellow's farmer, seen at 0.024 of a tile for a minute,
  was struck off as gone (final 90–101, true 91–101). Game B, 1896–1917 s: yellow's knight
  stands on the seam of (1,14) and (0,14) at the picture's bottom edge, (0,14) set aside on
  most looks; unseen for two turns, it was put on the road its tile had closed at 1873 s,
  22 s before it was first seen, and taken off with it (final 97–83, true 99–83).
- **Each player's figure colour is measured on the footage** (`vision.figure_colour`). The
  built-in colours were measured on the broadcast; another camera or copy of the game shows
  them otherwise (game K's yellow is amber), and red, green, black and pink were never
  measured on any footage. A player puts a figure only on the tile they have just laid, so
  each player's newest tile is watched for blobs of figure size, well inside the tile, that
  differ strongly from its art (residual over 45: K's amber figure differs by 61, print the
  camera shows otherwise than the reference art mostly by 6–34) and that no working colour
  explains. One that stays put for 8 of 12 looks is a sample. A player whose colour has found
  none of their figures, once they have laid four tiles, gets the colour of two of their
  samples on tiles not side by side that agree (within 15), if it is vivid or dark like a
  figure, clear of every colour the players are tested with, on a figure's share of at most a
  couple of the other tiles, and in no sample on another player's tiles (what is left
  there is print: K's olive of shaded grass shows on both players' tiles). It is then tested
  by its distance like a colour given with `--figure-colour`. A colour that found figures is
  kept: measured off them, the colour was mostly grass (game E, final 63–101 instead of
  91–101).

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
- **A wrong "standing" still wins over where the figure lies.** Game D, turn 68: a blue
  farmer lying in a field, read "standing" (-0.14), goes on the road and blue ends 5 points
  short. A rule "standing is not believed for a figure that touches no road, city or
  monastery and is clear of them" was measured on G, H, B and D and dropped: of about 70
  standing figures five touch nothing, and the farmer of D is 0.127 tile from its road
  while a real thief of H is 0.135 from its own. Tried on H, the rule turned that thief
  into a farmer (71 -> 70 moves). Distance does not tell the two apart; a better pose
  reading for blue would.

### Meeples measured on the tile itself (`--meeple-det-box`)

A tile's meeples used to be measured in its lattice cell, shifted by up to 0.16 tile to fit
the tile's art. The tile itself lies a little off that square: for 48 meeples of G and H
the tile detector's box is 0.03 tile off the bare cell in the median (0.18 at most) and
turned by 1.0 degree (6.2 at most). With this option the square is the detector's box.

![The square each tile's meeples are measured in](img/meeple_boxes.jpg)

*Game G, the camera straightened onto the grid: orange is the detector's box of each tile,
magenta a meeple found on the last look.*

- **Where the box comes from.** One pass of the tile detector over the play area gives a
  centre and a turn for every tile; the size stays the lattice pitch. Tiles do not move
  once laid, so the readings are pooled per cell: the median of the last 5, used from 3 on.
  The pass runs on every look while a tile is new (a candidate, or laid for under 120 s and
  with fewer than 5 readings), then every 30 s. The readings are kept in the camera picture
  and turned into the lattice in hand when they are used, so they hold while the lattice of
  a small board is re-fitted; they are dropped when the board itself is moved. It adds 10
  to 30 s to a game.
- **What is measured in it.** The tile is cut out in its box and compared with its art
  there. Where a figure stands on the tile, its outline over the tile's features, and which
  of two tiles a figure between them belongs to are all taken in the box. The fit to the
  art is not put on top: tried on G, it pulled a box that fitted well 0.13 to 0.23 tile off
  and the road figure of G turn 71 was lost.
- **What stays on the lattice cell.** A tile partly shown on that look, and a tile with
  fewer than 3 readings. Of 108 meeples placed on G, H, B and D, 105 were measured in the
  box. The other 3 are two tiles cut by the picture's edge and one figure seen 0.25 s after
  its tile.
- **A figure of the cloth's colour cannot be read "lying".** A figure hanging over the
  edge of the board gives no pose, because its outline is cut there. In the box more looks
  pass that test, and blue knights standing at a tile's outer edge, against the blue cloth,
  were then read as lying: 1 on G (a knight by the key), 4 on B and D and 2 on I. On G, B
  and D each was a farmer for 44 s to 4.5 minutes, until its city was finished and the
  tracker put it back. Three blue figures on fields were read "lying" too (one is a farmer
  by the key of G, B and D have no turn list), but all three were on the field by where
  they stood. So when the cloth scores at least as high as the meeple's own colour in the
  outline cut, "lying" counts as no answer and "standing" still counts. On these games
  that is blue only.

Measured with `--clock placer --det gate,locate,snap --read-past-roi 1 --read-partial 0.4
--meeple-fixes --feature-fixes`, before -> after adding `--meeple-det-box`. The final score
is the live tracker's, yellow-blue:

| Game | Tiles read (of 72), wrong | Whole moves, decoded (of 71) | Final score (true) |
|---|---|---|---|
| G | 72, 0 -> 72, 0 | 68 -> 68 | 75-102 -> 75-102 (75-104) |
| H | 72, 0 -> 72, 0 | 71 -> 71 | 121-79 -> 121-79 (123-79) |
| I | 72, 0 -> 72, 0 | 69 -> 70 | 103-92 -> 103-96 (107-96) |
| B | 72, 0 -> 72, 0 | no turn list | 103-95 -> 103-95 (99-83) |
| D | 72, 0 -> 72, 0 | no turn list | 117-79 -> 117-79 (111-84) |

Meeples that stay on the board, G, H and I together (37 of each colour in the keys):

| | Right | Wrong feature | Not found | Extra |
|---|---|---|---|---|
| Blue, before -> after | 35 -> 36 | 1 -> 0 | 1 -> 1 | 1 -> 1 |
| Yellow, before -> after | 37 -> 37 | 0 -> 0 | 0 -> 0 | 0 -> 0 |

**The box by itself does not make the move log better; the "lying" rule gains one move.**

- On G, H, B and D no whole move, tile or final score changes.
- **Game I turn 4**, a blue knight, is now right: 69 -> 70 of 71, and blue's final score
  goes from 92 to the true 96. The lattice path had put it on the city, read it "lying"
  (-0.058) four seconds later and made it a farmer. That is the same misreading, and the
  rule stops it; the box has no part in it.
- Where a figure stands is measured as well as before, not better. Against the key
  positions the error is 0.058 -> 0.057 tile in the median and 0.168 -> 0.177 at the 90th
  percentile on G and H (28 figures), and 0.073 -> 0.073 and 0.211 -> 0.292 on I (22
  figures). The lattice cell with its fit to the art was already that close.

The option is in the settings used because the tile as the detector found it is the
sounder square to measure in, and the squares now sit on the tiles; the box is not there
for a gain in the numbers.

Four moves are still wrong: the unseen knight of G (turns 64 and 66) and two claims made
and taken back on the spot (G 54, I 55).

What differs from the lattice path on G, H, B and D (the moves the engine ends up with are
the same on G, B and D):

- **G turn 62**, a blue farmer: read "standing" on the first looks and put on the road for
  3 s, then on the field. Before, it had no pose and was a farmer from the start.
- **H turn 54**, blue: on the road from the first look. Before, field first and road 3 s
  later.
- **Timing**: the road figure of G turn 71 is found 12 s later and a blue knight of D 13 s
  later; a yellow monk of D is found 5 s earlier.
- **H, 312 s: a broadcast graphic is taken for a meeple.** A round orange mark drawn over
  a tile's corner passes as a yellow knight and stays in the game for two minutes, until it
  is dropped as not seen again. The lattice path takes another mark of the same graphic for
  a farmer for 6 s, with or without the option. `--refuse-orange-figures` (next section)
  guards against these.
- With the option off, game G is the same event for event.

Limits:

- The one move gained is on game I and comes from the "lying" rule, not from the box. The
  rule has no number to tune and was worked out on the five knights of G, B and D. But
  game I had been run once with the box before the rule existed (69 of 71, with the knights
  of turns 4 and 34 misread), so its second look is not a clean held-out result.
- The "lying" rule rests on 10 blue readings (7 of knights, 3 of figures on fields) from
  one broadcast with one cloth. On a cloth of another colour it does nothing.
- A box is trusted as it is: there is no check that it is right for a tile cut by the
  picture's edge but not counted as partly shown, and a tile held in a hand is kept out
  only by the arm test and by the box having to lie within 0.3 tile of a cell.
- A single tile nudged out of place is followed only through the 30 s re-read and the
  median of 5.

### Drawn graphics are not meeples (`--refuse-orange-figures`)

While a commentator explains a position, the broadcast draws marks over the board. One of
them is a flat orange disc with a number in it, about as big as a meeple seen from above.
It passes the yellow colour test, so it was placed as a yellow meeple: in H a "knight" that
stayed for two minutes (312 to 435 s) and a "farmer" for 6 s, in D a "knight" for 16 s.

- **What tells a disc from a meeple: its hue.** A disc is one flat colour: OpenCV hue 21
  on every look at every disc. The 55 real yellow figures placed on G, H, B and D have a
  hue of 28 to 33 (the median over the figure's pixels). With the option, a yellow
  candidate whose hue is below 25 is never placed. It stays a candidate, is logged as
  dropped ("orange disc") and goes when the graphic goes.
- **What did not tell them apart**, measured on the same looks: a hand or arm near the
  spot, the spot having been bare before, drawn lines found in the frame, several figures
  appearing at once.

Measured with `--clock placer --det gate,locate,snap --read-past-roi 1 --read-partial 0.4
--meeple-fixes --feature-fixes --meeple-det-box`, before -> after adding
`--refuse-orange-figures`. One row per game; "refused" counts the candidates turned down as
discs, "false meeples" the discs that got into the game; the final score is the live
tracker's, yellow-blue:

| Game | Refused | False meeples | Whole moves, decoded (of 71) | Final score (true) |
|---|---|---|---|---|
| G | 0 | 0 -> 0 | 68 -> 68 | 75-102 -> 75-102 (75-104) |
| H | 4 | 2 -> 0 | 71 -> 71 | 121-79 -> 123-79 (123-79) |
| B | 0 | 0 -> 0 | no turn list | 103-95 -> 103-95 (99-83) |
| D | 2 | 1 -> 0 | no turn list | 117-79 -> 117-79 (111-84) |

- G and B are the same event for event (504 and 663 events).
- **H gains its 2 missing points.** The false farmer of 321 s stood on the tile of a road
  claim that yellow had made and taken back. When the order of play was re-decided at
  1282 s the claim was dropped because "the placer has a meeple of its own there". Without
  the false farmer the claim stays (`--claim-fixes` mends that rule itself).
- D: the false knight is gone; moves and score are the same.

Limits:

- One broadcast, one colour of disc. A mark of another colour is not covered. Its magenta
  lines, skulls and warning triangles made no meeple in these games.
- The gap is 3 hue steps: 25 against 28 for the most orange real figure. Under warmer light
  a real yellow meeple could be refused. Only yellow is guarded.
- Game I was not run for this option alone; it is run once for the whole set of changes
  ([results.md](results.md)).

### Claims made and taken back on the spot (`--claim-fixes`)

A player who finishes a small road or city often puts a meeple on it and takes it straight
back with the points. The meeple is in the picture for a second or not at all, so when a
tile finishes a feature nobody holds, the tracker assumes its placer claimed it. Two things
lost such a claim:

- **A tile read late.** A tile that cannot be read when it is laid (under a hand, or at the
  rim of the play area) is written into the log at its own turn once it can be read. Its
  turn was not watched, so no claim was assumed. G move 54: the tile's lower edge lay on
  the border of the play area, its outline counted as an arm for 40 s, and blue's 2-point
  road was missed. With the option such a tile is judged at its own turn once it has lain
  for 10 s; a meeple of its placer seen on it by then means there was no instant claim. A
  tile read late and logged as a *new* turn still gets no claim, because its place in the
  log is not its turn.
- **A re-ordering.** When new evidence changes who laid some tiles, assumed claims are
  checked again, and one was dropped on any tile where its placer had a meeple of that
  turn: also where the placer had not changed, and for a false sighting already taken
  off. H lost yellow's 2-point road at 1282 s that way. Over the 319 stored runs of G, H,
  B and D this rule dropped a claim in 31 runs, each time this one, each time wrongly. With
  the option a claim is dropped only on a tile whose placer changed.
- **A tile re-labelled after its turn.** A tile misread when it is laid can be corrected
  minutes later, once its neighbours pin it down. The claim of its turn had been judged on
  the wrong tile. I move 55: yellow's tile was read as a monastery tile, because the tile
  above it was read a quarter turn off. 200 s later both were corrected, the tile became
  a city edge that closes a 4-point city, and nobody was given the claim. With the option,
  a correction has the claims of every closed turn whose road or city reaches a corrected
  tile judged again on the corrected board: a claim now due is added at that turn, and one
  whose feature is no longer finished is taken back. Labels that flip back and forth end
  with the claims of the last. On I this gives move 55 and yellow's true 107 (before:
  103). On G, H, B, C, D and E no claim changes; D's one late correction touches no turn
  with a claim to give or take.

Same settings as above (without `--refuse-orange-figures`), before -> after adding
`--claim-fixes`; one row per game:

| Game | Whole moves, decoded (of 71) | Final score (true) | What changed |
|---|---|---|---|
| G | 68 -> 69 | 75-102 -> 75-104 (75-104) | one claim added: blue's road, move 54 |
| H | 71 -> 71 | 121-79 -> 123-79 (123-79) | the claim of 1282 s is kept |
| B | no turn list | 103-95 -> 103-95 (99-83) | nothing, event for event |
| D | no turn list | 117-79 -> 117-79 (111-84) | nothing, event for event |

- With the option off, game G is the same event for event.
- The other tiles read late on these games get no claim. The keys agree for G 64 and 68
  and H 10, 36, 40 and 44; D 54 has no key to check against.

Limits:

- The gain on G is one claim, and the key's entry for it was itself worked out from the
  broadcast's score box, not seen.
- G's two wrong moves that are left (64 and 66) are the knight the camera never shows.
- Game I was not run for this option alone ([results.md](results.md)).

### Two faults in how the detector's boxes were used (fixed, no option)

- **`snap` cut tiles at the wrong angle.** `snap` reads a tile a second time in a crop cut
  at the detector's centre and angle, and keeps that reading if it fits better. The
  detector gives the angle in radians, in the camera picture; it was used as degrees in the
  board's frame. The second crop was therefore cut at about the lattice's own turn (2.7
  degrees on G) and not the tile's (5.1 degrees in the median over G's snapped tiles). On G
  the two lie close enough that nothing showed. The turn is now carried into the board's
  frame.
- **The boxes went stale when the lattice was re-fitted.** A tile's readings were stored as
  an offset from its lattice cell and dropped only when the board was found again after a
  move. The lattice of a small board is re-fitted many times a minute (G: 41 times between
  237 and 322 s, its turn going back and forth between -0.8 and -6.0 degrees; D: its tile
  size from 61.4 to 66.5 px in 5 s), and each time the stored offsets pointed elsewhere.
  The readings are now kept in the camera picture, where a tile stays put while the lattice
  estimate moves. They are dropped when the board itself moved: found again after a move,
  rebuilt, re-fitted more than 0.2 tile away, or the start tile squared up.

Same settings as the table of `--meeple-det-box`, three runs per game: before -> `snap`
fixed -> both fixed. "In the box / on the cell" counts the meeples measured in the
detector's box and on the lattice cell:

| Game | Whole moves, decoded (of 71) | Final score | Meeples in the box / on the cell |
|---|---|---|---|
| G | 68 -> 68 -> 68 | 75-102 in all three | 20 / 0 -> 21 / 0 -> 21 / 0 |
| H | 71 -> 71 -> 71 | 121-79 in all three | 30 / 1 in all three |
| B | no turn list | 103-95 -> 105-95 -> 105-95 | 25 / 1 -> 26 / 1 -> 25 / 2 |
| D | no turn list | 117-79 in all three | 30 / 1 in all three |

- **B finds one more meeple, through the `snap` fix.** The tile at the board's cell (0,13)
  is read 86 s earlier (1847 s, not 1933 s) and yellow's knight on it is found. Against the
  meeples checked by eye at 1920 s, 12 -> 13 of 13 are right. The last two moves of B also
  alternate now; before, both went to yellow.
- G with the `snap` fix shows a wrong yellow farmer for 13 s (373 to 386 s). It is taken
  off again and no move changes.
- The second fix changes no move in any game: a few candidates are dropped at other
  moments and some sightings come 0.25 to 10 s earlier or later.
- Tiles read: 72 of 72, none wrong, in all twelve runs.

Two things showed only when games C, E and I were run with both fixes:

- **A blue blob beside the tile was booked as a farmer** (I move 50; fixed, with
  `--meeple-det-box`). The colour mask is taken a little beyond each tile (4 %), where the
  dark seam between tiles and the cloth past a rounded corner lie. For blue on the blue
  cloth those pass as figure colour. With boxes that no longer go stale, two looks of such
  a blob in a row, 80 to 86 % of it outside the tile, were enough for a figure. A blob of
  the cloth's own colour with more than half of its pixels outside its tile is now
  refused. Over the 62 blue figures known to be real in seven games the largest share
  outside is 27 %. Yellow is never judged this way: a real yellow knight stands on a seam
  with 44 to 54 % outside. Game I: move 50 right, no false figure; no figure lost in G, H,
  B, C, D or E.
- **C and E each lose a blue farmer to the second fix** (not fixed). On C a farmer at the
  end of a road is booked on the road: blue 105 -> 96 (true 105). On E a farmer beside a
  city is booked in the city: blue 116 -> 101 (true 116). The fix is kept all the same.
  Measured against the tile's art on C, E and I, the box now lies closer to the tile (off
  by 1.3 to 1.5 px in the median; before, 1.5 to 1.9 px). On E the earlier right answer
  came from a box that was 6 to 7 px off: the tracker dropped the figure as "tile unlike
  its art" and read it again. What is left is the blue farmer whose pose cannot be read
  (README, Limits).

Limits: each variant ran once. B and D have no turn list, so their moves were compared
between runs only. A small board that is turned by hand without being slid keeps its old
readings until new ones outvote them (the median of 5, used from 3).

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
the frame's edge. `scripts/demo_new_table.py` makes a clip of it (kept locally, not in this repository).
In a live dashboard run of game I at 1.5x every frame was processed and the final was 121-80, as
offline; at 6x the server drops frames and the final came out 92-85. The same holds on a busy
machine: while other jobs took the processor, a run of game G at 0.5x skipped frames.

## Another camera and table (game K)

Game K (see [results.md](results.md)) was filmed by another camera: a white table, the 2014 tile
art, a low-bitrate stream. Run once as it was, the tracker got 36 of 71 whole moves. Four things
were wrong, each measured on the run and its frames; replayed with all four fixes, the broadcast's
games keep every whole move (G, H, I, J: 282 of 284) and the final scores of A, C, D, G, H, I, J.
Two lost one meeple at the end, each a figure the picture barely shows, which the old detector
had kept by the luck of when it was looked at: B, a yellow knight under the broadcast's bottom
bar (final 97–83, was 99–83, true 99–83), and E, a yellow farmer seen faint for a minute and
struck off (90–101, was 91–101). Both are kept since by the rule for figures the picture does
not show in full (see `--meeple-fixes`). G gains one (14 of 14 meeples at 1803 s, was 13).

- **The yellow figures are another colour** (`--figure-colour`). The built-in yellow test was set
  on the broadcast (hue 19–34.5, saturation over 145, lightness over 165); K's yellow figures
  measure Lab 143,127,186 (lightness 110–163, 5th–95th percentile), darker and more amber, and
  not one pixel of the 11 that stood on a tile passed. Given the footage's colour, a colour is
  tested by its distance to it, like the others: at the built-in distance (10) that keeps 81 % of
  the figures' pixels and 0.09 % of the print of the 66 tiles without a yellow figure. The rule
  that refuses drawn orange discs (`--refuse-orange-figures`) is kept relative to yellow's own
  hue: 6 below it (the broadcast: 31 → under 25, as before; K: 25 → under 19). The colour is
  measured with `python -m vision.meeples VIDEO --at SECONDS --xy X,Y` on one figure. It is now
  measured on the footage itself (`--meeple-fixes`, "Each player's figure colour is measured
  on the footage"): K learns 147,127,189 at 222 s, from yellow's monk and a figure on a road,
  and gets 63 of 71 whole moves without the option (65 with it: the two figures yellow put
  down before 222 s stand on a seam and at a tile's edge, where nothing is sampled, and are
  booked to the wrong turn). Recoloured copies of K check the other colours up to 1290 s
  (42 moves; 40 right on K as it is): red figures are learned (89,170,151 for 90,170,150 put
  in) and get 37; green ones pass the built-in green and get 37 (both lose the same 3 moves to
  a tile taken for a try on one look); black ones pass the built-in black and get 34, the
  shading of the blue figures read as black and the flat black figure's pose misread. The
  copies are made by recolouring K's amber pixels, not filmed.
- **Shadows on a white table were taken for arms** (no option). Hands over the white table throw
  grey shadows down to lightness 100–140 from 193, more than the table test allowed, and a shadow
  reaching the edge of the play area counts as an arm: 5–18 % of K's bare table was called "not
  table" at quiet moments, and cells under it were held back (123 "hand" refusals). A shadow may
  now take the table down by 47 % of its own lightness. On a table without colour of its own the
  colour allowed where it is lit is narrowed too, so a pale tile in glare is not taken for table
  (K turn 53 was: 64 % of its face, over the 35 % at which a cell is refused as bare). Bare table
  called a thing at the same moments: 2–8 %; of any tile's face called table: at most 16 %. On a table darker than lightness 109 and with colour (the broadcast's blue
  cloth: lightness 59–66) the test is the old one, bit for bit (`vision.grid.table_like`).
- **The tile detector did not see half the tiles** (fine-tuned). It was trained on the broadcast's
  frames and on synthetic boards in the 2021 art on blue or coloured cloth. On K it found 34 of the
  71 tiles 20 s after they were laid, and `--det gate` holds a tile back until it does: half the
  tiles were read more than 48 s late and the wrong player was given 23 moves. Synthetic boards
  were added with both arts, white, grey, black and wooden tables, hand shadows and the softness of
  a low-bitrate stream (`vision.det_synth --wide`, 3000 boards), and the old detector was trained
  on, from its own weights, on the old data and both synthetic sets (`det_train --init`, 4000
  steps, 8 minutes). It finds 69 of K's 71 tiles. On the nine broadcast games it confirms the tiles
  as the old one did: 1220 of 1302 looks 2 and 10 s after each tile was first seen (old: 1219), at
  most 2 fewer or 3 more on any game; the detector's own scores on the validation and test games
  are as before (G precision / recall 98.2 / 98.1 %, old 98.1 / 98.1 %; H 99.3 / 99.2 %, the
  same). A detector trained from scratch on the same data found 68 of
  K's tiles but confirmed 18 fewer of those looks (D 8 fewer, I 4), and on D a tile with a figure on
  its edge then waited ten minutes and three figures were lost; it is not used. No frame of K was
  trained on. The old weights are kept as `models/variants/tile_det_both_v2.pt`.
- **A knight on the seam was given to the wrong turn** (part of `--meeple-fixes`). K's tiles lie
  loosely, and yellow's knight at the edge of yellow's newest tile was read on the older tile
  beside it, first big enough to count after blue had laid the next tile, so it went to yellow's
  turn before (2 moves wrong). A new figure just across the seam of its player's newest tile is
  now booked to that tile (see `--meeple-fixes` above).

| game K | as first run | with the four fixes |
|---|---|---|
| whole moves right, of 71 | 36 | **65** |
| player right | 48 | 69 |
| meeple decision right | 44 | 67 |
| tiles at the end | 70 of 72, none wrong | 71 of 72, none wrong |
| tile read after the move (median) | 48.5 s | 3.2 s |
| yellow meeples seen | 0 | 10 |
| meeples on the board at 2500 s, of 12 | 5 | 9 |
| final score read (true 81–99) | 23–97 | 91–94 |

The six moves still wrong: a blue farmer and a yellow knight missed, a yellow knight read as a
farmer (3), the placer swapped on one pair of moves (2), and one tile never read in the fast
finish (1). The players' score track is no help on K: its picture-in-picture is small, the card
is often not found, and yellow's marker never.
