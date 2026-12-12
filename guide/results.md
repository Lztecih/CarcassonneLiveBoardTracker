# Results and how they were measured

[← Back to the README](../README.md)

## Where it stands now

Every game run once with the options of the README's command: `--clock placer
--det gate,locate,snap --read-past-roi 1 --read-partial 0.4 --meeple-fixes --feature-fixes
--meeple-det-box --refuse-orange-figures --claim-fixes`, plus `--score-track` with each
game's box (`scripts/run_dev_games.sh`). Each row is a game. The columns are:

- the tiles read right at the end of the game;
- the whole moves right (G, H, I and J have a turn-by-turn key);
- the final score as read, yellow first;
- the reference for it: the key replayed under the rules for G to J, the broadcast's
  score box for A to E;
- where the players' own markers stand on their score track after the final count, as
  read by the program (the track is read modulo 50, the lap is taken from the other
  columns);
- the meeples right against a hand-made list of the meeples on the board at one moment.

| game | tiles | whole moves | final score read | reference | players' track at the end | meeples at one moment |
|---|---|---|---|---|---|---|
| G | 72 / 72 | 69 / 71 | 75–104 | 75–104 | 75–104 | – |
| H | 72 / 72 | 71 / 71 | 123–79 | 123–79 | card lost | – |
| I | 72 / 72 | 71 / 71 | 107–96 | 107–96 | 107–96 | – |
| J | 72 / 72 | 71 / 71 | 99–85 | 99–85 | 99–85 | 13 of 13 at 1490 s |
| A | 70 / 70 | no key | 98–101 | 98–98 | 98–101 | – |
| B | 72 / 72 | no key | 99–83 | 99–83 | card not readable | 13 of 13 at 1920 s |
| C | 72 / 72 | no key | 78–96 | 73–105 | 78–105 | 12 of 14 at 1452 s |
| D | 72 / 72 | no key | 117–79 | 111–84 | 117–84 | 11 of 14 at 1633 s |
| E | 71 / 71 | no key | 91–101 | 91–116 | final count not on the track | 12 of 13 at 1848 s |

G, H, I and J together: 282 of 284 whole moves. All four were used to build the system.
I and J were each run once as a clean test first: I 69 of 71, J 68 of 71 (below).

- **The broadcast's box against the players' own track (A, C, D).** The reference for A
  to E is the score box the broadcast typed in. On three games the players' own markers
  end somewhere else, and each time where the tracker has that player:
  - **A, blue 101** (box 98). The difference is in the final count: blue's marker goes
    50, 70, 78, 83, 101. By the players' count the tracker's 98–101 is exact.
  - **C, yellow 78** (box 73). The 5 points are a claim the players booked at 1408 s.
  - **D, yellow 117** (box 111). The 6 points are a city the players booked at 1594 s.
  - Blue stays 9 short on C and 5 short on D, by the box and by the track alike.
  - These are the program's readings: no picture of those cards was looked at. Where a
    turn-by-turn key can judge the reader (G to J) it is right in 94 to 100 % of quiet
    seconds, and its misses there are markers moved late ([usage.md](usage.md)).
- **G.** Both misses are one knight on a part of a tile the camera never shows.
- **I** was the test game until this round, at 69 of 71. Its two misses were then opened
  and traced, which makes it a building game from here on.
  - Move 55, an instant claim not worked out: the tile was misread when laid and
    corrected 200 s later, and the claim of its turn was never judged again. Fixed
    (`--claim-fixes`).
  - Move 50, a blue farmer the key does not have: a blob of seam and cloth beside the
    tile's corner. Fixed (`--meeple-det-box`). Both are described in [usage.md](usage.md).
- **J** was the test game of this round: round 1 of the same broadcast, the only game of
  it not yet used. Its keys were made by eye without running any part of the tracker, and
  the tracker ran on it once, after the fixes above. The picture comes to the table three
  moves in. This round has no score box, so the key's instant claims were worked out from
  the players' own score track.
  - **The test run: 68 of 71.** The tile and the player were right on all 71 moves. The
    three misses:
    - **Move 1, before the camera came.** Yellow's instant claim of a 4-point city. A turn
      that was not watched gets no assumed claim.
    - **Moves 53 and 67.** Yellow's farmer lies across the border between its tile and the
      tile below. It was booked as a farmer in the right field at first, then measured on
      the lower tile now and then. When the road on its own tile was finished at move 67
      and the figure was not found there for a moment, it was taken for that road's thief,
      which cancelled the claim correctly assumed for move 67.
  - **The key was wrong on two moves, and this page first said 66 of 71.** The reader of
    the players' score track, built afterwards, read blue 2 points above the key from move
    30 on. Looked at on enlarged pictures of the card, the track is right:
    - **Move 30:** blue's marker goes from 8 to 14. The tile finishes blue's 4-point road
      and a second, 2-point road nobody held. The key had no claim on it, the tracker had
      assumed one, and the players booked it.
    - **Move 62:** a blue figure at the end of a road, on the border to the next tile. The
      key had a thief, its author unsure. The tracker booked a farmer. The track ends at
      yellow 99, blue 85, and the key replayed under the rules gives exactly that only
      with a farmer there: the big field then holds two blue farmers against one yellow
      and its 12 points are blue's alone, and blue has no 3 points for the road.
    - With both corrected the key gives 62–35 before the final scoring and 99–85 after
      it, the numbers on the track. As first made it gave 62–33 and 111–86, and the
      by-eye readings of the track noted with it were 2 low for blue.
  - **After the test J became a building game**, like I before it:
    - Moves 53 and 67 are fixed (`--meeple-fixes`: a figure seen just across its tile's
      border has not left the table).
    - Move 1 is taken from the score track (`--score-track`): the track stood at yellow 4,
      blue 0 when the camera came, and the one feature that explains it is that city.
    - On the final code: 71 of 71, the final score 99–85 as on the track, 13 of 13
      meeples at 1490 s. The run differs from the one without the score track in move 1
      alone.
  - **No miss came from a broadcast graphic**, though the commentators drew over this
    game as well (magenta lines, a grid overlay, a meeple pictogram).
  - Three faults in the scoring tools showed on J and were fixed without changing the
    tracker: the decoder stopped with an error when several tiles are first seen in one
    frame, the comparison could not print a key entry with no time, and the decoder
    counted four tiles parked beside the board as moves (75 moves for a box of 71).
- **A.** Blue has 3 points more than the broadcast's box and exactly what the players'
  own track shows (above). The key is the board two tiles before the end, so 70 tiles
  are checked.
- **B.** The play area used to take in the broadcast's bottom band, where a name banner
  hides part of a tile. Drawn short of it (`--roi 680,60,1360,1020`), the tile is read at
  its turn with the knight on it, and a city that was scored as a tie goes to one player:
  103–95 became 103–83. The last 4 points too many were an instant claim of a 4-point
  city that the tracker assumed and that was not made. The players' score track never
  showed those points, so the claim is taken back (`--score-track`): 99–83. (97–83 for a
  while after the detector was retrained for game K: a knight under the bottom bar, unseen for
  two turns, was put on a road completed before it was first seen. A figure the picture does
  not show in full is no longer taken off: 99–83 again.)
- **C and E.** On each, one blue farmer lying next to a road (C) or a city (E) is booked
  on it: blue has 9 too few on C and 15 too few on E. Before the detector's boxes were
  kept in the camera picture both were right, by a box that had gone stale
  ([usage.md](usage.md)).
- **D.** Yellow has 6 points more than the broadcast's box, booked at 1592 s. The players
  booked them on their own track two seconds later, so it is the box that stopped
  following. Blue has 5 too few: a blue
  farmer lying in a field was read as standing and booked on the road beside it. The three
  meeples wrong at 1633 s are that farmer, a thief placed one second after the list's
  moment, and a blue knight booked one tile away from where the list (unsure there) has it.

## A game from other footage (K)

Every game above comes from one broadcast. Game K does not: it is a national championship
final streamed live by a game club (1080p, about 670 kbit/s, so a softer picture). The
camera is fixed overhead, the table is white, the tiles are the 2014 art, the two players
have blue and yellow, and there is no chess clock in view. The players' score track is
shown only as a small picture-in-picture from a second camera.

- **How it was tested.** The keys (final board, 71 turns, the meeples at 2500 s) were made
  by eye without running any part of the tracker; every placement is accepted by the
  rules, and the key replayed under the rules gives 81–99, which matches where the
  players' own markers end (modulo 50, read by eye). The tracker then ran once, with the README's options less
  `--clock placer` (no clock), plus `--score-track` on the picture-in-picture
  (`scripts/run_dev_games.sh`, game `k`).
- **The test run: 36 of 71 whole moves.**

  | | game K |
  |---|---|
  | tiles at the end | 70 of 72 read, all 70 right, none wrong |
  | tile right, turn by turn | 69 of 71 |
  | player right | 48 of 71 |
  | meeple decision right | 44 of 71 |
  | whole moves right | **36 of 71** |
  | final score read (true) | 23–97 (81–99) |
  | meeples at 2500 s | 5 of 12 |

- **What went wrong**, as measured on the run afterwards:
  - **No yellow meeple was ever seen** (0 of the 11 that stood on a tile). This camera
    shows the yellow figures amber: four of them measure L 84–153, a* 127–137, b* 166–190, against the
    yellow the tracker expects, L 200, a* 110, b* 194. Blue's figures measure where the
    tracker expects them.
  - **Tiles were read late**: half of the reads came more than 48 s after the move, 31
    of them more than a minute after it. The move log then has the turns in the wrong order (33 of 71
    marked as read late) and the wrong player on 23 moves. Why they are read late on this
    table has not been traced.
  - **Two of the last seven tiles were never read**; those seven were laid within 46 s.
  - **The score track did nothing here**: blue's marker was read, yellow's never, and the
    check needs both.
- **After the test K became a building game**, like I and J before it. Four fixes, described
  in [usage.md](usage.md) ("Another camera and table"): the yellow figures' colour given for the
  footage (`--figure-colour`), shadows on a pale table counted as table, the tile detector
  trained on with synthetic boards of both arts on white, grey, black and wooden tables, and a
  new figure just across the seam of its player's newest tile booked to that tile. The late
  reads were the detector: it found 34 of K's 71 tiles, and `--det gate` waits for it. With the
  four: **65 of 71** whole moves, the player right on 69, the tile read a median 3.2 s after the
  move (was 48.5 s), the final score read 91–94 (true 81–99). The figure colour is now measured
  on the footage instead (`--meeple-fixes`): learned at 222 s, it gives **63 of 71**, the two
  figures yellow put down before then booked to the wrong turn. These are numbers on a game the
  fixes were made on; the clean test stays 36 of 71.

What each option does and what it changed, game by game, is in [usage.md](usage.md). The
rest of this page is the history of how the numbers got here.

## Measuring accuracy

```bash
# one still frame against hand-checked labels
.venv/bin/python -m vision.evaluate data/gt/wc2026_t27900.json

# a whole recorded game, then compare with the real final board
.venv/bin/python -m vision.run_video data/footage/wc2026/final_4fps.mp4 --start 365 \
    --roi 640,0,1400,1010 --players blue,yellow --seats blue=north,yellow=south \
    --out data/runs/wc2026.json
.venv/bin/python -m vision.compare_run data/runs/wc2026.json data/gt/wc2026_t27900.json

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
and is not seen, so the city is scored as a tie. (Solved later by drawing the play area
short of that banner: see "Where it stands now" at the top.)

Switching the trained per-tile detector on (`--det gate,locate,snap`) changes none of
these whole-game numbers, on the development games or on I.

`python -m vision.compare_turns RUN TURNS [FINAL]` scores a run turn by turn against
`data/gt/*_turns.json`.

To re-run every development game after a change:

```bash
scripts/run_dev_games.sh mytag        # writes data/runs/<game>_mytag.{json,log}; DET=gate,locate,snap adds the detector,
                                      # CLOCK=placer reads the chess clock (see below), EXTRA="..." passes any other option
```

The tracker was also checked on game A replayed with the picture shifted, turned or cut at a
chosen moment, to see that it notices and recovers.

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
