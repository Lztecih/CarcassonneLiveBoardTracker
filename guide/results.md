# Results and how they were measured

[← Back to the README](../README.md)

## Where it stands now

Every game run once with the options of the README's command: `--clock placer
--det gate,locate,snap --read-past-roi 1 --read-partial 0.4 --meeple-fixes --feature-fixes
--meeple-det-box --refuse-orange-figures --claim-fixes`. Each row is a game. The columns are
the tiles read right at the end of the game, the whole moves right (only G, H and I have a
turn-by-turn key), the final score as read beside the true one, and the meeples right
against a hand-made list of the meeples on the board at one moment (only B and D have one
that was checked here).

| game | tiles | whole moves | final score, read (true) | meeples at one moment |
|---|---|---|---|---|
| G | 72 / 72 | 69 / 71 | 75–104 (75–104) | – |
| H | 72 / 72 | 71 / 71 | 123–79 (123–79) | – |
| I, held out | 72 / 72 | 69 / 71 | 103–96 (107–96) | – |
| B | 72 / 72 | no key | 103–83 (99–83) | 13 of 13 at 1920 s |
| D | 72 / 72 | no key | 117–79 (111–84 in the broadcast's box) | 11 of 14 at 1633 s |

- **G.** Both misses are one knight on a part of a tile the camera never shows.
- **I** was run once for the last set of changes (`--refuse-orange-figures`, `--claim-fixes`
  and the two fixes to how the detector's boxes are used) and came out at 69, down from 70.
  One miss is the old one, an instant claim that was not inferred. The other is new: a blue
  farmer the key does not have. It has not been traced, because looking into it would be
  tuning on the held-out game. The same changes took G from 68 to 69 and left H at 71, so
  the three games together stay at 209 of 213.
- **B.** The play area used to take in the broadcast's bottom band, where a name banner
  hides part of a tile. Drawn short of it (`--roi 680,60,1360,1020`), the tile is read at
  its turn with the knight on it, and a city that was scored as a tie goes to one player:
  103–95 became 103–83. The 4 points still too many are an instant claim of a 4-point city
  that the tracker assumed and that was not made.
- **D.** One player has 6 points too many, booked at 1592 s; the broadcast's score box may
  have stopped following by then, which was not verified. The other has 5 too few: a blue
  farmer lying in a field was read as standing and booked on the road beside it. The three
  meeples wrong at 1633 s are that farmer, a thief placed one second after the list's
  moment, and a blue knight booked one tile away from where the list (unsure there) has it.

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
