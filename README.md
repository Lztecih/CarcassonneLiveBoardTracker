# Carcassonne live board tracker

An overhead camera watches a real game of Carcassonne (base game, 72 tiles) and writes the
**move log**: for every turn, who laid which tile where, and what they did with a meeple.
A live dashboard shows the board as it was read, the moves, the scores and the tiles left
in the bag.

![The dashboard following a recorded game](guide/img/demo.gif)

*A whole recorded game, one picture per move: the camera, the board as the system read it,
the move list, the tiles left in the bag, the scores. The same game as a video, sped up 15
times: [guide/img/demo_full_game.mp4](guide/img/demo_full_game.mp4). The players are shown as
Lz1 and Lz2, and the broadcast's own graphics round the table are blacked out.*

## Results

Four recorded two-player tournament games of 71 moves each, scored against turn-by-turn
answer keys made by hand. All four have been used to build the system. I and J were each
run once as a clean test first: a game nobody had looked at, its key made without the
tracker.

| | Game G | Game H | Game I | Game J |
|---|---|---|---|---|
| Tiles read right, of 72 | 72 | 72 | 72 | 72 |
| Whole moves right, of 71 | 69 | 71 | 71 | 71 |
| Final score read (true) | 75–104 (75–104) | 123–79 (123–79) | 107–96 (107–96) | 99–85 (99–85) |
| As a clean test, before any fix on it | – | – | 69 | **68** |

- A whole move counts only if the tile, its cell and rotation, the player and the meeple
  decision are all right.
- The tile and the player are right on all 284 moves. Every miss is a meeple decision.
- **Now: 282 of 284 (99 %).** The 2 misses left are one knight on G, on a part of a tile
  the camera never shows.
- **The clean tests: I 69 of 71, J 68 of 71 (96 %).** J's three misses, all fixed since:
  - a claim made before the camera came to the table (its first 3 moves are off camera),
    now taken from the players' own score track;
  - a farmer lying across the border of two tiles, booked right at first and then taken
    for a thief when the road beside it was completed, which also cancelled a claim that
    had been worked out correctly (2 moves).

  None of them came from a graphic the broadcast drew over the board.
- **J's key was wrong on two moves**, and this page first said 66 of 71. The players book
  their points on a score track beside the board. Read by the new score-track reader and
  checked by eye, it shows a claim the key did not have (move 30) and ends at 99–85, which
  the rules give only if the figure of move 62 is a farmer. The tracker had read both
  moves that way. The account is in [guide/results.md](guide/results.md).
- No game of this broadcast is left that has not been used.
- **On another table it was much weaker: 36 of 71.** Game K is a national final streamed
  by a game club: a white table, the 2014 tile art, a softer picture, no chess clock in
  view. Its key was made by eye without the tracker and the tracker ran on it once. It
  read 70 of the 72 tiles and none wrongly, but the whole move was right on 36 of 71: it
  never saw a yellow meeple (this camera shows them amber) and read half the tiles a
  minute late, which put the wrong player on 23 moves. Four fixes since (the figures'
  colour measured on the footage, shadows on a white table, the tile detector trained on
  wider synthetic boards, a figure on the seam of its player's newest tile) bring K to 63
  of 71 (65 with the colour given by hand), on a game they were made on. The broadcast's
  games keep every move, and B and E, which had each lost a meeple the picture barely
  shows, read their true final scores again ([guide/results.md](guide/results.md)).
- **Figure colours other than the broadcast's** are learned from the footage: a colour
  that finds none of its player's figures takes the colour of steady blobs on their newest
  tiles that differ from the tile art. Tried on copies of K recoloured by hand, not on
  filmed games: red is learned, green passes as it is, black is found but the blue
  figures' shading is read as black too.

## How it works

| 1. Camera frame | 2. Find every tile | 3. Read each tile | 4. Find the meeples |
|---|---|---|---|
| ![Camera frame](guide/img/step1_frame.jpg) | ![Detector heat map](guide/img/step2_detector.jpg) | ![Tiles found and read](guide/img/step3_tiles.jpg) | ![Meeples found](guide/img/step4_meeples.jpg) |

1. **Find every tile.** A small detector (0.98 M parameters) finds each face-up tile, so
   the tiles do not have to lie on a straight grid.
2. **Read each tile.** Template matching blended with a small CNN (198k parameters) picks
   one of the 24 tile types and its rotation. The rules throw out readings that cannot be:
   edges must match, and the box holds a fixed number of each tile.
3. **Find the meeples** by colour, on each tile where the detector found it. Where a figure
   stands on its tile, and whether it stands or lies, says which road, city, monastery or
   field it claims.
4. **Close the move** when the turn changes. A chess clock beside the board, if there is
   one, says whose turn it is. The players' own score track, if it is in the picture,
   gives the starting score of a game the camera joined late and shows whether a claim
   nobody could see was really made.
5. **Decode the game.** `vision.decode_moves` solves the finished game as a whole under the
   rules and fills in what was not seen. Scores come from replaying the move log through a
   rules engine.

The code follows the same path: `vision/` (tiles, meeples, clock) → `carcassonne/` (rules,
scoring) → `server/` (WebSocket) → `web/` (dashboard).

## Run it

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

The demo plays a simulated game and needs nothing else:

```bash
.venv/bin/python -m server.app --mode sim --port 8765
```

A recorded game on the dashboard, with the settings behind the results above. `--roi` is
the play area in camera pixels, and `--start` should be a moment before the first tile:

```bash
.venv/bin/python -m server.app --mode video --port 8765 --video GAME.mp4 --start 0 \
    --roi 640,0,1400,1010 --players blue,yellow --seats blue=north,yellow=south \
    --clock placer --det gate,locate,snap --read-past-roi 1 --read-partial 0.4 \
    --meeple-fixes --feature-fixes --meeple-det-box --refuse-orange-figures --claim-fixes
```

Then open http://127.0.0.1:8765. For a live camera, put `--mode camera --camera 0` in place
of `--mode video --video GAME.mp4 --start 0`. If the players' score track is in the picture,
add `--score-track x0,y0,x1,y1`, a rough box round it.

The move log alone, without the dashboard:

```bash
.venv/bin/python -m vision.run_video GAME.mp4 --out run.json   # plus the options above, from --roi on
.venv/bin/python -m vision.decode_moves run.json --out moves.json
```

The footage, the tile art used as templates, the answer keys and the trained weights are
not in this repository. The demo runs as it is. A recorded or live game needs your own
video and tile art, and the detector and classifier trained first
([guide/models.md](guide/models.md)).

## Limits

- Two players, base game, one fixed overhead camera, a plain cloth. All the test games come
  from one broadcast with a blue cloth. On a second table (black cloth) only tile finding
  was tried. On a third (white table, game K) the first run got half the moves right; 63 of
  71 after fixes made on that game.
- Figure colours other than yellow and blue were tried only on recoloured copies of K, not
  on filmed games. Black is the weak one there: the blue figures' shading passes as black.
  A colour learned from the footage comes only after two of its figures stand well inside
  a tile; figures put down before then may be booked late.
- A meeple on a part of a tile the camera never shows cannot be found (the 2 misses on G).
- A game joined in progress: the tiles already on the table are read, but a meeple placed
  and taken back before the camera came cannot be seen. With `--score-track` the game
  starts from the players' own score track (J: move 1's claim and the right total).
  Without it the screen shows points since the join, not totals.
- The score track is used for two things: that starting score, and taking back an
  assumed claim the players never booked (one in nine games, on B, rightly; nothing else
  changed). Whether a marker lies flat (+50) is not read reliably, so the track is
  compared modulo 50.
- A meeple placed and taken back within a second or two is not seen at all. The tracker
  assumes the claim whenever a tile finishes a road or city nobody holds. All 41 such
  claims in the four keys are in the move log (one of them, made before the camera came,
  through the score track). On G it also assumed one that was not made, on the city the
  hidden knight holds; the score track cannot tell, the points are the same.
- Blue meeples are the weak spot. Whether a blue figure stands or lies often cannot be told
  from above at about 60 px per tile, on a blue cloth, so its feature is decided mostly by
  where it stands. On three other games a blue farmer lying next to a road or a city was
  booked on that road or city.
- A figure lying across the border of two tiles can be booked on either tile. One seen
  just across the border is now taken for the same figure (2 misses on J's test run).
- A graphic the broadcast draws over the board can be taken for a meeple. The orange discs
  of this broadcast are told apart by their colour and refused; a mark of another colour
  would not be.
- The play area (`--roi`) has to stop short of the broadcast's own bars and banners. A tile
  under one is read from the part that shows, but only when it lies outside the play area.
- Live scores are less sure than the move log, because one wrong meeple can move a whole
  field or city. The final score is exact on G, H, I, J and B. On A, C, D and E, which
  have no turn-by-turn key, it differs from the broadcast's score box by up to 15. By
  the players' own score track, read by the program after their final count, A is exact
  too and C and D are off for one player only, by 9 and 5
  ([guide/results.md](guide/results.md)).

## More

| Page | What is in it |
|---|---|
| [guide/usage.md](guide/usage.md) | Every option, the screen, camera setup, a moved board, a game joined in progress and the score track, tiles beyond the play area, a new table |
| [guide/results.md](guide/results.md) | How accuracy is measured and every result, game by game |
| [guide/models.md](guide/models.md) | Training the tile detector, the tile classifier and the optional meeple pose CNN |
| [guide/moves.md](guide/moves.md) | The whole-game move decoder and the chess clock |
| [guide/code.md](guide/code.md) | Where things are in the code, and the local data folders |

Tests: `.venv/bin/python -m pytest tests -q` (404 tests).

## Credits

The pictures are frames of the broadcast of the 20th Carcassonne World Championship (2026)
with the tracker's output drawn on them. Carcassonne and its tile artwork belong to Hans im
Glück Verlag. They are shown here only to document the tracker, are not covered by this
repository's licence (GPL v3, which covers the code), and will be taken down on request.
