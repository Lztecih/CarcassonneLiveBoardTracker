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
answer keys made by hand. G, H and I were used to build the system. J is the test: a game
nobody looked at while building, its key made without the tracker, run once at the end.

| | Game G | Game H | Game I | Game J (test) |
|---|---|---|---|---|
| Tiles read right, of 72 | 72 | 72 | 72 | 72 |
| Whole moves right, of 71 | 69 | 71 | 71 | **66** |
| Final score read (true) | 75–104 (75–104) | 123–79 (123–79) | 107–96 (107–96) | 95–85 (111–86) |

- A whole move counts only if the tile, its cell and rotation, the player and the meeple
  decision are all right.
- The tile and the player are right on all 284 moves. Every miss is a meeple decision.
- **Games used for building: 211 of 213 (99 %).** The 2 misses are one knight on G, on a
  part of a tile the camera never shows.
- **Test game: 66 of 71 (93 %).** The 5 misses:
  - a claim made before the camera came to the table (its first 3 moves are off camera);
  - a claim the tracker assumed and the player did not make;
  - a farmer lying across the border of two tiles: booked right at first, then taken for
    a thief when the road beside it was completed, which also cancelled a claim that had
    been worked out correctly (2 moves);
  - a blue figure at the end of a road, booked as a farmer where the key has a thief.

  None of them comes from a graphic the broadcast drew over the board.
- The broadcast shows no score for J, so its true score is the key replayed under the
  rules. The players' own score track ends near 98–86: about 12 points fewer for yellow than
  the rules give for the board as the key has it. Which is right was not settled.
- Game I was the test before J. Its last two misses were traced and fixed, which makes it
  a building game. The full account is in [guide/results.md](guide/results.md) and
  [guide/usage.md](guide/usage.md).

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
   one, says whose turn it is.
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
of `--mode video --video GAME.mp4 --start 0`.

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
  was tried.
- A meeple on a part of a tile the camera never shows cannot be found (the 2 misses on G).
- A game joined in progress: the tiles already on the table are read, but a meeple placed
  and taken back before the camera came cannot be known (1 miss on J). The screen then
  shows points since the join, not totals.
- A meeple placed and taken back within a second or two is not seen at all. The tracker
  assumes the claim whenever a tile finishes a road or city nobody holds. Of the 40 such
  claims in the four keys it has 38; on J it also assumed one the player did not make.
- Blue meeples are the weak spot. Whether a blue figure stands or lies often cannot be told
  from above at about 60 px per tile, on a blue cloth, so its feature is decided mostly by
  where it stands. On three other games a blue farmer lying next to a road or a city was
  booked on that road or city, and on J a blue figure at the end of a road was booked as a
  farmer.
- A figure lying across the border of two tiles can be booked on either tile and change
  over later (2 of the misses on J).
- A graphic the broadcast draws over the board can be taken for a meeple. The orange discs
  of this broadcast are told apart by their colour and refused; a mark of another colour
  would not be.
- The play area (`--roi`) has to stop short of the broadcast's own bars and banners. A tile
  under one is read from the part that shows, but only when it lies outside the play area.
- Live scores are less sure than the move log, because one wrong meeple can move a whole
  field or city. The final score is exact on G, H and I. On J it is off by 1 and 16
  points, and on five more games, which have no turn-by-turn key, by up to 15.

## More

| Page | What is in it |
|---|---|
| [guide/usage.md](guide/usage.md) | Every option, the screen, camera setup, a moved board, tiles beyond the play area, a new table |
| [guide/results.md](guide/results.md) | How accuracy is measured and every result, game by game |
| [guide/models.md](guide/models.md) | Training the tile detector, the tile classifier and the optional meeple pose CNN |
| [guide/moves.md](guide/moves.md) | The whole-game move decoder and the chess clock |
| [guide/code.md](guide/code.md) | Where things are in the code, and the local data folders |

Tests: `.venv/bin/python -m pytest tests -q` (312 tests).

## Credits

The pictures are frames of the broadcast of the 20th Carcassonne World Championship (2026)
with the tracker's output drawn on them. Carcassonne and its tile artwork belong to Hans im
Glück Verlag. They are shown here only to document the tracker, are not covered by this
repository's licence (GPL v3, which covers the code), and will be taken down on request.
