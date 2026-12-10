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

Three recorded two-player tournament games of 71 moves each, scored against turn-by-turn
answer keys made by hand:

| | Game G | Game H | Game I | Together |
|---|---|---|---|---|
| Tiles read right, of 72 | 72 | 72 | 72 | 216 of 216 |
| Whole moves right, of 71 | 69 | 71 | 69 | **209 of 213 (98 %)** |
| Final score read (true) | 75–104 (75–104) | 123–79 (123–79) | 103–96 (107–96) | |

- A whole move counts only if the tile, its cell and rotation, the player and the meeple
  decision are all right.
- The tile and the player are right on all 213 moves. The 4 misses are meeple decisions:
  on G a knight on a part of a tile the camera never shows (2 moves); on I a claim made
  and taken back on the spot that was not inferred, and a blue farmer reported that the
  key does not have.
- G and H were used to build the system. Game I was kept out of tuning and run once per
  change. The last set of changes took G from 68 to 69 and I from 70 to 69; the new miss
  on I has not been traced, because looking into it would be tuning on the held-out game.
  Two of I's right moves are not clean held-out results: one fix was tracked down on game
  I itself, and one came after an extra run of it. The full account is in
  [guide/results.md](guide/results.md) and [guide/usage.md](guide/usage.md).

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
- A meeple on a part of a tile the camera never shows cannot be found, and one placed and
  taken back within a second or two can only be guessed. These are 3 of the 4 missed moves.
- Blue meeples are the weak spot. Whether a blue figure stands or lies often cannot be told
  from above at about 60 px per tile, on a blue cloth, so its feature is decided mostly by
  where it stands. On G and H every meeple that is seen and stays on the board is on the
  right feature; the fourth missed move, on I, is a blue farmer the key does not have, and
  on another game a lying blue farmer was read as standing and booked on the road.
- A graphic the broadcast draws over the board can be taken for a meeple. The orange discs
  of this broadcast are told apart by their colour and refused; a mark of another colour
  would not be.
- The play area (`--roi`) has to stop short of the broadcast's own bars and banners. A tile
  under one is read from the part that shows, but only when it lies outside the play area.
- Live scores are less sure than the move log: on the three games above a player's final
  score was off by 0 to 4 points (exact on G and H), and by up to 6 on two more games
  that have no turn-by-turn key.

## More

| Page | What is in it |
|---|---|
| [guide/usage.md](guide/usage.md) | Every option, the screen, camera setup, a moved board, tiles beyond the play area, a new table |
| [guide/results.md](guide/results.md) | How accuracy is measured and every result, game by game |
| [guide/models.md](guide/models.md) | Training the tile detector, the tile classifier and the optional meeple pose CNN |
| [guide/moves.md](guide/moves.md) | The whole-game move decoder and the chess clock |
| [guide/code.md](guide/code.md) | Where things are in the code, and the local data folders |

Tests: `.venv/bin/python -m pytest tests -q` (300 tests).

## Credits

The pictures are frames of the broadcast of the 20th Carcassonne World Championship (2026)
with the tracker's output drawn on them. Carcassonne and its tile artwork belong to Hans im
Glück Verlag. They are shown here only to document the tracker, are not covered by this
repository's licence (GPL v3, which covers the code), and will be taken down on request.
