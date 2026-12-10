# Carcassonne live board tracker

An overhead camera watches a real game of Carcassonne (base game, 72 tiles) and writes the
**move log**: for every turn, who laid which tile where, and what they did with a meeple.
A live dashboard shows the board as it was read, the moves, the scores and the tiles left
in the bag.

![The dashboard following a recorded game](guide/img/demo.gif)

*Turns 18 to 29 of a recorded game, sped up. From the left: the camera, the board as the system
read it, the move list, the tiles left in the bag, the scores. Player names are replaced
by Lz1 and Lz2.*

## How well it works

Three recorded two-player tournament games, 71 moves each, scored against turn-by-turn
answer keys made by hand:

| | Game G | Game H | Game I | Together |
|---|---|---|---|---|
| Tiles read, of 72 | 72 | 72 | 72 | 216 of 216 |
| Tiles read wrong | 0 | 0 | 0 | 0 |
| Whole moves right, of 71 | 68 | 71 | 70 | **209 of 213 (98 %)** |

A whole move counts only if the tile, its cell and rotation, the player and the meeple
decision are all right. The player is right on all 213 moves. All 4 moves missed are
meeple decisions, 3 of them about blue meeples (see [Limits](#limits)).

G and H were used to build the system. Game I was kept out of tuning and run once per
change, with one exception: `--meeple-fixes` repairs a fault that was tracked down on game
I's turn 54, so that one move is not a held-out result. `--feature-fixes` was worked out
on G and H and gained one move on each; game I stayed
at 69. `--meeple-det-box` measures meeples on each tile as the detector found it, which
by itself changed no move. With it a blue figure is no longer read "lying" against the
blue cloth, a rule worked out on G, B and D, and that put right the blue knight of game I's
turn 4 (69 to 70). Game I had been run once with the option before the rule was added, so
this move is not a clean held-out result either.
Settings: `--clock placer --det gate,locate,snap --read-past-roi 1 --read-partial 0.4 --meeple-fixes --feature-fixes --meeple-det-box`,
then `vision.decode_moves`. Every number, and what went wrong on the way, is in
[guide/results.md](guide/results.md) and [guide/usage.md](guide/usage.md).

## How it works

| 1. Camera frame | 2. Find every tile | 3. Read each tile | 4. Find the meeples |
|---|---|---|---|
| ![Camera frame](guide/img/step1_frame.jpg) | ![Detector heat map](guide/img/step2_detector.jpg) | ![Tiles found and read](guide/img/step3_tiles.jpg) | ![Meeples found](guide/img/step4_meeples.jpg) |

- **Find every tile.** A small detector (0.98 M parameters) gives one peak per face-up
  tile, so the board does not have to lie on a straight grid.
- **Read each tile.** Each tile is cut out and matched against the 24 tile types in every
  rotation: template matching blended with a small CNN (198k parameters). The rules then
  throw out readings that cannot be (edges must match, the box holds a fixed number of
  each tile).
- **Find the meeples** by colour, on each tile as the detector found it. Where one stands
  on its tile, and whether it stands or lies, says which road, city, monastery or field it
  claims.
- **Close the move** when the turn changes. A chess clock beside the board, if there is
  one, says whose turn it is. `vision.decode_moves` then solves the finished game as a
  whole and fills in what was not seen.
- **Score** by replaying the move log through a rules engine.

```mermaid
flowchart LR
  cam["camera / video"] --> vision["vision/<br/>tiles, meeples, clock"]
  vision --> rules["carcassonne/<br/>rules, scoring"]
  rules --> server["server/<br/>WebSocket"]
  server --> web["web/<br/>dashboard"]
```

## Try it

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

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

This repository holds the code, the tests and these pages. The footage, the tile art used
as templates, the answer keys and the trained weights stay local, so a recorded game needs
your own video, and the trained classifier and detector are skipped until you train them
([guide/models.md](guide/models.md)). The demo runs as it is.

## Limits

- Two players, base game, one fixed overhead camera, a plain cloth. All the test games
  come from one broadcast with a blue cloth; on a second table (black cloth) only tile
  finding was tried.
- A tile that is never wholly in the picture is read only with `--read-partial` (two each in
  games G and H). A meeple on its visible part is found with `--meeple-fixes`; one on its
  hidden part cannot be seen at all (a knight in game G, which costs two moves).
- **Blue meeples are still the weak spot.** Of the 4 wrong meeple decisions, 3 are blue:
  a knight that is never in the picture (two moves) and a claim made and taken back on the
  spot. Every meeple seen on these three games that stays on the board is now on the right
  feature, but for blue that rests more on where the figure stands than on its pose. Whether
  a blue figure stands or lies (lying = farmer) often cannot be told from above at about
  60 px per tile: on games G and H the pose reader has no answer for 15 of 25 blue figures
  (2 of 24 yellow ones) when the feature is decided, and then goes by where the figure
  stands. For 13 of the 15 no look at the settled figure could be read; the case checked on
  the footage is a figure at the edge of the board, whose outline is cut there. With `--feature-fixes`
  the pose is read again later and 7 of the 15 then read "standing", rightly. Only a late
  "standing" is trusted: the 3 late "lying" readings met on five games were all wrong,
  and of the 10 late "standing" ones on G, H and I one was wrong (game I, where it did no
  harm). These counts are from runs without `--meeple-det-box`. With it 14 of the 25 blue
  figures are without an answer, and a blue figure is never read "lying" against the blue
  cloth: of 10 such readings 7 were of knights. A CNN trained
  for the pose was confidently wrong on 3 to 6 of 24 blue figures, whatever was tried, so
  it is not used for blue ([guide/models.md](guide/models.md)).
  Better pictures of blue figures (closer, or higher resolution) are what is missing.
- A meeple placed and taken back within a second or two can only be guessed.
- Live scores are less sure than the move log: on these three games a player's final score
  was off by 0 to 4 points.

## More

| Page | What is in it |
|---|---|
| [guide/usage.md](guide/usage.md) | Options, the screen, camera setup, a moved board, tiles beyond the play area, a new table |
| [guide/results.md](guide/results.md) | How accuracy is measured and every result, game by game |
| [guide/models.md](guide/models.md) | Training the tile classifier, the tile detector and the meeple pose CNN |
| [guide/moves.md](guide/moves.md) | The whole-game move decoder and the chess clock |
| [guide/code.md](guide/code.md) | Where things are in the code, and the local data folders |

Tests: `.venv/bin/python -m pytest tests -q` (281 tests).

## Credits

The pictures are frames of the broadcast of the 20th Carcassonne World Championship (2026)
with the tracker's output drawn on them. Carcassonne and its tile artwork belong to Hans im
Glück Verlag. They are shown here only to document the tracker, are not covered by this
repository's licence (GPL v3, which covers the code), and will be taken down on request.
