# Moves: the whole-game decoder and the chess clock

[← Back to the README](../README.md)

## The whole game as 71 moves (`vision/decode_moves.py`)

The tracker's own log holds only what it saw as it happened; a move it did not see is
simply missing. `vision/decode_moves.py` reads a finished (or running) run and answers the
other question: who did what in every move. It solves the whole game at once under what
must be true, and marks what it deduced:

- there are never more moves than tiles on the table (one move is one tile; a finished
  game is the start tile and 71 moves);
- players alternate, and with a clock each stretch of one side running is one turn;
- the board grows connected, with matching edges;
- the box has 72 tiles with fixed counts, so the types of unread tiles are what is left;
- a meeple put on a tile in its own turn has the mover's colour, and one still standing
  on a feature its own tile completed must be on another feature.
- a hidden move the tracker took back is no move: a tile parked on the cloth beside the
  board is first counted as a tile laid where it cannot be read and withdrawn when the
  cloth shows again (J: four such cells had made 75 moves for a box of 71).

```bash
.venv/bin/python -m vision.clock VIDEO --start S --end E --out clock.json        # optional
.venv/bin/python -m vision.decode_moves data/runs/RUN.json --clock clock.json --out moves.json --explain
.venv/bin/python -m vision.compare_turns moves.json data/gt/GAME_turns.json data/gt/GAME_final.json
```

Whole moves right of 71, on the runs of snapshot `n21` (H against its corrected key):

| Game | Tracker's log, no clock, before the blue-meeple fix | Tracker's log (`--clock placer`) | Decoded (with or without the clock) |
|---|---|---|---|
| G | 59 | 64 | 64 |
| H | 59 | 63 | 67 |
| I | 66 | 66 | 66 |

The player is right on all 71 moves of each game when decoded with the clock. G and H
were used to build the decoder; game I was never opened while it was built. Two things
did not go straight: the first version, built on G alone, scored 55 on H (worse than the
log) because a rule that held on G ("a move noticed out of sight and read later was laid
when it was noticed") did not hold on H; and its first meeple rules were thresholds on
blob size and duration that made up for blue figures the tracker could not see. Once the
tracker saw them, those rules produced two new errors on game I and were removed: the
decoder now overrides a meeple the tracker read only where a rule of the game makes that
reading impossible. That costs two moves it used to get right on the older runs (65, 67,
67). What it cannot do: say where a tile that was never read lies (it answers "unknown"
and lists the types that fit), and it inherits the tracker's meeple reading.

## The chess clock (optional)

![Reading the chess clock](img/clock.jpg)

*The clock beside the board: its two displays are found and thresholded; the side whose time is changing is the player to move.*

Tournament games are played with a two-sided chess clock, and it is in the picture in all
eight test games. `vision/clock.py` reads it with ordinary image processing (no trained
model, no digit reading) and the tracker can use it as one more piece of evidence. Without
`--clock` nothing is read and a run is exactly what it was before.

```bash
# the clock alone: whose side runs, every switch, and a check against a turn list
.venv/bin/python -m vision.clock data/footage/wc2026_r/game_g_4fps.mp4 --start 200 --end 1960 \
    --out clock.json --turns data/gt/wc2026_g_turns.json
# a tracked game with the clock as evidence for who laid each tile (two players, --seats needed)
.venv/bin/python -m vision.run_video VIDEO --roi ... --players blue,yellow --seats blue=north,yellow=south --clock placer
```

How it is read:

- **The displays.** A lit LED segment is a bright blue pixel that stands out from its
  neighbourhood (a top-hat on the blue channel), which rejects the blue table cloth. The two
  displays are two equal, elongated blocks of such pixels lying end to end on a dark body.
- **Whose side runs.** The running display's last digits change once a second, so its image
  differs from the one a second earlier; a stopped display does not. A small white lamp
  beside the running display is the second cue. Neither display changing means a pause.
- **A hand over the clock** (skin-coloured pixels, or segments missing) holds the last state.
- **A clock that is pushed aside** is followed by template matching every ten seconds.

It costs under 1 ms per frame. Checked against the turn lists (71 moves a game), read
frame by frame as the tracker reads it:

| Game | Clock ran for the mover as the tile was laid | Exactly one switch after the move | None | Two or more |
|---|---|---|---|---|
| G | 70 | 69 | 2 | 0 |
| H | 71 | 71 | 0 | 0 |
| I | 69 | 69 | 2 | 0 |

G was used to build the reader; H and I were read once (69 and 68 moves with the mover's
clock running) and then used to fix one fault: under one minute the display changes to
seconds and tenths, the digit that changes each second moves to the middle, and the reader
took a running clock for a paused one. The numbers above are after that fix.

In these 213 moves no clock was pressed and pressed back within a turn. What does go wrong
is the opposite: one press that did not register (G), a clock paused while the board is
rebuilt (G), and no presses after the last tiles. So the clock is used as evidence and
never as a rule.

What the tracker does with it (`--clock placer`):

- `placer`. The side that was running 1.5 s before a tile was first read is
  evidence, with weight 0.9, for who laid it, and goes into `vision/turn_order.py` beside
  the alternation of turns and the meeple colours. It changes no timing, so the board and
  the meeples read are the same as without it.

Two more uses were tried and taken out of the code again (kept locally under `archive/`):

- `commit`. A move is over when the placer's clock stops and the other one starts; while the
  placer's clock still runs, "hands off for 8 s" and "calm for 30 s" wait.
- `gate`. A next tile is not placed while the previous placer's clock still runs, for at
  most 10 s.

Whole moves right of 71 (tile, cell, rotation, player, meeple decision), measured with the
first version of the reader on snapshot `n18` (H against its corrected key):

| Game | No clock | `placer` | `placer,commit,gate` |
|---|---|---|---|
| G (used to build it) | 59 | 63 | 63 |
| H (test) | 59 | 61 | 59 |
| I (test) | 66 | 66 | 66 |

- `placer` fixes the moves that were wrong only because of who laid them: all four on G, and
  on H four are put right and two that were right go wrong. On game B, which has no turn
  list, nine tiles change player; all nine were checked by eye (the hand comes from the
  north seat) and are right with the clock. Games A, C, D, E and I do not change at all.
- `commit` and `gate` do what they were meant to only in part: tiles declared laid and then
  taken back fall from 11 to 7 over the eight games. But declaring moves over sooner
  disturbs other parts: game B loses three tiles (the end of the game is called two seconds
  earlier, before three tiles that were read late), two blue meeples on H are read as
  farmers, and game D's final score moves 6 points further off. That is why they were
  taken out.

Limits: one clock model in one room, thresholds chosen on game G; `--clock` needs two
players and `--seats`; the tracker results in the table above were measured before the
reader learned the last-minute display and before it found the clock ahead of the first
move (it used to miss the first two tiles of game G); saving and resuming with the clock on
is tested only on the saved data (a unit test), not on a whole game.
