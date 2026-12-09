# Where things are

[← Back to the README](../README.md)

| Path | What |
|---|---|
| `carcassonne/tiles.json` | The 24 tile types: edges, features, shields, counts |
| `carcassonne/engine.py` | Rules: placement, scoring, majorities, farmers, bag, replay/correction |
| `carcassonne/narrate.py` | Event wording and narrator talking points (the place to translate) |
| `vision/grid.py` | Table colour, tile lattice, which cells are occupied |
| `vision/classify.py`, `edges.py` | Which tile is in a cell: template match + edge reading + shield detector |
| `vision/solve.py` | Rules as error correction (edges must match, bag counts) |
| `vision/meeples.py`, `features.py` | Meeple detection and which feature a meeple claims |
| `vision/meeple_cnn.py`, `build_meeple_set.py`, `train_meeple_cnn.py`, `meeple_pose_logo.py` | The optional pose CNN for meeples: model, crops from the answer keys, training, leave-one-game-out experiment |
| `vision/dataset.py`, `augment.py`, `cnn_model.py`, `train_cnn.py`, `eval_cnn.py`, `eval_games.py` | Harvest crops, train and evaluate the CNN; `eval_games` scores variants crop by crop on other games |
| `vision/det_*.py` | The trained per-tile detector: dataset, synthetic boards, model, training, grid mapping, evaluation, tracker API |
| `vision/compare_run.py`, `compare_scores.py`, `compare_turns.py` | Score a tracked game against the real board, the broadcast's scores, and a turn-by-turn answer key |
| `vision/compare_meeples.py`, `compare_pose.py` | Meeples at the end of a game, and standing / lying readings, against answers checked by eye |
| `vision/eval_board_at.py`, `eval_gt_board.py`, `eval_sheets.py` | Helpers for making and checking answer keys: the board at a given time, a proposed final board, contact sheets |
| `vision/tracker.py` | Video → engine calls: settings, the frame loop, the move log, save / resume |
| `vision/tracking/` | The tracker's parts: `board.py` (lattice, table colour, hands), `relocate.py` (board moved), `tiles.py` (read, place, take back), `meeples.py`, `turns.py` (turn end, scoring, who laid each tile, chess clock) |
| `vision/turn_order.py` | Who laid each tile, inferred over the whole sequence (Viterbi) |
| `vision/decode_moves.py` | The whole game as 71 moves: who did what, deduced under the rules from a run (and the clock) |
| `vision/clock.py` | Reads a two-player chess clock beside the board: whose side runs, every switch |
| `server/app.py` | FastAPI + WebSocket; `sim`, `video`, `camera` modes |
| `web/` | Dashboard (no build step) |
| `scripts/` | Re-run the development games and the board-move cases; the table-cloth and new-table experiments |
| `guide/` | These pages and their pictures |
| `tests/` | Unit tests: rules engine, turn order, chess clock, move decoder, meeple colours |

## Data

None of the folders below is in this repository: footage and tile art are not ours to
publish, and the rest is large or derived from them. `docs/` (slides, figures, demo clips,
`STATE_CONTRACT.md`) is also kept local. The few pictures on these pages are small frames with
the tracker's output drawn on them (see Credits in the README).

No public labelled dataset of photographed Carcassonne tiles exists, so:

- `data/reference/` — reference tile art (2014 and 2021 editions) used as templates.
  Publisher artwork, here for local recognition only: do not redistribute.
- `data/footage/` — test footage (20th World Championship 2026, top-down, eight games).
  Broadcast footage for local evaluation only: do not redistribute.
- `data/gt/` — hand-made answer keys per game: final board, scores over time, meeples at
  the end, and for games G, H and I every turn (`*_turns.json`).
- `data/det/` — frames and labels for the tile detector (real games and synthetic boards).
- `data/snapshots/` — frozen copies of the code each reported run was made with. `n17` is `n16` with unused
  code removed (all eight games give the same output as before); `n18` adds the chess clock and gives the
  same output as `n17` when `--clock` is not used (checked on game G); `n21`, the current one, adds the
  blue-meeple fix, the clock reader that starts before the first move, and the whole-game decoder (its
  tracker is the one the eight games were last run with, as `n20`).
- `data/tiles/` — tile crops harvested for training (final) and testing (semi-final).
