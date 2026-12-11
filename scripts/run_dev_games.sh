#!/bin/bash
# Run the tracker once on every development game (h only when named) and write data/runs/<game>_<TAG>.{json,log}.
#   scripts/run_dev_games.sh m1            # all six games, one after another (about 80 minutes)
#   scripts/run_dev_games.sh m1 g e        # only the games named (a b c d e g h i j k)
#   DET=gate,locate,snap scripts/run_dev_games.sh d1   # same, with the trained per-tile detector switched on
#   CLOCK=placer scripts/run_dev_games.sh k1   # same, reading the chess clock beside the board
#   EXTRA="--read-past-roi 1 --meeple-fixes" scripts/run_dev_games.sh x1   # any other option of vision.run_video
# Games H, I, J and K (development games since their clean tests) run only when named.
# K is from other footage: no chess clock in view, so --clock is left out for it; its yellow figures are
# darker and more amber than the broadcast's (--figure-colour, measured with python -m vision.meeples).
# --score-track is each game's rough box round the players' score card (the card is found inside it).
cd "$(dirname "$0")/.." || exit 1
TAG=${1:?usage: run_dev_games.sh TAG [games...]}; shift
GAMES=${*:-g e d a b c}
PY=.venv/bin/python
P="--players blue,yellow --seats blue=north,yellow=south"
X="${DET:+--det $DET} ${CLOCK:+--clock $CLOCK} ${EXTRA:-}"   # DET=gate,locate,snap: trained per-tile detector; CLOCK=...: chess clock
seq_() { python3 -c "print(','.join(str(t) for t in range($1,$2,$3)))"; }
for g in $GAMES; do
  case $g in
    a) $PY -u -m vision.run_video data/footage/wc2026/final_4fps.mp4 --start 365 --end 2450 --roi 640,0,1400,1010 $P $X \
         --score-track 360,220,680,640 --checkpoints "$(seq_ 620 2381 80)" --out data/runs/final_$TAG.json > data/runs/final_$TAG.log 2>&1 ;;
    b) # the play area stops short of the broadcast's bars (top to y=60, bottom from y=1022): a tile under one is
       # read from its visible part (--read-past-roi 1 --read-partial 0.4); inside the play area it was read late
       $PY -u -m vision.run_video data/footage/wc2026_semi/semi_4fps.mp4 --start 92 --end 2060 --roi 680,60,1360,1020 $P $X \
         --score-track 360,220,700,770 --checkpoints "$(seq_ 100 2061 20)" --out data/runs/semi_$TAG.json > data/runs/semi_$TAG.log 2>&1 ;;
    c) $PY -u -m vision.run_video data/footage/wc2026_qf/qf_4fps.mp4 --start 112 --end 1645 --roi 650,60,1570,1010 $P $X \
         --score-track 360,375,650,770 --checkpoints "$(seq_ 120 1646 20)" --out data/runs/qf_$TAG.json > data/runs/qf_$TAG.log 2>&1 ;;
    d) $PY -u -m vision.run_video data/footage/wc2026_r/game_d_4fps.mp4 --start 60 --end 1780 --roi 650,60,1800,1010 $P $X \
         --score-track 360,375,650,770 --checkpoints "$(seq_ 130 1631 60)" --out data/runs/d_$TAG.json > data/runs/d_$TAG.log 2>&1 ;;
    e) $PY -u -m vision.run_video data/footage/wc2026_r/game_e_4fps.mp4 --start 10 --end 1960 --roi 650,0,1500,1010 $P $X \
         --score-track 360,375,650,770 --checkpoints "112,$(seq_ 140 1821 60),1848,1880,1940" --out data/runs/e_$TAG.json > data/runs/e_$TAG.log 2>&1 ;;
    g) # the true first player is yellow; blue,yellow is passed on purpose (an operator can get it wrong)
       $PY -u -m vision.run_video data/footage/wc2026_r/game_g_4fps.mp4 --start 200 --end 1960 --roi 650,0,1500,1010 $P $X \
         --score-track 360,375,650,770 --checkpoints "400,445,$(seq_ 505 1766 60),1803,1825,1885,1945" --out data/runs/g_$TAG.json > data/runs/g_$TAG.log 2>&1 ;;
    h) $PY -u -m vision.run_video data/footage/wc2026_r/game_h_4fps.mp4 --start 120 --end 2100 --roi 650,0,1800,1010 $P $X \
         --score-track 410,380,685,775 --checkpoints "$(seq_ 172 1913 60),1798,1975" --out data/runs/h_$TAG.json > data/runs/h_$TAG.log 2>&1 ;;
    i) # the true first player is yellow; blue,yellow is passed on purpose (as in the clean test, data/runs/i_test1.json)
       $PY -u -m vision.run_video data/footage/wc2026_r/game_i_4fps.mp4 --start 300 --end 2190 --roi 650,0,1800,1010 $P $X \
         --score-track 360,375,650,770 --checkpoints "$(seq_ 360 1981 60),2045,2160" --out data/runs/i_$TAG.json > data/runs/i_$TAG.log 2>&1 ;;
    j) # the picture comes to the table three moves in: the game starts from the players' own score track
       # (--score-track, the card left of the board); the true first player is yellow and blue,yellow is passed
       # on purpose; same play area as H and I (the same table of the same broadcast)
       $PY -u -m vision.run_video data/footage/wc2026_r/game_j_4fps.mp4 --start 42 --end 1935 --roi 650,0,1800,1010 $P $X \
         --score-track 410,380,685,775 \
         --checkpoints "$(seq_ 100 1461 60),1490,1530" --out data/runs/j_$TAG.json > data/runs/j_$TAG.log 2>&1 ;;
    k) $PY -u -m vision.run_video data/footage/dm2023/game_k_4fps.mp4 --start 45 --end 2780 --roi 420,80,1530,1027 \
         --players yellow,blue --seats blue=north,yellow=south ${DET:+--det $DET} ${EXTRA:-} \
         --score-track 0,440,334,682 --figure-colour yellow=143,127,186 \
         --checkpoints "$(seq_ 100 2641 60),2600,2620,2700" --out data/runs/k_$TAG.json > data/runs/k_$TAG.log 2>&1 ;;
    *) echo "unknown game: $g" >&2 ;;
  esac
done
echo "$GAMES" > data/runs/${TAG}_done.txt
