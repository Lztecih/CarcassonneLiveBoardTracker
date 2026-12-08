#!/bin/bash
# The five "board moved" regression cases on game A: three shifts, a turned start, a jump cut.
#   scripts/run_shift_tests.sh m1     ->  data/runs/shift{1,2,3}_m1.json, shift4_turn_m1.json, shift5_cut_m1.json
# Each result file says how long the tracker was lost and whether board and scores match the undisturbed run.
cd "$(dirname "$0")/.." || exit 1
TAG=${1:?usage: run_shift_tests.sh TAG}
PY=.venv/bin/python
R="--roi 640,0,1400,1010 --players blue,yellow --seats blue=north,yellow=south"
V=data/footage/wc2026/final_4fps.mp4
$PY -m vision.shift_test $V --start 560 --at 600 --end 650 --dx 1 --dy 0 $R --out data/runs/shift1_$TAG.json > /dev/null 2>&1
$PY -m vision.shift_test $V --start 1150 --at 1200 --end 1270 --dx 0.5 --dy 0 $R --out data/runs/shift2_$TAG.json > /dev/null 2>&1
$PY -m vision.shift_test $V --start 1150 --at 1200 --end 1270 --dx 2.3 --dy -1.4 $R --out data/runs/shift3_$TAG.json > /dev/null 2>&1
$PY -m vision.shift_test $V --mode turn --start 540 --at 597 --end 660 --angle 10 --dx 0.6 --dy 0.3 $R --out data/runs/shift4_turn_$TAG.json > /dev/null 2>&1
$PY -m vision.shift_test $V --mode cut --start 1150 --at 1200 --skip 120 --end 1400 $R --out data/runs/shift5_cut_$TAG.json > /dev/null 2>&1
echo done > data/runs/shifts_${TAG}_done.txt
