#!/usr/bin/env bash
# Val development grid (Claude, 2026-11-18): T0s42 and T1s42, seed 401, all 15 conditions x H0-H3 (clean: H0 only).
# Val is for selector development only; reduced grid chosen for time (181 s per run). evaluate.py resumes finished runs.
py="C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe"
declare -A W=( [T0s42]=../train/runs/T0_yolov8s_s42/weights/last.pt [T1s42]=runs/T1_yolov8s_s42/weights/last.pt )
conds="clean dots_0.1 dots_1 col1_0.1 col1_1 col7_0.1 col7_1 clu3_0.1 clu3_1 clu9_0.1 clu9_1 row3_1 mixed_1 dots_1_maskerr clu3_1_maskerr"
for m in T0s42 T1s42; do for c in $conds; do
  hs="H0 H1 H2 H3"; [ "$c" = clean ] && hs="H0"
  for h in $hs; do
    out="results/val/$m/$c/s401/$h"
    [ -f "$out/.done_claude" ] && continue
    "$py" -E -B -X utf8 evaluate.py "${W[$m]}" --split val --condition $c --seed 401 --handling $h --imgsz 960 --output "$out" >> logs/val_dev.out 2>&1 || { echo "FAIL $out"; exit 1; }
    touch "$out/.done_claude"; echo "$(date +%H:%M) done $out"
  done; done; done
echo ALL_DONE
