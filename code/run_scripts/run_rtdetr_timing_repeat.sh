#!/usr/bin/env bash
# Claude 2026-11-24 23:00: Amendment 7 validity check failed for RT-DETR (H0 median dots_1 vs
# dots_1_maskerr differ ~40%, both models; CPU log quiet). Repeat once the affected units, decided
# before any repeat result: all units whose median inference time was > 58 ms (dots_1, dots_1_maskerr
# all handlings both models; col7_1 H2 and mixed_1 H2 both models) = 24 units -> rtdetr_timing_b.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
out=results_multi/rtdetr_timing_b
units=()
for c in dots_1 dots_1_maskerr; do for h in H0 H1 H2 H3 H4; do units+=("$c $h"); done; done
units+=("col7_1 H2" "mixed_1 H2")
for m in T0s42 T1s42; do
  for u in "${units[@]}"; do
    set -- $u
    "$py" -E -B -X utf8 evaluate_multi_v2.py --dataset visdrone --detector rtdetr --split test-dev \
        --condition "$1" --seed 401 --models "$m=runs/${m%s42}_rtdetr_l_s42/weights/last.pt" --handlings "$2" \
        --imgsz 960 --every 4 --out-root "$out" --runs-csv "$out/runs.csv"
  done
done
