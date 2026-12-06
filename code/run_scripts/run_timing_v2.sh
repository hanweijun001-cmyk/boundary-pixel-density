#!/usr/bin/env bash
# PROTOCOL Amendment 7 repeat of the Amendment 3 timing pass (Claude, 2026-11-20): one (model, handling) per process,
# every 4th test-dev image, defect seed 401, T0s42 and T1s42. Accuracy numbers from here are not used.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
models=('T0s42=../train/runs/T0_yolov8s_s42/weights/last.pt' 'T1s42=runs/T1_yolov8s_s42/weights/last.pt')
conditions=(clean dots_0.1 dots_1 col1_0.1 col1_1 col7_0.1 col7_1 clu3_0.1 clu3_1 clu9_0.1 clu9_1 row3_1 mixed_1 dots_1_maskerr clu3_1_maskerr)
for condition in "${conditions[@]}"; do
  handlings=(H0 H1 H2 H3 H4); [[ "$condition" == clean ]] && handlings=(H0)
  for m in "${models[@]}"; do for h in "${handlings[@]}"; do
    "$py" -E -B -X utf8 evaluate_multi.py --split test-dev --condition "$condition" --seed 401 \
      --models "$m" --handlings "$h" --imgsz 960 --every 4 --out-root results_multi/timing_v2
    echo "$(date +%H:%M) timing done $condition ${m%%=*} $h"
  done; done
done
echo TIMING_DONE
