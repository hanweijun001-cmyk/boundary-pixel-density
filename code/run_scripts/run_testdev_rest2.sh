#!/usr/bin/env bash
# Remaining test-dev units after the 2026-11-20 04:47 disk-full stop (Claude). Same command as run_testdev.sh.
# Finished units are not re-checked here: units before 11-19 09:58 recorded the PROTOCOL.md hash
# before Amendments 5-6 were appended, later units the hash after; evaluation code hashes are unchanged.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
study_python='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
models=(
    'T0s42=../train/runs/T0_yolov8s_s42/weights/last.pt'
    'T0s43=../train/runs/T0_yolov8s_s43/weights/last.pt'
    'T1s42=runs/T1_yolov8s_s42/weights/last.pt'
    'T1s43=runs/T1_yolov8s_s43/weights/last.pt'
)
units=("dots_1_maskerr 502" "dots_1_maskerr 603")
for c in clu3_1_maskerr; do for s in 401 502 603; do units+=("$c $s"); done; done
for u in "${units[@]}"; do
    set -- $u
    "$study_python" -E -B -X utf8 evaluate_multi.py --split test-dev \
        --condition "$1" --seed "$2" --models "${models[@]}" \
        --handlings H0 H1 H2 H3 H4 --imgsz 960 --out-root results_multi/test-dev
done
echo REST_DONE
