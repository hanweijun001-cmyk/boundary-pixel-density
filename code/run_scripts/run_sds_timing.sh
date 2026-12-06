#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
# Claude 2026-11-24 17:40: hold until logs/SDS_TIMING_GO exists (user asked to look for a faster SDS timing pass).
while [ ! -e logs/SDS_TIMING_GO ]; do sleep 30; done

study_python='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
imgsz=960
out=results_multi/sds_timing
models=(
    'T0s42=runs/T0_yolov8s_sds_s42/weights/last.pt'
    'T1s42=runs/T1_yolov8s_sds_s42/weights/last.pt'
)
conditions=(
    clean dots_0.1 dots_1 col1_0.1 col1_1 col7_0.1 col7_1
    clu3_0.1 clu3_1 clu9_0.1 clu9_1 row3_1 mixed_1 dots_1_maskerr clu3_1_maskerr
)

for condition in "${conditions[@]}"; do
    handlings=(H0 H1 H2 H3 H4)
    if [[ "$condition" == clean ]]; then handlings=(H0); fi
    for model in "${models[@]}"; do
        for handling in "${handlings[@]}"; do
            "$study_python" -E -B -X utf8 evaluate_multi_v2.py --dataset sds --detector yolo --split test \
                --condition "$condition" --seed 401 --models "$model" --handlings "$handling" \
                --imgsz "$imgsz" --every 4 --out-root "$out" --runs-csv "$out/runs.csv"
        done
    done
done
