#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

study_python='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
imgsz="${1:-960}"
if [[ "$imgsz" != 960 && "$imgsz" != 640 ]]; then
    echo "Usage: bash run_rtdetr_testdev.sh [960|640]" >&2
    exit 2
fi
out=results_multi/rtdetr_test-dev
models=(
    'T0s42=runs/T0_rtdetr_l_s42/weights/last.pt'
    'T1s42=runs/T1_rtdetr_l_s42/weights/last.pt'
)
conditions=(
    clean dots_0.1 dots_1 col1_0.1 col1_1 col7_0.1 col7_1
    clu3_0.1 clu3_1 clu9_0.1 clu9_1 row3_1 mixed_1 dots_1_maskerr clu3_1_maskerr
)

for condition in "${conditions[@]}"; do
    handlings=(H0 H1 H2 H3 H4)
    if [[ "$condition" == clean ]]; then handlings=(H0); fi
    seeds=(401 502 603)
    if [[ "$condition" == clean ]]; then seeds=(401); fi
    for seed in "${seeds[@]}"; do
        "$study_python" -E -B -X utf8 evaluate_multi_v2.py --dataset visdrone --detector rtdetr --split test-dev \
            --condition "$condition" --seed "$seed" --models "${models[@]}" \
            --handlings "${handlings[@]}" --imgsz "$imgsz" --out-root "$out" --runs-csv "$out/runs.csv"
    done
done
