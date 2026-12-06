#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

study_python='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
"$study_python" -E -B -X utf8 -c '
from selector import RULE_AMENDMENT
if RULE_AMENDMENT is None:
    raise SystemExit("Freeze the dated val-only H4 rule before test-dev")
'

models=(
    'T0s42=../train/runs/T0_yolov8s_s42/weights/last.pt'
    'T0s43=../train/runs/T0_yolov8s_s43/weights/last.pt'
    'T1s42=runs/T1_yolov8s_s42/weights/last.pt'
    'T1s43=runs/T1_yolov8s_s43/weights/last.pt'
)
conditions=(
    clean dots_0.1 dots_1 col1_0.1 col1_1 col7_0.1 col7_1
    clu3_0.1 clu3_1 clu9_0.1 clu9_1 row3_1 mixed_1 dots_1_maskerr clu3_1_maskerr
)

for condition in "${conditions[@]}"; do
    handlings=(H0 H1 H2 H3 H4)
    if [[ "$condition" == clean ]]; then
        handlings=(H0)
    fi
    seeds=(401 502 603)
    if [[ "$condition" == clean ]]; then seeds=(401); fi  # clean has no defect seed (Claude)
    for seed in "${seeds[@]}"; do
        # The engine checks provenance, skips completed pairs and chunks, and
        # reconciles the CSV if a previous invocation stopped after summary.json.
        "$study_python" -E -B -X utf8 evaluate_multi.py --split test-dev \
            --condition "$condition" --seed "$seed" --models "${models[@]}" \
            --handlings "${handlings[@]}" --imgsz 960 --out-root results_multi/test-dev
    done
done
