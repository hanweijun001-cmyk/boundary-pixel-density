#!/usr/bin/env bash
# Claude 2026-11-25: after run_raw.sh, run the clean condition (H0 only) for both detectors, then raw_ci.py.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
log() { echo "$(date +%m-%d_%H:%M) $*"; }
until [ -f logs/RAW_DONE ]; do sleep 120; done
yolo=(T0s42=../train/runs/T0_yolov8s_s42/weights/last.pt T0s43=../train/runs/T0_yolov8s_s43/weights/last.pt
      T1s42=runs/T1_yolov8s_s42/weights/last.pt T1s43=runs/T1_yolov8s_s43/weights/last.pt)
rtdetr=(T0s42=runs/T0_rtdetr_l_s42/weights/last.pt T1s42=runs/T1_rtdetr_l_s42/weights/last.pt)
"$py" -E -B -X utf8 evaluate_raw.py --dataset visdrone --detector yolo --split test-dev --condition clean --seed 401 \
    --models "${yolo[@]}" --handlings H0 --imgsz 960 --out-root results_multi/raw_yolo \
    --runs-csv results_multi/raw_yolo/runs_clean.csv > logs/raw/yolo_clean2.out 2>&1 & a=$!
"$py" -E -B -X utf8 evaluate_raw.py --dataset visdrone --detector rtdetr --split test-dev --condition clean --seed 401 \
    --models "${rtdetr[@]}" --handlings H0 --imgsz 960 --out-root results_multi/raw_rtdetr \
    --runs-csv results_multi/raw_rtdetr/runs_clean.csv > logs/raw/rtdetr_clean2.out 2>&1 & b=$!
wait $a && log "yolo clean done" || log "yolo clean FAILED"
wait $b && log "rtdetr clean done" || log "rtdetr clean FAILED"
log "raw_ci start"
"$py" -E -B -X utf8 raw_ci.py > logs/raw_ci.out 2>&1 && log "raw_ci done" || log "raw_ci FAILED"
touch logs/RAW_ALL_DONE
