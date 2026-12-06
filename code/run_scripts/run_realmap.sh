#!/usr/bin/env bash
# Claude 2026-11-24: real-map check (user approved). Waits until the overnight chain has finished all
# timing work (log line "rtdetr640 eval start"), then: smoke test (25 images) -> YOLO 4 models -> RT-DETR.
# Accuracy only; runs beside the 640 evaluation.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
log() { echo "$(date +%m-%d_%H:%M) $*"; }
until grep -q "rtdetr640 eval start" logs/overnight_1125.out 2>/dev/null; do
    grep -q "timing chain FAILED" logs/overnight_1125.out 2>/dev/null && { log "chain failed; stop"; exit 1; }
    sleep 60
done
yolo=(T0s42=../train/runs/T0_yolov8s_s42/weights/last.pt T0s43=../train/runs/T0_yolov8s_s43/weights/last.pt
      T1s42=runs/T1_yolov8s_s42/weights/last.pt T1s43=runs/T1_yolov8s_s43/weights/last.pt)
rtdetr=(T0s42=runs/T0_rtdetr_l_s42/weights/last.pt T1s42=runs/T1_rtdetr_l_s42/weights/last.pt)
log "smoke start"
"$py" -E -B -X utf8 evaluate_realmap.py --dataset visdrone --detector yolo --split test-dev --condition real_decam \
    --seed 401 --models "${yolo[@]:2:1}" --handlings H0 H4 --imgsz 960 --limit 25 \
    --out-root results_multi/_smoke_realmap --runs-csv results_multi/_smoke_realmap/runs.csv \
    && log "smoke ok" || { log "smoke FAILED"; exit 1; }
for cam in real_decam real_hayabusa real_decamctr; do
    log "yolo $cam start"
    "$py" -E -B -X utf8 evaluate_realmap.py --dataset visdrone --detector yolo --split test-dev --condition $cam \
        --seed 401 --models "${yolo[@]}" --handlings H0 H1 H2 H3 H4 --imgsz 960 \
        --out-root results_multi/realmap_yolo --runs-csv results_multi/realmap_yolo/runs.csv \
        && log "yolo $cam done" || log "yolo $cam FAILED"
done
for cam in real_decam real_hayabusa real_decamctr; do
    log "rtdetr $cam start"
    "$py" -E -B -X utf8 evaluate_realmap.py --dataset visdrone --detector rtdetr --split test-dev --condition $cam \
        --seed 401 --models "${rtdetr[@]}" --handlings H0 H1 H2 H3 H4 --imgsz 960 \
        --out-root results_multi/realmap_rtdetr --runs-csv results_multi/realmap_rtdetr/runs.csv \
        && log "rtdetr $cam done" || log "rtdetr $cam FAILED"
done
touch logs/REALMAP_DONE
log REALMAP_DONE
