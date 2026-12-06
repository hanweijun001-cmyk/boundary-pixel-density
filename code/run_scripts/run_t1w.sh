#!/usr/bin/env bash
# Claude 2026-11-26: PROTOCOL Amendment 11 (M4). Train T1w RT-DETR-l then T1w YOLOv8s (p=0.25, seed 42),
# then evaluate each on test-dev seed 401, all 15 conditions, H0 H1 H3 H4 (clean H0), gzip each finished condition.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
log() { echo "$(date +%m-%d_%H:%M) $*"; }
conds=(clean dots_0.1 dots_1 col1_0.1 col1_1 col7_0.1 col7_1 clu3_0.1 clu3_1 clu9_0.1 clu9_1 row3_1 mixed_1 dots_1_maskerr clu3_1_maskerr)
while pgrep -f gpu_repair_timing >/dev/null 2>&1 || [ ! -f results_multi/gpu_repair/gpu_repair.md ]; do sleep 60; done
log "M3 done, start training"
if [ ! -f runs/T1w_rtdetr_l_s42/weights/last.pt ] || [ ! -f runs/T1w_rtdetr_l_s42/wallclock.json ]; then
  "$py" -E -B -X utf8 train_d2_weak.py rtdetr T1 --batch 8 --workers 2 && log "rtdetr T1w trained" || { log "rtdetr T1w FAILED"; exit 1; }
fi
if [ ! -f runs/T1w_yolov8s_s42/wallclock.json ]; then
  "$py" -E -B -X utf8 train_T1w.py 42 && log "yolo T1w trained" || { log "yolo T1w FAILED"; exit 1; }
fi
evaljob() {  # $1 detector $2 weights $3 out
  local d=$1 wt=$2 out=$3 c hs
  for c in "${conds[@]}"; do
    hs=(H0 H1 H3 H4); [ "$c" = clean ] && hs=(H0)
    [ -f "$out/T1ws42/$c/s401/H0/summary.json" ] && [ "$c" = clean ] && continue
    "$py" -E -B -X utf8 evaluate_multi_v2.py --dataset visdrone --detector "$d" --split test-dev --condition "$c" \
        --seed 401 --models "T1ws42=$wt" --handlings "${hs[@]}" --imgsz 960 --out-root "$out" --runs-csv "$out/runs.csv" \
        > "logs/t1w_${d}_$c.out" 2>&1 && log "eval $d $c done" || { log "eval $d $c FAILED"; continue; }
    "$py" -E -B -X utf8 gz_done.py "$out"/T1ws42/"$c" >> logs/t1w_gz.out 2>&1 || log "gzip $d $c FAILED"
  done
}
mkdir -p results_multi/t1w_yolo results_multi/t1w_rtdetr
evaljob yolo runs/T1w_yolov8s_s42/weights/last.pt results_multi/t1w_yolo
evaljob rtdetr runs/T1w_rtdetr_l_s42/weights/last.pt results_multi/t1w_rtdetr
touch logs/T1W_DONE; log T1W_DONE
