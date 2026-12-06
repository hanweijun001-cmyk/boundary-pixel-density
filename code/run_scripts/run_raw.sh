#!/usr/bin/env bash
# Claude 2026-11-25: Amendment 10 RAW-domain check. 3 parallel workers over (detector, condition) jobs,
# mkdir locks in logs/raw_locks; engine is resumable, a failed job is retried once. Accuracy only.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p logs/raw_locks logs/raw results_multi/raw_yolo results_multi/raw_rtdetr
conds=(clean dots_0.1 dots_1 col1_0.1 col1_1 col7_0.1 col7_1 clu3_0.1 clu3_1 clu9_0.1 clu9_1 row3_1 mixed_1 dots_1_maskerr clu3_1_maskerr)
yolo=(T0s42=../train/runs/T0_yolov8s_s42/weights/last.pt T0s43=../train/runs/T0_yolov8s_s43/weights/last.pt
      T1s42=runs/T1_yolov8s_s42/weights/last.pt T1s43=runs/T1_yolov8s_s43/weights/last.pt)
rtdetr=(T0s42=runs/T0_rtdetr_l_s42/weights/last.pt T1s42=runs/T1_rtdetr_l_s42/weights/last.pt)
log() { echo "$(date +%m-%d_%H:%M) $*"; }

job() {  # $1 worker, $2 detector, $3 condition
    local w=$1 d=$2 c=$3 models
    mkdir "logs/raw_locks/${d}_$c" 2>/dev/null || return 0
    if [ "$d" = yolo ]; then models=("${yolo[@]}"); else models=("${rtdetr[@]}"); fi
    for try in 1 2; do
        log "w$w $d $c start (try $try)"
        if "$py" -E -B -X utf8 evaluate_raw.py --dataset visdrone --detector "$d" --split test-dev \
            --condition "$c" --seed 401 --models "${models[@]}" --handlings H0 H1 H3 H4 --imgsz 960 \
            --out-root "results_multi/raw_$d" --runs-csv "results_multi/raw_$d/runs_w$w.csv" \
            > "logs/raw/${d}_$c.out" 2>&1; then
            log "w$w $d $c done"
            # 2026-11-25 21:40 (after disk-full failure): gzip this job's outputs right away
            "$py" -E -B -X utf8 gz_done.py results_multi/raw_$d/T*/"$c" >> logs/raw/gz.out 2>&1 \
                && log "w$w $d $c gzipped" || log "w$w $d $c gzip FAILED"
            # then move the finished condition to E:/C: with a junction (writes must stay on F:, reads are fine)
            "$py" -E -B -X utf8 offload.py out "$d" "$c" >> logs/raw/offload.out 2>&1 \
                && log "w$w $d $c offloaded" || log "w$w $d $c offload FAILED"
            return 0
        fi
        log "w$w $d $c FAILED (try $try)"; sleep 30
    done
}

worker() {  # $1 worker, $2 first detector, $3 second detector
    local w=$1 c
    for d in "$2" "$3"; do for c in "${conds[@]}"; do job "$w" "$d" "$c"; done; done
}

log "raw start"
worker 1 yolo rtdetr & p1=$!
sleep 90; worker 2 yolo rtdetr & p2=$!
sleep 90; worker 3 rtdetr yolo & p3=$!
wait $p1 $p2 $p3
touch logs/RAW_DONE; log RAW_DONE
