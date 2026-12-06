#!/usr/bin/env bash
# Claude 2026-11-24: user approved ("Yes, parallelize"). The sequential SDS loop (run_sds_test.sh)
# was stopped after starting col7_1 (Windows PID $1, left running). Remaining conditions run in
# 3 workers with one mkdir lock per condition. Same evaluate_multi_v2.py arguments as
# run_sds_test.sh except a per-worker runs CSV. At the end run_sds_test.sh runs once more: every
# condition is then complete, so it only reconciles results_multi/sds_test/runs.csv (or resumes any
# unfinished one). Then logs/SDS_EVAL_DONE is touched for run_overnight_stats.sh.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
col7_pid="$1"
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
out=results_multi/sds_test
conds=(clu3_0.1 clu3_1 clu9_0.1 clu9_1 row3_1 mixed_1 dots_1_maskerr clu3_1_maskerr)
mkdir -p logs/sds_locks

worker() {
    local w=$1 c
    for c in "${conds[@]}"; do
        mkdir "logs/sds_locks/$c" 2>/dev/null || continue
        echo "$(date +%m-%d_%H:%M) w$w $c start"
        if "$py" -E -B -X utf8 evaluate_multi_v2.py --dataset sds --detector yolo --split test \
            --condition "$c" --seed 401 \
            --models T0s42=runs/T0_yolov8s_sds_s42/weights/last.pt T1s42=runs/T1_yolov8s_sds_s42/weights/last.pt \
            --handlings H0 H1 H2 H3 H4 --imgsz 960 --out-root "$out" \
            --runs-csv "$out/runs_w$w.csv" > "logs/sds_w${w}_$c.out" 2>&1; then
            echo "$(date +%m-%d_%H:%M) w$w $c done"
        else
            echo "$(date +%m-%d_%H:%M) w$w $c FAILED"; return 1
        fi
    done
}

echo "$(date +%m-%d_%H:%M) parallel start"
worker 1 & p1=$!
sleep 120; worker 2 & p2=$!
sleep 120; worker 3 & p3=$!
ok=1
for p in $p1 $p2 $p3; do wait "$p" || ok=0; done
[ "$ok" = 1 ] || { echo "$(date +%m-%d_%H:%M) workers FAILED"; exit 1; }
echo "$(date +%m-%d_%H:%M) workers done; waiting for col7_1 PID $col7_pid"
while tasklist //FI "PID eq $col7_pid" | grep -q " $col7_pid "; do sleep 60; done
echo "$(date +%m-%d_%H:%M) reconcile start"
bash run_sds_test.sh >> logs/sds_reconcile.out 2>&1 || { echo "$(date +%m-%d_%H:%M) reconcile FAILED"; exit 1; }
n=$(find "$out" -name summary.json | wc -l)
echo "$(date +%m-%d_%H:%M) reconcile done; summaries: $n; runs.csv rows: $(($(wc -l < "$out/runs.csv")-1))"
[ "$n" = 142 ] || { echo "expected 142 summaries"; exit 1; }
touch logs/SDS_EVAL_DONE
echo "$(date +%m-%d_%H:%M) SDS_EVAL_DONE"
