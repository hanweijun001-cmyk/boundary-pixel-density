#!/usr/bin/env bash
# Claude 2026-11-24: user asked to use more of the machine. Replaces the run_sds_parallel.sh
# controller (stopped; its 3 running evaluate processes keep going, Windows PIDs in $1 $2 $3).
# Workers 4 and 5 start now; workers 1-3 each wait for one old PID to exit first. Same per-condition
# mkdir locks (logs/sds_locks), same evaluate_multi_v2.py arguments. Then reconcile and done marker.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
old=("$1" "$2" "$3")
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
out=results_multi/sds_test
conds=(clu3_0.1 clu3_1 clu9_0.1 clu9_1 row3_1 mixed_1 dots_1_maskerr clu3_1_maskerr)

alive() { tasklist //FI "PID eq $1" | grep -q " $1 "; }

worker() {
    local w=$1 wait_pid=$2 c
    if [ -n "$wait_pid" ]; then while alive "$wait_pid"; do sleep 60; done; fi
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

echo "$(date +%m-%d_%H:%M) parallel5 start; old PIDs ${old[*]}"
worker 4 "" & p4=$!
sleep 120; worker 5 "" & p5=$!
worker 1 "${old[0]}" & p1=$!
worker 2 "${old[1]}" & p2=$!
worker 3 "${old[2]}" & p3=$!
ok=1
for p in $p1 $p2 $p3 $p4 $p5; do wait "$p" || ok=0; done
[ "$ok" = 1 ] || { echo "$(date +%m-%d_%H:%M) workers FAILED"; exit 1; }
for p in "${old[@]}"; do while alive "$p"; do sleep 60; done; done
echo "$(date +%m-%d_%H:%M) reconcile start"
bash run_sds_test.sh >> logs/sds_reconcile.out 2>&1 || { echo "$(date +%m-%d_%H:%M) reconcile FAILED"; exit 1; }
n=$(find "$out" -name summary.json | wc -l)
echo "$(date +%m-%d_%H:%M) reconcile done; summaries: $n; runs.csv rows: $(($(wc -l < "$out/runs.csv")-1))"
[ "$n" = 142 ] || { echo "expected 142 summaries"; exit 1; }
touch logs/SDS_EVAL_DONE
echo "$(date +%m-%d_%H:%M) SDS_EVAL_DONE"
