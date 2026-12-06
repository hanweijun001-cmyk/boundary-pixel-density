#!/usr/bin/env bash
# Claude 2026-11-24 23:00: supplementary RT-DETR-l test-dev accuracy at imgsz 640 (training size),
# because the val check showed 960 lowers both arms (val AP 21.1/18.6 at 960 vs 26.7/26.5 at 640).
# Primary results stay at 960 (PROTOCOL). Reduced design: defect seed 401 only, all 15 conditions,
# H0-H4, T0s42/T1s42. Accuracy only (not timing), so parallel workers are allowed. Workers: $1 (default 4).
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
out=results_multi/rtdetr_test-dev_640
nw="${1:-3}"
conds=(dots_1 mixed_1 dots_1_maskerr clu9_1 clu3_1 clu3_1_maskerr row3_1 col7_1 col1_1
       dots_0.1 col1_0.1 col7_0.1 clu3_0.1 clu9_0.1 clean)
mkdir -p "$out" logs/rtdetr640_locks
worker() {
    local w=$1 c h
    for c in "${conds[@]}"; do
        mkdir "logs/rtdetr640_locks/$c" 2>/dev/null || continue
        h=(H0 H1 H2 H3 H4); [ "$c" = clean ] && h=(H0)
        echo "$(date +%m-%d_%H:%M) w$w $c start"
        "$py" -E -B -X utf8 evaluate_multi_v2.py --dataset visdrone --detector rtdetr --split test-dev \
            --condition "$c" --seed 401 \
            --models T0s42=runs/T0_rtdetr_l_s42/weights/last.pt T1s42=runs/T1_rtdetr_l_s42/weights/last.pt \
            --handlings "${h[@]}" --imgsz 640 --out-root "$out" --runs-csv "$out/runs_w$w.csv" \
            > "logs/rtdetr640_w${w}_$c.out" 2>&1 \
            && echo "$(date +%m-%d_%H:%M) w$w $c done" || { echo "$(date +%m-%d_%H:%M) w$w $c FAILED"; return 1; }
    done
}
pids=()
for w in $(seq 1 "$nw"); do worker "$w" & pids+=($!); sleep 90; done
ok=1; for p in "${pids[@]}"; do wait "$p" || ok=0; done
[ "$ok" = 1 ] || { echo "$(date +%m-%d_%H:%M) rtdetr640 workers FAILED"; exit 1; }
# reconcile into one runs.csv (all pairs complete -> only appends rows)
for c in "${conds[@]}"; do
    h=(H0 H1 H2 H3 H4); [ "$c" = clean ] && h=(H0)
    "$py" -E -B -X utf8 evaluate_multi_v2.py --dataset visdrone --detector rtdetr --split test-dev \
        --condition "$c" --seed 401 \
        --models T0s42=runs/T0_rtdetr_l_s42/weights/last.pt T1s42=runs/T1_rtdetr_l_s42/weights/last.pt \
        --handlings "${h[@]}" --imgsz 640 --out-root "$out" --runs-csv "$out/runs.csv" > /dev/null 2>&1 || exit 1
done
n=$(find "$out" -name summary.json | wc -l)
echo "$(date +%m-%d_%H:%M) rtdetr640 done; summaries $n (expected 142)"
[ "$n" = 142 ]
