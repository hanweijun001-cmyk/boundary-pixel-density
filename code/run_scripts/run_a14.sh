#!/usr/bin/env bash
# Claude 2026-11-28: PROTOCOL Amendment 14. RT-DETR-l T0a/T1a with AdamW (s42), then evaluate as the main study.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
log() { echo "$(date +%m-%d_%H:%M) $*"; }
conds=(clean dots_0.1 dots_1 col1_0.1 col1_1 col7_0.1 col7_1 clu3_0.1 clu3_1 clu9_0.1 clu9_1 row3_1 mixed_1 dots_1_maskerr clu3_1_maskerr)
train() {  # $1 arm $2 run name
  [ -f "runs/$2/wallclock.json" ] && { log "$2 already trained"; return 0; }
  log "$2 train start"
  "$py" -E -B -X utf8 train_d2_sds.py rtdetr "$1" --seed 42 --batch 8 --workers 2 --recipe adamw --name "$2" \
      && log "$2 trained" || { log "$2 FAILED"; return 1; }
}
train T0 T0a_rtdetr_l_s42 || exit 1
train T1 T1a_rtdetr_l_s42 || exit 1
M=(T0a=runs/T0a_rtdetr_l_s42/weights/last.pt T1a=runs/T1a_rtdetr_l_s42/weights/last.pt)
out=results_multi/rtdetr_adamw_test-dev; mkdir -p "$out"
for c in "${conds[@]}"; do
  hs=(H0 H1 H3 H4); [ "$c" = clean ] && hs=(H0)
  "$py" -E -B -X utf8 evaluate_multi_v2.py --dataset visdrone --detector rtdetr --split test-dev --condition "$c" \
      --seed 401 --models "${M[@]}" --handlings "${hs[@]}" --imgsz 960 --out-root "$out" --runs-csv "$out/runs.csv" \
      > "logs/a14_$c.out" 2>&1 && log "eval $c done" || log "eval $c FAILED"
  "$py" -E -B -X utf8 gz_done.py "$out"/*/"$c" >> logs/a14_gz.out 2>&1 || log "gzip $c FAILED"
done
out=results_multi/realmap_rtdetr_adamw; mkdir -p "$out"
for cam in real_decam real_hayabusa real_decamctr; do
  "$py" -E -B -X utf8 evaluate_realmap.py --dataset visdrone --detector rtdetr --split test-dev --condition $cam \
      --seed 401 --models "${M[@]}" --handlings H0 H1 H3 H4 --imgsz 960 --out-root "$out" --runs-csv "$out/runs.csv" \
      > "logs/a14_realmap_$cam.out" 2>&1 && log "realmap $cam done" || log "realmap $cam FAILED"
  "$py" -E -B -X utf8 gz_done.py "$out"/*/"$cam" >> logs/a14_gz.out 2>&1 || log "gzip $cam FAILED"
done
touch logs/A14_DONE; log A14_DONE
