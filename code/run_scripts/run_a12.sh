#!/usr/bin/env bash
# Claude 2026-11-27: PROTOCOL Amendment 12. RT-DETR-l s43: train T0, T1, T1w (one at a time), then evaluate
# test-dev seed 401 (15 conditions, H0 H1 H3 H4; clean H0) and the three real maps (T0/T1). Writes logs/A12_DONE.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
log() { echo "$(date +%m-%d_%H:%M) $*"; }
conds=(clean dots_0.1 dots_1 col1_0.1 col1_1 col7_0.1 col7_1 clu3_0.1 clu3_1 clu9_0.1 clu9_1 row3_1 mixed_1 dots_1_maskerr clu3_1_maskerr)
train() {  # $1 script $2 arm $3 run name
  [ -f "runs/$3/wallclock.json" ] && { log "$3 already trained"; return 0; }
  log "$3 train start"
  "$py" -E -B -X utf8 "$1" rtdetr "$2" --seed 43 --batch 8 --workers 2 && log "$3 trained" || { log "$3 FAILED"; return 1; }
}
train train_d2_sds.py T0 T0_rtdetr_l_s43 || exit 1
train train_d2_sds.py T1 T1_rtdetr_l_s43 || exit 1
train train_d2_weak.py T1 T1w_rtdetr_l_s43 || exit 1
evaljob() {  # $1 out root, rest = models
  local out=$1 c hs; shift
  mkdir -p "$out"
  for c in "${conds[@]}"; do
    hs=(H0 H1 H3 H4); [ "$c" = clean ] && hs=(H0)
    "$py" -E -B -X utf8 evaluate_multi_v2.py --dataset visdrone --detector rtdetr --split test-dev --condition "$c" \
        --seed 401 --models "$@" --handlings "${hs[@]}" --imgsz 960 --out-root "$out" --runs-csv "$out/runs.csv" \
        > "logs/a12_$(basename "$out")_$c.out" 2>&1 && log "eval $out $c done" || log "eval $out $c FAILED"
    "$py" -E -B -X utf8 gz_done.py "$out"/*/"$c" >> logs/a12_gz.out 2>&1 || log "gzip $out $c FAILED"
  done
}
evaljob results_multi/rtdetr_test-dev_s43 T0s43=runs/T0_rtdetr_l_s43/weights/last.pt T1s43=runs/T1_rtdetr_l_s43/weights/last.pt
evaljob results_multi/t1w_rtdetr_s43 T1ws43=runs/T1w_rtdetr_l_s43/weights/last.pt
for cam in real_decam real_hayabusa real_decamctr; do
  "$py" -E -B -X utf8 evaluate_realmap.py --dataset visdrone --detector rtdetr --split test-dev --condition $cam \
      --seed 401 --models T0s43=runs/T0_rtdetr_l_s43/weights/last.pt T1s43=runs/T1_rtdetr_l_s43/weights/last.pt \
      --handlings H0 H1 H3 H4 --imgsz 960 --out-root results_multi/realmap_rtdetr --runs-csv results_multi/realmap_rtdetr/runs.csv \
      > "logs/a12_realmap_$cam.out" 2>&1 && log "realmap $cam done" || log "realmap $cam FAILED"
done
touch logs/A12_DONE; log A12_DONE
