#!/usr/bin/env bash
# Claude 2026-11-28: PROTOCOL Amendment 13 (best.pt sensitivity). Waits for logs/A12_DONE, merges the amendment
# into PROTOCOL.md (backup first), then evaluates best.pt of the s43 RT-DETR-l runs exactly as Amendment 12. Writes logs/A13_DONE.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
log() { echo "$(date +%m-%d_%H:%M) $*"; }
log "waiting for A12_DONE"
while [ ! -f logs/A12_DONE ]; do sleep 300; done
cp ../PROTOCOL.md ../logs_PROTOCOL_before_A13_$(date +%Y-%m-%d).bak
cat ../logs_PROTOCOL_pending_amendment13.md >> ../PROTOCOL.md && log "A13 merged; PROTOCOL sha $(sha256sum ../PROTOCOL.md | cut -c1-16)"
conds=(clean dots_0.1 dots_1 col1_0.1 col1_1 col7_0.1 col7_1 clu3_0.1 clu3_1 clu9_0.1 clu9_1 row3_1 mixed_1 dots_1_maskerr clu3_1_maskerr)
evaljob() {  # $1 out root, rest = models
  local out=$1 c hs; shift
  mkdir -p "$out"
  for c in "${conds[@]}"; do
    hs=(H0 H1 H3 H4); [ "$c" = clean ] && hs=(H0)
    "$py" -E -B -X utf8 evaluate_multi_v2.py --dataset visdrone --detector rtdetr --split test-dev --condition "$c" \
        --seed 401 --models "$@" --handlings "${hs[@]}" --imgsz 960 --out-root "$out" --runs-csv "$out/runs.csv" \
        > "logs/a13_$(basename "$out")_$c.out" 2>&1 && log "eval $out $c done" || log "eval $out $c FAILED"
    "$py" -E -B -X utf8 gz_done.py "$out"/*/"$c" >> logs/a13_gz.out 2>&1 || log "gzip $out $c FAILED"
  done
}
evaljob results_multi/rtdetr_test-dev_s43_best T0s43b=runs/T0_rtdetr_l_s43/weights/best.pt T1s43b=runs/T1_rtdetr_l_s43/weights/best.pt
evaljob results_multi/t1w_rtdetr_s43_best T1ws43b=runs/T1w_rtdetr_l_s43/weights/best.pt
for cam in real_decam real_hayabusa real_decamctr; do
  "$py" -E -B -X utf8 evaluate_realmap.py --dataset visdrone --detector rtdetr --split test-dev --condition $cam \
      --seed 401 --models T0s43b=runs/T0_rtdetr_l_s43/weights/best.pt T1s43b=runs/T1_rtdetr_l_s43/weights/best.pt \
      --handlings H0 H1 H3 H4 --imgsz 960 --out-root results_multi/realmap_rtdetr_best --runs-csv results_multi/realmap_rtdetr_best/runs.csv \
      > "logs/a13_realmap_$cam.out" 2>&1 && log "realmap $cam done" || log "realmap $cam FAILED"
done
touch logs/A13_DONE; log A13_DONE
