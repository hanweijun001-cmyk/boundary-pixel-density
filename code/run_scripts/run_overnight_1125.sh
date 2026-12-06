#!/usr/bin/env bash
# Claude 2026-11-24 23:10: user asked to keep the experiments going overnight without stopping.
# Order: (wait SDS timing) -> RT-DETR timing repeat (quiet) -> SDS timing repeat if its check fails
# (quiet) -> C7 latency table -> RT-DETR 640 accuracy (3 workers) -> stats for rtdetr640 -> done marker.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
log() { echo "$(date +%m-%d_%H:%M) $*"; }
until grep -q TIMING_STUDIES_DONE logs/timing_studies.out; do
    grep -q FAILED logs/timing_studies.out && { log "timing chain FAILED; stop"; exit 1; }
    sleep 60
done
log "SDS timing done; units: $(find results_multi/sds_timing -name summary.json | wc -l)"
log "rtdetr timing repeat start"
bash run_rtdetr_timing_repeat.sh > logs/rtdetr_timing_repeat.out 2>&1 && log "rtdetr timing repeat done ($(find results_multi/rtdetr_timing_b -name summary.json | wc -l) units)" || log "rtdetr timing repeat FAILED"
log "sds timing check/repeat start"
bash run_sds_timing_repeat.sh > logs/sds_timing_repeat.out 2>&1 && log "sds timing repeat step done ($(wc -l < logs/sds_slow_units.txt) units)" || log "sds timing repeat FAILED"
"$py" -E -B -X utf8 c7_latency.py > logs/c7_latency.out 2>&1 && log "c7_latency done" || log "c7_latency FAILED"
log "rtdetr640 eval start"
if bash run_rtdetr640.sh 3 > logs/rtdetr640.out 2>&1; then
    log "rtdetr640 eval done"
    bash run_stats_study.sh rtdetr640 6 && log "rtdetr640 stats done" || log "rtdetr640 stats FAILED"
else
    log "rtdetr640 eval FAILED"
fi
touch logs/OVERNIGHT_1125_DONE
log OVERNIGHT_1125_DONE
