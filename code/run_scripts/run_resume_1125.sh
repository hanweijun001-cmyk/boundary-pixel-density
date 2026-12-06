#!/usr/bin/env bash
# Claude 2026-11-25 ~03:00: all GPU evaluations failed at 02:39 because F: was full. Free space by moving
# the finished RT-DETR 960 outputs to E: (junction left), then resume: RT-DETR 640 eval + real-map check
# in parallel -> rtdetr640 stats -> SDS timing repeat (quiet machine). Done marker logs/ALL_1125_DONE.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
log() { echo "$(date +%m-%d_%H:%M) $*"; }
log "offload start"
pwsh -NoProfile -File logs/offload_rtdetr.ps1 > logs/offload_rtdetr.out 2>&1 || { log "offload FAILED"; cat logs/offload_rtdetr.out; exit 1; }
cat logs/offload_rtdetr.out; log "F: free $(df -h /f | tail -1 | awk '{print $4}')"
log "rtdetr640 eval (resume) start"
bash run_rtdetr640.sh 3 > logs/rtdetr640_resume.out 2>&1 & p640=$!
sleep 60
bash run_realmap.sh > logs/realmap_resume.out 2>&1 & prm=$!
wait $p640 && log "rtdetr640 eval done" || log "rtdetr640 eval FAILED"
wait $prm; log "realmap finished: $(tail -1 logs/realmap_resume.out)"
log "F: free $(df -h /f | tail -1 | awk '{print $4}')"
if grep -q "rtdetr640 done" logs/rtdetr640_resume.out; then
    bash run_stats_study.sh rtdetr640 6 && log "rtdetr640 stats done" || log "rtdetr640 stats FAILED"
fi
while tasklist | grep -qi python; do sleep 60; done
log "sds timing repeat start"
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu \
    --format=csv -l 2 > logs/sds_repeat_gpu.csv 2>&1 & smi=$!
bash run_sds_timing_repeat.sh > logs/sds_timing_repeat2.out 2>&1 && log "sds timing repeat done" || log "sds timing repeat FAILED"
kill $smi 2>/dev/null; taskkill //F //IM nvidia-smi.exe > /dev/null 2>&1
touch logs/ALL_1125_DONE; log ALL_1125_DONE
