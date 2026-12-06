#!/usr/bin/env bash
# Claude 2026-11-25 02:10: the first SDS repeat attempt failed at once (CRLF in the unit list; fixed).
# GPU evaluations now run, so the repeat waits until the machine is quiet: both the overnight chain
# (640 eval + stats) and the real-map run are done. nvidia-smi clock/P-state log is recorded alongside
# (read-only), to test whether the bimodal inference times come from GPU clock states.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
log() { echo "$(date +%m-%d_%H:%M) $*"; }
until [ -e logs/OVERNIGHT_1125_DONE ] && [ -e logs/REALMAP_DONE ]; do sleep 60; done
while tasklist | grep -qi python; do sleep 60; done
log "sds timing repeat start"
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu \
    --format=csv -l 2 > logs/sds_repeat_gpu.csv 2>&1 &
smi=$!
bash run_sds_timing_repeat.sh > logs/sds_timing_repeat2.out 2>&1 && log "sds timing repeat done" || log "sds timing repeat FAILED"
kill $smi 2>/dev/null; taskkill //F //IM nvidia-smi.exe > /dev/null 2>&1
touch logs/SDS_REPEAT_DONE
