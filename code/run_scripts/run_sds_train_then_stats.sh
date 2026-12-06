#!/usr/bin/env bash
# Claude 2026-11-22: user approved pausing the statistics to train SDS (T0 then T1) while the RT-DETR evaluation runs; stats v2 resume afterwards.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py="C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe -E -B -X utf8"
step() { echo "$(date +%m-%d_%H:%M) $1 start"; shift; "$@" || { echo "$(date +%m-%d_%H:%M) FAILED rc=$?: $*"; exit 1; }; }
step sds_T0 $py train_d2_sds.py sds T0
step sds_T1 $py train_d2_sds.py sds T1
echo "$(date +%m-%d_%H:%M) SDS training done; resuming stats v2"
bash run_stats_v2.sh
