#!/usr/bin/env bash
# Claude 2026-11-23: user approved running everything overnight. Wait for the RT-DETR test-dev eval
# launcher (bash PID given as $1) to exit, then run the SDS test evaluation (GPU).
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
pid="$1"
echo "$(date +%m-%d_%H:%M) waiting for RT-DETR eval PID $pid"
while tasklist //FI "PID eq $pid" | grep -q " $pid "; do sleep 60; done
echo "$(date +%m-%d_%H:%M) RT-DETR eval finished; rows: $(($(wc -l < results_multi/rtdetr_test-dev/runs.csv)-1))"
touch logs/RTDETR_EVAL_DONE
echo "$(date +%m-%d_%H:%M) sds_test start"
bash run_sds_test.sh && echo "$(date +%m-%d_%H:%M) sds_test done" && touch logs/SDS_EVAL_DONE || echo "$(date +%m-%d_%H:%M) sds_test FAILED"
