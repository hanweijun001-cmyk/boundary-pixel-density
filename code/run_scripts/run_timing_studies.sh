#!/usr/bin/env bash
# Claude 2026-11-24: timing passes for RT-DETR-l (Amendment 6) and SeaDronesSee (Amendment 5), design of
# Amendments 3/7 (every 4th image, 20 warm-up, one model+handling per process, seed 401), run one after
# the other on a quiet machine. CPU load is logged every 5 s to logs/timing_studies_cpu.csv.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
echo "$(date +%m-%d_%H:%M) rtdetr timing start"
bash run_rtdetr_timing.sh 960 || { echo "$(date +%m-%d_%H:%M) rtdetr timing FAILED"; exit 1; }
echo "$(date +%m-%d_%H:%M) rtdetr timing done; units: $(find results_multi/rtdetr_timing -name summary.json | wc -l)"
echo "$(date +%m-%d_%H:%M) sds timing start"
bash run_sds_timing.sh || { echo "$(date +%m-%d_%H:%M) sds timing FAILED"; exit 1; }
echo "$(date +%m-%d_%H:%M) sds timing done; units: $(find results_multi/sds_timing -name summary.json | wc -l)"
echo TIMING_STUDIES_DONE
