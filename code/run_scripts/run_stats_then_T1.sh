#!/usr/bin/env bash
# Claude 2026-11-21: VisDrone statistics alone (2 workers), then RT-DETR T1 training.
# Each step must succeed; any failure stops the whole script (no T1 start).
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py="C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe -E -B -X utf8"
step() { echo "$(date +%m-%d_%H:%M) $1 start"; shift; "$@" || { echo "$(date +%m-%d_%H:%M) FAILED rc=$?: $*"; exit 1; }; }
step cache  $py cache_build.py --workers 2
step c4ref  $py bootstrap_gz.py --a results_multi/test-dev/T1s42/clean/s401/H0 results_multi/test-dev/T1s43/clean/s401/H0 --b results_multi/test-dev/T0s42/clean/s401/H0 results_multi/test-dev/T0s43/clean/s401/H0 --output results_multi/bootstrap/C4_clean_reference
step parity $py cstats.py --parity
step cstats $py cstats.py --workers 1
step timing $py timing_stats.py
echo "$(date +%m-%d_%H:%M) STATS_DONE"
step T1train $py train_d2_sds.py rtdetr T1
echo "$(date +%m-%d_%H:%M) ALL_DONE"
