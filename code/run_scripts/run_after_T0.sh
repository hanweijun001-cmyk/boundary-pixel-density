#!/usr/bin/env bash
# Claude 2026-11-21: after RT-DETR T0 training ends, run the VisDrone statistics alone (2 workers), then RT-DETR T1 training.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
py="C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe -E -B -X utf8"
while powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object {\$_.CommandLine -like '*train_d2_sds.py rtdetr T0*'}) {exit 0} else {exit 1}"; do sleep 60; done
echo "$(date +%m-%d_%H:%M) T0 training process gone; results rows: $(wc -l < runs/T0_rtdetr_l_s42/results.csv)"
(
  set -e
  echo "$(date +%H:%M) cache start"; $py cache_build.py --workers 2 > logs/stats_cache.out 2>&1
  echo "$(date +%H:%M) c4ref start"; $py bootstrap_gz.py --a results_multi/test-dev/T1s42/clean/s401/H0 results_multi/test-dev/T1s43/clean/s401/H0 --b results_multi/test-dev/T0s42/clean/s401/H0 results_multi/test-dev/T0s43/clean/s401/H0 --output results_multi/bootstrap/C4_clean_reference > logs/stats_c4ref.out 2>&1
  echo "$(date +%H:%M) parity start"; $py cstats.py --parity > logs/stats_parity.out 2>&1; tail -3 logs/stats_parity.out
  echo "$(date +%H:%M) cstats start"; $py cstats.py --workers 1 > logs/stats_cstats.out 2>&1
  echo "$(date +%H:%M) timing_stats start"; $py timing_stats.py > logs/stats_timing.out 2>&1
  echo "$(date +%H:%M) STATS_DONE"
) || echo "$(date +%H:%M) STATS_FAILED"
echo "$(date +%H:%M) T1 training start"
$py train_d2_sds.py rtdetr T1 > logs/train_rtdetr_T1.out 2>&1
echo "$(date +%m-%d_%H:%M) T1 training rc=$?"
