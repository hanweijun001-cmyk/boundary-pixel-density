#!/usr/bin/env bash
# Claude 2026-11-21: wait until RT-DETR T1 training has ended, then run the fast score-table statistics.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py="C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe -E -B -X utf8"
while powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object {\$_.CommandLine -like '*train_d2_sds.py rtdetr T1*'}) {exit 0} else {exit 1}"; do sleep 60; done
echo "$(date +%m-%d_%H:%M) T1 training process gone"
step() { echo "$(date +%m-%d_%H:%M) $1 start"; shift; "$@" || { echo "$(date +%m-%d_%H:%M) FAILED rc=$?: $*"; exit 1; }; }
step score_table $py score_table.py --workers 6
step parity      $py cstats_table.py --parity
step parity_cs   $py cstats_table.py --parity-cstats
step cstats      $py cstats_table.py
echo "$(date +%m-%d_%H:%M) STATS_DONE"
