#!/usr/bin/env bash
# Claude 2026-11-22: v2 batched scorer (fast_ap2, bit-identical on 3 real caches), then parity checks and full cstats_table.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py="C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe -E -B -X utf8"
# (no wait: T1 training already finished 11-22 08:23)
echo "$(date +%m-%d_%H:%M) stats v2 chain start"
step() { echo "$(date +%m-%d_%H:%M) $1 start"; shift; "$@" || { echo "$(date +%m-%d_%H:%M) FAILED rc=$?: $*"; exit 1; }; }
step score_table $py score_table.py --engine v2 --workers 6
step parity      $py cstats_table.py --parity
step parity_cs   $py cstats_table.py --parity-cstats
step cstats      $py cstats_table.py
echo "$(date +%m-%d_%H:%M) STATS_DONE"
