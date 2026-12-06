#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

study="${1:-}"
workers="${2:-1}"
case "$study" in
    yolo|rtdetr|sds|rtdetr640|rtdetr_adamw) ;;  # Claude 2026-11-25: rtdetr640 added (supplementary 640 run)
    *) echo "Usage: bash run_stats_study.sh <yolo|rtdetr|sds> [workers]" >&2; exit 2 ;;
esac
if [[ $# -gt 2 || ! "$workers" =~ ^[1-9][0-9]*$ ]]; then
    echo "Expected a study and an optional positive worker count" >&2
    exit 2
fi

export UAV_STUDY="$study"
py="C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe -E -B -X utf8"
mkdir -p logs
exec >>"logs/stats_${study}.out" 2>&1

step() {
    local name="$1" rc
    shift
    echo "$(date +%m-%d_%H:%M) $name start"
    if "$@"; then
        echo "$(date +%m-%d_%H:%M) $name done"
    else
        rc=$?
        echo "$(date +%m-%d_%H:%M) $name FAILED rc=$rc"
        exit "$rc"
    fi
}

step cache_build $py cache_build.py --workers "$workers"
step score_table $py score_table.py --engine v2 --workers "$workers"
step cstats_table $py cstats_table.py
step camera_policy_apply $py camera_policy_apply.py --workers "$workers"
step c7_table $py c7_table.py
