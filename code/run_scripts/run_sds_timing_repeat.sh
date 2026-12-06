#!/usr/bin/env bash
# Claude 2026-11-24: if the SDS Amendment 7 validity check fails, repeat once the units listed by
# slow_units.py (rule fixed before the SDS check result was seen) into results_multi/sds_timing_b.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
out=results_multi/sds_timing_b
"$py" -E -B -X utf8 slow_units.py sds | tr -d '\r' > logs/sds_slow_units.txt
echo "SDS units to repeat: $(wc -l < logs/sds_slow_units.txt)"
while read -r m c h; do
    "$py" -E -B -X utf8 evaluate_multi_v2.py --dataset sds --detector yolo --split test \
        --condition "$c" --seed 401 --models "$m=runs/${m%s42}_yolov8s_sds_s42/weights/last.pt" --handlings "$h" \
        --imgsz 960 --every 4 --out-root "$out" --runs-csv "$out/runs.csv" < /dev/null
done < logs/sds_slow_units.txt
