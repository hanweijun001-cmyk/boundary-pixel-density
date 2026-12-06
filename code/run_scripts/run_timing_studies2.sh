#!/usr/bin/env bash
# Claude 2026-11-24: replaces the run_timing_studies.sh controller (user approved the RT-DETR clean check).
# Waits for the running RT-DETR timing pass (MSYS PID $1), then a short RT-DETR T0/T1 clean check on
# VisDrone val (H0, seed 401, 960 and 640; outside the protocol, diagnostic only), then the SDS timing pass.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
while kill -0 "$1" 2>/dev/null; do sleep 60; done
echo "$(date +%m-%d_%H:%M) rtdetr timing ended; units: $(find results_multi/rtdetr_timing -name summary.json | wc -l)"
for sz in 960 640; do
  out=results_multi/_diag_rtdetr_val_clean_$sz
  "$py" -E -B -X utf8 evaluate_multi_v2.py --dataset visdrone --detector rtdetr --split val \
    --condition clean --seed 401 --models T0s42=runs/T0_rtdetr_l_s42/weights/last.pt T1s42=runs/T1_rtdetr_l_s42/weights/last.pt \
    --handlings H0 --imgsz $sz --out-root $out --runs-csv $out/runs.csv \
    && echo "$(date +%m-%d_%H:%M) val check $sz done" || echo "$(date +%m-%d_%H:%M) val check $sz FAILED"
done
echo "$(date +%m-%d_%H:%M) sds timing start"
bash run_sds_timing.sh || { echo "$(date +%m-%d_%H:%M) sds timing FAILED"; exit 1; }
echo "$(date +%m-%d_%H:%M) sds timing done; units: $(find results_multi/sds_timing -name summary.json | wc -l)"
echo TIMING_STUDIES_DONE
