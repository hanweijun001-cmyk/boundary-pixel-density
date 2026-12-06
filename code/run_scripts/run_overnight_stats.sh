#!/usr/bin/env bash
# Claude 2026-11-23: user approved running items 1-5 overnight.
# YOLO C7 now; RT-DETR stats after RT-DETR eval; SDS stats after SDS eval.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py="C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe -E -B -X utf8"
echo "$(date +%m-%d_%H:%M) yolo C7 start"
( export UAV_STUDY=yolo; $py camera_policy_apply.py --workers 8 && $py c7_table.py ) \
  && echo "$(date +%m-%d_%H:%M) yolo C7 done" || echo "$(date +%m-%d_%H:%M) yolo C7 FAILED"
until [ -f logs/RTDETR_EVAL_DONE ]; do sleep 60; done
echo "$(date +%m-%d_%H:%M) rtdetr stats start"
bash run_stats_study.sh rtdetr 5 && echo "$(date +%m-%d_%H:%M) rtdetr stats done" || echo "$(date +%m-%d_%H:%M) rtdetr stats FAILED (see logs/stats_rtdetr.out)"
until [ -f logs/SDS_EVAL_DONE ]; do sleep 60; done
echo "$(date +%m-%d_%H:%M) sds stats start"
bash run_stats_study.sh sds 5 && echo "$(date +%m-%d_%H:%M) sds stats done" || echo "$(date +%m-%d_%H:%M) sds stats FAILED (see logs/stats_sds.out)"
echo "$(date +%m-%d_%H:%M) OVERNIGHT_DONE"
