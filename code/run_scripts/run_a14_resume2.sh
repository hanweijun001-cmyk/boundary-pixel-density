#!/usr/bin/env bash
# Claude 2026-11-29 20:2x: T1a crashed with CUDA out of memory at epoch 10 (20:13; epochs 1-9 saved).
# User: "接着跑吧". Resume from last.pt (epoch 9), write wallclock.json = epochs 1-9 (results.csv time) + resume,
# then continue run_a14.sh unchanged (it skips trained arms; evaluation follows).
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
log() { echo "$(date +%m-%d_%H:%M) $*"; }
r=runs/T1a_rtdetr_l_s42
log "T1a resume start"
"$py" -E -B -X utf8 train_d2_sds.py rtdetr T1 --name T1a_rtdetr_l_s42 --resume || { log "T1a resume FAILED"; exit 1; }
"$py" -E -B -X utf8 -c "
import json
a=3915.67; b=json.load(open('$r/wallclock_resume1.json'))['seconds']
json.dump({'seconds':a+b,'note':'epochs 1-9 from results.csv time (3915.67 s) + wallclock_resume1.json; CUDA OOM at epoch 10, resumed 2026-11-29'},open('$r/wallclock.json','w'))
" && log "T1a resumed and finished"
bash run_a14.sh
