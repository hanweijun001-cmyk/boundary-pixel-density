#!/usr/bin/env bash
# Claude 2026-11-29: T0a hung at the close_mosaic dataloader rebuild (start of epoch 91, no CPU for >18 min).
# Resume from last.pt (epoch 90), write wallclock.json = epochs 1-90 (results.csv time) + resume, then continue A14.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
log() { echo "$(date +%m-%d_%H:%M) $*"; }
r=runs/T0a_rtdetr_l_s42
log "T0a resume start"
"$py" -E -B -X utf8 train_d2_sds.py rtdetr T0 --name T0a_rtdetr_l_s42 --resume || { log "T0a resume FAILED"; exit 1; }
"$py" -E -B -X utf8 -c "
import json
a=35930.3; b=json.load(open('$r/wallclock_resume1.json'))['seconds']
json.dump({'seconds':a+b,'note':'epochs 1-90 from results.csv time (35930.3 s) + wallclock_resume1.json; hung at epoch 91 close_mosaic, resumed 2026-11-29'},open('$r/wallclock.json','w'))
" && log "T0a resumed and finished"
bash run_a14.sh
