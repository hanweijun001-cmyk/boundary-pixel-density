"""POST HOC (decided 2026-11-27 after seeing the M4 RT-DETR result; user chose "如实报告+best.pt检查").
T1w RT-DETR-l collapsed after epoch 90 (val mAP50-95 0.090 at epoch 100 vs 0.26 for T0/T1). Amendment 11 fixes
last.pt, so the registered W1 is -8.20. This script reports clean T1w(best.pt, epoch 58) - T0 and - T1 with the same
estimator as t1w_ci.py, as a post hoc check only. Output: results_multi/t1w_ci/t1w_best_posthoc_rtdetr.{md,json}"""
import json

import fast_ap
from t1w_ci import OUT, ci, fmt, load

fast_ap.install()
s, p = load({'T1w': 't1w_rtdetr_best_posthoc', 'T0': 'rtdetr_test-dev', 'T1': 'rtdetr_test-dev'}, 'clean', ('H0',))
res = {'best_minus_T0': ci(s['T1w', 'H0'] - s['T0', 'H0'], p['T1w', 'H0'] - p['T0', 'H0']),
       'best_minus_T1': ci(s['T1w', 'H0'] - s['T1', 'H0'], p['T1w', 'H0'] - p['T1', 'H0']),
       'T1_minus_T0': ci(s['T1', 'H0'] - s['T0', 'H0'], p['T1', 'H0'] - p['T0', 'H0'])}
lines = ['# POST HOC: RT-DETR-l T1w best.pt (epoch 58) on clean test-dev, AP_small points (AP in brackets)', '']
lines += [f"{k}: {fmt(v[1])} (AP {fmt(v[0])})" for k, v in res.items()]
(OUT / 't1w_best_posthoc_rtdetr.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
(OUT / 't1w_best_posthoc_rtdetr.md').write_text('\n'.join(lines), encoding='utf-8')
print('\n'.join(lines))
