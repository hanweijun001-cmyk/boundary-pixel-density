"""List timing units to repeat (Amendment 7 rule as applied 2026-11-24 by Claude).

Usage: python slow_units.py <sds|rtdetr>. Exit 0 and print nothing if the validity check passes.
If it fails: print 'model condition handling' for every unit whose median inference time is
> 1.10 x the median inference time of the same model's clean H0 unit.
"""
import json
import sys

import numpy as np

import c7_latency as c

study = sys.argv[1]
r = c.study_result(study, np.random.default_rng(0))
if all(v['passed'] for v in r['validity']):
    sys.exit(0)
root = c.STUDIES[study]('x')
field = 'inference_nms_ms' if study == 'sds' else 'inference_postprocess_no_nms_ms'
med = lambda f: float(np.median([x[field] for x in json.loads(f.read_text(encoding='utf-8'))]))
for model in ('T0s42', 'T1s42'):
    ref = med(root / model / 'clean' / 's401' / 'H0' / 'images.json')
    for f in sorted((root / model).glob('*/s401/*/images.json')):
        if med(f) > 1.10 * ref:
            print(model, f.parent.parent.parent.name, f.parent.name)
