"""Real-map check (PROTOCOL_pending_amendment9.md, questions a-c): paired cluster-bootstrap CIs.

Claude 2026-11-25. Same estimator as the main study: AP recomputed per resample from COCO match caches
(bootstrap.metric_cache + fast_ap2.score_all), 2000 resamples of sequence prefixes, seed 20261117.
YOLO: the two training seeds are averaged per draw (as in cstats). RT-DETR: s42 only.
Policy P8 per camera = Amendment 8 rule (boundary density <= 0.0034 -> H0, else H4), fixed before results:
real_decamctr -> H0, real_decam and real_hayabusa -> H4.
Usage: python realmap_ci.py  -> results_multi/realmap_ci/realmap_ci.{md,json}
       python realmap_ci.py rtdetr_adamw  -> results_multi/realmap_ci_rtdetr_adamw/ (Amendment 14 models, no H2;
       added 2026-11-30). Fix 2026-11-30: metric points are already in AP points, so the old x100 was removed.
"""
import json
from pathlib import Path
import sys

import numpy as np

import bootstrap_gz  # noqa: F401  (gz-aware read_json)
import bootstrap
import fast_ap
import fast_ap2

ROOT = Path(__file__).resolve().parent / 'results_multi'
OUT = ROOT / 'realmap_ci'
CAMERAS = ('real_decam', 'real_hayabusa', 'real_decamctr')
POLICY = {'real_decam': 'H4', 'real_hayabusa': 'H4', 'real_decamctr': 'H0'}
STUDIES = {'yolo': ('realmap_yolo', ('s42', 's43')), 'rtdetr': ('realmap_rtdetr', ('s42',))}
EXTRA = {'rtdetr_adamw': ('realmap_rtdetr_adamw', ('a',))}  # T0a / T1a
HANDLINGS = ('H0', 'H1', 'H2', 'H3', 'H4')
METRICS = ('AP', 'AP_small', 'AP50')
# (name, model A, handling A, model B, handling B); 'P8' = the camera's policy handling.
COMPARISONS = (
    ('a_regret T1+P8 - T1+H4', 'T1', 'P8', 'T1', 'H4'),
    ('C1 T1: H1 - H3', 'T1', 'H1', 'T1', 'H3'),
    ('C1 T0: H1 - H3', 'T0', 'H1', 'T0', 'H3'),
    ('C3 T1: H4 - H0', 'T1', 'H4', 'T1', 'H0'),
    ('T0: H4 - H0', 'T0', 'H4', 'T0', 'H0'),
    ('c T1+H4 - T0+H4', 'T1', 'H4', 'T0', 'H4'),
    ('T1+H0 - T0+H0', 'T1', 'H0', 'T0', 'H0'),
)


def draws_for(groups):
    names = sorted(set(groups))
    rng = np.random.default_rng(bootstrap.BOOTSTRAP_SEED)
    draws = np.empty((bootstrap.RESAMPLES, len(names)), np.int64)
    for rep in range(bootstrap.RESAMPLES):
        draws[rep] = np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))
    index = np.array([names.index(g) for g in groups])
    return draws[:, index]


def main():
    global STUDIES, OUT, HANDLINGS
    if len(sys.argv) > 1:
        STUDIES = {sys.argv[1]: EXTRA[sys.argv[1]]}
        OUT = ROOT / f'realmap_ci_{sys.argv[1]}'
        HANDLINGS = ('H0', 'H1', 'H3', 'H4')
    fast_ap.install()
    OUT.mkdir(parents=True, exist_ok=True)
    results, lines = [], ['# Real-map check: paired cluster-bootstrap (2000 resamples), A - B, AP points', '']
    for study, (folder, seeds) in STUDIES.items():
        for camera in CAMERAS:
            scores, points, weights, groups0 = {}, {}, None, None
            for t in ('T0', 'T1'):
                for h in HANDLINGS:
                    per_seed_s, per_seed_p = [], []
                    for s in seeds:
                        item = bootstrap.metric_cache(ROOT / folder / f'{t}{s}' / camera / 's401' / h)
                        groups = [r['group'] for r in item['timing']]
                        if weights is None:
                            weights, groups0 = draws_for(groups), groups
                        elif groups != groups0:
                            raise ValueError(f'{study} {camera} {t}{s} {h}: image order differs')
                        per_seed_s.append(fast_ap2.score_all(item, weights))
                        per_seed_p.append(item['point'])
                    scores[t, h] = np.mean(per_seed_s, 0)
                    points[t, h] = np.mean(per_seed_p, 0)
                    print(study, camera, t, h, np.round(points[t, h], 2), flush=True)
            lines += [f'## {study} {camera} (policy {POLICY[camera]})', '',
                      '| comparison | ' + ' | '.join(METRICS) + ' |', '|---' * (1 + len(METRICS)) + '|']
            for name, ta, ha, tb, hb in COMPARISONS:
                ha, hb = (POLICY[camera] if x == 'P8' else x for x in (ha, hb))
                d, p = scores[ta, ha] - scores[tb, hb], points[ta, ha] - points[tb, hb]
                lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
                cells = [f'{p[i]:+.2f} [{lo[i]:+.2f}, {hi[i]:+.2f}]' for i in range(3)]
                lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
                results.append(dict(study=study, camera=camera, comparison=name, a=f'{ta}+{ha}', b=f'{tb}+{hb}',
                                    **{m: dict(point=float(p[i]), low95=float(lo[i]),
                                               high95=float(hi[i])) for i, m in enumerate(METRICS)}))
            lines.append('')
    (OUT / 'realmap_ci.json').write_text(json.dumps(results, indent=1), encoding='utf-8')
    (OUT / 'realmap_ci.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
