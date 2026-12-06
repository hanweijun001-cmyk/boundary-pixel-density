"""M4 weak recipe (PROTOCOL Amendment 11, questions W1-W4): paired cluster-bootstrap CIs. Claude 2026-11-27.

Same estimator as raw_ci.py / realmap_ci.py (bootstrap.metric_cache + fast_ap2.score_all, 2000 resamples of
sequence prefixes, seed 20261117). Partners: main-study T0s42 and T1s42 only (Amendment 11), seed 401.
P8 = Amendment 8 choices (same as raw_ci.POLICY).
Usage: python t1w_ci.py yolo|rtdetr -> results_multi/t1w_ci/t1w_ci_<study>.{md,json}
"""
import json
import sys
from pathlib import Path

import numpy as np

import bootstrap_gz  # noqa: F401
import bootstrap
import fast_ap
import fast_ap2
from realmap_ci import draws_for
from raw_ci import DEFECT, POLICY, fmt
from raw_ci import ci as _ci_x100


def ci(d, p):
    """raw_ci.ci multiplies by 100, but score_all and item['point'] are already AP points (fix 2026-11-27)."""
    return [{k: v / 100 for k, v in c.items()} for c in _ci_x100(d, p)]

ROOT = Path(__file__).resolve().parent / 'results_multi'
OUT = ROOT / 't1w_ci'
STUDIES = {'yolo': ('t1w_yolo', 'test-dev'), 'rtdetr': ('t1w_rtdetr', 'rtdetr_test-dev')}
EXACT = tuple(c for c in DEFECT if not c.endswith('_maskerr'))  # 12 exact-mask conditions


def load(path_by_model, cond, hs):
    box, scores, points = [None, None], {}, {}
    for m, folder in path_by_model.items():
        for h in hs:
            item = bootstrap.metric_cache(ROOT / folder / f'{m}s42' / cond / 's401' / h)
            groups = [r['group'] for r in item['timing']]
            if box[0] is None:
                box = [draws_for(groups), groups]
            elif groups != box[1]:
                raise ValueError(f'{folder} {m} {cond} {h}: image order differs')
            scores[m, h] = fast_ap2.score_all(item, box[0])
            points[m, h] = item['point']
    return scores, points


def main(study):
    fast_ap.install()
    OUT.mkdir(parents=True, exist_ok=True)
    t1w, main_folder = STUDIES[study]
    models = {'T1w': t1w, 'T0': main_folder, 'T1': main_folder}
    res = {}
    lines = [f'# M4 weak recipe T1w (p=0.25), {study}: paired cluster bootstrap, 2000 resamples, A - B, AP_small points',
             '(AP in brackets for W1 only.) Partners T0s42 / T1s42, test-dev, defect seed 401.', '']
    s, p = load(models, 'clean', ('H0',))
    w1a = ci(s['T1w', 'H0'] - s['T0', 'H0'], p['T1w', 'H0'] - p['T0', 'H0'])
    w1b = ci(s['T1', 'H0'] - s['T0', 'H0'], p['T1', 'H0'] - p['T0', 'H0'])
    res['W1_clean_T1w_minus_T0'], res['W1_clean_T1_minus_T0'] = w1a, w1b
    lines += [f'W1 clean: T1w - T0 = {fmt(w1a[1])} (AP {fmt(w1a[0])}); T1 - T0 = {fmt(w1b[1])} (AP {fmt(w1b[0])})', '',
              '| condition | P8 | W2 T1w+H4 - T0+H4 | (T1+H4 - T0+H4) | W3 T1w+P8 - T1w+H4 | W4 T1w+H0 - T1+H0 | '
              'W4 T1w+H0 - T0+H0 |', '|---' * 7 + '|']
    w2d = w2p = w3d = w3p = 0
    for cond in DEFECT:
        s, p = load(models, cond, ('H0', 'H4'))
        ph = POLICY[cond]
        rows = {
            'W2': ci(s['T1w', 'H4'] - s['T0', 'H4'], p['T1w', 'H4'] - p['T0', 'H4']),
            'T1_ref': ci(s['T1', 'H4'] - s['T0', 'H4'], p['T1', 'H4'] - p['T0', 'H4']),
            'W3': ci(s['T1w', ph] - s['T1w', 'H4'], p['T1w', ph] - p['T1w', 'H4']),
            'W4_vs_T1': ci(s['T1w', 'H0'] - s['T1', 'H0'], p['T1w', 'H0'] - p['T1', 'H0']),
            'W4_vs_T0': ci(s['T1w', 'H0'] - s['T0', 'H0'], p['T1w', 'H0'] - p['T0', 'H0']),
        }
        if cond in EXACT:
            w2d = w2d + (s['T1w', 'H4'] - s['T0', 'H4']) / len(EXACT)
            w2p = w2p + (p['T1w', 'H4'] - p['T0', 'H4']) / len(EXACT)
        w3d = w3d + (s['T1w', ph] - s['T1w', 'H4']) / len(DEFECT)
        w3p = w3p + (p['T1w', ph] - p['T1w', 'H4']) / len(DEFECT)
        res[cond] = rows
        lines.append(f'| {cond} | {ph} | ' + ' | '.join(fmt(rows[k][1]) for k in rows) + ' |')
        print(cond, 'done', flush=True)
    w2, w3 = ci(w2d, w2p), ci(w3d, w3p)
    res['W2_pooled_12_exact'], res['W3_pooled_14'] = w2, w3
    lines += ['', f'W2 pooled (12 exact-mask conditions) T1w+H4 - T0+H4: {fmt(w2[1])}; '
              f'claim "no gain after repair" kept (<= +0.3): {w2[1]["point"] <= 0.3}',
              f'W3 pooled (14 conditions) T1w+P8 - T1w+H4: {fmt(w3[1])}; holds (>= -0.3): {w3[1]["point"] >= -0.3}', '']
    (OUT / f't1w_ci_{study}.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    (OUT / f't1w_ci_{study}.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1])
