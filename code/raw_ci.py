"""RAW-domain check (PROTOCOL Amendment 10, questions R1-R6): paired cluster-bootstrap CIs, AP_small etc.

Claude 2026-11-25. Same estimator as realmap_ci.py (2000 resamples of sequence prefixes, seed 20261117).
YOLO: training seeds s42/s43 averaged per draw; RT-DETR: s42 only. P8 per condition = Amendment 8 rule on the
undilated sensor map (same choices as the main study).
Usage: python raw_ci.py -> results_multi/raw_ci/raw_ci.{md,json}
"""
import json
from pathlib import Path

import numpy as np

import bootstrap_gz  # noqa: F401
import bootstrap
import fast_ap
import fast_ap2
from realmap_ci import draws_for

ROOT = Path(__file__).resolve().parent / 'results_multi'
OUT = ROOT / 'raw_ci'
DEFECT = ('dots_0.1', 'dots_1', 'col1_0.1', 'col1_1', 'col7_0.1', 'col7_1', 'clu3_0.1', 'clu3_1',
          'clu9_0.1', 'clu9_1', 'row3_1', 'mixed_1', 'dots_1_maskerr', 'clu3_1_maskerr')
H0_SET = {'dots_0.1', 'col1_0.1', 'col7_0.1', 'col7_1', 'clu3_0.1', 'clu9_0.1'}
POLICY = {c: ('H0' if c in H0_SET else 'H4') for c in DEFECT}
DENSITY = {'dots_0.1': .00100, 'dots_1': .01000, 'col1_0.1': .00100, 'col1_1': .01000, 'col7_0.1': .00029,
           'col7_1': .00286, 'clu3_0.1': .00089, 'clu3_1': .00887, 'clu9_0.1': .00040, 'clu9_1': .00393,
           'row3_1': .00739, 'mixed_1': .00760, 'dots_1_maskerr': .00900, 'clu3_1_maskerr': .00799}
STUDIES = {'yolo': (('raw_yolo', 'test-dev'), ('s42', 's43')), 'rtdetr': (('raw_rtdetr', 'rtdetr_test-dev'), ('s42',))}
METRICS = ('AP', 'AP_small', 'AP50')
HS = ('H0', 'H1', 'H3', 'H4')


def load(folder, seeds, cond, weights_box):
    """scores[(t,h)] -> (resamples, 3); points[(t,h)] -> (3,)"""
    scores, points = {}, {}
    hs = ('H0',) if cond == 'clean' else HS if folder.startswith('raw') else ('H0', 'H4')  # clean: H0 only (fix 11-26)
    for t in ('T0', 'T1'):
        for h in hs:
            ss, pp = [], []
            for s in seeds:
                item = bootstrap.metric_cache(ROOT / folder / f'{t}{s}' / cond / 's401' / h)
                groups = [r['group'] for r in item['timing']]
                if weights_box[0] is None:
                    weights_box[0], weights_box[1] = draws_for(groups), groups
                elif groups != weights_box[1]:
                    raise ValueError(f'{folder} {cond} {t}{s} {h}: image order differs')
                ss.append(fast_ap2.score_all(item, weights_box[0]))
                pp.append(item['point'])
            scores[t, h], points[t, h] = np.mean(ss, 0), np.mean(pp, 0)
    return scores, points


def ci(d, p):
    lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
    return [dict(point=100 * float(p[i]), low95=100 * float(lo[i]), high95=100 * float(hi[i])) for i in range(3)]


def fmt(c):
    return f"{c['point']:+.2f} [{c['low95']:+.2f}, {c['high95']:+.2f}]"


def main():
    fast_ap.install()
    OUT.mkdir(parents=True, exist_ok=True)
    res, lines = {}, ['# RAW-domain check (Amendment 10): paired cluster bootstrap, 2000 resamples, A - B, points', '']
    for study, ((raw, main_folder), seeds) in STUDIES.items():
        res[study] = {}
        pooled_d, pooled_p = 0, 0
        lines += [f'## {study}', '', '| condition | P8 | R2 T1: H4-H0 | R3 T1: H1-H3 | R3 T0: H1-H3 | R4 T1+H4 - T0+H4 | '
                  'P8 - T1+H4 |', '|---' * 7 + '|']
        losses = []
        for cond in DEFECT:
            box = [None, None]
            s, p = load(raw, seeds, cond, box)
            ph = POLICY[cond]
            rows = {
                'R2': ci(s['T1', 'H4'] - s['T1', 'H0'], p['T1', 'H4'] - p['T1', 'H0']),
                'R3_T1': ci(s['T1', 'H1'] - s['T1', 'H3'], p['T1', 'H1'] - p['T1', 'H3']),
                'R3_T0': ci(s['T0', 'H1'] - s['T0', 'H3'], p['T0', 'H1'] - p['T0', 'H3']),
                'R4': ci(s['T1', 'H4'] - s['T0', 'H4'], p['T1', 'H4'] - p['T0', 'H4']),
                'P8_minus_H4': ci(s['T1', ph] - s['T1', 'H4'], p['T1', ph] - p['T1', 'H4']),
            }
            pooled_d = pooled_d + (s['T1', ph] - s['T1', 'H4']) / len(DEFECT)
            pooled_p = pooled_p + (p['T1', ph] - p['T1', 'H4']) / len(DEFECT)
            losses.append(rows['R2'][1]['point'])
            res[study][cond] = rows
            lines.append(f'| {cond} | {ph} | ' + ' | '.join(fmt(rows[k][1]) for k in rows) + ' |')
        r1 = ci(pooled_d, pooled_p)
        res[study]['R1_pooled_P8_minus_H4'] = r1
        from scipy.stats import spearmanr
        rho = float(spearmanr([DENSITY[c] for c in DEFECT], losses).correlation)
        res[study]['R6_spearman_density_vs_R2'] = rho
        lines += ['', f'R1 pooled P8 - T1+H4 (14 conditions), AP_small: {fmt(r1[1])}; holds (>= -0.3): '
                  f'{r1[1]["point"] >= -0.3}', f'R6 Spearman(boundary density, R2 loss) = {rho:.2f}', '']
        # R5: RAW clean vs main-study clean
        box_r, box_m = [None, None], [None, None]
        sr, pr = load(raw, seeds, 'clean', box_r)
        sm, pm = load(main_folder, seeds, 'clean', box_m)
        if box_r[1] != box_m[1]:
            raise ValueError('clean image order differs between RAW and main study')
        for t in ('T0', 'T1'):
            r5 = ci(sr[t, 'H0'] - sm[t, 'H0'], pr[t, 'H0'] - pm[t, 'H0'])
            res[study][f'R5_{t}_rawclean_minus_clean'] = r5
            lines.append(f'R5 {t}: RAW-clean - clean = AP_small {fmt(r5[1])}, AP {fmt(r5[0])}')
        lines.append('')
    (OUT / 'raw_ci.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    (OUT / 'raw_ci.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
