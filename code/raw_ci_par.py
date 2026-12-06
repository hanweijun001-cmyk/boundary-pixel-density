"""Parallel version of raw_ci.py (same estimator, same outputs). Claude 2026-11-26.

raw_ci.py ran one condition at a time (~27 min per YOLO condition, ~10 h total). Here each (study, condition)
is one process; the bootstrap weights depend only on the image groups (draws_for), so results are identical.
Usage: python raw_ci_par.py [workers]  -> results_multi/raw_ci/raw_ci.{md,json}
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')

import numpy as np  # noqa: E402

import raw_ci as rc  # noqa: E402


def _init():
    rc.fast_ap.install()


CACHE = rc.OUT / 'cache'


def one(job):
    """Cached per job (added 11-26 after a crash lost all in-memory results)."""
    import pickle
    path = CACHE / f'{job[0]}_{job[1]}.pkl'
    if path.is_file():
        return pickle.loads(path.read_bytes())
    out = _one(job)
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(pickle.dumps(out))
    os.replace(tmp, path)
    return out


def _one(job):
    study, cond = job
    (raw, main_folder), seeds = rc.STUDIES[study]
    if cond == 'clean':
        box_r, box_m = [None, None], [None, None]
        sr, pr = rc.load(raw, seeds, 'clean', box_r)
        sm, pm = rc.load(main_folder, seeds, 'clean', box_m)
        if box_r[1] != box_m[1]:
            raise ValueError(f'{study}: clean image order differs between RAW and main study')
        return job, {t: rc.ci(sr[t, 'H0'] - sm[t, 'H0'], pr[t, 'H0'] - pm[t, 'H0']) for t in ('T0', 'T1')}, None
    box = [None, None]
    s, p = rc.load(raw, seeds, cond, box)
    ph = rc.POLICY[cond]
    rows = {
        'R2': rc.ci(s['T1', 'H4'] - s['T1', 'H0'], p['T1', 'H4'] - p['T1', 'H0']),
        'R3_T1': rc.ci(s['T1', 'H1'] - s['T1', 'H3'], p['T1', 'H1'] - p['T1', 'H3']),
        'R3_T0': rc.ci(s['T0', 'H1'] - s['T0', 'H3'], p['T0', 'H1'] - p['T0', 'H3']),
        'R4': rc.ci(s['T1', 'H4'] - s['T0', 'H4'], p['T1', 'H4'] - p['T0', 'H4']),
        'P8_minus_H4': rc.ci(s['T1', ph] - s['T1', 'H4'], p['T1', ph] - p['T1', 'H4']),
    }
    return job, rows, (s['T1', ph] - s['T1', 'H4'], p['T1', ph] - p['T1', 'H4'])


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(st, c) for st in rc.STUDIES for c in rc.DEFECT + ('clean',)]
    # biggest first: YOLO (4 models) before RT-DETR (2 models)
    jobs.sort(key=lambda j: (j[1] != 'clean', j[0] != 'yolo'))  # clean first: fail fast
    got = {}
    with ProcessPoolExecutor(workers, initializer=_init) as pool:
        for job, rows, diff in pool.map(one, jobs):
            got[job] = (rows, diff)
            print('done', job, flush=True)
    from scipy.stats import spearmanr
    res, lines = {}, ['# RAW-domain check (Amendment 10): paired cluster bootstrap, 2000 resamples, A - B, points', '']
    for study in rc.STUDIES:
        res[study] = {}
        lines += [f'## {study}', '', '| condition | P8 | R2 T1: H4-H0 | R3 T1: H1-H3 | R3 T0: H1-H3 | R4 T1+H4 - T0+H4 | '
                  'P8 - T1+H4 |', '|---' * 7 + '|']
        pooled_d, pooled_p, losses = 0, 0, []
        for cond in rc.DEFECT:
            rows, (d, p) = got[study, cond]
            pooled_d = pooled_d + d / len(rc.DEFECT)
            pooled_p = pooled_p + p / len(rc.DEFECT)
            losses.append(rows['R2'][1]['point'])
            res[study][cond] = rows
            lines.append(f'| {cond} | {rc.POLICY[cond]} | ' + ' | '.join(rc.fmt(rows[k][1]) for k in rows) + ' |')
        r1 = rc.ci(pooled_d, pooled_p)
        res[study]['R1_pooled_P8_minus_H4'] = r1
        rho = float(spearmanr([rc.DENSITY[c] for c in rc.DEFECT], losses).correlation)
        res[study]['R6_spearman_density_vs_R2'] = rho
        lines += ['', f'R1 pooled P8 - T1+H4 (14 conditions), AP_small: {rc.fmt(r1[1])}; holds (>= -0.3): '
                  f'{r1[1]["point"] >= -0.3}', f'R6 Spearman(boundary density, R2 loss) = {rho:.2f}', '']
        clean_rows, _ = got[study, 'clean']
        for t in ('T0', 'T1'):
            r5 = clean_rows[t]
            res[study][f'R5_{t}_rawclean_minus_clean'] = r5
            lines.append(f'R5 {t}: RAW-clean - clean = AP_small {rc.fmt(r5[1])}, AP {rc.fmt(r5[0])}')
        lines.append('')
    (rc.OUT / 'raw_ci.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    (rc.OUT / 'raw_ci.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
