"""C7 latency part (PROTOCOL Amendment 8) and the Amendment 7 timing validity check, per study.

Claude 2026-11-24. P8 latency = latency of the handling the camera policy picks (H0 or H4 unit of
T1s42 in the timing pass); compared with T1s42+H4 on the union of the 14 defect conditions.
Paired per image; 95% cluster-bootstrap CI (sequence prefixes / SDS video groups), 2000 resamples.
Usage: python c7_latency.py  -> results_multi/c7_latency/c7_latency.{md,json}
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / 'results_multi'
DEFECT = ('dots_0.1 dots_1 col1_0.1 col1_1 col7_0.1 col7_1 clu3_0.1 clu3_1 clu9_0.1 clu9_1 '
          'row3_1 mixed_1 dots_1_maskerr clu3_1_maskerr').split()
# Amendment 7: YOLO latency uses timing_v2b for clean, dots_0.1, dots_1 and timing_v2 otherwise.
STUDIES = {
    'yolo': lambda c: ROOT / ('timing_v2b' if c in ('clean', 'dots_0.1', 'dots_1') else 'timing_v2'),
    'rtdetr': lambda c: ROOT / 'rtdetr_timing',
    'sds': lambda c: ROOT / 'sds_timing',
}
OUT = ROOT / 'c7_latency'


def load(study, model, condition, handling):
    folder = STUDIES[study](condition) / model / condition / 's401' / handling
    rows = json.loads((folder / 'images.json').read_text(encoding='utf-8'))
    return {r['file_name']: (r['group'], float(r['latency_ms'])) for r in rows}


def skip_set(study):
    policy = json.loads((ROOT / 'camera_policy' / f'skip_{study}.json').read_text(encoding='utf-8'))
    return {e['condition'] for e in policy['entries'] if e['seed'] == 401 and e['handling'] == 'H0'}


def cluster_ci(groups, diffs, rng, n=2000):
    labels = sorted(set(groups))
    index = {g: np.array([i for i, x in enumerate(groups) if x == g]) for g in labels}
    sums = np.array([diffs[index[g]].sum() for g in labels])
    counts = np.array([len(index[g]) for g in labels])
    draws = rng.integers(0, len(labels), size=(n, len(labels)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    return [float(x) for x in np.percentile(boot, [2.5, 97.5])]


def study_result(study, rng):
    skip = skip_set(study)
    groups, p8, h4, per_condition = [], [], [], []
    for condition in DEFECT:
        a = load(study, 'T1s42', condition, 'H4')
        chosen = 'H0' if condition in skip else 'H4'
        b = a if chosen == 'H4' else load(study, 'T1s42', condition, 'H0')
        if set(a) != set(b):
            raise ValueError(f'{study} {condition}: H0/H4 image sets differ')
        names = sorted(a)
        x = np.array([b[n][1] for n in names]); y = np.array([a[n][1] for n in names])
        groups += [a[n][0] for n in names]; p8.append(x); h4.append(y)
        per_condition.append(dict(condition=condition, p8_handling=chosen, images=len(names),
                                  p8_mean_ms=float(x.mean()), h4_mean_ms=float(y.mean()),
                                  diff_ms=float((x - y).mean())))
    p8, h4 = np.concatenate(p8), np.concatenate(h4)
    diffs = p8 - h4
    validity = []
    for model in ('T0s42', 'T1s42'):
        for base, err in (('dots_1', 'dots_1_maskerr'), ('clu3_1', 'clu3_1_maskerr')):
            m1 = float(np.median([v[1] for v in load(study, model, base, 'H0').values()]))
            m2 = float(np.median([v[1] for v in load(study, model, err, 'H0').values()]))
            validity.append(dict(model=model, pair=f'{base} vs {err}', median_a_ms=m1, median_b_ms=m2,
                                 rel_diff=abs(m1 - m2) / min(m1, m2),
                                 passed=abs(m1 - m2) / min(m1, m2) <= .10))
    return dict(study=study, h0_conditions=sorted(skip), images=int(len(diffs)),
                p8_mean_ms=float(p8.mean()), h4_mean_ms=float(h4.mean()),
                diff_ms=float(diffs.mean()), diff_ci95=cluster_ci(groups, diffs, rng),
                rel_change=float(diffs.mean() / h4.mean()), latency_win=bool(diffs.mean() < 0),
                per_condition=per_condition, validity=validity)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261124)
    results = [study_result(s, rng) for s in STUDIES]
    (OUT / 'c7_latency.json').write_text(json.dumps(results, indent=1), encoding='utf-8')
    lines = ['# C7 latency part (T1s42; P8 vs T1+H4; 14 defect conditions pooled; timing pass)', '',
             '| study | images | P8 mean ms | H4 mean ms | diff ms [95% cluster CI] | change | lower? |',
             '|---|---|---|---|---|---|---|']
    for r in results:
        lo, hi = r['diff_ci95']
        lines.append(f"| {r['study']} | {r['images']} | {r['p8_mean_ms']:.2f} | {r['h4_mean_ms']:.2f} | "
                     f"{r['diff_ms']:.2f} [{lo:.2f}, {hi:.2f}] | {100*r['rel_change']:.1f}% | {r['latency_win']} |")
    for r in results:
        lines += ['', f"## {r['study']} per condition", '', '| condition | P8 | P8 ms | H4 ms | diff ms |',
                  '|---|---|---|---|---|']
        lines += [f"| {c['condition']} | {c['p8_handling']} | {c['p8_mean_ms']:.2f} | {c['h4_mean_ms']:.2f} | "
                  f"{c['diff_ms']:.2f} |" for c in r['per_condition']]
        lines += ['', 'Amendment 7 validity check (H0 median latency, identical inputs, <= 10%):', '']
        lines += [f"- {v['model']} {v['pair']}: {v['median_a_ms']:.2f} vs {v['median_b_ms']:.2f} ms, "
                  f"{100*v['rel_diff']:.1f}% -> {'pass' if v['passed'] else 'FAIL'}" for v in r['validity']]
    (OUT / 'c7_latency.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines[:6 + len(results)]))


if __name__ == '__main__':
    main()
