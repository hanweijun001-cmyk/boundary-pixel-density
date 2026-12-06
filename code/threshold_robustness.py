"""Robustness of the Amendment 8 threshold (0.0034, boundary-pixel density). Claude 2026-11-25.

(1) Leave-one-condition-out on val: drop one condition, re-pick the threshold as the midpoint of the
    largest-gap rule used originally (max density of the 'small loss' group, min of the 'large loss' group),
    and list which test conditions change handling.
(2) Threshold sweep on test: every distinct policy reachable by moving the threshold (conditions ordered by
    density; the k lowest -> H0). For each, the pooled AP_small difference P8 - T1+H4 (mean over the 14
    conditions of the per-condition point difference; equal image counts, so this matches the pooled point
    up to AP's non-linearity) and the share of conditions skipped (latency saved).
Point estimates only, from summary.json; T1 models; all defect seeds available per study.
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / 'results_multi'
DEFECT = ('dots_0.1 dots_1 col1_0.1 col1_1 col7_0.1 col7_1 clu3_0.1 clu3_1 clu9_0.1 clu9_1 '
          'row3_1 mixed_1 dots_1_maskerr clu3_1_maskerr').split()
SMALL_LOSS = {'col7_0.1', 'clu9_0.1', 'col1_0.1', 'clu3_0.1', 'dots_0.1', 'col7_1'}  # Amendment 8 val groups
STUDIES = {'yolo': ('test-dev', ('T1s42', 'T1s43'), (401, 502, 603)),
           'rtdetr': ('rtdetr_test-dev', ('T1s42',), (401, 502, 603)),
           'rtdetr640': ('rtdetr_test-dev_640', ('T1s42',), (401,)),
           'sds': ('sds_test', ('T1s42',), (401,))}
THRESHOLD = 0.0034
OUT = ROOT / 'threshold_robustness'


def val_density():
    with open(ROOT / 'camera_policy' / 'val_descriptors.csv', encoding='utf-8') as f:
        return {r['cond']: float(r['boundary']) for r in csv.DictReader(f)}


def aps(study):
    folder, models, seeds = STUDIES[study]
    out = {}
    for c in DEFECT:
        d = []
        for m in models:
            for s in seeds:
                get = lambda h: json.loads((ROOT / folder / m / c / f's{s}' / h / 'summary.json')
                                           .read_text(encoding='utf-8'))['AP_small']
                d.append(get('H0') - get('H4'))
        out[c] = float(np.mean(d))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dens = val_density()
    order = sorted(DEFECT, key=dens.get)
    lines = ['# Threshold robustness (Amendment 8 rule; boundary-pixel density)', '',
             '## Val densities (ordered)', '', '| condition | density | val group |', '|---|---|---|']
    lines += [f'| {c} | {dens[c]:.5f} | {"small loss" if c in SMALL_LOSS else "large loss"} |' for c in order]
    base = {c for c in DEFECT if dens[c] <= THRESHOLD}
    lines += ['', '## (1) Leave-one-condition-out on val', '',
              '| left out | new threshold | test conditions that change handling |', '|---|---|---|']
    loo = []
    for drop in DEFECT:
        keep = [c for c in DEFECT if c != drop]
        t = (max(dens[c] for c in keep if c in SMALL_LOSS) + min(dens[c] for c in keep if c not in SMALL_LOSS)) / 2
        new = {c for c in DEFECT if dens[c] <= t}
        flips = sorted(new ^ base)
        loo.append(dict(left_out=drop, threshold=t, flips=flips))
        lines.append(f'| {drop} | {t:.5f} | {", ".join(flips) or "none"} |')
    diffs = {s: aps(s) for s in STUDIES}
    lines += ['', '## (2) Threshold sweep on test: k lowest-density conditions -> H0',
              '', 'Pooled AP_small P8 - T1+H4 (points); win margin -0.3. * = frozen threshold 0.0034.', '',
              '| k | threshold range | added condition | ' + ' | '.join(STUDIES) + ' |',
              '|---' * (3 + len(STUDIES)) + '|']
    sweep = []
    for k in range(len(order) + 1):
        lo = dens[order[k - 1]] if k else 0.0
        hi = dens[order[k]] if k < len(order) else float('inf')
        chosen = set(order[:k])
        row = {s: float(np.mean([diffs[s][c] if c in chosen else 0.0 for c in DEFECT])) for s in STUDIES}
        star = '*' if chosen == base else ''
        sweep.append(dict(k=k, low=lo, high=hi, h0=sorted(chosen), **row))
        lines.append(f'| {k}{star} | [{lo:.5f}, {hi:.5f}) | {order[k-1] if k else "-"} | '
                     + ' | '.join(f'{row[s]:+.3f}' for s in STUDIES) + ' |')
    lines += ['', '## Per-condition T1 H0 - H4 AP_small (test)', '',
              '| condition | density | ' + ' | '.join(STUDIES) + ' |', '|---' * (2 + len(STUDIES)) + '|']
    lines += [f'| {c} | {dens[c]:.5f} | ' + ' | '.join(f'{diffs[s][c]:+.3f}' for s in STUDIES) + ' |' for c in order]
    (OUT / 'threshold_robustness.json').write_text(json.dumps(dict(loo=loo, sweep=sweep, diffs=diffs), indent=1),
                                                   encoding='utf-8')
    (OUT / 'threshold_robustness.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
