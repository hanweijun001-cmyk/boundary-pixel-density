"""Post-hoc scale check (Claude 2026-11-25, after all test results were seen; the frozen rule is unchanged).

Question: does boundary-pixel density predict the T1 + H0 loss better when it is computed at the detector's
input scale instead of the native sensor scale? Motivation: SDS 4K frames are downscaled ~4x to 960, where
thick defects become thin (descriptor_compare.md: SDS Spearman 0.61 vs coverage 0.71).

Definition fixed before running: the supplied mask is resized like the image (ultralytics LetterBox:
r = min(960/h, 960/w), size round(w*r) x round(h*r), cv2.INTER_LINEAR). Primary: a detector-scale pixel is
defective if any defect weight reaches it (> 0). Secondary: if the weight is >= 0.5.
Scaled boundary density = defective pixels removed by a 3x3 erosion / pixels, at detector scale.
24 images per study (first 24 of the run, native sizes), defect seed 401, same masks as the evaluation.
The threshold is refitted on val (same procedure as descriptor_compare.py) and applied unchanged to tests.
"""
import collections
import csv
import glob
import gzip
import json
import pathlib
import sys

import cv2
import numpy as np
from scipy.stats import spearmanr

CODE = pathlib.Path(r'F:/在研项目/UAV缺陷SCI/code')
sys.path.insert(0, str(CODE))
from defects import CONDITIONS, condition_spec, drop_units, generate_mask, test_seed  # noqa: E402

OUT = CODE / 'results_multi/descriptor_compare'
IMGSZ, TOL = 960, 0.3
GT = {'val': 'results/val/T0s42/clean/s401/H0', 'yolo_testdev': 'results_multi/test-dev/T1s42/clean/s401/H0',
      'rtdetr_testdev': 'results_multi/test-dev/T1s42/clean/s401/H0',  # same VisDrone test-dev images
      'sds_test': 'results_multi/sds_test/T1s42/clean/s401/H0'}


def read_json(path):
    path = CODE / path
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    with gzip.open(str(path) + '.gz', 'rt', encoding='utf-8') as f:
        return json.load(f)


def bdensity(b):
    return (b.sum() - cv2.erode(b, np.ones((3, 3), np.uint8)).sum()) / b.size


def descriptors(study):
    images = sorted(read_json(GT[study] + '/ground_truth.json')['images'], key=lambda x: x['id'])[:24]
    out = {}
    for c in CONDITIONS[1:]:
        acc = []
        for im in images:
            h, w, name = im['height'], im['width'], im['file_name']
            m, v, u = generate_mask(h, w, *condition_spec(c), test_seed(name, c, 401))
            s = drop_units(m, u, .1, test_seed(name, c, 401, True)) if c.endswith('_maskerr') else m
            b = (s != 0).astype(np.uint8)
            r = min(IMGSZ / h, IMGSZ / w)
            small = cv2.resize(b.astype(np.float32), (round(w * r), round(h * r)), interpolation=cv2.INTER_LINEAR)
            acc.append([b.mean(), bdensity(b), bdensity((small > 0).astype(np.uint8)),
                        bdensity((small >= 0.5).astype(np.uint8)), r])
        out[c] = np.mean(acc, 0)
    return out


def losses(pattern):
    R = collections.defaultdict(list)
    for f in glob.glob(str(CODE / pattern)):
        s = json.load(open(f, encoding='utf-8'))
        R[(s['condition'], s['handling'])].append(s['AP_small'])
    return {c: np.mean(R[(c, 'H4')]) - np.mean(R[(c, 'H0')]) for c in CONDITIONS[1:]
            if R.get((c, 'H4')) and R.get((c, 'H0'))}


def val_losses():
    with open(CODE / 'results/runs.csv', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == 'val' and 'T1' in r['weights'] and r['seed'] == '401']
    out = {}
    for c in CONDITIONS[1:]:
        h0 = [float(r['AP_small']) for r in rows if r['condition'] == c and r['handling'] == 'H0']
        rep = [float(r['AP_small']) for r in rows if r['condition'] == c and r['handling'] in ('H1', 'H3')]
        if h0 and rep:
            out[c] = max(rep) - h0[0]
    return out


def best_thr(x, need):
    xs = sorted(set(x))
    cands = [(a + b) / 2 for a, b in zip(xs, xs[1:])] + [xs[0] - 1, xs[-1] + 1]
    return min(cands, key=lambda t: sum((xi > t) != ni for xi, ni in zip(x, need)))


def main():
    L = {'val': val_losses(),
         'yolo_testdev': losses('results_multi/test-dev/T1s4*/*/s*/H*/summary.json'),
         'rtdetr_testdev': losses('results_multi/rtdetr_test-dev/T1s42/*/s*/H*/summary.json'),
         'sds_test': losses('results_multi/sds_test/T1s42/*/s*/H*/summary.json')}
    D = {s: descriptors(s) for s in GT}
    names = ['coverage', 'boundary_native', 'boundary_detector_any', 'boundary_detector_half']
    lines = ['# Scale check (post hoc, 2026-11-25): boundary density at native vs detector scale', '',
             'Mean resize factor r: ' + ', '.join(f'{s} {np.mean([D[s][c][4] for c in D[s]]):.3f}' for s in GT), '',
             '| descriptor | ' + ' | '.join(f'Spearman {s}' for s in GT) + ' | val thr | '
             + ' | '.join(f'errors {s}' for s in GT) + ' |', '|' + '---|' * (2 + 2 * len(GT))]
    for i, n in enumerate(names):
        vc = [c for c in D['val'] if c in L['val']]
        thr = best_thr([D['val'][c][i] for c in vc], [L['val'][c] >= TOL for c in vc])
        rho, err = [], []
        for s in GT:
            cs = [c for c in D[s] if c in L[s]]
            rho.append(spearmanr([D[s][c][i] for c in cs], [L[s][c] for c in cs])[0])
            err.append(f'{sum((D[s][c][i] <= thr) != (L[s][c] < TOL) for c in cs)}/{len(cs)}')
        lines.append(f'| {n} | ' + ' | '.join(f'{r:.2f}' for r in rho) + f' | {thr:.5f} | ' + ' | '.join(err) + ' |')
    lines += ['', '## Per condition (native / detector-any boundary density; SDS loss)', '',
              '| condition | val native | val det | sds native | sds det | sds loss |', '|---|---|---|---|---|---|']
    for c in CONDITIONS[1:]:
        lines.append(f"| {c} | {D['val'][c][1]:.5f} | {D['val'][c][2]:.5f} | {D['sds_test'][c][1]:.5f} | "
                     f"{D['sds_test'][c][2]:.5f} | {L['sds_test'].get(c, float('nan')):.2f} |")
    (OUT / 'scale_check.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
