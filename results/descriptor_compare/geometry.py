"""Post-hoc geometric explanation (Claude, 2026-11-25 night, after all test results were seen; not a test).
Idea: a defect hurts a small object when it falls within ~r px of it (r ~ object half-size). The share of
image positions within r of a defect is the dilated coverage D_r = |M + B_r| / |image|. For small r and few
overlaps (Steiner-type expansion) D_r ~ A + r * Per + O(r^2): coverage A plus r times boundary length.
Boundary-pixel density (Amendment 8) is a pixel estimate of the first-order (perimeter) term.
Checks: (1) D_r as predictor across r; (2) B vs D_1 - A; (3) small-object half-size in VisDrone test-dev."""
import sys, pathlib, json
import numpy as np, cv2
from scipy.stats import spearmanr
HERE = pathlib.Path(__file__).resolve().parent
exec(open(HERE / 'descriptor_compare.py', encoding='utf-8').read().split('# 3. Spearman')[0]
     .replace("desc[c] = np.mean(acc, 0)", "desc[c] = np.mean(acc, 0)").split('# 1. descriptors')[0])
from defects import CONDITIONS, condition_spec, generate_mask, test_seed, drop_units
imgs = json.load(open(CODE / 'results/val/T0s42/clean/s401/H0/images.json', encoding='utf-8'))[:24]
H, W = 765, 1360
RS = (1, 2, 3, 4, 6, 8, 12, 16)
desc = {}
for c in CONDITIONS[1:]:
    acc = []
    for r in imgs:
        m, v, u = generate_mask(H, W, *condition_spec(c), test_seed(r['file_name'], c, 401))
        s = drop_units(m, u, .1, test_seed(r['file_name'], c, 401, True)) if c.endswith('_maskerr') else m
        b = (s != 0).astype(np.uint8)
        A = b.mean(); B = (b.sum() - cv2.erode(b, np.ones((3, 3), np.uint8)).sum()) / b.size
        N = (cv2.connectedComponents(b, connectivity=8)[0] - 1) / b.size
        D = [cv2.dilate(b, np.ones((2 * k + 1, 2 * k + 1), np.uint8)).mean() for k in RS]
        acc.append([A, B, N] + D)
    desc[c] = np.mean(acc, 0)
NAMES = ['coverage', 'boundary_density', 'components_per_px'] + [f'D_r{k}' for k in RS]
exec(open(HERE / 'descriptor_compare.py', encoding='utf-8').read().split('# 2. losses')[1].split(chr(10), 1)[1].split('# 3. Spearman')[0])
TOL = 0.3
def best_thr(x, need):
    xs = sorted(set(x)); cands = [(a + b) / 2 for a, b in zip(xs, xs[1:])] + [xs[0] - 1, xs[-1] + 1]
    return min(cands, key=lambda t: sum((xi > t) != ni for xi, ni in zip(x, need)))
lines = ['# Geometric explanation of boundary density (post hoc, 2026-11-25 night)', '',
         'D_rk = coverage after dilation by a (2k+1)x(2k+1) square (share of positions within k px of a defect).',
         'Mask size 765x1360 (24 val images, as Amendment 8). Loss = AP_small(T1+repair) - AP_small(T1+H0).', '',
         '| descriptor | ' + ' | '.join(f'rho {s}' for s in studies) + ' | val thr | ' + ' | '.join(f'err {s}' for s in studies) + ' |',
         '|' + '---|' * (2 + 2 * len(studies))]
for i, n in enumerate(NAMES):
    vc = [c for c in desc if c in val]
    thr = best_thr([desc[c][i] for c in vc], [val[c] >= TOL for c in vc])
    rho, err = [], []
    for s, L in studies.items():
        cs = [c for c in desc if c in L]
        rho.append(spearmanr([desc[c][i] for c in cs], [L[c] for c in cs])[0])
        err.append(f"{sum((desc[c][i] > thr) != (L[c] >= TOL) for c in cs)}/{len(cs)}")
    lines.append(f'| {n} | ' + ' | '.join(f'{r:.2f}' for r in rho) + f' | {thr:.5f} | ' + ' | '.join(err) + ' |')
lines += ['', '## Per condition: A, B, D_1 - A, (D_r - A)/r for r = 2, 4, 8', '',
          '| condition | A | B | D1-A | (D2-A)/2 | (D4-A)/4 | (D8-A)/8 | yolo loss |', '|---' * 8 + '|']
L = studies['yolo_testdev']
for c in desc:
    d = desc[c]; A = d[0]; Dr = dict(zip(RS, d[3:]))
    lines.append(f'| {c} | {A:.5f} | {d[1]:.5f} | {Dr[1]-A:.5f} | {(Dr[2]-A)/2:.5f} | {(Dr[4]-A)/4:.5f} | {(Dr[8]-A)/8:.5f} | {L.get(c, float("nan")):.2f} |')
x = np.array([desc[c][1] for c in desc]); y = np.array([dict(zip(RS, desc[c][3:]))[1] - desc[c][0] for c in desc])
lines += ['', f'Pearson r(B, D1 - A) over 14 conditions = {np.corrcoef(x, y)[0, 1]:.3f}; Spearman = {spearmanr(x, y)[0]:.3f}']
# 3. small-object size in VisDrone test-dev (native px): half of sqrt(w*h) for boxes with w*h < 32^2 at native res
from make_conditions import inventory
half = []
for row in inventory(['test-dev'])['test-dev']:
    for line in open(row['annotation'], encoding='utf-8-sig'):
        p = [float(t) for t in line.strip().rstrip(',').split(',')[:6]] if line.strip() else None
        if p and p[4] != 0 and 0 < p[2] * p[3] < 32 * 32:
            half.append(np.sqrt(p[2] * p[3]) / 2)
q = np.percentile(half, [25, 50, 75])
lines += [f'VisDrone test-dev small objects (native px, area < 32^2, score flag 1): n = {len(half)}, half-size quartiles '
          f'{q[0]:.1f} / {q[1]:.1f} / {q[2]:.1f} px']
(HERE / 'geometry.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('\n'.join(lines))
