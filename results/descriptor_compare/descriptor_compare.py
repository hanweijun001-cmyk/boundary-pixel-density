"""Post-hoc analysis (2026-11-25, after all test results were seen): which mask descriptor
predicts the AP_small lost by T1 + H0 versus T1 + H4? Compares coverage, boundary-pixel density
(Amendment 8), Kassaw et al. (2026) diffuseness, and diffuseness x coverage. Not a pre-specified test."""
import json, sys, glob, pathlib, collections, csv
import numpy as np, cv2
from scipy.stats import spearmanr
CODE = pathlib.Path(r'F:/在研项目/UAV缺陷SCI/code')
sys.path.insert(0, str(CODE))
from defects import CONDITIONS, condition_spec, generate_mask, test_seed, drop_units
OUT = CODE / 'results_multi/descriptor_compare'

# 1. descriptors on the same 24 val images / size as val_descriptors_script.py
imgs = json.load(open(CODE / 'results/val/T0s42/clean/s401/H0/images.json', encoding='utf-8'))[:24]
H, W = 765, 1360
K = np.ones((3, 3), np.float32); K[1, 1] = 0
desc = {}
for c in CONDITIONS[1:]:
    acc = []
    for r in imgs:
        m, v, u = generate_mask(H, W, *condition_spec(c), test_seed(r['file_name'], c, 401))
        s = drop_units(m, u, .1, test_seed(r['file_name'], c, 401, True)) if c.endswith('_maskerr') else m
        b = (s != 0).astype(np.uint8)
        cov = b.mean()
        bnd = (b.sum() - cv2.erode(b, np.ones((3, 3), np.uint8)).sum()) / b.size
        # Kassaw diffuseness: mean over defect pixels of fraction of 8 neighbours that are not defect
        # (out-of-image neighbours count as not defect; border constant 0)
        nb = cv2.filter2D(b.astype(np.float32), -1, K, borderType=cv2.BORDER_CONSTANT)
        dif = float(((8 - nb[b == 1]) / 8).mean()) if b.any() else 0.0
        acc.append([cov, bnd, dif, dif * cov])
    desc[c] = np.mean(acc, 0)
NAMES = ['coverage', 'boundary_density', 'diffuseness', 'diffuseness_x_coverage']

# 2. losses = mean AP_small(T1+H4) - mean AP_small(T1+H0), per condition
def losses(pattern):
    R = collections.defaultdict(list)
    for f in glob.glob(str(CODE / pattern)):
        s = json.load(open(f, encoding='utf-8'))
        R[(s['condition'], s['handling'])].append(s['AP_small'])
    return {c: np.mean(R[(c, 'H4')]) - np.mean(R[(c, 'H0')]) for c in desc if R.get((c, 'H4')) and R.get((c, 'H0'))}

val = {}
with open(CODE / 'results/runs.csv', encoding='utf-8') as f:
    rows = [r for r in csv.DictReader(f) if r['split'] == 'val' and 'T1' in r['weights'] and r['seed'] == '401']
for c in desc:
    h0 = [float(r['AP_small']) for r in rows if r['condition'] == c and r['handling'] == 'H0']
    rep = [float(r['AP_small']) for r in rows if r['condition'] == c and r['handling'] in ('H1', 'H3')]
    if h0 and rep:
        val[c] = max(rep) - h0[0]   # val has no H4; best of H1/H3 (H4 picks one of them)
studies = {
    'val_yolo(T1s42,best H1/H3)': val,
    'yolo_testdev': losses('results_multi/test-dev/T1s4*/*/s*/H*/summary.json'),
    'rtdetr_testdev': losses('results_multi/rtdetr_test-dev/T1s42/*/s*/H*/summary.json'),
    'sds_test': losses('results_multi/sds_test/T1s42/*/s*/H*/summary.json'),
}

# 3. Spearman per study; threshold fitted on val (best split of "loss >= 0.3"), applied to tests
TOL = 0.3
def best_thr(x, need):
    xs = sorted(set(x)); cands = [(a + b) / 2 for a, b in zip(xs, xs[1:])] + [xs[0] - 1, xs[-1] + 1]
    err = lambda t: sum((xi > t) != ni for xi, ni in zip(x, need))
    return min(cands, key=err)
lines = ['# Descriptor comparison (post hoc, 2026-11-25)', '',
         'Loss = AP_small(T1 + repair) - AP_small(T1 + H0), points; "needs repair" = loss >= 0.3.',
         'Threshold for each descriptor fitted on val (fewest misclassified conditions), then applied unchanged to the test studies.', '',
         '| condition | ' + ' | '.join(NAMES) + ' | ' + ' | '.join(studies) + ' |',
         '|' + '---|' * (1 + len(NAMES) + len(studies))]
for c in desc:
    lines.append(f'| {c} | ' + ' | '.join(f'{v:.5f}' for v in desc[c]) + ' | ' +
                 ' | '.join(f'{studies[s].get(c, float("nan")):.2f}' for s in studies) + ' |')
lines += ['', '| descriptor | ' + ' | '.join(f'Spearman {s}' for s in studies) + ' | val thr | ' +
          ' | '.join(f'errors {s}' for s in studies) + ' | regret sum (test, pts) |', '|' + '---|' * (3 + 2 * len(studies))]
for i, n in enumerate(NAMES):
    vc = [c for c in desc if c in val]
    thr = best_thr([desc[c][i] for c in vc], [val[c] >= TOL for c in vc])
    rho, err, regret = [], [], 0.0
    for s, L in studies.items():
        cs = [c for c in desc if c in L]
        rho.append(spearmanr([desc[c][i] for c in cs], [L[c] for c in cs])[0])
        e = 0
        for c in cs:
            skip = desc[c][i] <= thr
            e += skip != (L[c] < TOL)
            if s != list(studies)[0] and skip:
                regret += max(L[c], 0.0)       # AP_small lost by skipping repair
            if s != list(studies)[0] and not skip:
                regret += max(-L[c], 0.0)      # AP_small lost by repairing when H0 was better
        err.append(f'{e}/{len(cs)}')
    lines.append(f'| {n} | ' + ' | '.join(f'{r:.2f}' for r in rho) + f' | {thr:.5f} | ' + ' | '.join(err) + f' | {regret:.2f} |')
(OUT / 'descriptor_compare.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('\n'.join(lines))
# Claude 2026-11-28: full-precision export for figures (the md table rounds losses to 2 decimals).
with open(OUT / 'descriptor_values.csv', 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f)
    w.writerow(['condition'] + NAMES + list(studies))
    for c in desc:
        w.writerow([c] + [repr(float(v)) for v in desc[c]] + [repr(float(studies[s][c])) if c in studies[s] else '' for s in studies])
