import json, sys, numpy as np, cv2, csv
sys.path.insert(0, r'F:/在研项目/UAV缺陷SCI/code')
from defects import CONDITIONS, condition_spec, generate_mask, test_seed, drop_units
imgs = json.load(open(r'F:/在研项目/UAV缺陷SCI/code/results/val/T0s42/clean/s401/H0/images.json', encoding='utf-8'))[:24]
H, W = 765, 1360
rows = []
for c in CONDITIONS[1:]:
    acc = []
    for r in imgs:
        m, v, u = generate_mask(H, W, *condition_spec(c), test_seed(r['file_name'], c, 401))
        s = m
        if c.endswith('_maskerr'):
            s = drop_units(m, u, .1, test_seed(r['file_name'], c, 401, True))
        b = (s != 0).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        d = [b.mean(), (n - 1) / (H * W) * 1e6]
        for rad in (2, 4, 8, 16):
            k = np.ones((2 * rad + 1, 2 * rad + 1), np.uint8)
            d.append(cv2.dilate(b, k).mean())
        er = cv2.erode(b, np.ones((3, 3), np.uint8))
        d.append((b.sum() - er.sum()) / (H * W))  # boundary pixel density
        acc.append(d)
    rows.append([c] + list(np.mean(acc, 0)))
cols = ['cond', 'coverage', 'comp_per_MP', 'dil2', 'dil4', 'dil8', 'dil16', 'boundary']
with open(sys.argv[1], 'w', newline='') as f:
    w = csv.writer(f); w.writerow(cols); w.writerows(rows)
for r in rows:
    print(r[0], ' '.join(f'{x:.4f}' for x in r[1:]))
