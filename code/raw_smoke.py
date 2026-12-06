"""Amendment 10 smoke check: self-test result, PSNR RAW-clean vs original, preview crops."""
import sys, numpy as np, cv2
from pathlib import Path
import raw_sim
from make_conditions import inventory
from defects import generate_mask, condition_spec, test_seed
from study_io import image_read
print('bayer code', raw_sim.CODE_NAME)
rows = inventory(['test-dev'])['test-dev'][:10]
out = Path('results_multi/_raw_preview'); ps = []
for i, r in enumerate(rows):
    img = image_read(r['source']); h, w = img.shape[:2]
    z = np.zeros((h, w), np.uint8)
    c = raw_sim.raw_apply(img, z, z)
    mse = np.mean((c.astype(float) - img) ** 2); ps.append(10 * np.log10(255 ** 2 / mse))
    if i == 0:
        for cond in ('dots_1', 'col1_1', 'clu3_1', 'col7_1'):
            m, v, u = generate_mask(h, w, *condition_spec(cond), test_seed(r['file_name'], cond, 401))
            d = raw_sim.raw_apply(img, m, v)
            y, x = h // 2, w // 2
            crop = np.hstack([cv2.resize(a[y:y+60, x:x+80], (320, 240), interpolation=cv2.INTER_NEAREST)
                              for a in (img, np.where(m[..., None] != 0, v[..., None], img).astype(np.uint8), d,
                                        cv2.cvtColor(raw_sim.footprint(m) * 255, cv2.COLOR_GRAY2BGR))])
            cv2.imwrite(str(out / f'{cond}.png'), crop)
print('PSNR RAW-clean vs original (dB):', np.round(ps, 2), 'mean', round(float(np.mean(ps)), 2))
