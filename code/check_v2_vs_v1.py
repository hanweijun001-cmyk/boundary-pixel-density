"""Claude 2026-11-22: independent check that fast_ap2.score_all equals the v1 per-draw loop on heavy-defect caches."""
import sys, time
from pathlib import Path
import numpy as np
import bootstrap, cstats, fast_ap, fast_ap2, score_table
fast_ap.install()
specs = list(cstats.comparisons())
folders, groups, names = score_table.preflight(specs)
draws, gi = score_table.verified_draws(groups, names)
want = sys.argv[1:]
picked = [f for f in folders if any(all(part in Path(f).parts for part in w.split('/')) for w in want)]
print(len(picked), "picked", flush=True)
for folder in picked:
    item = cstats.load_payload(folder)
    t = time.perf_counter(); s2 = fast_ap2.score_all(item, draws[:, gi]); t2 = time.perf_counter() - t
    t = time.perf_counter(); s1 = np.array([bootstrap.score(item, c[gi]) for c in draws]); t1 = time.perf_counter() - t
    ok = np.array_equal(s1, s2, equal_nan=True)
    print(('PASS' if ok else 'FAIL'), folder, f'v1 {t1:.0f}s v2 {t2:.0f}s', flush=True)
