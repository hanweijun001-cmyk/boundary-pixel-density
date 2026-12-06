"""Claude 2026-11-26: raw_ci.ci() multiplied by 100 although metric_cache/fast_ap2 already give AP in points.
Divide every point/low95/high95 by 100, re-check R1 against -0.3, rewrite raw_ci.md/json (originals kept as *_x100)."""
import json, shutil
import raw_ci as rc
J, M = rc.OUT / 'raw_ci.json', rc.OUT / 'raw_ci.md'
if not (rc.OUT / 'raw_ci_x100.json').exists():
    shutil.copy(J, rc.OUT / 'raw_ci_x100.json'); shutil.copy(M, rc.OUT / 'raw_ci_x100.md')
res = json.loads((rc.OUT / 'raw_ci_x100.json').read_text(encoding='utf-8'))
def fix(x):
    if isinstance(x, dict):
        return {k: (v / 100 if k in ('point', 'low95', 'high95') else fix(v)) for k, v in x.items()}
    if isinstance(x, list):
        return [fix(v) for v in x]
    return x
res = fix(res)
fmt = lambda c: f"{c['point']:+.3f} [{c['low95']:+.3f}, {c['high95']:+.3f}]"
L = ['# RAW-domain check (Amendment 10): paired cluster bootstrap, 2000 resamples, A - B, AP points', '',
     'Note (2026-11-26): the first output multiplied by 100 twice (AP was already in points). All values below are',
     'divided by 100; the uncorrected files are kept as raw_ci_x100.{md,json}. AP_small unless stated.', '']
for st in rc.STUDIES:
    r = res[st]
    L += [f'## {st}', '', '| condition | P8 | R2 T1: H4-H0 | R3 T1: H1-H3 | R3 T0: H1-H3 | R4 T1+H4 - T0+H4 | P8 - T1+H4 |',
          '|---' * 7 + '|']
    for c in rc.DEFECT:
        L.append(f'| {c} | {rc.POLICY[c]} | ' + ' | '.join(fmt(r[c][k][1]) for k in r[c]) + ' |')
    r1 = r['R1_pooled_P8_minus_H4'][1]
    L += ['', f'R1 pooled P8 - T1+H4 (14 conditions): {fmt(r1)}; holds (>= -0.3): {r1["point"] >= -0.3}',
          f'R6 Spearman(boundary density, R2 loss) = {r["R6_spearman_density_vs_R2"]:.2f}', '']
    for t in ('T0', 'T1'):
        q = r[f'R5_{t}_rawclean_minus_clean']
        L.append(f'R5 {t}: RAW-clean - clean = AP_small {fmt(q[1])}, AP {fmt(q[0])}')
    L.append('')
J.write_text(json.dumps(res, indent=1), encoding='utf-8'); M.write_text('\n'.join(L), encoding='utf-8')
print('\n'.join(L))
