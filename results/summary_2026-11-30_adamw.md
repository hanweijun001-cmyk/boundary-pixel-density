# Amendment 14 results: RT-DETR-l retrained with AdamW (T0a / T1a), Claude 2026-11-30

Stats: `run_stats_study.sh rtdetr_adamw 4` (study_cfg: T0a/T1a, seed 401, H0 H1 H3 H4 — no H2 by design), rc 0.
Tables: `cstats_rtdetr_adamw/cstats_table.md`, `cstats_rtdetr_adamw/c7_table.md`. Real maps: `realmap_ci_rtdetr_adamw/realmap_ci.md`
(`realmap_ci.py rtdetr_adamw`; the old x100 bug was removed from the script on 2026-11-30).
Validation check (A14): no collapse in T0a or T1a (no epoch below half the running best after epoch 10). T0a best 0.275, T1a best 0.276.

All values AP_small points, A - B, 95% paired cluster-bootstrap CI (2000 resamples).

| claim | result |
|---|---|
| C7 pooled, T1a: P8 - H4 (win margin -0.3) | -0.026 [-0.061, -0.016] → pass |
| C7 pooled, T0a: P8 - H4 | -0.117 [-0.163, -0.073] |
| C7 per condition, worst | dots_0.1 -0.21 [-0.44, -0.13] (lower CI past -0.3; pooled is the frozen test) |
| C6 pooled H4 - H1 / H4 - H3 | +0.000 [-0.006, +0.014] / +0.002 [-0.012, +0.010] |
| C1 T0a H1 - H3 (dots_0.1, dots_1) | -0.00 [-0.03, +0.02], +0.01 [-0.03, +0.04] |
| C4 clean T1a - T0a | +0.06 [-0.36, +0.48] (SGD models: -1.77) |
| C3b T1a+H1 - T0a+H1, exact maps (12 conditions) | +0.02 to +0.18, every CI contains 0 |
| C3b mask error | dots_1_maskerr +0.79 [+0.24, +1.51]; clu3_1_maskerr +0.30 [-0.15, +0.78] |
| MaskErr cost (maskerr - exact, H1) | T0a dots_1 -0.93 [-1.56, -0.45] vs T1a -0.19 [-0.40, -0.04]; clu3_1 T0a -0.32 vs T1a -0.13 |
| Real maps, P8 regret (T1a) | decam 0, hayabusa 0, decamctr -0.04 [-0.09, +0.01] |
| Real maps, T1a+H4 - T0a+H4 | +0.08, +0.10, +0.06, all CIs contain 0 |
| Real maps, T1a+H0 - T0a+H0 (hayabusa, no repair) | +4.86 [+3.99, +5.83] |

Reading: same conclusions as YOLO and SDS. With an exact map, defect training gives no gain after repair and now no clean cost
(the old -1.77 clean deficit was the SGD collapse). Defect training helps when the map is incomplete or when repair is skipped.
Latency for C7 was not re-measured here; use the CPU-side latency result (`c7_latency/c7_latency_cpuside.md`).
