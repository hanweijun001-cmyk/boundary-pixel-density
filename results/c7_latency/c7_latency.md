# C7 latency part (T1s42; P8 vs T1+H4; 14 defect conditions pooled; timing pass)

| study | images | P8 mean ms | H4 mean ms | diff ms [95% cluster CI] | change | lower? |
|---|---|---|---|---|---|---|
| yolo | 5642 | 31.18 | 38.47 | -7.29 [-8.91, -6.53] | -18.9% | True |
| rtdetr | 5642 | 75.20 | 82.54 | -7.35 [-8.91, -6.60] | -8.9% | True |
| sds | 6230 | 118.01 | 154.83 | -36.82 [-48.45, -22.06] | -23.8% | True |

## yolo per condition

| condition | P8 | P8 ms | H4 ms | diff ms |
|---|---|---|---|---|
| dots_0.1 | H0 | 17.49 | 30.13 | -12.64 |
| dots_1 | H4 | 37.01 | 37.01 | 0.00 |
| col1_0.1 | H0 | 17.41 | 30.05 | -12.64 |
| col1_1 | H4 | 36.64 | 36.64 | 0.00 |
| col7_0.1 | H0 | 17.48 | 35.75 | -18.27 |
| col7_1 | H0 | 17.45 | 44.32 | -26.87 |
| clu3_0.1 | H0 | 17.48 | 30.39 | -12.91 |
| clu3_1 | H4 | 37.60 | 37.60 | 0.00 |
| clu9_0.1 | H0 | 17.40 | 36.09 | -18.70 |
| clu9_1 | H4 | 46.51 | 46.51 | 0.00 |
| row3_1 | H4 | 37.98 | 37.98 | 0.00 |
| mixed_1 | H4 | 62.93 | 62.93 | 0.00 |
| dots_1_maskerr | H4 | 36.42 | 36.42 | 0.00 |
| clu3_1_maskerr | H4 | 36.68 | 36.68 | 0.00 |

Amendment 7 validity check (H0 median latency, identical inputs, <= 10%):

- T0s42 dots_1 vs dots_1_maskerr: 34.89 vs 33.87 ms, 3.0% -> pass
- T0s42 clu3_1 vs clu3_1_maskerr: 26.43 vs 26.43 ms, 0.0% -> pass
- T1s42 dots_1 vs dots_1_maskerr: 16.82 vs 16.87 ms, 0.3% -> pass
- T1s42 clu3_1 vs clu3_1_maskerr: 16.86 vs 16.84 ms, 0.1% -> pass

## rtdetr per condition

| condition | P8 | P8 ms | H4 ms | diff ms |
|---|---|---|---|---|
| dots_0.1 | H0 | 57.79 | 70.60 | -12.81 |
| dots_1 | H4 | 106.26 | 106.26 | 0.00 |
| col1_0.1 | H0 | 57.04 | 69.94 | -12.90 |
| col1_1 | H4 | 75.89 | 75.89 | 0.00 |
| col7_0.1 | H0 | 57.15 | 75.40 | -18.24 |
| col7_1 | H0 | 57.11 | 84.69 | -27.59 |
| clu3_0.1 | H0 | 57.96 | 71.19 | -13.23 |
| clu3_1 | H4 | 77.98 | 77.98 | 0.00 |
| clu9_0.1 | H0 | 57.90 | 75.97 | -18.07 |
| clu9_1 | H4 | 86.97 | 86.97 | 0.00 |
| row3_1 | H4 | 77.72 | 77.72 | 0.00 |
| mixed_1 | H4 | 106.26 | 106.26 | 0.00 |
| dots_1_maskerr | H4 | 99.69 | 99.69 | 0.00 |
| clu3_1_maskerr | H4 | 77.03 | 77.03 | 0.00 |

Amendment 7 validity check (H0 median latency, identical inputs, <= 10%):

- T0s42 dots_1 vs dots_1_maskerr: 62.32 vs 87.37 ms, 40.2% -> FAIL
- T0s42 clu3_1 vs clu3_1_maskerr: 57.10 vs 57.36 ms, 0.4% -> pass
- T1s42 dots_1 vs dots_1_maskerr: 62.33 vs 87.19 ms, 39.9% -> FAIL
- T1s42 clu3_1 vs clu3_1_maskerr: 57.01 vs 57.31 ms, 0.5% -> pass

## sds per condition

| condition | P8 | P8 ms | H4 ms | diff ms |
|---|---|---|---|---|
| dots_0.1 | H0 | 65.48 | 131.26 | -65.79 |
| dots_1 | H4 | 134.24 | 134.24 | 0.00 |
| col1_0.1 | H0 | 27.48 | 89.69 | -62.21 |
| col1_1 | H4 | 125.73 | 125.73 | 0.00 |
| col7_0.1 | H0 | 27.55 | 120.62 | -93.07 |
| col7_1 | H0 | 27.35 | 164.25 | -136.91 |
| clu3_0.1 | H0 | 27.09 | 92.46 | -65.36 |
| clu3_1 | H4 | 138.06 | 138.06 | 0.00 |
| clu9_0.1 | H0 | 27.92 | 120.05 | -92.13 |
| clu9_1 | H4 | 178.82 | 178.82 | 0.00 |
| row3_1 | H4 | 141.75 | 141.75 | 0.00 |
| mixed_1 | H4 | 351.03 | 351.03 | 0.00 |
| dots_1_maskerr | H4 | 201.44 | 201.44 | 0.00 |
| clu3_1_maskerr | H4 | 178.14 | 178.14 | 0.00 |

Amendment 7 validity check (H0 median latency, identical inputs, <= 10%):

- T0s42 dots_1 vs dots_1_maskerr: 108.17 vs 110.27 ms, 1.9% -> pass
- T0s42 clu3_1 vs clu3_1_maskerr: 31.50 vs 58.03 ms, 84.2% -> FAIL
- T1s42 dots_1 vs dots_1_maskerr: 31.49 vs 108.69 ms, 245.1% -> FAIL
- T1s42 clu3_1 vs clu3_1_maskerr: 31.44 vs 57.84 ms, 84.0% -> FAIL
