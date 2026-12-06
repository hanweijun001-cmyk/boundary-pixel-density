# Descriptor comparison (post hoc, 2026-11-25)

Loss = AP_small(T1 + repair) - AP_small(T1 + H0), points; "needs repair" = loss >= 0.3.
Threshold for each descriptor fitted on val (fewest misclassified conditions), then applied unchanged to the test studies.

| condition | coverage | boundary_density | diffuseness | diffuseness_x_coverage | val_yolo(T1s42,best H1/H3) | yolo_testdev | rtdetr_testdev | sds_test |
|---|---|---|---|---|---|---|---|---|
| dots_0.1 | 0.00100 | 0.00100 | 0.99911 | 0.00100 | 0.24 | 0.17 | 0.12 | -0.10 |
| dots_1 | 0.01000 | 0.01000 | 0.99017 | 0.00990 | 1.84 | 1.44 | 0.71 | 1.51 |
| col1_0.1 | 0.00100 | 0.00100 | 0.75048 | 0.00075 | 0.18 | 0.05 | 0.02 | 0.03 |
| col1_1 | 0.01000 | 0.01000 | 0.73610 | 0.00736 | 0.80 | 0.47 | 0.16 | 0.53 |
| col7_0.1 | 0.00100 | 0.00029 | 0.11178 | 0.00011 | 0.00 | 0.02 | -0.01 | 0.13 |
| col7_1 | 0.01000 | 0.00286 | 0.10808 | 0.00108 | 0.18 | 0.17 | 0.04 | 0.25 |
| clu3_0.1 | 0.00100 | 0.00089 | 0.44499 | 0.00044 | 0.23 | 0.11 | 0.03 | 0.09 |
| clu3_1 | 0.01000 | 0.00887 | 0.44123 | 0.00441 | 1.53 | 0.89 | 0.30 | 1.94 |
| clu9_0.1 | 0.00100 | 0.00040 | 0.16140 | 0.00016 | 0.11 | 0.02 | -0.00 | 0.12 |
| clu9_1 | 0.01000 | 0.00393 | 0.15978 | 0.00160 | 0.63 | 0.41 | 0.14 | 1.81 |
| row3_1 | 0.01000 | 0.00739 | 0.29453 | 0.00295 | 1.57 | 0.87 | 0.18 | 3.08 |
| mixed_1 | 0.01000 | 0.00760 | 0.50455 | 0.00505 | 1.23 | 0.80 | 0.29 | 1.60 |
| dots_1_maskerr | 0.00900 | 0.00900 | 0.99121 | 0.00892 | 1.68 | 1.24 | 0.63 | 1.63 |
| clu3_1_maskerr | 0.00900 | 0.00799 | 0.44174 | 0.00398 | 1.27 | 0.79 | 0.25 | 1.84 |

| descriptor | Spearman val_yolo(T1s42,best H1/H3) | Spearman yolo_testdev | Spearman rtdetr_testdev | Spearman sds_test | val thr | errors val_yolo(T1s42,best H1/H3) | errors yolo_testdev | errors rtdetr_testdev | errors sds_test | regret sum (test, pts) |
|---|---|---|---|---|---|---|---|---|---|---|
| coverage | 0.62 | 0.72 | 0.66 | 0.71 | 0.00500 | 1/14 | 1/14 | 7/14 | 1/14 | 0.92 |
| boundary_density | 0.87 | 0.90 | 0.90 | 0.61 | 0.00340 | 0/14 | 0/14 | 6/14 | 0/14 | 1.38 |
| diffuseness | 0.43 | 0.36 | 0.44 | -0.24 | 0.13578 | 4/14 | 4/14 | 10/14 | 4/14 | 0.72 |
| diffuseness_x_coverage | 0.89 | 0.93 | 0.94 | 0.60 | 0.00134 | 0/14 | 0/14 | 6/14 | 0/14 | 1.38 |

## Reading (Claude, 2026-11-25)
- Post hoc: run after all test results were seen; the Amendment 8 rule is unchanged. n = 14 conditions (two mask-error pairs are near-duplicates), so Spearman differences of ~0.2 are not significant on their own.
- Kassaw diffuseness alone is intensive (dots_0.1 and dots_1 both ~0.99), so it cannot see how much of the sensor is defective: rho 0.36-0.44, -0.24 on SDS; 4/14 val errors.
- Boundary-pixel density and diffuseness x coverage are almost the same quantity (both image-normalised boundary contact) and perform the same: rho 0.87-0.94 on val, YOLOv8s and RT-DETR-l test-dev; 0/14 errors at the val threshold on val, YOLOv8s test-dev and SDS. Coverage: rho 0.62-0.72, 1/14 errors.
- SDS ranking is weaker for all boundary measures (rho ~0.6; coverage 0.71): row3_1 loses 3.08 and clu9_1 1.81 there. Possible cause: 4K images are downscaled ~4x to 960, so thick defects become thin at detector scale (scale-aware density is a candidate, not tested).
- RT-DETR-l losses are smaller (max 0.71), so the fixed 0.3-point cut gives 6-10/14 "errors" for every descriptor; these are mostly repairs that were not needed (time, not accuracy). Ranking still holds (rho 0.90).
- "regret sum" counts accuracy only and ignores time saved, so it favours descriptors that repair almost everything (diffuseness); do not use it alone.
