# Scale check (post hoc, 2026-11-25): boundary density at native vs detector scale

Mean resize factor r: val 0.812, yolo_testdev 0.706, rtdetr_testdev 0.706, sds_test 0.500

| descriptor | Spearman val | Spearman yolo_testdev | Spearman rtdetr_testdev | Spearman sds_test | val thr | errors val | errors yolo_testdev | errors rtdetr_testdev | errors sds_test |
|---|---|---|---|---|---|---|---|---|---|
| coverage | 0.62 | 0.71 | 0.65 | 0.71 | 0.00500 | 1/14 | 1/14 | 7/14 | 1/14 |
| boundary_native | 0.87 | 0.90 | 0.90 | 0.61 | 0.00340 | 0/14 | 0/14 | 6/14 | 0/14 |
| boundary_detector_any | 0.90 | 0.93 | 0.94 | 0.60 | 0.00467 | 0/14 | 0/14 | 6/14 | 1/14 |
| boundary_detector_half | 0.76 | 0.78 | 0.74 | 0.60 | 0.00467 | 0/14 | 0/14 | 6/14 | 3/14 |

## Per condition (native / detector-any boundary density; SDS loss)

| condition | val native | val det | sds native | sds det | sds loss |
|---|---|---|---|---|---|
| dots_0.1 | 0.00100 | 0.00212 | 0.00100 | 0.00400 | -0.10 |
| dots_1 | 0.01000 | 0.02102 | 0.01000 | 0.03941 | 1.51 |
| col1_0.1 | 0.00100 | 0.00137 | 0.00100 | 0.00200 | 0.03 |
| col1_1 | 0.01000 | 0.01366 | 0.01000 | 0.01987 | 0.53 |
| col7_0.1 | 0.00029 | 0.00040 | 0.00029 | 0.00058 | 0.13 |
| col7_1 | 0.00287 | 0.00394 | 0.00285 | 0.00562 | 0.25 |
| clu3_0.1 | 0.00089 | 0.00122 | 0.00089 | 0.00178 | 0.09 |
| clu3_1 | 0.00887 | 0.01218 | 0.00887 | 0.01771 | 1.94 |
| clu9_0.1 | 0.00041 | 0.00055 | 0.00040 | 0.00080 | 0.12 |
| clu9_1 | 0.00393 | 0.00540 | 0.00393 | 0.00786 | 1.81 |
| row3_1 | 0.00734 | 0.00992 | 0.00708 | 0.01372 | 3.08 |
| mixed_1 | 0.00762 | 0.01150 | 0.00760 | 0.01808 | 1.60 |
| dots_1_maskerr | 0.00900 | 0.01894 | 0.00900 | 0.03552 | 1.63 |
| clu3_1_maskerr | 0.00799 | 0.01097 | 0.00799 | 0.01595 | 1.84 |

## Reading (Claude, 2026-11-25)
- The scale hypothesis is NOT supported. SDS frames are downscaled 2x (r = 0.50), not 4x as guessed. Detector-scale
  density does not improve the SDS ranking (0.60 vs native 0.61) and adds one SDS error at the refitted threshold.
- On VisDrone (val, YOLOv8s, RT-DETR-l) detector-scale "any" density ranks slightly better (0.90-0.94 vs 0.87-0.90);
  the difference is small with n = 14 and post hoc. Native density stays the rule (frozen, simpler, no detector input).
- The SDS gap comes from which shapes hurt there, not from scale: row3_1 (3.08) and clu9_1 (1.81) lose far more on
  SDS than on VisDrone (0.87, 0.41). Line-like and blob defects over open water look like small objects or wakes.
  Ranking is weaker but the rule still makes 0/14 errors on SDS at the frozen threshold.
