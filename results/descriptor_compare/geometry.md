# Geometric explanation of boundary density (post hoc, 2026-11-25 night)

D_rk = coverage after dilation by a (2k+1)x(2k+1) square (share of positions within k px of a defect).
Mask size 765x1360 (24 val images, as Amendment 8). Loss = AP_small(T1+repair) - AP_small(T1+H0).

| descriptor | rho val_yolo(T1s42,best H1/H3) | rho yolo_testdev | rho rtdetr_testdev | rho sds_test | val thr | err val_yolo(T1s42,best H1/H3) | err yolo_testdev | err rtdetr_testdev | err sds_test |
|---|---|---|---|---|---|---|---|---|---|
| coverage | 0.62 | 0.72 | 0.66 | 0.71 | 0.00500 | 1/14 | 1/14 | 7/14 | 1/14 |
| boundary_density | 0.87 | 0.90 | 0.90 | 0.61 | 0.00340 | 0/14 | 0/14 | 6/14 | 0/14 |
| components_per_px | 0.76 | 0.75 | 0.84 | 0.33 | 0.00000 | 3/14 | 3/14 | 9/14 | 3/14 |
| D_r1 | 0.90 | 0.94 | 0.96 | 0.60 | 0.01389 | 0/14 | 0/14 | 6/14 | 0/14 |
| D_r2 | 0.93 | 0.95 | 0.98 | 0.57 | 0.01823 | 1/14 | 1/14 | 7/14 | 1/14 |
| D_r3 | 0.91 | 0.93 | 0.97 | 0.53 | 0.02304 | 1/14 | 1/14 | 7/14 | 1/14 |
| D_r4 | 0.91 | 0.93 | 0.97 | 0.53 | 0.02830 | 1/14 | 1/14 | 7/14 | 1/14 |
| D_r6 | 0.90 | 0.91 | 0.96 | 0.51 | 0.04016 | 1/14 | 1/14 | 7/14 | 1/14 |
| D_r8 | 0.88 | 0.89 | 0.95 | 0.48 | 0.05469 | 1/14 | 1/14 | 7/14 | 1/14 |
| D_r12 | 0.88 | 0.89 | 0.95 | 0.48 | 0.08777 | 1/14 | 1/14 | 7/14 | 1/14 |
| D_r16 | 0.88 | 0.89 | 0.95 | 0.48 | 0.12592 | 1/14 | 1/14 | 7/14 | 1/14 |

## Per condition: A, B, D_1 - A, (D_r - A)/r for r = 2, 4, 8

| condition | A | B | D1-A | (D2-A)/2 | (D4-A)/4 | (D8-A)/8 | yolo loss |
|---|---|---|---|---|---|---|---|
| dots_0.1 | 0.00100 | 0.00100 | 0.00795 | 0.01182 | 0.01913 | 0.03100 | 0.17 |
| dots_1 | 0.01000 | 0.01000 | 0.07638 | 0.10586 | 0.13637 | 0.11661 | 1.44 |
| col1_0.1 | 0.00100 | 0.00100 | 0.00200 | 0.00200 | 0.00201 | 0.00201 | 0.05 |
| col1_1 | 0.01000 | 0.01000 | 0.01959 | 0.01932 | 0.01879 | 0.01803 | 0.47 |
| col7_0.1 | 0.00100 | 0.00029 | 0.00030 | 0.00030 | 0.00030 | 0.00031 | 0.02 |
| col7_1 | 0.01000 | 0.00286 | 0.00287 | 0.00285 | 0.00285 | 0.00285 | 0.17 |
| clu3_0.1 | 0.00100 | 0.00089 | 0.00178 | 0.00222 | 0.00309 | 0.00476 | 0.11 |
| clu3_1 | 0.01000 | 0.00887 | 0.01751 | 0.02157 | 0.02897 | 0.03997 | 0.89 |
| clu9_0.1 | 0.00100 | 0.00040 | 0.00050 | 0.00054 | 0.00064 | 0.00083 | 0.02 |
| clu9_1 | 0.01000 | 0.00393 | 0.00490 | 0.00538 | 0.00630 | 0.00807 | 0.41 |
| row3_1 | 0.01000 | 0.00739 | 0.00784 | 0.00782 | 0.00774 | 0.00754 | 0.87 |
| mixed_1 | 0.01000 | 0.00760 | 0.02306 | 0.02977 | 0.04155 | 0.05609 | 0.80 |
| dots_1_maskerr | 0.00900 | 0.00900 | 0.06907 | 0.09645 | 0.12719 | 0.11435 | 1.24 |
| clu3_1_maskerr | 0.00900 | 0.00799 | 0.01579 | 0.01949 | 0.02628 | 0.03670 | 0.79 |

Pearson r(B, D1 - A) over 14 conditions = 0.693; Spearman = 0.925
VisDrone test-dev small objects (native px, area < 32^2, score flag 1): n = 50816, half-size quartiles 4.6 / 7.5 / 11.1 px

## Reading (Claude, 2026-11-25 night; post hoc, n = 14 conditions, frozen rule unchanged)
- The share of image positions within r px of a defect (dilated coverage D_r) ranks the no-repair loss best:
  rho 0.93 / 0.95 / 0.98 (val, YOLOv8s, RT-DETR-l) at r = 2, vs 0.87 / 0.90 / 0.90 for boundary density and
  0.62 / 0.72 / 0.66 for coverage. SDS stays weaker for every descriptor (0.48-0.61).
- Steiner-type view: D_r ~ A + r * (boundary term) + O(r^2) until neighbouring dilations overlap. Coverage A misses
  the boundary term (col7_1 and dots_1 both cover 1%, but D_1 - A differs 27x); Kassaw diffuseness is a ratio and
  misses the extent. Boundary-pixel density is a monotone pixel proxy of the boundary term (Spearman 0.93 with
  D_1 - A; not proportional: an isolated dot adds 8 outer pixels, a 1-px line adds 2 per pixel).
- As a decision rule at the val threshold, D_r1 makes the same errors as boundary density (0/14 val, YOLOv8s, SDS;
  6/14 RT-DETR-l), larger r one more error. So the explanation supports the frozen descriptor; it does not beat it.
- Predictive signal peaks at r = 1-2 px (mask at 765x1360) and decays slowly to r = 16, while the median small-object
  half-size is 7.5 px (quartiles 4.6 / 11.1). The loss is driven by defects at or next to object pixels, not by a
  full object-size neighbourhood; large r saturates because dilated dots overlap.
