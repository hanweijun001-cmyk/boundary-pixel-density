# Post hoc (Claude 2026-12-05): descriptor Spearman with RT-DETR-l AdamW (A14); same method as descriptor_compare.py
Loss = mean AP_small(H4) - mean AP_small(H0) per condition (points), 14 defect conditions, all defect seeds evaluated for that model (YOLO and RT-DETR SGD: 401/502/603; AdamW and SDS: 401).
Check: the SGD T1s42 column reproduces descriptor_compare.md (0.66 / 0.90 / 0.44 / 0.94).

| study | n | loss min | loss max | rho coverage | rho boundary | rho diffuseness | rho diff x cov |
|---|---|---|---|---|---|---|---|
| yolo_T1(s42,s43) | 14 | +0.02 | +1.44 | 0.72 | 0.90 | 0.36 | 0.93 |
| yolo_T0 | 14 | +0.01 | +6.47 | 0.60 | 0.85 | 0.40 | 0.89 |
| rtdetr_sgd_T1s42 | 14 | -0.01 | +0.71 | 0.66 | 0.90 | 0.44 | 0.94 |
| rtdetr_adamw_T1a | 14 | -0.08 | +1.32 | 0.60 | 0.89 | 0.42 | 0.91 |
| rtdetr_adamw_T0a | 14 | +0.02 | +8.24 | 0.48 | 0.81 | 0.52 | 0.85 |
| sds_T1s42 | 14 | -0.10 | +3.08 | 0.71 | 0.61 | -0.24 | 0.60 |
| sds_T0s42 | 14 | +1.14 | +14.04 | 0.65 | 0.64 | 0.02 | 0.64 |
