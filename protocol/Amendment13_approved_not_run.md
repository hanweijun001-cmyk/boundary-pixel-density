
## Amendment 13 (2026-11-28 JST, 16:10): best.pt sensitivity analysis for the RT-DETR-l s43 runs. Written after the T0_rtdetr_l_s43 validation curve was seen and BEFORE any s43 test-dev or real-map result existed; user approved 2026-11-28 ("快补救"). Kept as a separate file with its SHA-256 logged while Amendment 12 runs (PROTOCOL.md must not change during those runs); run_a13.sh appends it to PROTOCOL.md after logs/A12_DONE and before its own evaluations.

Reason: T0_rtdetr_l_s43 finished with final val mAP50-95 0.205, below the Amendment 12 line of 0.234, so it is marked "did not converge". Its best epoch (87) reached 0.257, close to T0s42 (0.260); the last eight epochs oscillated between 0.157 and 0.234. The registered comparisons use last.pt, so a weak last epoch can bias every s43 comparison. This amendment adds a secondary analysis; it is chosen after seeing the validation curve, and the paper says so.
Status: addition only. Amendment 12 is unchanged: last.pt stays the registered weight, its results are the primary results, the "did not converge" marks stay, and nothing is retrained. Section 7 forbids reporting best.pt; this amendment makes one narrow exception: best.pt results appear only as this labelled sensitivity analysis, next to the last.pt results, and never replace them in a claim, table of main results or abstract. (Added 2026-11-28 16:45 JST, before any s43 test result existed.)

### What is added
- Weights: best.pt as saved by Ultralytics for T0_rtdetr_l_s43, T1_rtdetr_l_s43 and T1w_rtdetr_l_s43 (selected on the val split by Ultralytics fitness = 0.1 mAP50 + 0.9 mAP50-95). For T0_rtdetr_l_s42 and T1_rtdetr_l_s42, best.pt and last.pt are the same file (checked 2026-11-28: identical SHA-256 for T0s42; the fitness maximum of both runs is epoch 100), so their existing results serve as the s42 best.pt results. T1w_rtdetr_l_s42 best.pt was evaluated post hoc on clean only (2026-11-27) and stays labelled post hoc.
- Evaluation: exactly as Amendment 12 (evaluate_multi_v2.py, VisDrone test-dev, imgsz 960, defect seed 401, 15 conditions, H0 H1 H3 H4, clean H0; real maps real_decam, real_hayabusa, real_decamctr for T0/T1). Model names T0s43b, T1s43b, T1ws43b. Out roots results_multi/rtdetr_test-dev_s43_best, results_multi/t1w_rtdetr_s43_best, results_multi/realmap_rtdetr_best.
- Questions: S1-S3 of Amendment 12 recomputed with the best.pt models in place of the s43 last.pt models (same estimator, thresholds and pooling), labelled "best.pt sensitivity analysis (Amendment 13)".

### Reporting
- Both versions are reported side by side. The last.pt version is primary in every registered claim.
- If both versions agree on a claim (same side of its threshold), the paper says the claim is robust to the checkpoint choice. If they disagree, both are stated and the claim is described with the last.pt result; the disagreement is reported, not resolved in favour of either.
- No other checkpoint rule (mean of last epochs, EMA variants, early stopping) is tried.

### Cost
About 15 h of GPU after Amendment 12 (2 x 5 h test-dev + about 2 h real maps + T1w 5 h).
