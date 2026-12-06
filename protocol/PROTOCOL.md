# Protocol: repair or robust training for known sensor-defect maps in UAV small-object detection

Written 2026-11-17 by Claude (planner) BEFORE any defect experiment of this study. Changes after results are only allowed as dated amendments that say whether results had been seen.

## 1. Data
- VisDrone2019-DET, local copy F:\共享资产\UAV_SOD_无人机小目标\datasets\visdrone.
  - train 6,471: detector training only.
  - val 548: development only (selector rule, sanity checks). Never used for final numbers.
  - test-dev 1,610: frozen final test, used once per configuration after the selector rule is frozen.
- SeaDronesSee (second dataset): same design, added later as amendment with its own split description.

## 2. Detectors and training
- D1 = YOLOv8s (ultralytics 8.4.135, COCO init yolov8s.pt), 640, 100 epochs, SGD lr0 0.01, wd 5e-4, batch 16, workers 2, default ultralytics augmentations, plots off. NMS runs on CPU (torchvision here is a CPU build). Final weights = last.pt (not best.pt, so val is not used for model selection).
- D2 = a second detector family (planned: RT-DETR; needs COCO weights download, user approval pending). Same arms.
- Training arms: T0 clean; T1 defect-augmented (each training image, with probability 0.5, gets one random defect map from the TRAIN family in section 3, generated on the fly, applied after the other augmentations, no repair).
- Seeds: 2 training seeds per arm (42, 43). Measured cost: ~95 s per epoch, ~2.6 h per run.

## 3. Defects (known mask; RGB 8-bit image domain)
Each defective pixel takes value 0 (dead) or 255 (hot) in all three channels, 50/50 per defect unit.
- TRAIN family (used by T1 and for all main test conditions): dots (single pixels), vertical columns 1 px wide, vertical columns 7 px wide, square clusters 3x3, square clusters 9x9. Coverage per image log-uniform in [0.05%, 2%] for training.
- Test conditions: each of the five morphologies at coverage 0.1% and 1% (10 conditions) + clean.
- HELD-OUT test conditions (never seen in T1 training): horizontal rows 3 px wide at 1%; a mixed map (all five morphologies plus rows, equal pixel shares) at 1%.
- Exact pixel budget K = round(c x H x W) per image; 3 defect seeds per image and condition (seed from SHA-256 of file name + condition + seed id, as in the thesis).
- Mask error condition (robustness): 10% of defect units missing from the mask given to the repair, dots and 3x3 at 1%.

## 4. Test-time handling
- H0 none; H1 Mean-valid (mean of valid 8-neighbours, thesis implementation); H2 Median-valid; H3 OpenCV Telea (radius 3); H4 selector.
- H4 selector: a rule on cheap mask statistics (connected-component size distribution, coverage) that chooses among H0/H1/H3. Its form and thresholds are chosen on val only, then frozen in a dated amendment BEFORE test-dev is evaluated.
- Combined arms: every H applied to both T0 and T1 detectors.

## 5. Metrics
- COCO-style AP, AP50, AP_small with VisDrone ignore regions (reuse the thesis evaluation code), on test-dev, averaged over the 3 defect seeds.
- Full-pipeline latency per image: read + repair (CPU) + inference + NMS (batch 1, RTX 2070 SUPER, median over images, warm-up 20 images).
- Uncertainty: paired bootstrap over images clustered by sequence prefix, 2,000 resamples, 95% percentile intervals.

## 6. Pre-specified comparisons
C1 (replication): T0+H1 vs T0+H3 on dots at 0.1% and 1%: AP_small difference and latency ratio.
C2 (main): T1+H0 vs T0+best fixed repair, per condition: AP_small difference with interval; latency difference.
C3: T1+H1 vs T1+H0 (does repair still help a robust detector?).
C4: clean-image cost of T1: T1 vs T0 on clean test-dev (AP and AP_small).
C5: held-out conditions: C2 repeated on rows and mixed map (does robust training generalise to unseen morphologies?).
C6: H4 selector vs each fixed H on the union of all test conditions: AP_small within 0.3 points of the best fixed handling AND lower mean latency counts as a win.
Report every comparison, whatever its direction. No comparison is dropped after results.

## 7. Not allowed
Changing defect families, coverages, epochs, seeds or metrics after test-dev results; using test-dev for any choice; reporting best.pt.

## Amendment 1 (2026-11-18, before any defect image was generated or evaluated)
- Overlap: rows (full width) and columns (full height) always cross, so the mixed map cannot be non-overlapping. Rule for ALL conditions: units may overlap; the budget K counts unique defective pixels; units are added until K unique pixels are reached and the last unit is cropped (raster order) to hit K exactly.
- Storage: writing all defective and repaired images would need ~2.2 TB. Defects and repairs are generated in memory per image at evaluation time (same seeds, so fully reproducible); only predictions, per-image timings and mask statistics are stored.

## Amendment 2 (2026-11-18, before any T1 training or any evaluation)
- T1 defects are applied to each source image at its NATIVE resolution when it is read from disk (before ultralytics resizes it to the 640 training size and before mosaic/affine), instead of at the final 640 training size. Reason: at test time defects are added at native sensor resolution and then resized by the detector; training must see the same pipeline. Coverage and morphologies are unchanged. Found by Claude when looking at the exported augmented batches.
- Inference size for all evaluations: 960 (as in the thesis), training size 640.

## Amendment 3 (2026-11-18, after val development runs, before any test-dev evaluation)
- Val development grid actually run: T0 s42 and T1 s42, defect seed 401, all 15 conditions x H0-H3 (clean: H0). Val is development only, so this is not a change to the test design.
- Engine: test-dev accuracy is computed with code/evaluate_multi.py, which reads each image and generates its defects once, then runs every handling and every model on it. Check on val (dots_1, seed 401, T0s42 and T1s42, H0-H3): predictions identical to evaluate.py (box, score and AP differences all 0).
- Latency: in the shared engine, interleaving models and handlings made inference about 3.5 ms slower and Telea about 5 ms slower (caches), so its timings are NOT used. Latency is measured in a separate timing pass: one (model, handling) per process, as in evaluate.py, on a fixed subset of test-dev = every 4th image in sorted order (403 images), with 20 warm-up images, models T0 s42 and T1 s42, defect seed 401, all conditions and handlings (H4 after its rule is frozen). Latency definition unchanged (read + repair + inference/NMS; H4 adds mask statistics and selection). Accuracy numbers from the timing pass are not used.
- Results seen before this amendment: val accuracy and timings of the development grid only. No test-dev result has been seen.

## Amendment 4 (2026-11-18): H4 selector rule, FROZEN before any test-dev evaluation
- Evidence (val only, T0 s42, seed 401): AP_small of H1, H2 and H3 differ by <= 0.2 points in every condition, so the selector only needs to minimise repair cost. Mean-valid (H1) is fast for thin defects (dots, 1-px columns, 3x3 clusters, 3-px rows) and slow for thick ones (7-px columns, 9x9 clusters, mixed maps containing them); Telea (H3) is the reverse. Mean component size does not separate these cases (1-px columns are large but thin).
- Rule (code/selector.py): empty mask -> H0; else if any defect pixel survives a 5x5 erosion of the supplied mask (thickness >= 5 px) -> H3; else -> H1. H0 is never chosen for a non-empty mask, because T0 + H0 loses up to ~9 AP_small points on val.
- Val check (every 4th val image, 14 defect conditions): the rule picks the faster of H1/H3 for 97-100% of images per condition; mean repair time 9.9 ms vs 9.8 ms per-image optimum, 20.5 ms always-H1 and 22.9 ms always-H3. Feature cost ~1.4 ms (counted in H4 latency together with the mask statistics).
- The rule is not changed after this point. C6 is tested on test-dev exactly as written in section 6.

## Amendment 5 (2026-11-19): second dataset SeaDronesSee, reduced design. Written while the VisDrone test-dev grid is running; Claude has not looked at any test-dev metric.
- Data: SeaDronesSee Object Detection v2 (5 classes: swimmer, boat, jetski, life_saving_appliances, buoy), local copy converted to F:\在研项目\UAV缺陷SCI\sds\data (hardlinks; lists in sds\lists). The official test GT is server-only, so it cannot give clustered bootstrap intervals and is not used.
- Split by video group (official val videos also appear in official train, so the official split is not used): train 5,741 images / 25 videos; val 1,143 / 4 (training monitoring only, no choice is made on it); test 1,780 / 8 videos. No video group is shared between parts.
- Disclosure: these test videos were the evaluation set ("E") of earlier unpublished work by the same authors on a different method (detector + refiner). No choice in this study uses SeaDronesSee: defect families, coverages, handlings, the H4 rule (Amendment 4), training hyperparameters and inference size are all fixed from VisDrone. The paper states this provenance.
- Reduced design (GPU cost; user decision 2026-11-19): YOLOv8s only, T0 and T1, training seed 42 only, same hyperparameters as section 2 (640 training, 100 epochs, last.pt) and T1 augmentation as section 3 and Amendment 2 (defects at native resolution). One epoch of each arm is timed first; if a full run is estimated above 30 h, batch size and workers may be lowered for memory/time reasons only, before any SeaDronesSee result is seen.
- Evaluation: test split, inference 960, all 15 conditions, H0-H4, defect seed 401 only. Metrics as section 5 without ignore regions (SeaDronesSee has none). Latency: timing pass as Amendment 3 (every 4th test image in sorted order, 20 warm-up). Bootstrap clusters = the 8 video groups; with 8 clusters the intervals are wide, and this is reported.
- Comparisons C1-C6 are repeated as written. SeaDronesSee is a replication: results are reported whatever their direction, and no VisDrone conclusion is changed after seeing them except by stating agreement or disagreement.

## Amendment 6 (2026-11-19): second detector D2 = RT-DETR-l, VisDrone only. Written while the VisDrone test-dev grid is running; Claude has not looked at any test-dev metric.
- Weights: ultralytics rtdetr-l.pt (COCO), downloaded 2026-11-19 with user approval from github.com/ultralytics/assets release v8.3.0, sha256 6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f, stored at F:\共享资产\UAV_SOD_无人机小目标\weights_rtdetr\rtdetr-l.pt.
- Training: VisDrone train, T0 and T1 (same T1 augmentation), training seed 42 only. 640, last.pt. Optimizer and learning-rate settings = ultralytics defaults for RT-DETR (optimizer=auto), because the YOLO SGD settings are not suitable for a DETR model; epochs 100 unless the one-epoch timing gives more than 24 h per run, in which case epochs = the largest multiple of 10 that fits 24 h, fixed for both arms before any result. Batch size = largest of 16/8/4 that fits 8 GB.
- RT-DETR has no NMS. This tests whether the defect-induced slowdown seen with YOLO (NMS time grows with defects) depends on NMS.
- Evaluation: VisDrone test-dev, inference 960, all 15 conditions, defect seeds 401/502/603, H0-H4 (H4 rule unchanged), plus the timing pass of Amendment 3. C1-C6 repeated for D2. If 960 inference does not fit memory, 640 is used for both arms and stated.

## Amendment 7 (2026-11-20): timing pass repeated on a quiet machine. Written after all YOLOv8s test-dev accuracy results and the first timing pass had been seen.
- Fault found: in the first timing pass (Amendment 3, run 2026-11-18 15:00-17:53) the same input gave very different times. dots_1 and dots_1_maskerr feed identical images to the detector under H0 (the mask error only changes the mask given to a repair), yet T0s42 H0 inference+NMS was 92.1 ms for dots_1 (15:15) and 30.8 ms for dots_1_maskerr (17:23); the accuracy run measured both at about 30 ms. NMS runs on the CPU, so other CPU jobs running at the time (executor tasks) inflated some measurements. The fault is in the measurement, so the whole timing pass is repeated; the first pass is kept on disk (results_multi/timing) and is not used.
- Repeat: same design as Amendment 3 (every 4th test-dev image, 20 warm-up images, one model and handling per process, T0s42 and T1s42, seed 401, all conditions, H0-H4), output results_multi/timing_v2, with no training, evaluation or other heavy job on the machine. CPU load is logged every 10 s during the pass.
- Validity check, fixed before the repeat: for H0, dots_1 vs dots_1_maskerr and clu3_1 vs clu3_1_maskerr (identical inputs) must agree within 10% in median latency for both models. If a check fails, the affected part is repeated once more and the report says so.
- All latency numbers and C6 use timing_v2 only.

### Amendment 7, check result (2026-11-20 17:55, written after the timing_v2 pass had been seen)
- timing_v2 ran 14:57-17:42 with CPU load mean 7% (max 45%, whole-CPU average). Check: T1s42 passed both pairs (0.3% and 0.1%); T0s42 clu3_1 passed (0.0%); T0s42 dots_1 failed: H0 median 98.9 ms (run 15:12) vs dots_1_maskerr 33.9 ms (run 17:11). Detector outputs were identical (same AP, 1,037,148 predictions in both), so the gap is measurement, not method.
- Diagnostic (not used as data, results_multi/_diag_timing): T0s42 H0 rerun at 17:45-17:55 gave dots_1_maskerr 35.1, dots_1 34.5, dots_1 34.4 ms.
- Affected part, defined by run order: every unit from the start of the pass up to the last unit where T0s42 and T1s42 disagree by more than 25% on a repaired input (H1-H4), i.e. conditions clean, dots_0.1 and dots_1 (run 14:57-15:32; 22 units). All units from 15:32 on agree between the two models within a few percent. The cause in the first 35 minutes is not known (the whole-CPU log does not show it; a single busy core would not show).
- These 22 units are repeated once into results_multi/timing_v2b, with per-core maximum load logged as well. If the check then passes, latency numbers use timing_v2b for those 22 units and timing_v2 for the rest. If it fails again, both values are reported and C6 is stated as not settled for the affected conditions.
- Repeat result (2026-11-20 17:55-18:28, 22 units into timing_v2b): check passed. T0s42 dots_1 H0 34.9 ms (v2b) vs dots_1_maskerr 33.9 ms (v2), 3.0%; T1s42 16.8 vs 16.9 ms, 0.3%. Latency numbers and C6 therefore use timing_v2b for clean, dots_0.1 and dots_1 and timing_v2 for all other units. Per-core load during the repeat: whole-CPU mean 11%, one core at >90% in 130 of 327 samples (the timing process itself).

## Note 2026-11-21: T1 RT-DETR-l run paused and resumed (user needed the PC)
- `runs/T1_rtdetr_l_s42` was stopped by the user's request after epoch 19 had been validated and saved (`weights/last.pt`, 20:24; epoch 19 val mAP50 0.287). The partial epoch 20 was discarded.
- It was resumed from that `last.pt` with Ultralytics' standard resume (`train_d2_sds.py rtdetr T1 --resume`), which restores model, EMA, optimizer, LR schedule and epoch counter; all training arguments come from the checkpoint. The defect augmentation is seeded by epoch number (`set_epoch`), so epochs 20–100 see the same defect draws as an uninterrupted run. Only the data-loader shuffle order after the resume may differ from an uninterrupted run.
- Backups before the resume: `code/logs/T1_results_before_resume1.csv`, `code/logs/T1_last_epoch19_before_resume1.pt`. Resume log: `code/logs/T1_rtdetr_l_s42_resume1.log`. Training-script backup: `code/train_d2_sds.py.bak_noresume`.
- Wall-clock for this run is the sum of `wallclock` from the first part (not written, since it was stopped; epochs 1–19 took 8525 s per `results.csv`) and `wallclock_resume1.json`.

## Amendment 8 (2026-11-23, JST evening): once-per-camera repair policy for the defect-trained detector, FROZEN
- Status: exploratory addition. It changes no earlier rule, comparison or result. Written after the YOLOv8s test-dev accuracy results had been seen (Amendment 7), and BEFORE Claude has seen any RT-DETR-l test-dev metric or any SeaDronesSee test metric (only progress logs). The RT-DETR-l and SeaDronesSee results are therefore the held-out tests of this rule; the YOLOv8s test-dev check is not blind and is reported as such.
- Evidence (val only: YOLOv8s T1 s42, defect seed 401, `code/results/runs.csv`): the AP_small lost by T1 + H0 against T1 + repair (H1 or H3 as chosen by the Amendment 4 rule) is 0.01-0.24 points for col7_0.1, clu9_0.1, col1_0.1, clu3_0.1, dots_0.1, col7_1 and 0.59-1.84 points for the other eight defect conditions. Coverage does not separate these (col7_1 and dots_1 both cover 1%). Six cheap descriptors of the supplied mask were compared on val (coverage, components per megapixel, coverage after 2/4/8/16-px dilation, boundary-pixel density); boundary-pixel density separates the two groups without error: <= 0.0029 for the first group, >= 0.0039 for the second (`code/results_multi/camera_policy/val_descriptors.csv`, computed on 24 val images at 1360x765 by `val_descriptors_script.py`). The threshold is the midpoint, 0.0034. The descriptor and threshold were chosen on val after looking at these numbers; this is disclosed.
- Rule (`code/camera_policy.py`): boundary-pixel density = fraction of image pixels that are supplied-mask pixels removed by a 3x3 erosion. Computed ONCE per camera from its supplied defect map, offline. Density <= 0.0034 -> H0 (no repair); otherwise -> H4 (Amendment 4 rule). Used with the T1 detector only. In this study one "camera" = one (condition, defect seed); its density is the mean over the evaluated images' supplied masks (each image carries its own draw of the same defect process).
- C7 (pre-specified): policy P8 (T1 + rule) vs T1 + H4, on the union of the 14 defect conditions, separately for each study (YOLOv8s test-dev, both training seeds; RT-DETR-l test-dev; SeaDronesSee test). Win = pooled AP_small difference (P8 - H4) >= -0.3 points (point estimate, as C6) AND lower mean latency. Reported with the cluster-bootstrap CI, per condition, and the AP_small regret against the per-condition oracle among {T1+H0, T1+H4}. P8 latency = latency of the chosen handling in the timing pass (H0 or H4 units); the one-off descriptor cost is not part of per-image latency.
- Secondary (reported, not a test): the same rule applied to T0, expected to lose more because T0 + H0 loses up to ~9 AP_small points on val.
- The rule and threshold stay unchanged whatever the test results are. Backup of the protocol before this amendment: `code/logs/PROTOCOL_before_amendment8.md`.

## Amendment 9 (draft written 2026-11-24 23:10 JST before the results it covers; merged 2026-11-25 by Claude after all runs that hash PROTOCOL.md had finished)
1. RT-DETR timing validity check (Amendment 7 rule) FAILED on the first pass: H0 median latency
   dots_1 vs dots_1_maskerr (identical inputs) differs by ~40% for both models (inference ~58 vs ~83 ms;
   bimodal ~58/~83 ms inference states inside some dots units). CPU log quiet (mean ~11%). Before any
   repeat result: the 24 units with median inference > 58 ms (dots_1 and dots_1_maskerr, all handlings,
   both models; col7_1 H2 and mixed_1 H2, both models) are repeated once into results_multi/rtdetr_timing_b
   (run_rtdetr_timing_repeat.sh). Use as in Amendment 7: if the check passes on the repeat, latency uses
   rtdetr_timing_b for those units; otherwise both values are reported and the affected comparisons are
   stated as not settled. C7 P8 = H4 for dots_1 and dots_1_maskerr, so these units do not change P8 - H4.
2. SDS timing: the same check; if it fails, units with median inference > 1.10 x the same model's clean
   H0 median are repeated once into results_multi/sds_timing_b (slow_units.py, run_sds_timing_repeat.sh).
3. Supplementary RT-DETR-l evaluation at imgsz 640 (training size), decided after the val check
   (clean val AP at 960: T0 21.13, T1 18.58; at 640: T0 26.69, T1 26.50), before any 640 test-dev result:
   test-dev, all 15 conditions, H0-H4, defect seed 401 only, T0s42/T1s42; same C1-C7 statistics
   (UAV_STUDY=rtdetr640). The 960 results stay primary as pre-specified; 640 is reported as a
   secondary analysis.
4. Real-map check (user approved download and run 2026-11-24 ~23:00 JST; fixed before any result).
   Maps (realmap/realmap.py): DECam CCD 1 DES BPM with the DES pipeline's own bad set 0x0c5b, FLAT_MIN-only
   pixels dead (0), others hot (255); Hayabusa2 ONC-T +10 C hot-pixel mask (the -30 C mask is empty), hot.
   Three cameras: real_decam (sensor-origin crop; dense bad columns, ~2% of pixels, boundary density ~0.011
   -> policy H4), real_hayabusa (tiled; isolated hot pixels ~1.7%, density ~0.017 -> H4), real_decamctr
   (centred interior crop; ~0.04%, density ~0.0004 -> H0). Supplied mask = true mask. VisDrone test-dev,
   YOLOv8s T0/T1 s42+s43 and RT-DETR-l T0/T1 s42, imgsz 960, H0-H4 (evaluate_realmap.py).
   Questions: (a) does the frozen camera policy pick the better of T1+H0 / T1+H4 on each real map (regret);
   (b) do C1 (H1 ~ H3) and C3 (repair helps T1 on dense maps) hold; (c) T1 vs T0 after repair.

### Outcome note, SDS timing repeat (Claude 2026-11-25 12:10 JST, written after the repeat result was seen)
- The repeat of the 41 SDS units (results_multi/sds_timing_b, 08:35-12:00) did NOT fix the validity check:
  merged H0 medians differ by 0.7% (T0 dots_1 pair) but 99-734% for the other three pairs.
- GPU log (logs/sds_repeat_gpu.csv, 2 s samples) ties inference speed to the GPU power state:
  08:35-11:00 mostly P8/P5 (300 MHz class) -> inference ~40 or ~85 ms; after ~11:00 mostly P2 -> ~13 ms
  (= the clean H0 reference 12.7-12.8 ms). CPU load was quiet throughout.
- Consequence: SDS total-latency numbers carry GPU power-state noise of up to ~70 ms per image.
  The SDS C7 latency result is reported on CPU-side latency (latency - inference_nms_ms), which does not
  depend on the GPU state, with total latency given beside it. This metric choice was made after the
  first-pass totals were seen; the paper states that. Locking GPU clocks (nvidia-smi -lgc) was not done
  (it changes system settings and needs the user's permission).

### Outcome note, RT-DETR timing repeat (Claude 2026-11-25)
- The repeat (results_multi/rtdetr_timing_b, done 2026-11-25 02:02) passes the check (dots_1 vs dots_1_maskerr H0
  median 87.5 vs 87.5 ms), but both units ran in the slow GPU state (~83-87 ms inference vs ~53-58 ms fast state).
  The pass therefore shows consistency, not the fast-state speed. Same treatment as SDS: total and CPU-side
  latency are both reported. C7 latency (P8 - T1+H4, 14 conditions pooled): total -7.35 ms [-8.91, -6.60];
  CPU-side -7.26 ms (-29%).

## Note 2026-11-25: post hoc analyses (after all test results were seen; no frozen rule changed)
Reported in the paper as analysis, not as tests.
- Real-map check results: results_multi/realmap_ci/realmap_ci.md (paired cluster bootstrap, 2000 resamples).
- RT-DETR-l 640 statistics: results_multi/cstats_rtdetr640/.
- Threshold robustness (leave-one-condition-out on val; threshold sweep on test): code/threshold_robustness.py,
  results_multi/threshold_robustness/threshold_robustness.md.
- Descriptor comparison with Kassaw et al. (Pattern Recognition 2026) diffuseness, coverage and diffuseness x
  coverage: results_multi/descriptor_compare/descriptor_compare.md (written in a side session, checked by Claude).
- Scale check (boundary density at detector input scale): results_multi/descriptor_compare/scale_check.md;
  the scale hypothesis for the weaker SDS ranking is not supported.
- Summary of 2026-11-25 results: results_multi/summary_2026-11-25.md.

## Amendment 10 (2026-11-25 night JST): RAW-domain defect check. Written BEFORE any RAW-domain result exists.
Reason: simulated review (模拟外审_2026-11-25.md, M1): main-study defects are written into the final 8-bit RGB image,
but real dead/hot pixels sit on the Bayer sensor and pass through demosaicing and JPEG. User approved this test 2026-11-25.
Status: post hoc robustness check (all main results already seen). No frozen rule changes.
- Camera simulation per test image (code/raw_sim.py): 8-bit sRGB image -> linear (inverse sRGB curve) -> RGGB Bayer
  mosaic (one channel per pixel) -> defects written on the Bayer plane at sensor coordinates (dead = 0, hot = full
  scale; same masks, values and seeds as the main study, defects.generate_mask/test_seed) -> 16-bit bilinear
  demosaic (OpenCV) -> sRGB curve -> 8-bit -> JPEG quality 95 encode/decode. The clean condition goes through the
  same chain (RAW clean reference). Inverting an already processed JPEG is approximate; this is stated.
- Supplied mask for repair and for the H4 selector = sensor mask (after the mask-error drop for *_maskerr) dilated
  by a 3x3 square, the footprint of a bilinear demosaic. JPEG residue outside it is left unrepaired.
- Camera policy P8: boundary density computed on the undilated sensor map (the calibration map), so P8 choices are
  the same as in the main study (H0 for dots_0.1, col1_0.1, col7_0.1, col7_1, clu3_0.1, clu9_0.1; H4 otherwise).
- Data and models: VisDrone test-dev (1,610), defect seed 401, all 15 conditions, imgsz 960, handlings H0 H1 H3 H4
  (H2 dropped: not needed by the questions); YOLOv8s T0/T1 s42+s43 and RT-DETR-l T0/T1 s42. Accuracy only (several
  processes share the GPU, so no latency is recorded or used). Output results_multi/raw_yolo, raw_rtdetr.
- Questions, statistics as realmap_ci.py (paired cluster bootstrap, 2000 resamples, AP_small):
  R1 C7: P8 - T1+H4 pooled over the 14 defect conditions per study; holds if the point estimate >= -0.3.
  R2 C3: T1+H4 - T1+H0 per condition (does repair still help the defect-trained detector on dense maps?).
  R3 C1: H1 - H3 for T0 and T1. R4: T1+H4 - T0+H4 per condition. R5: RAW-clean minus main-study clean, T0 and T1.
  R6 (descriptive): Spearman of sensor-map boundary density vs the R2 loss over the 14 conditions.
- Smoke check before the full run (10 images): demosaic pattern self-test; PSNR of RAW-clean vs original reported;
  preview crops inspected by Claude. Results are reported whatever their direction.

## Amendment 11 (2026-11-26 JST afternoon): weaker defect-training recipe, GPU repair latency, error analysis. Written BEFORE any of the results it covers exists.
Reason: review-risk list 审稿问题与对策_2026-11-25.md (M4: T1 may be a straw man, one recipe only, RT-DETR clean cost 1.77; M3: repair may cost ~1 ms on GPU; N5: why small objects). User approved all three 2026-11-26.
Status: post hoc additions (all main, real-map and RAW results already seen). No frozen rule, threshold or earlier result changes.
- M4 recipe T1w: identical to T1 (section 2, Amendment 2: native-resolution defects, TRAIN family, coverage log-uniform [0.05%, 2%], no repair) except the per-image defect probability is 0.25 instead of 0.5. Training seed 42 only. RT-DETR-l (train_d2_weak.py rtdetr; same settings as Amendment 6, 100 epochs) first, then YOLOv8s (train_T1w.py; same settings as section 2). Run names T1w_rtdetr_l_s42, T1w_yolov8s_s42. Final weights = last.pt.
- M4 evaluation: evaluate_multi_v2.py, VisDrone test-dev, imgsz 960, defect seed 401, all 15 conditions, handlings H0 H1 H3 H4 (clean: H0), out roots results_multi/t1w_rtdetr and results_multi/t1w_yolo. Partners = the main-study T0s42 and T1s42 outputs for seed 401 (same images, same defects; image order checked).
- M4 questions (paired cluster bootstrap, 2000 resamples, seed 20261117, AP_small, points):
  W1 clean cost: T1w - T0 on clean, next to T1 - T0.
  W2 gain after repair: T1w+H4 - T0+H4 per condition and pooled over the 12 exact-mask conditions; the paper's claim "after repair, defect training adds no gain" is kept for this recipe if the pooled point estimate is <= +0.3.
  W3 rule: P8 (Amendment 8 choices) - T1w+H4 pooled over the 14 defect conditions; holds if >= -0.3.
  W4 descriptive: T1w+H0 - T1+H0 and T1w+H0 - T0+H0 per condition (robustness without repair).
  Every result is reported, whatever its direction.
- M3 GPU repair latency (descriptive): H1 (mean of valid neighbours, radius 1-3 fallback, same rule as repairs_thesis.simple) re-implemented in PyTorch on the GPU; output checked against the CPU H1 (pixel differences reported). Timing with CUDA events, 20 warm-up and 200 timed runs per image, 50 test-dev images (every 32nd in sorted order), conditions dots_1 col1_1 clu3_1 clu9_1 mixed_1, defect seed 401; reported: median GPU repair time with the image already on the GPU, and with host-to-device upload of image and mask. Run while no other GPU job runs; background disk work is noted.
- N5 error analysis (descriptive, post hoc): YOLOv8s s42, T0 and T1, H0 and H4, conditions dots_1 col1_1 clu3_1 clu9_1 mixed_1 and clean, seed 401. A ground-truth box (non-ignored) counts as found if a prediction of the same class with score >= 0.25 has IoU >= 0.5 (greedy by score). Miss rate by box area (< 16^2, 16^2-32^2, 32^2-96^2, >= 96^2 px at native resolution) and by distance from the box to the nearest defective pixel (inside, 1-4, 5-16, > 16 px). Used as explanation only, not as a test.

## Amendment 12 (2026-11-27 JST night): RT-DETR-l seed replicate (s43) and T1w retrain. Written BEFORE any of the runs it covers started; user approved 2026-11-27 ("同意，开始").

Reason: RT-DETR-l has one training seed (s42) for T0 and T1, while YOLOv8s has two (s42, s43); a reviewer can question every RT-DETR-l conclusion on that ground. The Amendment 11 T1w RT-DETR-l run (s42) did not converge: val mAP50-95 fell from 0.223 (epoch 58) to 0.090 at epoch 100, against 0.260 (T0s42) and 0.259 (T1s42). Its registered result (W1 = -8.20) and the post hoc best.pt check (-5.14) stay reported. User approved seed replicates on 2026-11-26 and a T1w retrain on 2026-11-27.
Status: additions. All main, real-map, RAW and Amendment 11 results have been seen. No frozen rule, threshold or earlier result changes. Every result below is reported, whatever its direction.

### Training (in this order, one at a time, nothing else on the GPU)
1. T0_rtdetr_l_s43: as T0_rtdetr_l_s42 (Amendment 6; train_d2_sds.py rtdetr T0), training seed 43.
2. T1_rtdetr_l_s43: as T1_rtdetr_l_s42 (Amendment 6; train_d2_sds.py rtdetr T1), training seed 43.
3. T1w_rtdetr_l_s43: as T1w_rtdetr_l_s42 (Amendment 11; train_d2_weak.py rtdetr T1, p = 0.25), training seed 43.
- Code change: a `--seed` option (choices 42, 43; default 42) is added to train_d2_sds.py and train_d2_weak.py. It sets the Ultralytics seed, the defect seed (defect_seed = cfg.seed, as before) and the run-name suffix. With the default, the scripts behave exactly as before.
- Same settings as the s42 runs: 100 epochs, imgsz 640, batch 8, workers 2, deterministic=True. Final weights = last.pt.
- Convergence check (fixed now): a run "did not converge" if its final-epoch val mAP50-95 is below 0.9 x the final value of T0_rtdetr_l_s42 (0.9 x 0.260 = 0.234). Such a run is still evaluated with last.pt and reported, marked "did not converge". It is not retrained again and not replaced by best.pt in any registered comparison.
- If a run crashes (not a convergence failure), it is resumed from last.pt as in the 2026-11-21 note; the crash is logged.

### Evaluation
- evaluate_multi_v2.py, VisDrone test-dev, imgsz 960, defect seed 401 only, all 15 conditions, handlings H0 H1 H3 H4 (clean: H0). Models T0s43, T1s43 (out root results_multi/rtdetr_test-dev_s43) and T1ws43 (out root results_multi/t1w_rtdetr_s43). H2 and defect seeds 502/603 are not run for s43 (GPU time); the s42 results with seeds 502/603 stay as reported.
- Real maps: evaluate_realmap.py, the three real maps (real_decam, real_hayabusa, real_decamctr), seed 401, T0s43 and T1s43, H0 H1 H3 H4, out root results_multi/realmap_rtdetr (model names T0s43/T1s43 next to the s42 ones).
- RAW-domain (Amendment 10) and timing passes are not repeated.

### Questions (paired cluster bootstrap, 2000 resamples, seed 20261117, AP_small, points; same estimator as raw_ci.py / t1w_ci.py with the x100 correction)
S1 RT-DETR-l seed replicate, VisDrone test-dev seed 401. For s43 alone and for the mean of s42 and s43 (per-image scores averaged over seeds, as realmap_ci.py):
  (a) T1+H4 - T0+H4 pooled over the 12 exact-mask conditions; the claim "after repair, defect training adds no gain" holds for RT-DETR-l if the point estimate is <= +0.3.
  (b) clean T1 - T0 (C4), reported.
  (c) P8 (Amendment 8 choices) - T1+H4 pooled over the 14 defect conditions; holds if >= -0.3.
  (d) H1 - H3 for T1, pooled over the 14 defect conditions (C1), reported.
  The paper's RT-DETR-l numbers switch to the two-seed mean (seed 401) where both seeds exist; the s42-only values with seeds 401/502/603 stay in the supplement.
S2 Real maps, RT-DETR-l: a_regret (T1+P8 - T1+H4) per camera for the two-seed mean; reported, threshold -0.3 as before.
S3 Weak recipe, RT-DETR-l s43: W1-W4 of Amendment 11 with partners T0s43 and T1s43 (same seed). W2 kept if <= +0.3, W3 holds if >= -0.3. If T1w_rtdetr_l_s43 did not converge (rule above), W1-W4 are still computed and reported, and the paper states that the weak recipe could not be trained to convergence on RT-DETR-l in two attempts.

### Not in this amendment
YOLOv8s third seed; SeaDronesSee seeds; IMX219 consumer-camera map (N2, separate amendment with its hot-pixel threshold).

### Estimated cost
Training about 3 x 12.5 h = 37 h; evaluation about 3 x 5 h (test-dev) + about 3 h (real maps). About 2.5 days in total.

## Amendment 14 (2026-11-28 JST night): RT-DETR-l retrained with AdamW. Written BEFORE any AdamW run started.
Reason: all RT-DETR-l runs used `optimizer=auto`; Ultralytics 8.4.135 then chose SGD (lr 0.01, momentum 0.937), the
YOLO recipe (training logs: "SGD(lr=0.01, momentum=0.937)"). Validation mAP50-95 collapsed repeatedly in every run
(e.g. T0 s42 epoch 75: 0.011; T1w s42 ended at 0.090 after a best of 0.223; T0 s43 last 0.205 vs best 0.257), so
between-model comparisons (C3b, C4, W1/W2 for RT-DETR) mostly reflect where training happened to stop.
User decision 2026-11-28: stop Amendments 12 and 13 and retrain ("快停掉 换成方案A").
- Stopped: A12 queue during T1 s43 epoch 79 (T0 s43 finished; no s43 evaluation was run); A13 never started
  (logs_PROTOCOL_pending_amendment13.md not merged). These SGD runs are kept and reported as such; they are not used
  for training comparisons.
- Recipe fix after a 1-epoch test (2026-11-28 20:48): warmup_bias_lr 0.1 -> 0.0 (an SGD value; Ultralytics itself uses 0 for Adam-type optimizers). Test run kept as runs/_test1epoch_T0a_rtdetr_l_s42_2026-11-28.
- New arms: T0a and T1a (T1 = defect augmentation p = 0.5, as before), RT-DETR-l, seed 42, 100 epochs, imgsz 640,
  batch 8, AdamW lr0 1e-4, weight decay 1e-4, everything else unchanged (code: train_d2_sds.py --recipe adamw).
- Weights: last.pt (as in the main study). Evaluation exactly as the main RT-DETR-l study: VisDrone test-dev, 15
  conditions, defect seed 401, H0 H1 H3 H4 (clean H0), imgsz 960; and the three real maps.
- Analyses: C1-C7 as frozen; within-model results (P8 vs H4, H1 vs H3) for the SGD models stay valid and are reported
  alongside. Training-comparison claims for RT-DETR-l use the AdamW models only.
- Check before use: the AdamW validation curve must not show collapses (an epoch below half of the running best after
  epoch 10). If it does, report it; no further recipe changes without the user.

## Note 2026-11-29: T0a RT-DETR-l (Amendment 14) hung and was resumed
- `runs/T0a_rtdetr_l_s42` finished and saved epoch 90 (`weights/last.pt`, 11:01 JST; val mAP50 0.463), then hung at the start of epoch 91 when Ultralytics closed mosaic and rebuilt the data loader ("Closing dataloader mosaic"): no log output and no CPU time in the main process for >18 min. No result of this run had been looked at beyond the training log.
- Stopped at 11:2x (run_a14.sh and the training process tree) and resumed from that `last.pt` with Ultralytics' standard resume (`train_d2_sds.py rtdetr T0 --name T0a_rtdetr_l_s42 --resume`, `run_a14_resume.sh`), as in the note of 2026-11-21. Epoch 91 started normally. Only the data-loader shuffle order after the resume may differ from an uninterrupted run; T0 has no defect augmentation.
- Backups: `code/logs/T0a_results_before_resume1.csv`, `code/logs/T0a_last_epoch90_before_resume1.pt`. Resume log: `code/logs/T0a_rtdetr_l_s42_resume1.log`. wallclock.json = epochs 1-90 (results.csv time, 35930.3 s) + `wallclock_resume1.json`. Then run_a14.sh continues unchanged (T1a training, test-dev and real-map evaluation).

## Note 2026-11-29 evening: T1a RT-DETR-l (Amendment 14) crashed with CUDA out of memory and was resumed
- `runs/T1a_rtdetr_l_s42` saved epoch 9 (`weights/last.pt`, 20:13 JST), then failed in epoch 10 with
  "CUDA error: out of memory" (6.77 GB in use on the 8 GB card; desktop apps also hold GPU memory). No result of this
  run had been looked at beyond the training log.
- User: "接着跑吧". Resumed from that `last.pt` with the standard resume (`run_a14_resume2.sh`), as for T0a.
  Only the data-loader shuffle order after the resume may differ from an uninterrupted run.
- Backups: `code/logs/T1a_results_before_resume1.csv`, `code/logs/T1a_last_epoch9_before_resume1.pt`.
  wallclock.json = epochs 1-9 (results.csv time, 3915.67 s) + `wallclock_resume1.json`. Then run_a14.sh continues
  unchanged (test-dev and real-map evaluation).

## Outcome note, Amendment 14 (Claude 2026-11-30 night JST, written after all A14 results were seen)
- Training finished for T0a and T1a (RT-DETR-l, AdamW, seed 42, 100 epochs; resumes as in the two notes above).
- Check before use passed: no collapse in either validation curve (no epoch below half the running best after
  epoch 10). Val mAP50-95: T0a best 0.275 (epoch 55), last 0.271; T1a best 0.276 (epoch 61), last 0.271.
  Both curves end within 0.005 of their best, unlike the SGD runs. Weights used: last.pt, as registered.
- Evaluation and statistics done as registered: `run_stats_study.sh rtdetr_adamw 4` (study rtdetr_adamw, seed 401,
  H0 H1 H3 H4) -> results_multi/cstats_rtdetr_adamw/; real maps: `realmap_ci.py rtdetr_adamw` ->
  results_multi/realmap_ci_rtdetr_adamw/. Script changes for the new study name only (study_cfg.py, cache_build.py,
  camera_policy_apply.py, run_stats_study.sh; backups code/logs/*.bak_1130). realmap_ci.py: an old x100 scaling bug
  was removed on 2026-11-30 (see the 2026-11-30 summary).
- Results (AP_small points, A - B, 95% paired cluster-bootstrap CI): summary in
  results_multi/summary_2026-11-30_adamw.md. C7 pooled T1a: P8 - H4 = -0.026 [-0.061, -0.016], holds (>= -0.3).
  Worst single condition dots_0.1 -0.21 [-0.44, -0.13]; the frozen test is the pooled one, and the paper lists the
  per-condition values beside it. C4 clean T1a - T0a = +0.06 [-0.36, +0.48]. C3b (T1a+H1 - T0a+H1) over the 12
  exact-mask conditions: +0.02 to +0.18, every CI contains 0; dots_1_maskerr +0.79 [+0.24, +1.51].
- Consequence for the paper, as fixed in Amendment 14: every RT-DETR-l between-model claim (C3b, C4, real-map
  T1 - T0) uses T0a/T1a. The SGD RT-DETR-l clean deficit (-1.77) is reported beside the AdamW value and attributed to the
  unstable SGD training (validation collapses), not to defect training, since the stable AdamW pair shows none.
  Within-model SGD results (P8 vs H4, H1 vs H3) stay valid and are reported alongside. The A12 s43 SGD model
  (T0 s43) and the A11 T1w RT-DETR-l s42 run are reported as SGD runs only; the A12 questions
  S1-S3 were not computed (no s43 evaluation was run).
