# UAV defect study - Amendment 2 implemented (2026-11-18)

T1 now adds defects at native source resolution before resize, mosaic and
affine, as required by Amendment 2. Evaluation defaults to **imgsz 960**;
training stays at 640. The old final-size `preprocess_batch()` override has
been removed. Claude must run the tests, batch export and smoke command below
before full training; the executor has not run torch/ultralytics.

Local/offline only; ultralytics 8.4.135. All new outputs are inside this `code`
directory. No installs or downloads. The executor did not launch Python 3.11,
import torch/ultralytics, decode images, or run training/inference. Codex Python
has no NumPy; Claude runs the numerical tests below with the specified runtime.
`VALIDATION_REPORT.json` is the unchanged **historical pre-amendment** report;
historical Amendment 1 static/persistence checks are in
`logs/amendment1_validation_1794928394399962900/report.json`.

Executor checks for Amendment 2: all ten study Python files compile; the
copied resize/buffer ASTs match the supplied source; stdlib stand-ins verify
native-before-resize/transform ordering, source metadata, epoch/cache reset,
resize branches and clean/skip paths. These do not replace actual NumPy,
OpenCV, worker or training validation. No such runtime was launched.

## Amendment behavior

All 15 conditions remain, in the specified fixed order. Units may overlap in
**every** condition. K = round(c*H*W) counts unique pixels. A final unit is
cropped to a raster prefix ending at the last needed new pixel. Later units
own overlapping pixels, including their single per-unit 50/50 0/255 value.
Mixed allocates K//6 newly covered pixels to each family, then one extra pixel
to the first K%6 families in dots/col1/col7/clu3/clu9/row3 order. Origins are
sampled so full unit footprints fit inside the image; invalid dimensions raise.

Mask-error conditions use exactly their base-condition defects and an extra
seed stream ending in 777. `drop_units` samples round(.1*n) generated IDs,
where n is the maximum unit ID. An overwritten unit may own no remaining
pixels; a dropped ID removes only pixels it currently owns. No pixels are
restored into the defective image; only the mask supplied to repair changes.

Full val/test-dev images are **never materialized**. `evaluate.py` reads each
original JPEG, creates corruption and repair in memory, predicts at batch 1,
and saves predictions, per-image timings and supplied-mask component statistics.
`make_conditions.py` only creates the preview described below. Evaluation does
not require that preview or any old `../data` tree.

## Verified inputs and source provenance

Dataset: `F:/共享资产/UAV_SOD_无人机小目标/datasets/visdrone`.
Image folders: `images/val` (548) and `images/test` (test-dev, 1,610).
Raw annotation folders under that root:

- `raw/VisDrone2019-DET-val/annotations`: 548 matching nonempty files; all 548
  images have scored category 1..10 objects, 38,759 objects before ignore filtering.
- `raw/VisDrone2019-DET-test-dev/annotations`: 1,610 matching nonempty files;
  all 1,610 images have scored objects, 75,102 objects before ignore filtering.

`repairs_thesis.py` and `metrics_thesis.py` retain source path/SHA-256 headers.
The following original functions were checked against local source ASTs:
Mean/Median `simple`, Telea `repair`, `round_matlab`, `ignore_map`, `ignored`,
COCO `evaluate`, and `cached_ap`. They remain unchanged. `cache` has only its
fixed 71-image allocation generalized to `max(ev.params.imgIds)`.
`SOURCE_PROVENANCE.json` contains full paths and SHA-256 values:

| Source | SHA-256 |
| --- | --- |
| `F:/new project/uav_repair_efficiency_2026-10-23/run_efficiency.py` | `6e80225b5b96f1579d48e60364ccdbd392c25cee6961105c175517f29b6607c8` |
| `F:/new project/uav_degradation_pilot_2026-10-23/run_pilot.py` | `ba30acb9c76728c8920b01f744deff83d5cfdc93b0563113f43d7f486d9903f5` |
| `F:/new project/uav_ignore_audit_2026-10-23/audit_v2.py` | `f99776e2d1f28b690598e85db684bbf3146dc45cabbefe51facac4e7817e0580` |
| `F:/new project/uav_final_confirmation_plan_2026-10-24/execution_v1/evaluate.py` | `2acb06bd8c1ad4d1dbe5d8cecccd24e6801c8dfbe21e03ed3212447a2dba4654` |
| `F:/new project/uav_final_confirmation_plan_2026-10-24/execution_v1/runner.py` (filename seed pattern) | `24c5a46c24a38dfa2a7719fbff5382b9453a7ac49825976c689ad9b57abdeadc` |

The supplied new seed entropy order/constants override the historical constants:
`SeedSequence([int(sha256(filename)[:8],16), condition_index, seed_id, 20261117])`.
Use the original basename including its extension. T1 uses its own image-index /
epoch / training-seed RNG, never the test seed streams.

## Commands, in order (Claude, PowerShell)

```powershell
$study = 'F:\在研项目\UAV缺陷SCI'
$py = 'C:\Users\Administrator\AppData\Local\Programs\Python\Python311\python.exe'
Set-Location -LiteralPath (Join-Path $study 'code')
& $py -B -X utf8 defects.py --selftest
if ($LASTEXITCODE -ne 0) { throw 'Defect selftest failed' }
& $py -B -X utf8 bootstrap.py --selftest
if ($LASTEXITCODE -ne 0) { throw 'COCO cache selftest failed' }
```

Defect tests are NumPy-only: 105 size/morphology/coverage cases, reproducibility,
exact K, bounds, per-unit values, later ownership, mixed incremental shares,
raster cropping, generated-ID drops and seed aliases. An independent scalar
placement reference includes the formerly impossible 640x640 mixed map.
Bootstrap selftest additionally needs existing pycocotools. Allow seconds to
minutes; neither test reads experimental images or runs a model.

```powershell
& $py -B -X utf8 make_conditions.py --estimate
if ($LASTEXITCODE -ne 0) { throw 'Preview estimate failed' }
& $py -B -X utf8 make_conditions.py
if ($LASTEXITCODE -ne 0) { throw 'Preview failed; inspect logs/make_conditions_*.log' }
& $py -B -X utf8 save_augmented_batches.py 42
if ($LASTEXITCODE -ne 0) { throw 'Batch export failed; inspect its progress.log' }
& $py -B -X utf8 train_T1.py 42 --smoke
if ($LASTEXITCODE -ne 0) { throw 'Smoke failed; inspect logs/T1_s42_smoke.log' }
```

Preview is the first 20 sorted val images x all 15 conditions x seed401 only:
`preview/val/<condition>/s401/{H0,H1,H2,H3,masks,records}/`, with a manifest.
H0 is the defective image; H1/H2/H3 are all three fixed repairs. Mask NPZ fields
are `true_mask`, `repair_mask`, `values`, `unit_ids`. All image output is lossless
PNG. Records include per-image repair wall/process CPU timings. Existing
completed preview records are reused; inconsistent existing payloads stop.

Disk estimate: **8,684,875,200 bytes = 8.685 decimal GB**, conservatively based
on 6,943,968,000 raw payload bytes +25% +16 KiB/record. Actual compressed use
will differ. There are 300 records, 1,200 PNGs and 300 NPZs. The script prints
its estimate before generation and stops above 60 GB, also guarding actual
preview-tree use. Preview CPU repair/encoding time is unmeasured; plan minutes,
then use its log for observed throughput. No test-dev preview is generated.

Inspect `runs/augmented_native_batches_s42/batch01.png` through `batch08.png` and
`augmentation_metadata.json`: eight real 16-image batches at 640, using the
same `build_native_dataset()` / `NativeDefectDataset.load_image()` as training,
with no optimization or detector inference. Metadata records native shape, epoch,
index, applied flag and (if applied) morphology/coverage/K for all source loads,
including additional mosaic/mixup sources. A source may be cropped out later;
metadata does not claim all its defective pixels survive the standard transforms.
Batch export planning range: 1-5 minutes, 10-100 MB; native CPU overhead is
unmeasured. Smoke uses
exactly 64 source images, one epoch, normal validation, and writes
`runs/smoke/T1_s42`; planning range 1-5 minutes and 0.1-0.3 GB, unmeasured.
The inherited T0 hyperparameters and standard image/label transforms remain;
the native defect step leaves labels unchanged. The exact override point is
`NativeDefectDataset(YOLODataset).load_image(i, rect_mode=True, resize_short=False)`,
replacing the method inherited from `ultralytics.data.base.BaseDataset` 8.4.135:
`data/base.py:228`. It uses the same `ultralytics.utils.patches.imread`, applies
`generate_mask` / `apply_defects` immediately to that native uint8 BGR image,
then performs the original resize/buffer logic (`base.py:270-300`). Thus this
happens before the first `cv2.resize`, before `get_image_and_label()` returns
(`base.py:415`), and before `__getitem__()` invokes transforms (`base.py:411`).
Mosaic also calls `get_image_and_label()` for its extra sources
(`data/augment.py:365`), so all sources pass through the native hook.

The train factory mirrors the detection branch of `data/build.py:237` using
that subclass. Validation uses the standard clean dataset. Native T1 rejects
RAM/disk image caching and bypasses `.npy` caches; the resized mosaic buffer
is retained within an epoch. Its independent RNG remains
`SeedSequence([training_seed, image_index, epoch, 20261117])`, with p=.5,
uniform selection of the five TRAIN families and log-uniform [.0005,.02]
coverage. The same source gets the same corruption when reused in an epoch.

At `on_train_epoch_start`, after the trainer sets `self.epoch`
(`engine/trainer.py:453-454`), the dataset sets its epoch and clears resized
buffers, then `InfiniteDataLoader.reset()` shuts down and respawns the two
workers (`data/build.py:102`). This discards prefetched previous-epoch images
and transfers the new epoch to Windows workers; changing a parent integer
alone would leave persistent workers on the old epoch. Worker restart adds
unmeasured overhead. The standard close-mosaic reset remains compatible.
Batch export uses the same native factory at epoch 0 with workers=0.

Inspected source copies under `_ultralytics_8.4.135_src/` remain untouched.
Copied resize/buffer and factory snippets name their local source path and
SHA-256 in `train_T1.py`: base.py
`2b6f0d4b34726796835dbd248b636ac50d8acf169dc50ca89781b7501b7a4ade`,
build.py `cc58a5b3a8303c9f13cbb64142cbeaf9d0942a5762d5fd500478d8a38674da05`.
The existing `runs/augmented_batches_s42/` contains pre-Amendment 2 exports;
leave it untouched. The updated export writes `runs/augmented_native_batches_s42/`
(or s43), so the export command can run without overwriting the historical files.
Existing new export/run/log paths still cause a safe refusal.

```powershell
& $py -B -X utf8 train_T1.py 42
if ($LASTEXITCODE -ne 0) { throw 'T1 seed42 failed' }
& $py -B -X utf8 train_T1.py 43
if ($LASTEXITCODE -ne 0) { throw 'T1 seed43 failed' }
```

Report `runs/T1_yolov8s_s42/weights/last.pt` and the seed43 equivalent.
The clean training reference is ~95 s/epoch, ~2.6 h per 100-epoch run;
native T1 mask generation and per-epoch worker restarts add unmeasured CPU
overhead. Reserve 0.1-0.3 GB per training run as a planning range. Existing T0 runs are read from
`../train/runs/T0_yolov8s_s42/weights/last.pt` and seed43 equivalent; the
executor does not modify or launch the outside-workdir T0 script.

Run fixed handling on val, **sequentially** on the single timing GPU:

```powershell
$conditions = @('clean','dots_0.1','dots_1','col1_0.1','col1_1','col7_0.1','col7_1','clu3_0.1','clu3_1','clu9_0.1','clu9_1','row3_1','mixed_1','dots_1_maskerr','clu3_1_maskerr')
$models = [ordered]@{
  T0s42 = (Join-Path $study 'train/runs/T0_yolov8s_s42/weights/last.pt')
  T0s43 = (Join-Path $study 'train/runs/T0_yolov8s_s43/weights/last.pt')
  T1s42 = (Join-Path $study 'code/runs/T1_yolov8s_s42/weights/last.pt')
  T1s43 = (Join-Path $study 'code/runs/T1_yolov8s_s43/weights/last.pt')
}
foreach ($model in $models.GetEnumerator()) {
  foreach ($condition in $conditions) {
    foreach ($seed in @(401,502,603)) {
      foreach ($handling in @('H0','H1','H2','H3')) {
        $output = "results/val/$($model.Key)/$condition/s$seed/$handling"
        & $py -B -X utf8 evaluate.py $model.Value --split val --condition $condition --seed $seed --handling $handling --imgsz 960 --output $output
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $output" }
      }
    }
  }
}
```

Repeat the **identical command** after interruption. Atomic `records/<id>.json`
files commit each image's predictions, timings and statistics. Completed images
are skipped; 20 warm-up images are rerun before the remaining images. Source
metadata, annotation hashes, weights SHA-256, implementation/protocol hashes,
condition, seed, handling and size must match `config.json`; mismatches stop.
Interrupted `.pending-*` files are ignored. Finished runs reconcile their CSV
row without rerunning inference. Use one output directory per configuration;
do not run concurrent jobs or reuse a directory for different settings.

Each run saves `predictions.json`, `predictions_filtered.json`,
`ground_truth.json`, `ignore_filter_audit.json`, `images.json`, `runtime.json`
and `summary.json`; `results/runs.csv` gets one row per completed run using
an atomic update that preserves previous rows. Detailed records persist for
resume; they duplicate raw predictions in the aggregate JSON. Long-job output
is in `progress_<timestamp>.log`, not the console.

Timing fields per image: `read_ms`, `repair_wall_ms`, `repair_cpu_ms`,
`inference_nms_ms` (preprocessing/transfers + inference + CPU NMS),
`defect_generation_ms`, `mask_statistics_ms`, `selector_ms`,
`latency_ms`, and `pipeline_wall_ms`. CUDA is synchronized. Protocol latency
is read/decode + live CPU repair + inference/NMS, plus online mask statistics
and rule time for H4. Synthetic corruption is experimental setup and excluded;
H0?H3 diagnostic statistics are also excluded. `pipeline_wall_ms` separately
includes those costs. Known-mask acquisition, model loading, 20 warm-up images,
metrics and serialization are excluded from protocol latency. Thus both the
protocol cost and in-memory generator overhead remain inspectable.

The thesis inference reference at 960 is **15-25 ms/image**. Including 20
warm-ups, inference alone is ~8.5-14.2 s per val run and ~24.5-40.8 s per
test-dev run. Four detectors x 15 conditions x 3 seeds x 4 fixed handling arms
is 720 val runs: **1.70-2.84 h inference alone**. The 900 test-dev runs below
(five arms) cost **6.11-10.19 h inference alone**. These exclude model loading,
read/decode, defect generation, statistics, repairs, COCO evaluation and JSON;
end-to-end totals have not been measured. Use initial run logs and the saved
stage timings to budget the remaining runs; do not interpret these as total
wall times. Resuming adds another 20 warm-ups per interrupted run.

Predictions disk depends on detections. At 3,000 detections/image and a planning
160 bytes/detection in compact JSON, the three retained raw/filtered/record
copies are about 0.79 GB/val run or 2.32 GB/test-dev run, plus masks' statistics,
audit, GT, configs and logs. This is a deliberately dense scenario, not a
measured size. Full sweeps can still consume substantial disk. Use actual
bytes in the first completed output directory to extrapolate; the 60 GB guard
applies to the preview, not prediction results. Full image materialization's
~2.2 TB requirement no longer applies.

AP/AP50/AP_small use the unchanged thesis ignore-prefilter + COCO bbox metric,
not the full official VisDrone evaluator. Conf=.001, CPU NMS IoU=.7,
inference max_det=3000, COCO maxDets=[1,10,100]. Scores are percentages.
Average the three defect-seed metrics arithmetically; keep training seeds
explicit. `--imgsz 640` is supported for a separately prespecified output.

Choose the best fixed handling and H4 rule on **val only**, freeze a dated
protocol amendment before test-dev, and fill `selector.py`'s `select_handling`
and `RULE_AMENDMENT`. The H4 stub intentionally raises until completed.
D2 and SeaDronesSee still await their own amendments; no alternative weights
or dataset have been added.

```powershell
& $py -B -X utf8 -c "from selector import RULE_AMENDMENT; assert RULE_AMENDMENT is not None, 'Freeze dated H4 amendment first'"
if ($LASTEXITCODE -ne 0) { throw 'H4 freeze is missing' }
foreach ($model in $models.GetEnumerator()) {
  foreach ($condition in $conditions) {
    foreach ($seed in @(401,502,603)) {
      foreach ($handling in @('H0','H1','H2','H3','H4')) {
        $output = "results/test-dev/$($model.Key)/$condition/s$seed/$handling"
        & $py -B -X utf8 evaluate.py $model.Value --split test-dev --condition $condition --seed $seed --handling $handling --imgsz 960 --output $output
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $output" }
      }
    }
  }
}
```

For paired uncertainty, e.g. C1 at 1% for training seed42:

```powershell
& $py -B -X utf8 bootstrap.py --a results/test-dev/T0s42/dots_1/s401/H1 results/test-dev/T0s42/dots_1/s502/H1 results/test-dev/T0s42/dots_1/s603/H1 --b results/test-dev/T0s42/dots_1/s401/H3 results/test-dev/T0s42/dots_1/s502/H3 results/test-dev/T0s42/dots_1/s603/H3 --output results/bootstrap/C1_T0s42_dots1
if ($LASTEXITCODE -ne 0) { throw 'Bootstrap failed; inspect its progress.log' }
```

Exactly 2,000 paired prefix-cluster resamples, seed20261117, with all images
in sampled prefixes retained and the same draws across arms/seeds. Prefix is
filename before the first underscore, a proxy cluster. AP is recomputed from
thesis COCO match caches, not averaged per-image AP; the selftest checks cache
parity. Results include A?B AP/AP50/AP_small differences, latency differences
and A/B ratios, 95% percentile intervals and resamples. Runtime depends on
prediction counts, minutes to hours; logs update every 20 draws. No inference
is run. Bootstrap result directories must be new.

Repeat for C1 at 0.1% and seed43; C2 pairs T1+H0 with the val-frozen T0 fixed
repair; C3 is T1+H1 versus T1+H0; C4 uses clean; C5 uses row3/mixed. For C6,
retain the prespecified union-of-conditions comparison and 0.3-point AP_small /
lower-mean-latency criterion. No post-test condition or comparison selection.


## Shared evaluation engine

From the `code` directory, run the val equivalence cohort in PowerShell.

```powershell
$py = 'C:\Users\Administrator\AppData\Local\Programs\Python\Python311\python.exe'
& $py -B -X utf8 evaluate_multi.py --split val --condition dots_1 --seed 401 --models 'T0s42=../train/runs/T0_yolov8s_s42/weights/last.pt' 'T1s42=runs/T1_yolov8s_s42/weights/last.pt' --handlings H0 H1 H2 H3 --imgsz 960 --out-root results_multi/val
if ($LASTEXITCODE -ne 0) { throw 'Shared val evaluation failed' }
& $py -B -X utf8 check_equivalence.py results/val/T0s42/dots_1/s401/H3 results_multi/val/T0s42/dots_1/s401/H3
if ($LASTEXITCODE -ne 0) { throw 'Equivalence check failed' }
```

Compare the other pairs the same way once their reference runs are available.
The checker matches image IDs and filenames and uses raw detections. It reports
count agreement, the largest box and score deltas on equal-count images,
AP/AP50/AP_small differences, and the new/reference median latency ratio. PASS
requires at least 99.5% count agreement, a box delta of at most 0.5 px, and each
AP difference within 0.05 percentage points.

After the val-only selector rule is implemented and its dated amendment is
recorded in `selector.RULE_AMENDMENT`, run the full grid with Git Bash.

```bash
bash run_testdev.sh
```

The script processes 45 condition/seed units sequentially on the timing GPU,
with four models and H0–H4 for each defect condition and H0 for clean
(852 model/handling outputs). Rerun the same script after interruption.
The engine verifies the configuration, skips completed pairs and committed
20-image chunks, and reconciles summaries with `results/runs_multi.csv`.
Each pending cohort warms up on the first 20 images before measurement.
Progress goes to `results_multi/<split>/<condition>/s<seed>/progress_<timestamp>.log`.
The reference-format outputs are in
`results_multi/<split>/<NAME>/<condition>/s<seed>/<handling>/` and can be passed
directly to `bootstrap.py`.

The engine shares JPEG decoding, synthetic corruption and supplied-mask
statistics across the cohort. It runs each requested handling once per image
and shares its repaired input across models. H4 runs the live repair it
selects. Each model and handling still gets batch-one inference, CPU NMS
and its own COCO evaluation. Only one source image's working set is kept
alongside the models, and metric aggregation runs one pair at a time.
Protocol latency is read/decode + repair wall time + synchronized inference/NMS,
with mask statistics and selection added for H4. The diagnostic
`pipeline_wall_ms` sums each pair's stage intervals, including synthetic setup
and statistics, and excludes work on other pairs. Shared preparation, model
startup, and chunked writes reduce repeated work. Actual speedup depends on the
condition and the share of time spent in inference and COCO evaluation.

