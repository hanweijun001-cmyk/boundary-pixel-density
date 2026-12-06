# RT-DETR-l on VisDrone and YOLOv8s on SeaDronesSee

Run these commands from `code/` in Git Bash after the current VisDrone job
finishes. They use the study's existing Python 3.11 and Ultralytics 8.4.135.

```bash
py='C:/Users/Administrator/AppData/Local/Programs/Python/Python311/python.exe'
```

## Training smoke and full runs

```bash
"$py" -E -B -X utf8 train_d2_sds.py rtdetr T0 --smoke
"$py" -E -B -X utf8 train_d2_sds.py rtdetr T1 --smoke
"$py" -E -B -X utf8 train_d2_sds.py sds T0 --smoke
"$py" -E -B -X utf8 train_d2_sds.py sds T1 --smoke
```

Smoke trains one epoch on the first 64 sorted training JPEGs, with the
first 20 sorted validation JPEGs. Its checkpoints are under
`runs/d2_sds_smoke/<name>/weights/last.pt`. For the protocol's one-epoch
cost estimate, use the full split with `--epochs 1 --name <new-pilot-name>`.
Both modes can read existing label caches and suppress label-cache writes.

Both arms use seed 42, 640 px, deterministic mode, two workers and 100 epochs
by default. `--data`, `--name`, `--epochs`, `--batch` and `--workers` are
available. The default batch is 8 for RT-DETR-l and 16 for YOLOv8s.
RT-DETR-l uses Ultralytics' native loss, default AMP and auto optimizer/LR
settings. Ultralytics enables deterministic algorithms in warn-only mode.
Its RT-DETR trainer flags CUDA grid sampling as a reproducibility limitation
and warns that AMP may produce NaNs. SDS uses the study's YOLO SGD settings.

Both T1 arms inherit the original native-resolution image reader from
`train_T1.py`. The inherited code applies defects before any resize or mosaic,
with probability 0.5, a uniform choice among the five training morphologies,
log-uniform coverage between 0.05% and 2%, and
`SeedSequence([42, image_index, epoch, 20261117])`. Both trainers use the
original epoch callback to clear the buffer and reset the worker loader.
RT-DETR's dataset keeps its native square-stretch resize and validation
uses the standard clean dataset for each detector.

```bash
"$py" -E -B -X utf8 train_d2_sds.py rtdetr T0
"$py" -E -B -X utf8 train_d2_sds.py rtdetr T1
"$py" -E -B -X utf8 train_d2_sds.py sds T0
"$py" -E -B -X utf8 train_d2_sds.py sds T1
```

The grid scripts read `runs/T{0,1}_rtdetr_l_s42/weights/last.pt` and
`runs/T{0,1}_yolov8s_sds_s42/weights/last.pt`. Training logs go to
`logs/<name>.log` or `logs/<name>_smoke.log`. Each completed run saves
`wallclock.json` alongside the weights directory.

## Evaluation checks

Compare against the saved `evaluate_multi.py` VisDrone validation outputs
at `results_multi/val/T0s42/dots_1/s401/{H0,H1}`. The commands check raw
prediction bytes and report prediction and AP deltas.

```bash
eq=results_multi/d2_sds_equivalence
"$py" -E -B -X utf8 evaluate_multi_v2.py --split val --condition dots_1 --seed 401 --models T0s42=../train/runs/T0_yolov8s_s42/weights/last.pt --handlings H0 H1 --out-root "$eq" --runs-csv "$eq/runs.csv"
(
  set -e
  for h in H0 H1; do
    ref="results_multi/val/T0s42/dots_1/s401/$h"
    new="$eq/T0s42/dots_1/s401/$h"
    cmp "$ref/predictions.json" "$new/predictions.json"
    "$py" -E -B -X utf8 check_equivalence.py "$ref" "$new"
  done
)
```

Use the smoke checkpoints for two 20-image evaluation checks.

```bash
"$py" -E -B -X utf8 evaluate_multi_v2.py --dataset sds --split test --condition dots_1 --seed 401 --models T0s42=runs/d2_sds_smoke/T0_yolov8s_sds_s42/weights/last.pt --handlings H0 H1 --limit 20 --out-root results_multi/sds_smoke --runs-csv results_multi/sds_smoke/runs.csv
"$py" -E -B -X utf8 evaluate_multi_v2.py --dataset visdrone --detector rtdetr --split val --condition dots_1 --seed 401 --models T0s42=runs/d2_sds_smoke/T0_rtdetr_l_s42/weights/last.pt --handlings H0 H1 --limit 20 --out-root results_multi/rtdetr_smoke --runs-csv results_multi/rtdetr_smoke/runs.csv
```

## Accuracy and timing grids

| Command | Output under `results_multi/` | Images per pair | Pairs |
|---|---|---:|---:|
| `bash run_rtdetr_testdev.sh` | `rtdetr_test-dev` | 1,610 | 422 |
| `bash run_rtdetr_timing.sh` | `rtdetr_timing` | 403 | 142 |
| `bash run_sds_test.sh` | `sds_test` | 1,780 | 142 |
| `bash run_sds_timing.sh` | `sds_timing` | 445 | 142 |

All grids use 15 conditions and the frozen H4 rule. Clean runs use only H0
at seed 401. RT-DETR accuracy uses defect seeds 401, 502 and 603 on the
other conditions. Timing uses seed 401 and one model and handling per
process on every fourth sorted image. Each pending process warms up on 20
unrecorded images. Both RT-DETR runners take positional `640` if the
960-pixel smoke hits the Amendment 6 memory limit. Set one size for both
arms and passes before starting the grids.

Each root holds its own `runs.csv` and the progress logs at
`<condition>/s<seed>/progress_<timestamp>.log`. Each pair writes under
`<NAME>/<condition>/s<seed>/<handling>/`, with a configuration, 20-image
record chunks, raw and filtered predictions, ground truth, ignore audit,
per-image timings and summary. Rerun the same command to resume from
committed chunks and reconcile the CSV. Run processes sequentially on the
timing GPU.

AP, AP50 and AP_small use the pinned COCO evaluator and native areas.
SeaDronesSee verifies the five model class names in YOLO index order against
COCO IDs 1–5. Its raw and filtered predictions contain the same detections.
Reported latency comes from the dedicated timing passes. RT-DETR measures
synchronized inference through its postprocessor in
`inference_postprocess_no_nms_ms` and summarizes it in
`inference_postprocess_no_nms_median_ms`. YOLO uses the original NMS fields.

## Video-cluster bootstrap

`sds_test_groups.json` maps the 1,780 test filenames to eight video groups
from the 2026-10-27 split's `confirmation_manifest.json` and
`group_assignments.json`, checked against the frozen test list and COCO GT.
Each paired bootstrap resamples whole videos 2,000 times. For example, run C1
at 1% using the full split for AP intervals and the timing subset for latency
intervals.

```bash
(
  set -e
  for pass in test timing; do
    pair="results_multi/sds_${pass}/T0s42/dots_1/s401"
    "$py" -E -B -X utf8 bootstrap_sds.py --a "$pair/H1" --b "$pair/H3" --output "results_multi/sds_bootstrap/C1_dots_1_${pass}"
  done
)
```

Each new bootstrap output directory contains `summary.json`,
`resamples.npz` and `progress.log`. Use `bootstrap.py` for RT-DETR's
VisDrone sequence-prefix intervals.
