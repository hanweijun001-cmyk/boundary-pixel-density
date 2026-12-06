# Boundary-pixel density: a calibration-map rule for dead and hot pixels in UAV small-object detection

Code, protocol and result files for the manuscript

> W. Han, D. Zhang. *Repair, Robust Training, or Neither? A Calibration-Map Rule for Dead and Hot Pixels in UAV Small-Object Detection.* Submitted to Image and Vision Computing, 2026.

## What the study does

A UAV camera's dead and hot pixels are known from its calibration map. The **boundary-pixel density**

ρ_b = |M \ (M ⊖ B)| / N  (B: 3 × 3 square, N: number of image pixels)

is the fraction of image pixels that are defective and border valid content. The once-per-camera rule **P8** skips repair when ρ_b ≤ 0.0034 and otherwise repairs every frame with the selector H4 (mean fill, or Telea inpainting for defects at least 5 px thick). The rule was frozen in a dated protocol and then tested blind on RT-DETR-l and SeaDronesSee.

## Repository layout

| Folder | Content |
|---|---|
| `protocol/` | `PROTOCOL.md`: the study protocol (17 Nov 2026) with all dated amendments A1–A14 and outcome notes; Amendment 13 (approved, never run) as a separate file. |
| `code/` | Defect generation (`defects.py`, `make_conditions.py`), repairs and selector (`repairs_thesis.py`, `selector.py`), camera rule (`camera_policy*.py`), training (`train_*.py`), evaluation (`evaluate*.py`, `fast_ap*.py`), statistics (`bootstrap*.py`, `cstats*.py`, `score_table.py`), latency (`c7_latency*.py`, `timing_stats.py`, `gpu_repair_timing.py`), real maps (`realmap.py`, `evaluate_realmap.py`, `realmap_ci.py`), Bayer-domain check (`raw_*.py`, `evaluate_raw.py`), SeaDronesSee split (`convert_sds.py`, `sds_test_groups.json`). `run_scripts/` holds the shell scripts used to launch the runs. |
| `results/` | Per-image score tables (`score_table*`), pre-specified comparisons C1–C7 with 95 % cluster-bootstrap intervals (`cstats*`), descriptor comparison, threshold sweep, camera-rule choices, latency, real-map, Bayer-domain, weak-recipe and error-analysis results. |
| `figures/` | Scripts that draw every figure from the result files, with a provenance file (input paths and SHA-256) per figure. |

Folder suffixes: none = YOLOv8s on VisDrone; `_rtdetr` = RT-DETR-l, SGD pair (960 px); `_rtdetr640` = same at 640 px; `_rtdetr_adamw` = RT-DETR-l, AdamW pair (main results); `_sds` = YOLOv8s on SeaDronesSee.

## Data and software

- VisDrone2019-DET and SeaDronesSee Object Detection v2 are available from their providers; they are not redistributed here. The SeaDronesSee video-group split is in `code/sds_test_groups.json`.
- DECam and Hayabusa2 ONC-T bad-pixel masks are public calibration products; `code/realmap.py` converts them.
- Ultralytics 8.4.135, Python 3, PyTorch, OpenCV. Statistics: paired cluster bootstrap, 2,000 resamples, seed 20261117.
- Trained weights are not included in this repository because of their size; they are available from the authors on request.

Paths inside scripts and result files refer to the authors' machine and must be adapted.

## Citation

If you use this code, please cite the paper above and this repository (see `CITATION.cff`).

## License

Code: MIT License (see `LICENSE`). Result files and protocol: CC BY 4.0.
