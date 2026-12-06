# C7 CPU-side latency reproduction, 2026-11-28

Exact match — folders as stored and seed 20261125.

CPU-side time is computed per image as latency minus inference/postprocessing time. YOLO and SDS store that time as `inference_nms_ms`. RT-DETR stores it as `inference_postprocess_no_nms_ms` (see `evaluate_multi_v2.py`). Pairs are sorted by filename within each of the 14 defects, with T1s42 and s401. One RNG is consumed across YOLO, RT-DETR and SDS in that order. The bootstrap uses 2,000 resamples of the original sequence or video groups.

The folders as stored are the exact view used by `c7_latency.py`, including any previously merged units. Its total-latency means from those paths agree with the archived total-latency table in all three studies. The script has no separate merge routine. A fresh repeat-over-base merge is equivalent to selecting the repeat file where present and falling back to the base file for all other units. Both views were tested without copying or changing input files. The early YOLO `timing` folder is outside the Amendment 7 selection used by the original script.

## Original table (2026-11-25)

| study | P8 CPU-side ms | H4 CPU-side ms | diff ms [95% cluster CI] | change |
|---|---|---|---|---|
| yolo | 17.56 | 24.77 | -7.22 [-8.81, -6.48] | -29.1% |
| rtdetr | 17.69 | 24.95 | -7.26 [-8.82, -6.49] | -29.1% |
| sds | 90.12 | 126.74 | -36.61 [-48.30, -21.66] | -28.9% |

## Folders as stored (c7_latency.py / stored merged view), seed 20261124

Exact rows at printed precision — none.

| study | P8 CPU-side ms | H4 CPU-side ms | diff ms [95% cluster CI] | change |
|---|---|---|---|---|
| yolo | 17.56 | 24.77 | -7.22 [-8.77, -6.47] | -29.1% |
| rtdetr | 17.69 | 24.95 | -7.26 [-8.80, -6.53] | -29.1% |
| sds | 90.12 | 126.74 | -36.61 [-48.29, -21.81] | -28.9% |

## Folders as stored (c7_latency.py / stored merged view), seed 20261125

Exact rows at printed precision — yolo, rtdetr, sds.

| study | P8 CPU-side ms | H4 CPU-side ms | diff ms [95% cluster CI] | change |
|---|---|---|---|---|
| yolo | 17.56 | 24.77 | -7.22 [-8.81, -6.48] | -29.1% |
| rtdetr | 17.69 | 24.95 | -7.26 [-8.82, -6.49] | -29.1% |
| sds | 90.12 | 126.74 | -36.61 [-48.30, -21.66] | -28.9% |

## Folders as stored (c7_latency.py / stored merged view), seed 20261117

Exact rows at printed precision — none.

| study | P8 CPU-side ms | H4 CPU-side ms | diff ms [95% cluster CI] | change |
|---|---|---|---|---|
| yolo | 17.56 | 24.77 | -7.22 [-8.76, -6.46] | -29.1% |
| rtdetr | 17.69 | 24.95 | -7.26 [-8.72, -6.51] | -29.1% |
| sds | 90.12 | 126.74 | -36.61 [-48.29, -21.80] | -28.9% |

## Repeat replaces base (fresh merged view), seed 20261124

Exact rows at printed precision — none.

| study | P8 CPU-side ms | H4 CPU-side ms | diff ms [95% cluster CI] | change |
|---|---|---|---|---|
| yolo | 17.56 | 24.77 | -7.22 [-8.77, -6.47] | -29.1% |
| rtdetr | 17.63 | 24.89 | -7.26 [-8.80, -6.53] | -29.2% |
| sds | 89.72 | 126.29 | -36.57 [-48.26, -21.81] | -29.0% |

## Repeat replaces base (fresh merged view), seed 20261125

Exact rows at printed precision — yolo.

| study | P8 CPU-side ms | H4 CPU-side ms | diff ms [95% cluster CI] | change |
|---|---|---|---|---|
| yolo | 17.56 | 24.77 | -7.22 [-8.81, -6.48] | -29.1% |
| rtdetr | 17.63 | 24.89 | -7.26 [-8.82, -6.49] | -29.2% |
| sds | 89.72 | 126.29 | -36.57 [-48.27, -21.67] | -29.0% |

## Repeat replaces base (fresh merged view), seed 20261117

Exact rows at printed precision — none.

| study | P8 CPU-side ms | H4 CPU-side ms | diff ms [95% cluster CI] | change |
|---|---|---|---|---|
| yolo | 17.56 | 24.77 | -7.22 [-8.76, -6.46] | -29.1% |
| rtdetr | 17.63 | 24.89 | -7.26 [-8.72, -6.51] | -29.2% |
| sds | 89.72 | 126.29 | -36.57 [-48.24, -21.81] | -29.0% |
