# C7 latency, CPU-side only (latency minus inference/NMS; same model and input size, so inference
# does not depend on the handling; removes GPU clock-state noise). Claude 2026-11-25.

| study | P8 CPU-side ms | H4 CPU-side ms | diff ms [95% cluster CI] | change |
|---|---|---|---|---|
| yolo | 17.56 | 24.77 | -7.22 [-8.81, -6.48] | -29.1% |
| rtdetr | 17.69 | 24.95 | -7.26 [-8.82, -6.49] | -29.1% |
| sds | 90.12 | 126.74 | -36.61 [-48.30, -21.66] | -28.9% |
