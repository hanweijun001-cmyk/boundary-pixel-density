# GPU H1 repair latency (Amendment 11, M3): NVIDIA GeForce RTX 2070 SUPER, torch 2.13.0+cu126, 51 test-dev images, seed 401, 20 warm-up + 200 timed runs per image

| condition | GPU, image on GPU (ms) | GPU incl. upload (ms) | CPU H1 (ms) | pixels differing from CPU H1 | max abs diff |
|---|---|---|---|---|---|
| dots_1 | 3.67 | 4.47 | 9.6 | 0 of 629000 | 0 |
| col1_1 | 3.68 | 4.47 | 9.5 | 0 of 629000 | 0 |
| clu3_1 | 3.65 | 4.39 | 10.1 | 0 of 629000 | 0 |
| clu9_1 | 12.86 | 13.62 | 59.7 | 0 of 629000 | 0 |
| mixed_1 | 12.85 | 13.61 | 51.5 | 0 of 629000 | 0 |

Medians over all timed runs of all images. Background: disk compression job (research-assets) was running.