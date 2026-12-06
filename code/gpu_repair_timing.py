"""M3 (PROTOCOL Amendment 11): GPU latency of H1 (mean of valid neighbours). Claude 2026-11-26.

H1 rule as repairs_thesis.simple(..., 'Mean'): each defective pixel takes the mean of ORIGINALLY valid pixels in the
square ring of radius 1, else radius 2, else radius 3 (centre excluded, out-of-image ignored), rounded half-to-even;
pixels with none get the per-channel median of all valid pixels. Here: masked box sums with conv2d on the GPU.
Output -> results_multi/gpu_repair/gpu_repair.{md,json}
"""
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from defects import condition_spec, generate_mask, apply_defects, test_seed
from repairs_thesis import simple
from study_io import split_paths, image_read
import cv2

OUT = Path(__file__).resolve().parent / 'results_multi' / 'gpu_repair'
CONDS = ('dots_1', 'col1_1', 'clu3_1', 'clu9_1', 'mixed_1')
KERN = {}


def kernel(r, dev):
    if r not in KERN:
        k = torch.ones(1, 1, 2 * r + 1, 2 * r + 1, device=dev)
        k[0, 0, r, r] = 0
        KERN[r] = k
    return KERN[r]


def gpu_mean_fill(img, mask):
    """img: HxWx3 uint8 cuda tensor; mask: HxW bool cuda tensor (True = defective)."""
    x = img.permute(2, 0, 1).float().unsqueeze(1)          # 3x1xHxW
    valid = (~mask).float()[None, None]                     # 1x1xHxW
    xv = x * valid
    out = x.clone()
    todo = mask.clone()
    for r in (1, 2, 3):
        k = kernel(r, img.device)
        cnt = F.conv2d(valid, k, padding=r)[0, 0]
        s = F.conv2d(xv, k, padding=r)[:, 0]               # 3xHxW
        take = todo & (cnt > 0)
        val = torch.round(s / cnt.clamp(min=1)).clamp(0, 255)
        out[:, 0] = torch.where(take, val, out[:, 0])
        todo = todo & ~take
    if bool(todo.any()):  # rare global fallback (synchronises; only when needed)
        med = x[:, 0][:, ~mask].median(dim=1).values      # torch lower median; numpy rounds the mean of the two
        out[:, 0] = torch.where(todo, med[:, None, None], out[:, 0])
    return out[:, 0].permute(1, 2, 0).to(torch.uint8)


def main():
    dev = torch.device('cuda')
    images = sorted(split_paths('test-dev')[0].glob('*.jpg'))[::32]
    warm, reps = 20, 200
    res = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'n_images': len(images),
           'warmup': warm, 'reps': reps, 'conditions': {}}
    for cond in CONDS:
        spec = condition_spec(cond)
        t_res, t_up, t_cpu, diffs = [], [], [], []
        for p in images:
            im = image_read(p)
            h, w = im.shape[:2]
            mask, values, _ = generate_mask(h, w, *spec, test_seed(p.name, cond, 401))
            im = apply_defects(im, mask, values)
            g_img = torch.from_numpy(im).to(dev)
            g_mask = torch.from_numpy(mask != 0).to(dev)
            ref, _ = simple(im, mask, 'Mean')
            got = gpu_mean_fill(g_img, g_mask).cpu().numpy()
            d = np.abs(got.astype(int) - ref.astype(int))
            diffs.append((int((d > 0).any(axis=2).sum()), int(d.max()), int(mask.sum())))
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for i in range(warm + reps):  # image already on the GPU
                ev0.record(); gpu_mean_fill(g_img, g_mask); ev1.record(); torch.cuda.synchronize()
                if i >= warm:
                    t_res.append(ev0.elapsed_time(ev1))
            for i in range(warm + reps):  # including host-to-device upload of image and mask
                ev0.record()
                gpu_mean_fill(torch.from_numpy(im).to(dev), torch.from_numpy(mask != 0).to(dev))
                ev1.record(); torch.cuda.synchronize()
                if i >= warm:
                    t_up.append(ev0.elapsed_time(ev1))
            for i in range(3):  # CPU H1 for reference (same process, not the main timing pass)
                s = time.perf_counter(); simple(im, mask, 'Mean'); t_cpu.append((time.perf_counter() - s) * 1000)
        res['conditions'][cond] = dict(
            gpu_resident_ms_median=statistics.median(t_res), gpu_with_upload_ms_median=statistics.median(t_up),
            cpu_h1_ms_median=statistics.median(t_cpu),
            pixels_differing_vs_cpu=sum(x[0] for x in diffs), max_abs_diff=max(x[1] for x in diffs),
            defective_pixels=sum(x[2] for x in diffs))
        print(cond, res['conditions'][cond], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'gpu_repair.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    lines = [f"# GPU H1 repair latency (Amendment 11, M3): {res['gpu']}, torch {res['torch']}, "
             f"{len(images)} test-dev images, seed 401, {warm} warm-up + {reps} timed runs per image", '',
             '| condition | GPU, image on GPU (ms) | GPU incl. upload (ms) | CPU H1 (ms) | pixels differing from CPU H1 | max abs diff |',
             '|---|---|---|---|---|---|']
    for c, v in res['conditions'].items():
        lines.append(f"| {c} | {v['gpu_resident_ms_median']:.2f} | {v['gpu_with_upload_ms_median']:.2f} | "
                     f"{v['cpu_h1_ms_median']:.1f} | {v['pixels_differing_vs_cpu']} of {v['defective_pixels']} | {v['max_abs_diff']} |")
    lines += ['', 'Medians over all timed runs of all images. Background: disk compression job (research-assets) was running.']
    (OUT / 'gpu_repair.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    sys.exit(main())
