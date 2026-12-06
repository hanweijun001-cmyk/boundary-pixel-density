"""Real-map check: evaluate_multi_v2 with a REAL sensor defect map in place of the synthetic generator.

Claude 2026-11-24 (user approved the download and the run, 23:xx JST). Three "cameras", fixed before
any result (see ../realmap/realmap.py and ../PROTOCOL_pending_amendment9.md):
  real_decam      DECam CCD 1 DES bad-pixel set, sensor-origin crop (dense bad columns, ~2% pixels)
  real_decamctr   same map, crop rows 1000.., columns centred (sparse interior, ~0.04% pixels)
  real_hayabusa   Hayabusa2 ONC-T +10 C hot-pixel mask, tiled (isolated hot pixels, ~1.7% pixels)
Every image gets the camera's fixed map at the same sensor coordinates; the supplied mask = true mask.
Usage: same arguments as evaluate_multi_v2.py, with --condition one of the names above and --seed 401.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'realmap'))
import realmap  # noqa: E402
import evaluate_multi_v2 as ev  # noqa: E402

CAMERAS = ('real_decam', 'real_decamctr', 'real_hayabusa')


def real_mask(h, w, name, seed=None):
    if name == 'real_decamctr':
        mask, values = realmap.full_map('decam')
        if w > 2048 or h > 3096:
            raise ValueError((h, w))
        r0, c0 = 1000, (2048 - w) // 2
        mask, values = mask[r0:r0 + h, c0:c0 + w].copy(), values[r0:r0 + h, c0:c0 + w].copy()
    else:
        mask, values = realmap.crop(name.removeprefix('real_'), h, w)
    units = mask.astype(np.int32)
    return mask, values, units


ev.CONDITIONS = tuple(ev.CONDITIONS) + CAMERAS
ev.condition_spec = lambda condition: (condition,)
ev.generate_mask = real_mask
ev.test_seed = lambda *args, **kwargs: None

if __name__ == '__main__':
    ev.main()
