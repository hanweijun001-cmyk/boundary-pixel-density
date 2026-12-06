"""Real sensor defect maps for the real-map check (Claude 2026-11-24, user approved download 23:xx JST).

Sources (downloaded 2026-11-24 into realmap/download, unchanged):
- DECam CCD 1 bad-pixel map, DES sample data (Morganson et al. 2018, PASP 130, 074501; Table 8).
  Defect set = the DES pipeline's own "bad pixel" definition BADPIX_BPM = BPM & 0x0c5b
  (FLAT_MIN 1, FLAT_MAX 2, BIAS_HOT 8, BIAS_WARM 16, BIAS_COL 64, FUNKY_COL 1024, WACKY_PIX 2048).
  Values: FLAT_MIN-only pixels (low response) -> 0 (dead); all other flagged pixels -> 255 (hot/bright).
  Crop for an HxW image: the sensor's first H rows and W columns (readout origin), W <= 2048.
- Hayabusa2 ONC-T hot-pixel mask, +10 C, 2019-07-14 (the -30 C mask is empty) (JAXA DARTS). Hot pixels -> 255.
  1024x1024 sensor; tiled (np.tile) to cover HxW, crop from (0, 0).
Every image from one "camera" gets the same map at the same sensor coordinates; the supplied mask = true mask.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DECAM = HERE / 'download' / 'D_c01_bpm.fits'
HAYABUSA = HERE / 'download' / 'hyb2_onc_c_dark_bpx_taf_10_20190714.fit'
DES_BAD = 0x0c5b
FLAT_MIN = 0x0001


def _decam():
    data = np.fromfile(DECAM, dtype='>i2', offset=2880, count=2048 * 4096)
    return (data.astype(np.int64) + 32768).reshape(4096, 2048)


def _hayabusa():
    data = np.fromfile(HAYABUSA, dtype='>f4', offset=2 * 2880, count=1024 * 1024).reshape(1024, 1024)
    return data


_CACHE = {}


def full_map(name):
    """Return (mask uint8 0/1, values uint8) at sensor size."""
    if name not in _CACHE:
        if name == 'decam':
            bpm = _decam()
            bad = (bpm & DES_BAD) != 0
            dead = bad & ((bpm & DES_BAD) == FLAT_MIN)
            values = np.where(dead, 0, 255).astype(np.uint8)
            mask = bad.astype(np.uint8)
        elif name == 'hayabusa':
            hot = _hayabusa() > 0.5
            mask = hot.astype(np.uint8)
            values = np.full(mask.shape, 255, np.uint8)
        else:
            raise ValueError(name)
        values[mask == 0] = 0
        _CACHE[name] = mask, values
    return _CACHE[name]


def crop(name, h, w):
    mask, values = full_map(name)
    if name == 'decam':
        if w > 2048 or h > 4096:
            raise ValueError((h, w))
        r0, c0 = 0, 0
        return mask[r0:r0 + h, c0:c0 + w].copy(), values[r0:r0 + h, c0:c0 + w].copy()
    reps = (-(-h // mask.shape[0]), -(-w // mask.shape[1]))
    return np.tile(mask, reps)[:h, :w].copy(), np.tile(values, reps)[:h, :w].copy()
