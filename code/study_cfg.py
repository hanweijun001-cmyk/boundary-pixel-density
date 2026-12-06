"""Paths and paired models for the selected bootstrap study."""

import os
from pathlib import Path

STUDY = os.environ.get('UAV_STUDY', 'yolo')
RESULT_DIRS = {'yolo': 'test-dev', 'rtdetr': 'rtdetr_test-dev', 'sds': 'sds_test',
               'rtdetr640': 'rtdetr_test-dev_640',
               'rtdetr_adamw': 'rtdetr_adamw_test-dev'}  # 2026-11-24 rtdetr640 (seed 401 only); 2026-11-30 rtdetr_adamw = Amendment 14 AdamW models, seed 401, no H2
if STUDY not in RESULT_DIRS:
    raise SystemExit(f'Invalid UAV_STUDY={STUDY!r}; expected yolo, rtdetr, rtdetr640, rtdetr_adamw or sds')

ROOT = Path('results_multi')
TEST_DEV = ROOT / RESULT_DIRS[STUDY]
SUFFIX = '' if STUDY == 'yolo' else f'_{STUDY}'
CACHE_ROOT = ROOT / f'bootstrap_cache{SUFFIX}'
SCORE_ROOT = ROOT / f'score_table{SUFFIX}'
OUTPUT = ROOT / f'cstats{SUFFIX}'
# The legacy YOLO cache and score runners publish their comparisons separately.
TABLE_OUTPUT = ROOT / 'cstats_table' if STUDY == 'yolo' else OUTPUT
SKIP_PATH = ROOT / 'camera_policy' / f'skip_{STUDY}.json'

T0 = ('T0s42', 'T0s43') if STUDY == 'yolo' else ('T0a',) if STUDY == 'rtdetr_adamw' else ('T0s42',)
T1 = ('T1s42', 'T1s43') if STUDY == 'yolo' else ('T1a',) if STUDY == 'rtdetr_adamw' else ('T1s42',)
MODELS = T0 + T1
SEEDS = (401,) if STUDY in ('sds', 'rtdetr640', 'rtdetr_adamw') else (401, 502, 603)
CLUSTER_UNIT = 'video groups' if STUDY == 'sds' else 'sequence prefixes'
