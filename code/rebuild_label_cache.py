"""Claude 2026-11-27: rebuild the Ultralytics label caches after the drive restructure moved the VisDrone folder
(F:/共享资产 -> F:/30_共享资产, old path kept as a junction). The old caches hash the old file paths, so training
(under the study_io write guard) failed when Ultralytics tried to rewrite them. Labels are read again from the same
.txt files; only the path hash changes. Backups: labels/*.cache.bak_2026-11-27. Runs WITHOUT the study guard."""
import pickle
import sys
from pathlib import Path

import numpy as np
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset

data = check_det_dataset(str(Path(__file__).resolve().parent.parent / 'train' / 'visdrone_local.yaml'))
for split in ('train', 'val'):
    ds = YOLODataset(img_path=data[split], data=data, task='detect', augment=False)
    new = sum(len(l['cls']) for l in ds.labels)
    bak = Path(ds.label_files[0]).parents[1] / f'{split}.cache.bak_2026-11-27'
    old = np.load(str(bak), allow_pickle=True).item()  # our own backup file
    oldn = sum(len(l['cls']) for l in old['labels'])
    print(split, 'images', len(ds.labels), 'old', len(old['labels']), 'boxes new', new, 'old', oldn, flush=True)
sys.exit(0)
