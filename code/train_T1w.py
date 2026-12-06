"""T1w YOLOv8s (PROTOCOL Amendment 11): copy of train_T1.py, defect probability 0.25 instead of 0.5. Claude 2026-11-26.
Usage: python train_T1w.py SEED."""
DEFECT_P = 0.25
import argparse
import contextlib
import importlib.metadata
import math
from copy import copy
import time
from pathlib import Path
from study_io import local_runtime, disable_ultralytics_installs
local_runtime()
import numpy as np
import cv2
import torchvision

_cpu_nms = torchvision.ops.nms

def _nms_on_cpu(boxes, scores, iou_threshold):
    return _cpu_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)

torchvision.ops.nms = _nms_on_cpu
from ultralytics import YOLO
disable_ultralytics_installs()
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import colorstr
from ultralytics.data.utils import get_split_fraction
from ultralytics.utils.patches import imread
from ultralytics.utils.torch_utils import unwrap_model
from defects import TRAIN_MORPHOLOGIES, generate_mask, apply_defects
from study_io import HERE, WEIGHTS, TRAIN_DATA, write_json


class NativeDefectDataset(YOLODataset):
    """Amendment 2: defect each source at native resolution, labels unchanged.

    Override YOLODataset's inherited ultralytics.data.base.BaseDataset.load_image
    in 8.4.135. The base method combines disk read and resize, so calling super()
    first would already be too late. Read with the same Unicode-safe imread,
    corrupt immediately, then use the base resize/buffer logic below. This runs
    before get_image_and_label returns and before __getitem__ calls transforms,
    including mosaic's additional source images and subsequent affine/HSV/flips.
    The defect operation changes only pixels; standard label transforms remain.

    Resize/buffer code adapted from the supplied read-only source:
    F:/在研项目/UAV缺陷SCI/code/_ultralytics_8.4.135_src/data/base.py
    SHA-256: 2b6f0d4b34726796835dbd248b636ac50d8acf169dc50ca89781b7501b7a4ade
    Deliberately bypass .npy/disk/RAM caches: they could bypass the native hook,
    freeze corruptions across epochs, or delete stale files outside the workdir.
    The usual per-worker resized mosaic buffer is retained within each epoch.
    """
    def __init__(self, *args, defect_seed, **kwargs):
        if kwargs.get('cache'):
            raise ValueError('Native T1 augmentation requires cache=False')
        self.defect_seed = int(defect_seed)
        self.defect_epoch = 0
        self.defect_metadata = {}
        self._defect_sources = []
        super().__init__(*args, **kwargs)

    def set_epoch(self, epoch):
        self.defect_epoch = int(epoch)
        # Clear resized corrupted images as well as metadata before new workers
        # are spawned; image-index/epoch RNG must never reuse an old corruption.
        self.ims = [None] * self.ni
        self.im_hw0 = [None] * self.ni
        self.im_hw = [None] * self.ni
        self.buffer.clear()
        self.defect_metadata.clear()
        self._defect_sources = []

    def __getitem__(self, index):
        self._defect_sources = []
        sample = super().__getitem__(index)
        # Attach AFTER transforms: includes every source loaded for mosaic/mixup,
        # even if subsequent cropping removes its pixels. collate_fn keeps tuples.
        sample['defect_sources'] = list(self._defect_sources)
        return sample

    def load_image(self, i, rect_mode=True, resize_short=False):
        im = self.ims[i]
        if im is None:
            im = imread(self.im_files[i], flags=self.cv2_flag)  # native BGR uint8
            if im is None:
                raise FileNotFoundError(f'Image Not Found {self.im_files[i]}')
            h0, w0 = im.shape[:2]
            # Independent RNG, deterministic for each (training seed, index, epoch).
            # Never consumes the global augmentation RNG or the test seed streams.
            rng = np.random.default_rng(np.random.SeedSequence(
                [self.defect_seed, i, self.defect_epoch, 20261117]))
            meta = dict(file=self.im_files[i], image_index=i, epoch=self.defect_epoch,
                        native_shape=[h0, w0], applied=False)
            if self.augment and rng.random() < DEFECT_P:
                morph = TRAIN_MORPHOLOGIES[int(rng.integers(5))]
                coverage = float(np.exp(rng.uniform(np.log(.0005), np.log(.02))))
                mask, values, _ = generate_mask(h0, w0, morph, coverage, rng)
                im = apply_defects(im, mask, values)  # BEFORE the first cv2.resize
                meta.update(applied=True, morphology=morph, coverage=coverage, K=int(mask.sum()))
            self.defect_metadata[i] = meta

            # BaseDataset.load_image resize/buffer logic, ultralytics 8.4.135.
            if rect_mode:
                if resize_short:
                    r = self.imgsz / min(h0, w0)
                    if r != 1:
                        w, h = (math.ceil(w0 * r), self.imgsz) if h0 < w0 else (self.imgsz, math.ceil(h0 * r))
                        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
                else:
                    r = self.imgsz / max(h0, w0)
                    if r != 1:
                        w, h = (min(math.ceil(w0 * r), self.imgsz), min(math.ceil(h0 * r), self.imgsz))
                        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
            elif not (h0 == w0 == self.imgsz):
                im = cv2.resize(im, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
            if im.ndim == 2:
                im = im[..., None]
            if self.augment and self.cache != 'ram':
                self.ims[i], self.im_hw0[i], self.im_hw[i] = im, (h0, w0), im.shape[:2]
                self.buffer.append(i)
                if 1 < len(self.buffer) >= self.max_buffer_length:
                    j = self.buffer.pop(0)
                    if self.cache != 'ram':
                        self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None
            result = im, (h0, w0), im.shape[:2]
        else:
            result = im, self.im_hw0[i], self.im_hw[i]
        self._defect_sources.append(self.defect_metadata[i])
        return result


def build_native_dataset(cfg, img_path, batch, data, stride=32):
    """Detection train factory matching data/build.py:build_yolo_dataset 8.4.135.

    Source: F:/在研项目/UAV缺陷SCI/code/_ultralytics_8.4.135_src/data/build.py
    SHA-256: cc58a5b3a8303c9f13cbb64142cbeaf9d0942a5762d5fd500478d8a38674da05
    Only dataset class and defect_seed differ from the detection training branch.
    """
    if cfg.task != 'detect':
        raise ValueError('This study uses YOLO detection only')
    return NativeDefectDataset(
        img_path=img_path, imgsz=cfg.imgsz, batch_size=batch, augment=True,
        hyp=copy(cfg), rect=cfg.rect, cache=cfg.cache or None,
        single_cls=cfg.single_cls or False, stride=stride, pad=0.0,
        prefix=colorstr('train: '), task=cfg.task, classes=cfg.classes, data=data,
        fraction=1.0 if data.get('complete') else get_split_fraction(cfg.fraction, 'train'),
        defect_seed=cfg.seed)


def _start_defect_epoch(trainer):
    """8.4.135 on_train_epoch_start runs after self.epoch is assigned.

    InfiniteDataLoader prefetches beyond epoch boundaries, so changing a parent
    integer alone cannot update workers. reset() shuts down old workers, discards
    old prefetch and spawns new workers with the dataset's new epoch/cache state.
    This also works with workers=0. Keep the protocol's workers=2 for training.
    """
    trainer.train_loader.dataset.set_epoch(trainer.epoch)
    trainer.train_loader.reset()


class DefectTrainer(DetectionTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback('on_train_epoch_start', _start_defect_epoch)

    def build_dataset(self, img_path, mode='train', batch=None):
        if mode != 'train':
            return super().build_dataset(img_path, mode, batch)  # clean validation
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        return build_native_dataset(self.args, img_path, batch, self.data, stride=gs)


def train_args(seed, smoke=False):
    if seed not in (42, 43):
        raise ValueError('Protocol training seeds are 42 and 43')
    if importlib.metadata.version('ultralytics') != '8.4.135':
        raise RuntimeError('Expected ultralytics 8.4.135')
    if not WEIGHTS.is_file() or not TRAIN_DATA.is_file():
        raise FileNotFoundError((WEIGHTS, TRAIN_DATA))
    args = dict(data=str(TRAIN_DATA), epochs=100, imgsz=640, batch=16, workers=2, device=0,
                optimizer='SGD', lr0=.01, weight_decay=.0005, seed=seed, deterministic=True,
                project=str(HERE / 'runs'), name=f'T1w_yolov8s_s{seed}', exist_ok=False,
                plots=False, verbose=True)
    if smoke:
        # build_dataset below limits the source list to exactly 64, including mosaic inputs.
        args.update(epochs=1, project=str(HERE / 'runs' / 'smoke'), name=f'T1_s{seed}')
    return args


class SmokeTrainer(DefectTrainer):
    def build_dataset(self, img_path, mode='train', batch=None):
        # Smoke uses a 64-image list, so its label hash differs from the shared labels/train.cache;
        # ultralytics would overwrite that shared cache. Skip cache saving in smoke mode only (Claude, 2026-11-18).
        import ultralytics.data.dataset as _uds
        def _no_save(prefix, path, x, version):
            x['version'] = version  # the original sets this key in place; keep it, skip only the file write
        _uds.save_dataset_cache_file = _no_save
        if mode == 'train':
            paths = sorted(Path(img_path).glob('*.jpg'))
            if len(paths) < 64:
                raise RuntimeError('Need at least 64 training images')
            manifest = Path(self.save_dir) / 'smoke_train64.txt'
            if not manifest.exists():
                with manifest.open('x', encoding='utf-8', newline='\n') as f:
                    f.write('\n'.join(str(p.resolve()) for p in paths[:64]) + '\n')
            img_path = str(manifest)
        return super().build_dataset(img_path, mode, batch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('seed', type=int)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    logdir = HERE / 'logs'
    logdir.mkdir(exist_ok=True)
    with (logdir / f'T1w_s{a.seed}{"_smoke" if a.smoke else ""}.log').open('x', encoding='utf-8') as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            args = train_args(a.seed, a.smoke)
            start = time.perf_counter()
            model = YOLO(str(WEIGHTS))
            model.train(trainer=SmokeTrainer if a.smoke else DefectTrainer, **args)
            write_json(Path(model.trainer.save_dir) / 'wallclock.json', {'seconds': time.perf_counter()-start})
    # Protocol reporting always uses this run's weights/last.pt, never best.pt.


if __name__ == '__main__':
    main()
