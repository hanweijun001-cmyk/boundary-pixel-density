"""Train seed-42 RT-DETR-l on VisDrone or YOLOv8s on SeaDronesSee."""

import argparse
import contextlib
from importlib.metadata import version
from pathlib import Path
import re
import time

from study_io import HERE, STUDY, TRAIN_DATA, WEIGHTS, local_runtime, write_json

local_runtime()
from train_T1 import DefectTrainer, NativeDefectDataset, _start_defect_epoch
from ultralytics import RTDETR, YOLO
from ultralytics.data import dataset as ultralytics_dataset
from ultralytics.data.utils import get_split_fraction
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.rtdetr.val import RTDETRDataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import colorstr


RTDETR_WEIGHTS = WEIGHTS.parent / 'weights_rtdetr' / 'rtdetr-l.pt'
SDS_DATA = STUDY / 'sds' / 'data' / 'dataset.yaml'


class NativeRTDETRDataset(NativeDefectDataset, RTDETRDataset):
    def load_image(self, i, rect_mode=False):
        # RTDETRDataset defaults to square stretch. Use the original native
        # defect hook with that same resize mode.
        return super().load_image(i, rect_mode=rect_mode)


class RTDETRDefectTrainer(RTDETRTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback('on_train_epoch_start', _start_defect_epoch)

    def build_dataset(self, img_path, mode='val', batch=None):
        if mode != 'train':
            return super().build_dataset(img_path, mode, batch)
        cfg = self.args
        # RTDETRTrainer.build_dataset in 8.4.135, with the native T1 subclass.
        return NativeRTDETRDataset(
            img_path=img_path, imgsz=cfg.imgsz, batch_size=batch, augment=True,
            hyp=cfg, rect=False, cache=cfg.cache or None,
            single_cls=cfg.single_cls or False, prefix=colorstr('train: '),
            classes=cfg.classes, data=self.data,
            fraction=1.0 if self.data.get('complete') else get_split_fraction(cfg.fraction, mode),
            defect_seed=cfg.seed,
        )


def skip_label_cache_write(prefix, path, cache, cache_version):
    # Keep the upstream in-memory result without creating or replacing a
    # label cache in the shared dataset, including on a full-run cache miss.
    cache['version'] = cache_version


class SmokeInputs:
    def get_dataset(self):
        data = super().get_dataset()
        # Keep the original image paths so the framework resolves the same labels.
        for split, limit in (('train', 64), ('val', 20)):
            source = data.get(split)
            paths = sorted(Path(source).glob('*.jpg')) if isinstance(source, str) else []
            if len(paths) < limit:
                raise ValueError(f'Smoke requires a directory with {limit} JPGs for {split}: {source}')
            manifest = self.save_dir / f'smoke_{split}{limit}.txt'
            with manifest.open('x', encoding='utf-8', newline='\n') as stream:
                stream.writelines(f'{path.resolve()}\n' for path in paths[:limit])
            data[split] = str(manifest)
        return data


class SmokeYOLOTrainer(SmokeInputs, DetectionTrainer):
    pass


class SmokeYOLODefectTrainer(SmokeInputs, DefectTrainer):
    pass


class SmokeRTDETRTrainer(SmokeInputs, RTDETRTrainer):
    pass


class SmokeRTDETRDefectTrainer(SmokeInputs, RTDETRDefectTrainer):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=('rtdetr', 'sds'))
    parser.add_argument('arm', choices=('T0', 'T1'))
    parser.add_argument('--data', type=Path)
    parser.add_argument('--name')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch', type=int)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--seed', type=int, default=42, choices=(42, 43), help='Claude 2026-11-27, PROTOCOL Amendment 12')
    parser.add_argument('--recipe', choices=('auto', 'adamw'), default='auto',
                        help='Claude 2026-11-28, PROTOCOL Amendment 14: adamw = AdamW lr0 1e-4, wd 1e-4 (RT-DETR only)')
    parser.add_argument('--resume', action='store_true', help='Claude 2026-11-21: resume runs/<name> from weights/last.pt after a user pause')
    args = parser.parse_args()
    if args.epochs < 1 or args.workers < 0 or (args.batch is not None and args.batch < 1):
        parser.error('Use positive epochs and batch, and nonnegative workers')
    if version('ultralytics') != '8.4.135':
        raise RuntimeError('Expected ultralytics 8.4.135')

    rtdetr = args.study == 'rtdetr'
    t1 = args.arm == 'T1'
    data = (args.data or (TRAIN_DATA if rtdetr else SDS_DATA)).resolve()
    weights = RTDETR_WEIGHTS if rtdetr else WEIGHTS
    if not data.is_file() or not weights.is_file():
        raise FileNotFoundError((data, weights))
    model_name = 'rtdetr_l' if rtdetr else 'yolov8s_sds'
    name = args.name or f'{args.arm}_{model_name}_s{args.seed}'
    if not re.fullmatch(r'[A-Za-z0-9_-]+', name) or Path(name).is_reserved():
        parser.error('Use a non-reserved run name made of letters, digits, underscores or hyphens')
    project = HERE / 'runs'
    if args.smoke:
        project /= 'd2_sds_smoke'
    run_dir = project / name
    last = run_dir / 'weights' / 'last.pt'
    if args.resume:
        if not last.is_file() or args.smoke:
            raise FileNotFoundError(last)
    elif run_dir.exists() or run_dir.resolve() != run_dir:
        raise FileExistsError(run_dir)
    log_path = HERE / 'logs' / f'{name}{"_smoke" if args.smoke else ""}.log'
    if args.resume:
        index = 1
        while (HERE / 'logs' / f'{name}_resume{index}.log').exists():
            index += 1
        log_path = HERE / 'logs' / f'{name}_resume{index}.log'
    log_path.parent.mkdir(exist_ok=True)

    if rtdetr:
        trainer = RTDETRDefectTrainer if t1 else RTDETRTrainer
        if args.smoke:
            trainer = SmokeRTDETRDefectTrainer if t1 else SmokeRTDETRTrainer
        model_class = RTDETR
        optimization = dict(optimizer='auto')
        if args.recipe == 'adamw':  # Amendment 14: 'auto' silently chose SGD lr 0.01 for RT-DETR-l
            optimization = dict(optimizer='AdamW', lr0=1e-4, weight_decay=1e-4, warmup_bias_lr=0.0)  # bias warm-up 0.1 is an SGD value
    else:
        trainer = DefectTrainer if t1 else DetectionTrainer
        if args.smoke:
            trainer = SmokeYOLODefectTrainer if t1 else SmokeYOLOTrainer
        model_class = YOLO
        optimization = dict(optimizer='SGD', lr0=.01, weight_decay=.0005)

    ultralytics_dataset.save_dataset_cache_file = skip_label_cache_write
    with log_path.open('x', encoding='utf-8') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        start = time.perf_counter()
        if args.resume:
            model = model_class(str(last))
            model.train(trainer=trainer, resume=True)
            write_json(model.trainer.save_dir / f'wallclock_resume{index}.json', {'seconds': time.perf_counter() - start})
            return
        model = model_class(str(weights))
        model.train(
            trainer=trainer, data=str(data), epochs=1 if args.smoke else args.epochs,
            imgsz=640, batch=args.batch or (8 if rtdetr else 16), workers=args.workers,
            device=0, seed=args.seed, deterministic=True, project=str(project), name=name,
            exist_ok=False, save=True, cache=False, plots=False, verbose=True,
            **optimization,
        )
        write_json(model.trainer.save_dir / 'wallclock.json', {'seconds': time.perf_counter() - start})


if __name__ == '__main__':
    main()
