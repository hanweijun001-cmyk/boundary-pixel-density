"""Save eight T1 batches: native defects -> resize -> mosaic/affine; no model execution."""
import argparse
import contextlib
import numpy as np
from train_T1 import DefectTrainer, train_args, build_native_dataset
from ultralytics.data.build import build_dataloader
from ultralytics.utils.torch_utils import init_seeds
from study_io import HERE, WEIGHTS, image_write_new, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('seed', type=int, choices=(42,43))
    a = p.parse_args()
    out = HERE / 'runs' / f'augmented_native_batches_s{a.seed}'
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    with (out / 'progress.log').open('x', encoding='utf-8') as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            args = train_args(a.seed)
            args.update(model=str(WEIGHTS), project=str(out), name='loader', device='cpu', workers=0)
            trainer = DefectTrainer(overrides=args)
            # No _setup_train(), train(), model loading or GPU inference required.
            init_seeds(a.seed, deterministic=True)
            ds = build_native_dataset(trainer.args, trainer.data['train'], 16, trainer.data, stride=32)
            ds.set_epoch(0)
            loader = build_dataloader(ds, batch=16, workers=0, shuffle=True, rank=-1, device=trainer.device)
            trainer.train_loader = loader
            trainer.epoch = 0
            metadata = []
            for j, batch in enumerate(loader):
                if j == 8:
                    break
                batch = trainer.preprocess_batch(batch)
                images = np.rint(batch['img'].cpu().numpy().transpose(0,2,3,1)*255).astype(np.uint8)
                assert len(images) == 16
                # 4x4 grid at original 640-pixel training size; RGB -> BGR for PNG.
                grid = np.concatenate([np.concatenate(images[k:k+4],axis=1) for k in range(0,16,4)],axis=0)
                image_write_new(out / f'batch{j+1:02}.png', grid[:,:,::-1])
                metadata.append(dict(batch=j+1, files=batch['im_file'], defect_sources=batch['defect_sources']))
                print(f'saved batch {j+1}/8', flush=True)
            loader.close()
            assert len(metadata) == 8
            write_json(out / 'augmentation_metadata.json', metadata)


if __name__ == '__main__':
    main()
