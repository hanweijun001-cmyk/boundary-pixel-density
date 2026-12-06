"""Amendment 1 preview only: first 20 sorted val images x 15 conditions x s401.
Writes PNGs, masks and all fixed repairs under code/preview; never test-dev.
Full evaluations generate defects/repairs in memory in evaluate.py.
"""
import argparse
import contextlib
import json
import hashlib
import io
import shutil
import time
from pathlib import Path
import numpy as np
from defects import CONDITIONS, condition_spec, test_seed, generate_mask, apply_defects, drop_units
from repairs_thesis import repair_image
from study_io import (HERE, split_paths, jpeg_shape, image_read,
                      png_bytes, read_json, write_json)


def inventory(splits):
    result = {}
    for split in splits:
        folder, annotations = split_paths(split)
        paths = sorted(folder.glob('*.jpg'))
        expected = {'val':548, 'test-dev':1610}[split]
        if len(paths) != expected:
            raise RuntimeError(f'{split}: expected {expected} images, found {len(paths)}')
        rows = []
        for i,p in enumerate(paths,1):
            ann = annotations / (p.stem + '.txt')
            if not ann.is_file():
                raise FileNotFoundError(ann)
            h,w = jpeg_shape(p)
            rows.append(dict(image_id=i, file_name=p.name, source=str(p), annotation=str(ann),
                             height=h, width=w, group=p.name.split('_')[0]))
        result[split] = rows
    return result


def compressed_masks(mask, values, units, supplied):
    stream = io.BytesIO()
    np.savez_compressed(stream, true_mask=mask, repair_mask=supplied, values=values, unit_ids=units)
    return stream.getvalue()


def estimate_disk(rows_by_split, conditions, seeds):
    """Conservative uncompressed payload + 25% for PNG/ZIP/JSON overhead.

    Four RGB images: 12 bytes/pixel. NPZ: two masks, values, int32 IDs: 7.
    Deliberately does not require image decoding or create image payloads.
    """
    splits = {}
    for split,rows in rows_by_split.items():
        pixels = sum(r['height']*r['width'] for r in rows)
        pairs = len(conditions)*len(seeds)
        payload = pixels*pairs*19
        splits[split] = dict(images=len(rows),condition_seed_pairs=pairs,
            uncompressed_payload_bytes=payload,
            estimated_bytes=int(1.25*payload)+pairs*len(rows)*16384)
    total = sum(s['estimated_bytes'] for s in splits.values())
    return dict(splits=splits,estimated_bytes=total,estimated_GB=total/1e9,
                limit_bytes=60_000_000_000,margin=1.25,
                interpretation='Conservative raw payload plus 25% and 16 KiB/record; decimal GB; preview ONLY')


def tree_bytes(folder):
    return sum(p.stat().st_size for p in folder.rglob('*') if p.is_file()) if folder.exists() else 0


def materialize(root, rows_by_split, conditions, seeds, log):
    used = tree_bytes(root)
    implementation = {name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                      for name in ('make_conditions.py','defects.py','repairs_thesis.py','study_io.py')}
    for split,rows in rows_by_split.items():
        for condition in conditions:
            morph,coverage = condition_spec(condition)
            for seed in seeds:
                base = root / split / condition / f's{seed}'
                manifest = base / 'manifest.json'
                config = dict(schema=2,protocol='Amendment 1: overlapping units, unique pixel budget', split=split, condition=condition, seed=seed,
                              storage='lossless PNG, masks NPZ', implementation_sha256=implementation, images=rows)
                if manifest.exists():
                    if read_json(manifest) != config:
                        raise RuntimeError(f'Resume configuration differs: {manifest}')
                else:
                    import json
                    manifest_size = len(json.dumps(config,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8'))
                    if used+manifest_size > 60_000_000_000:
                        raise RuntimeError('Actual disk guard: manifest would exceed 60 GB')
                    write_json(manifest,config)
                    used += manifest.stat().st_size
                for index,row in enumerate(rows,1):
                    stem = Path(row['file_name']).stem
                    done = base / 'records' / (stem + '.json')
                    targets = [base/h/(stem+'.png') for h in ('H0','H1','H2','H3')]
                    mask_path = base / 'masks' / (stem+'.npz')
                    if done.exists():
                        rec = read_json(done)
                        if all(p.is_file() and p.stat().st_size==rec['sizes'][str(p.relative_to(base))] for p in targets+[mask_path]):
                            continue
                        raise RuntimeError(f'Completed record missing/mismatched payload: {done}')
                    # An interruption before the record is recoverable: do not overwrite
                    # existing payloads; recompute and verify their exact bytes instead.
                    image = image_read(row['source'])
                    mask,values,units = generate_mask(row['height'],row['width'],morph,coverage,
                                                       test_seed(row['file_name'],condition,seed))
                    supplied = drop_units(mask,units,.1,test_seed(row['file_name'],condition,seed,True)) if condition.endswith('_maskerr') else mask
                    defective = apply_defects(image,mask,values)
                    outputs = {'H0':defective}
                    repair_ms = {'H0':0.0}
                    repair_cpu_ms = {'H0':0.0}
                    for handling in ('H1','H2','H3'):
                        wall,cpu = time.perf_counter(),time.process_time()
                        outputs[handling],_ = repair_image(defective,supplied,handling)
                        repair_cpu_ms[handling] = (time.process_time()-cpu)*1000
                        repair_ms[handling] = (time.perf_counter()-wall)*1000
                    payloads = [(p,png_bytes(outputs[h])) for p,h in zip(targets,('H0','H1','H2','H3'))]
                    payloads.append((mask_path,compressed_masks(mask,values,units,supplied)))
                    extra = sum(len(data) for p,data in payloads if not p.exists()) + 8192
                    if used+extra > 60_000_000_000:
                        raise RuntimeError('Actual task-tree disk guard: next image would exceed 60 GB')
                    hashes = {}
                    sizes = {}
                    for path,data in payloads:
                        path.parent.mkdir(parents=True,exist_ok=True)
                        if path.exists():
                            # np.savez uses ZIP timestamps; compare NPZ arrays semantically
                            # when resuming a payload written before its completion record.
                            if path.suffix == '.npz':
                                with np.load(path,allow_pickle=False) as old, np.load(io.BytesIO(data),allow_pickle=False) as new:
                                    if any(not np.array_equal(old[k],new[k]) for k in new.files):
                                        raise RuntimeError(f'Orphan mask differs: {path}')
                            elif path.read_bytes() != data:
                                raise RuntimeError(f'Orphan PNG differs: {path}')
                        else:
                            with path.open('xb') as f:
                                f.write(data)
                            used += len(data)
                        hashes[str(path.relative_to(base))] = hashlib.sha256(path.read_bytes()).hexdigest()
                        sizes[str(path.relative_to(base))] = path.stat().st_size
                    write_json(done,dict(image_id=row['image_id'], file_name=row['file_name'],
                        true_pixels=int(mask.sum()), supplied_pixels=int(supplied.sum()),
                        units=int(units.max()), repair_wall_ms=repair_ms, repair_cpu_ms=repair_cpu_ms,
                        hashes=hashes,sizes=sizes,
                        timing_note='CPU-only repair; perf_counter wall and process_time CPU; not full pipeline latency'))
                    used += done.stat().st_size
                    if index % 20 == 0 or index == len(rows):
                        print(f'{split}/{condition}/s{seed}: {index}/{len(rows)}; tree GB={used/1e9:.3f}', file=log,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--estimate',action='store_true',help='Print conservative preview disk estimate only')
    a = p.parse_args()
    rows = {'val':inventory(['val'])['val'][:3]}
    if len(rows['val']) != 3:
        raise RuntimeError('Need exactly 3 val preview images')
    conditions,seeds = list(CONDITIONS),[401]
    estimate = estimate_disk(rows,conditions,seeds)
    print(json.dumps(estimate,indent=2),flush=True)
    if estimate['estimated_bytes'] > estimate['limit_bytes']:
        raise SystemExit('STOP: estimated preview disk exceeds 60 GB; no preview written')
    if a.estimate:
        return
    root = HERE/'preview'
    existing = tree_bytes(root)
    requested_existing = sum(tree_bytes(root/'val'/c/'s401') for c in conditions)
    if existing-requested_existing+estimate['estimated_bytes'] > estimate['limit_bytes']:
        raise SystemExit('STOP: projected preview tree exceeds 60 GB')
    if shutil.disk_usage(HERE).free < max(0,estimate['estimated_bytes']-requested_existing):
        raise SystemExit('STOP: insufficient free disk space')
    logdir = HERE/'logs'
    logdir.mkdir(exist_ok=True)
    stamp = time.time_ns()
    with (logdir/f'make_conditions_{stamp}.log').open('x',encoding='utf-8') as log:
        with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            write_json(logdir/f'preview_disk_estimate_{stamp}.json',estimate)
            try:
                materialize(root,rows,conditions,seeds,log)
            except Exception:
                import traceback
                traceback.print_exc(file=log)
                raise


if __name__ == '__main__':
    main()
