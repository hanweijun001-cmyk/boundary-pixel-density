"""Evaluate a cohort of models and handlings while sharing per-image work."""
import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import os
import re
import time
import traceback
import uuid
from pathlib import Path

from evaluate import (
    CSV_FIELDS, CONDITIONS, SEEDS, HERE, np, apply_defects, coco_evaluate,
    condition_spec, drop_units, generate_mask, image_read, mask_statistics,
    prepare_gt_and_filter, publish_json, read_json, repair_image, select_handling,
    sha256, test_seed,
)
from make_conditions import inventory
from study_io import disable_ultralytics_installs, local_runtime

CHUNK_SIZE = 20
WARMUP_IMAGES = 20
HANDLINGS = ('H0', 'H1', 'H2', 'H3', 'H4')


def append_runs(completed):
    """Reconcile completed pairs in one atomic update on the single-GPU runner."""
    if not completed:
        return
    path = HERE/'results'/'runs_multi.csv'
    rows = {}
    if path.exists():
        with path.open('r', encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(CSV_FIELDS):
                raise RuntimeError(f'Unexpected CSV header: {path}')
            for row in reader:
                if None in row or any(v is None for v in row.values()) or row['run_id'] in rows:
                    raise RuntimeError(f'Invalid or duplicate CSV row: {path}')
                rows[row['run_id']] = row
    count = len(rows)
    for summary, out in completed:
        row = {k: str(summary[k]) for k in CSV_FIELDS if k != 'output'}
        row['output'] = str(out)
        old = rows.setdefault(row['run_id'], row)
        if old != row:
            raise RuntimeError(f'Conflicting CSV run: {row["run_id"]}')
    if len(rows) == count:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.pending-' + uuid.uuid4().hex)
    with pending.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows.values())
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)


def configurations(args, manifest):
    assets = []
    for row in manifest['images']:
        stat = Path(row['source']).stat()
        assets.append(dict(file_name=row['file_name'], size=stat.st_size,
                           mtime_ns=stat.st_mtime_ns,
                           annotation_sha256=sha256(row['annotation'])))
    implementation = {name: sha256(HERE/name) for name in (
        'evaluate.py', 'evaluate_multi.py', 'defects.py', 'repairs_thesis.py',
        'metrics_thesis.py', 'selector.py', 'study_io.py', 'make_conditions.py',
    )}
    cohort = [dict(name=name, weights=str(path), weights_sha256=sha256(path))
              for name, path in args.models.items()]
    common = dict(
        schema=2, protocol='PROTOCOL Amendment 1 (2026-11-18)',
        protocol_sha256=sha256(HERE.parent/'PROTOCOL.md'),
        split=args.split, condition=args.condition, seed=args.seed, imgsz=args.imgsz,
        every=args.every,
        batch=1, warmup_images=WARMUP_IMAGES, inference_conf=.001,
        inference_nms_iou=.7, inference_max_det=3000, coco_maxDets=[1, 10, 100],
        implementation_sha256=implementation, manifest=manifest, assets=assets,
        engine='evaluate_multi', co_run_models=cohort, co_run_handlings=args.handlings,
        record_chunk_size=CHUNK_SIZE,
    )
    pairs = {}
    for model in cohort:
        for handling in args.handlings:
            name = model['name']
            out = args.out_root/name/args.condition/f's{args.seed}'/handling
            if out.resolve() != out:
                raise ValueError(f'Unexpected redirected output directory: {out}')
            config = dict(common, model_name=name, handling=handling, weights=model['weights'],
                          weights_sha256=model['weights_sha256'])
            serialized = json.dumps(config, sort_keys=True, ensure_ascii=False)
            config['run_id'] = hashlib.sha256(serialized.encode('utf-8')).hexdigest()
            publish_json(out/'config.json', config)
            pairs[name, handling] = out, config
    return pairs


def detector_runtime(version):
    local_runtime()
    import torch
    import torchvision

    cpu_nms = torchvision.ops.nms

    def nms_on_cpu(boxes, scores, iou_threshold):
        return cpu_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)

    torchvision.ops.nms = nms_on_cpu
    from ultralytics import YOLO
    disable_ultralytics_installs()
    if not torch.cuda.is_available() or '2070 SUPER' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Protocol timing requires RTX 2070 SUPER device 0')
    runtime = dict(device=torch.cuda.get_device_name(0), torch_threads=torch.get_num_threads(),
                   torch=torch.__version__, torchvision=torchvision.__version__,
                   ultralytics=version)
    return YOLO, torch.cuda.synchronize, runtime


def pipeline(row, args, spec, models, targets, synchronize):
    """Yield predictions and timings for one source image."""
    synchronize()
    pipeline_start = time.perf_counter()
    start = time.perf_counter()
    image = image_read(row['source'])
    read_ms = (time.perf_counter() - start) * 1000
    if image.shape[:2] != (row['height'], row['width']):
        raise ValueError(f'Image/header shape mismatch: {row["source"]}')
    start = time.perf_counter()
    mask, values, units = generate_mask(
        row['height'], row['width'], *spec,
        test_seed(row['file_name'], args.condition, args.seed),
    )
    supplied = mask
    if args.condition.endswith('_maskerr'):
        supplied = drop_units(mask, units, .1,
                              test_seed(row['file_name'], args.condition, args.seed, True))
    image = apply_defects(image, mask, values)
    generation_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    statistics = mask_statistics(supplied)
    common_end = time.perf_counter()
    statistics_ms = (common_end - start) * 1000
    common_wall_ms = (common_end - pipeline_start) * 1000
    common = dict(image_id=row['image_id'], file_name=row['file_name'], group=row['group'],
                  read_ms=read_ms, defect_generation_ms=generation_ms,
                  mask_statistics_ms=statistics_ms, mask_statistics=statistics,
                  true_pixels=int(mask.sum()), supplied_pixels=int(supplied.sum()),
                  generated_units=int(units.max()))
    del mask, values, units

    for handling in args.handlings:
        names = targets.get(handling)
        if not names:
            continue
        handling_start = time.perf_counter()
        chosen = handling
        selector_ms = 0.
        if handling == 'H4':
            start = time.perf_counter()
            chosen = select_handling(statistics)
            selector_ms = (time.perf_counter() - start) * 1000
            if chosen not in ('H0', 'H1', 'H3'):
                raise ValueError(f'H4 selected invalid handling {chosen}')
        repair_ms = repair_cpu_ms = 0.
        repaired = image
        if chosen != 'H0':
            start, cpu = time.perf_counter(), time.process_time()
            repaired, _ = repair_image(image, supplied, chosen)
            repair_cpu_ms = (time.process_time() - cpu) * 1000
            repair_ms = (time.perf_counter() - start) * 1000
        handling_wall_ms = (time.perf_counter() - handling_start) * 1000

        for name in names:
            model = models[name]
            start = time.perf_counter()
            result = model.predict(source=repaired, imgsz=args.imgsz, batch=1, device=0,
                                   conf=.001, iou=.7, max_det=3000, verbose=False,
                                   save=False)[0]
            synchronize()
            inference_ms = (time.perf_counter() - start) * 1000
            latency_ms = read_ms + repair_ms + inference_ms
            if handling == 'H4':
                latency_ms += statistics_ms + selector_ms
            boxes = result.boxes.data.cpu().numpy()
            predictions = [
                dict(image_id=row['image_id'], category_id=int(c) + 1,
                     bbox=[float(x1), float(y1), float(x2-x1), float(y2-y1)],
                     score=float(score))
                for x1, y1, x2, y2, score, c in boxes
            ]
            # Predictors retain their last input in these fields. Release it
            # before advancing so previous images do not accumulate across models.
            model.predictor.results = model.predictor.batch = model.predictor.dataset = None
            del result, boxes
            timing = dict(
                common, latency_ms=latency_ms,
                pipeline_wall_ms=common_wall_ms + handling_wall_ms + inference_ms,
                repair_wall_ms=repair_ms, repair_cpu_ms=repair_cpu_ms,
                inference_nms_ms=inference_ms, selector_ms=selector_ms,
                selected_handling=chosen,
            )
            yield (name, handling), dict(predictions=predictions, timing=timing)
        del repaired


def targets_for(keys):
    targets = {}
    for name, handling in keys:
        targets.setdefault(handling, []).append(name)
    return targets


def chunk_path(out, index):
    return out/'records'/f'chunk_{index:06}.json'


def finalize(out, config, chunks):
    predictions, timings = [], []
    for index, rows in enumerate(chunks):
        path = chunk_path(out, index)
        chunk = read_json(path)
        records = chunk['records']
        if chunk['run_id'] != config['run_id'] or len(records) != len(rows):
            raise RuntimeError(f'Chunk identity mismatch: {path}')
        for rec, row in zip(records, rows):
            timing = rec['timing']
            if (timing['image_id'], timing['file_name']) != (row['image_id'], row['file_name']):
                raise RuntimeError(f'Chunk image identity mismatch: {path}')
            predictions.extend(rec['predictions'])
            timings.append(timing)
    gt, filtered, audit = prepare_gt_and_filter(config['manifest'], predictions)
    scores = coco_evaluate(gt, filtered)[0]
    for name, data in (
        ('predictions', predictions), ('predictions_filtered', filtered),
        ('ground_truth', gt), ('ignore_filter_audit', audit), ('images', timings),
    ):
        publish_json(out/f'{name}.json', data)
    summary = {key: config[key] for key in (
        'run_id', 'warmup_images', 'handling', 'imgsz', 'batch', 'weights',
        'weights_sha256', 'split', 'condition', 'seed',
    )}
    summary.update(
        AP=scores['AP'], AP50=scores['AP50'], AP_small=scores['APs'],
        all_thesis_metrics=scores, metric_units='percent; differences in percentage points',
        latency_mean_ms=float(np.mean([t['latency_ms'] for t in timings])),
        measured_images=len(timings), runtime=read_json(out/'runtime.json'),
        latency_includes='source JPEG read/decode + live CPU repair + preprocessing/transfers/inference/CPU NMS; H4 also includes mask statistics/selection; CUDA synchronized',
        latency_excludes='synthetic corruption/mask generation; H0-H3 statistics for logging; model loading, warmup, metric filtering, prediction conversion/serialization; known-mask acquisition',
        pipeline_wall_note='Sum of per-pair wall segments including synthetic setup and statistics; excludes time spent on other pairs. No defective/repaired images cached on disk.',
        note='Single seed. Arithmetic mean of metrics over 401/502/603; do not pool seeds as independent images.',
    )
    for field, key in (
        ('latency_median_ms', 'latency_ms'), ('repair_wall_median_ms', 'repair_wall_ms'),
        ('repair_cpu_median_ms', 'repair_cpu_ms'), ('inference_nms_median_ms', 'inference_nms_ms'),
    ):
        summary[field] = float(np.median([t[key] for t in timings]))
    publish_json(out/'summary.json', summary)
    return summary


def run(args, log):
    version = importlib.metadata.version('ultralytics')
    if version != '8.4.135':
        raise RuntimeError('Expected ultralytics 8.4.135')
    rows = inventory([args.split])[args.split]
    # Amendment 3 timing pass: fixed systematic subset (every Nth image in sorted order). Claude, 2026-11-18.
    rows = rows[::args.every]
    manifest = dict(split=args.split, condition=args.condition, seed=args.seed, images=rows)
    pairs = configurations(args, manifest)
    completed, unfinished = [], {}
    for key, (out, config) in pairs.items():
        summary_path = out/'summary.json'
        if summary_path.is_file():
            summary = read_json(summary_path)
            if summary['run_id'] != config['run_id']:
                raise RuntimeError(f'Completed summary/config mismatch: {out}')
            completed.append((summary, out))
        else:
            unfinished[key] = (out, config)
    append_runs(completed)
    print(f'{len(completed)}/{len(pairs)} pairs already complete', file=log, flush=True)
    if not unfinished:
        return

    chunks = [rows[start:start + CHUNK_SIZE] for start in range(0, len(rows), CHUNK_SIZE)]
    pending = [[key for key, (out, _) in unfinished.items()
                if not chunk_path(out, index).is_file()] for index in range(len(chunks))]
    active = {key for keys in pending for key in keys}
    print(f'{sum(map(len, pending))} pair chunks pending', file=log, flush=True)
    if active:
        YOLO, synchronize, runtime = detector_runtime(version)
        for key, (out, _) in unfinished.items():
            if key in active:
                publish_json(out/'runtime.json', runtime)
        active_names = {name for name, _ in active}
        models = {name: YOLO(str(path)) for name, path in args.models.items()
                  if name in active_names}
        spec = condition_spec(args.condition)
        warmup_targets = {handling: list(models) for handling in args.handlings}
        for row in rows[:WARMUP_IMAGES]:
            for _ in pipeline(row, args, spec, models, warmup_targets, synchronize):
                pass
        print('Warm-up complete: 20 unrecorded images', file=log, flush=True)

        for index, (chunk, keys) in enumerate(zip(chunks, pending)):
            if not keys:
                continue
            records = {key: [] for key in keys}
            targets = targets_for(keys)
            for row in chunk:
                for key, rec in pipeline(row, args, spec, models, targets, synchronize):
                    records[key].append(rec)
            for key in keys:
                out, config = unfinished[key]
                publish_json(chunk_path(out, index),
                             dict(run_id=config['run_id'], records=records[key]))
            print(f'Chunk {index + 1}/{len(chunks)} saved for {len(keys)} pairs',
                  file=log, flush=True)
            del records
        del models

    for out, config in unfinished.values():
        print(f'Computing metrics for {out}', file=log, flush=True)
        summary = finalize(out, config, chunks)
        append_runs([(summary, out)])
        print(f'Complete: {out}', file=log, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('val', 'test-dev'), required=True)
    parser.add_argument('--condition', choices=CONDITIONS, required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--models', nargs='+', metavar='NAME=PATH', required=True)
    parser.add_argument('--handlings', nargs='+', choices=HANDLINGS, required=True)
    parser.add_argument('--imgsz', type=int, choices=(640, 960), default=960)
    parser.add_argument('--out-root', type=Path, required=True)
    parser.add_argument('--every', type=int, default=1, help='use every Nth image (timing pass, Amendment 3)')
    args = parser.parse_args()
    if len(set(args.handlings)) != len(args.handlings):
        parser.error('Handlings must be unique')
    if args.condition == 'clean' and args.handlings != ['H0']:
        parser.error('Clean requires H0 only')
    if 'H4' in args.handlings:
        from selector import RULE_AMENDMENT
        if RULE_AMENDMENT is None:
            raise NotImplementedError('H4 requires a dated val-only rule freeze')
    models = {}
    names = set()
    for entry in args.models:
        name, separator, raw_path = entry.partition('=')
        reserved = re.fullmatch(r'CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]', name, re.I)
        if not separator or not raw_path or not re.fullmatch(r'[A-Za-z0-9_-]+', name) or reserved:
            parser.error(f'Invalid NAME=PATH: {entry}')
        if name.casefold() in names:
            parser.error(f'Duplicate model name: {name}')
        path = Path(raw_path).resolve()
        if not path.is_file():
            parser.error(f'Missing weights: {path}')
        names.add(name.casefold())
        models[name] = path
    args.models = models
    args.out_root = args.out_root.resolve()
    allowed_root = HERE/'results_multi'
    if args.out_root == allowed_root or not args.out_root.is_relative_to(allowed_root):
        parser.error('Output must be a subdirectory of code/results_multi')
    log_dir = args.out_root/args.condition/f's{args.seed}'
    if log_dir.resolve() != log_dir:
        raise ValueError(f'Unexpected redirected log directory: {log_dir}')
    local_runtime()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir/f'progress_{time.time_ns()}.log'
    with log_path.open('x', encoding='utf-8') as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                run(args, log)
            except Exception:
                traceback.print_exc(file=log)
                raise SystemExit(f'Evaluation failed. See {log_path}') from None


if __name__ == '__main__':
    main()
