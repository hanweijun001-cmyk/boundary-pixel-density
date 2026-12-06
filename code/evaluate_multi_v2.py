"""Resumable VisDrone and SeaDronesSee evaluation for YOLO and RT-DETR."""
import argparse
from collections import Counter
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
from evaluate_multi import CHUNK_SIZE, HANDLINGS, WARMUP_IMAGES, chunk_path, targets_for
from make_conditions import inventory
from study_io import disable_ultralytics_installs, local_runtime

SDS_ROOT = HERE.parent/'sds'
SDS_GT = SDS_ROOT/'data'/'gt'/'test.json'
SDS_LIST = SDS_ROOT/'lists'/'test.txt'
SDS_GROUPS = HERE/'sds_test_groups.json'
SDS_CLASSES = ('swimmer', 'boat', 'jetski', 'life_saving_appliances', 'buoy')


def sds_inputs():
    """Verify the frozen split, retaining native COCO box areas."""
    inputs = {path: path.read_bytes() for path in (SDS_GT, SDS_LIST, SDS_GROUPS)}
    gt = json.loads(inputs[SDS_GT].decode('utf-8'))
    groups = json.loads(inputs[SDS_GROUPS].decode('utf-8'))
    files = sorted(inputs[SDS_LIST].decode('utf-8').splitlines())
    by_file = {im['file_name']: im for im in gt['images']}
    if (len(files) != 1780 or len(set(files)) != len(files) or
            len(by_file) != len(gt['images']) or set(files) != by_file.keys() or
            set(files) != groups.keys() or len(set(groups.values())) != 8):
        raise ValueError('SeaDronesSee test list, ground truth and video assignments differ')
    categories = {cat['id']: cat['name'] for cat in gt['categories']}
    if len(gt['categories']) != 5 or categories != dict(enumerate(SDS_CLASSES, 1)):
        raise ValueError(f'Unexpected SeaDronesSee COCO categories: {categories}')
    source_ids = {im['id'] for im in gt['images']}
    if len(source_ids) != len(files) or any(
        ann['image_id'] not in source_ids or ann['category_id'] not in categories or
        ann.get('iscrowd', 0) or ann.get('ignore', 0)
        for ann in gt['annotations']
    ):
        raise ValueError('Invalid SeaDronesSee image/category ID or unexpected ignore annotation')
    rows = []
    for name in files:
        if Path(name).name != name:
            raise ValueError(f'Expected a SeaDronesSee basename: {name}')
        im = by_file[name]
        rows.append(dict(file_name=name, source=str(SDS_ROOT/'data'/'images'/'test'/name),
                         source_id=im['id'], height=im['height'], width=im['width'],
                         group=groups[name]))
    hashes = {path.name: hashlib.sha256(data).hexdigest() for path, data in inputs.items()}
    return rows, gt, hashes


def sds_gt_and_audit(rows, predictions, gt):
    by_source = {row['source_id']: row['image_id'] for row in rows}
    annotations = [dict(ann, image_id=by_source[ann['image_id']])
                   for ann in gt['annotations'] if ann['image_id'] in by_source]
    images = [dict(id=row['image_id'], file_name=row['file_name'],
                   width=row['width'], height=row['height']) for row in rows]
    expected = set(range(1, len(SDS_CLASSES) + 1))
    image_ids = set(by_source.values())
    if any(p['category_id'] not in expected or p['image_id'] not in image_ids
           for p in predictions):
        raise ValueError('SeaDronesSee prediction category or image ID is out of range')
    gt_counts = Counter(ann['image_id'] for ann in annotations)
    pred_counts = Counter(p['image_id'] for p in predictions)
    audit = [dict(image_id=i, GT_before=gt_counts[i], GT_removed=0,
                  predictions_before=pred_counts[i], prediction_removed_indices=[],
                  prediction_removed_fractions=[]) for i in by_source.values()]
    return dict(gt, images=images, annotations=annotations), predictions, audit


def inference_fields(detector):
    if detector == 'rtdetr':
        return 'inference_postprocess_no_nms_ms', 'inference_postprocess_no_nms_median_ms'
    return 'inference_nms_ms', 'inference_nms_median_ms'


def append_runs(completed, path, detector):
    """Reconcile completed pairs in one atomic update on the single-GPU runner."""
    if not completed:
        return
    _, median_field = inference_fields(detector)
    fields = [median_field if f == 'inference_nms_median_ms' else f for f in CSV_FIELDS]
    rows = {}
    if path.exists():
        with path.open('r', encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != fields:
                raise RuntimeError(f'Unexpected CSV header: {path}')
            for row in reader:
                if None in row or any(v is None for v in row.values()) or row['run_id'] in rows:
                    raise RuntimeError(f'Invalid or duplicate CSV row: {path}')
                rows[row['run_id']] = row
    count = len(rows)
    for summary, out in completed:
        row = {k: str(summary[k]) for k in fields if k != 'output'}
        row['output'] = str(out)
        old = rows.setdefault(row['run_id'], row)
        if old != row:
            raise RuntimeError(f'Conflicting CSV run: {row["run_id"]}')
    if len(rows) == count:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.pending-' + uuid.uuid4().hex)
    with pending.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows.values())
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)


def configurations(args, manifest, dataset_hashes):
    assets = []
    for row in manifest['images']:
        stat = Path(row['source']).stat()
        asset = dict(file_name=row['file_name'], size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        if args.dataset == 'visdrone':
            asset['annotation_sha256'] = sha256(row['annotation'])
        assets.append(asset)
    implementation = {name: sha256(HERE/name) for name in (
        'evaluate.py', 'evaluate_multi.py', 'evaluate_multi_v2.py', 'defects.py', 'repairs_thesis.py',
        'metrics_thesis.py', 'selector.py', 'study_io.py', 'make_conditions.py',
    )}
    cohort = [dict(name=name, weights=str(path), weights_sha256=sha256(path))
              for name, path in args.models.items()]
    common = dict(
        schema=3, protocol='PROTOCOL.md Amendments 1-6',
        protocol_sha256=sha256(HERE.parent/'PROTOCOL.md'),
        split=args.split, condition=args.condition, seed=args.seed, imgsz=args.imgsz,
        dataset=args.dataset, detector=args.detector, dataset_sha256=dataset_hashes,
        every=args.every, limit=args.limit,
        batch=1, warmup_images=min(WARMUP_IMAGES, len(manifest['images'])), inference_conf=.001,
        inference_nms_iou=.7 if args.detector == 'yolo' else None,
        inference_max_det=3000, coco_maxDets=[1, 10, 100],
        implementation_sha256=implementation, manifest=manifest, assets=assets,
        engine='evaluate_multi_v2', co_run_models=cohort, co_run_handlings=args.handlings,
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


def detector_runtime(version, detector):
    local_runtime()
    import torch
    import torchvision

    cpu_nms = torchvision.ops.nms

    def nms_on_cpu(boxes, scores, iou_threshold):
        return cpu_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)

    # Claude 2026-11-22: torchvision is a CPU build. YOLO needs CPU NMS for real predictions; RT-DETR never
    # calls NMS on its outputs, but Ultralytics' AutoBackend.warmup() runs one NMS on CUDA, so patch both.
    torchvision.ops.nms = nms_on_cpu
    from ultralytics import RTDETR, YOLO
    disable_ultralytics_installs()
    if not torch.cuda.is_available() or '2070 SUPER' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Protocol timing requires RTX 2070 SUPER device 0')
    runtime = dict(device=torch.cuda.get_device_name(0), torch_threads=torch.get_num_threads(),
                   torch=torch.__version__, torchvision=torchvision.__version__,
                   ultralytics=version)
    return RTDETR if detector == 'rtdetr' else YOLO, torch.cuda.synchronize, runtime


def pipeline(row, args, spec, models, targets, synchronize):
    """Yield predictions and timings for one source image."""
    predict_options = {'iou': .7} if args.detector == 'yolo' else {}
    inference_field, _ = inference_fields(args.detector)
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
                                   conf=.001, max_det=3000, verbose=False,
                                   save=False, **predict_options)[0]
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
                selector_ms=selector_ms, selected_handling=chosen,
            )
            timing[inference_field] = inference_ms
            yield (name, handling), dict(predictions=predictions, timing=timing)
        del repaired


def finalize(out, config, chunks, sds_gt):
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
    if sds_gt is None:
        gt, filtered, audit = prepare_gt_and_filter(config['manifest'], predictions)
    else:
        gt, filtered, audit = sds_gt_and_audit(config['manifest']['images'], predictions, sds_gt)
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
    inference_field, inference_median = inference_fields(config['detector'])
    postprocess = 'CPU NMS' if config['detector'] == 'yolo' else 'RT-DETR postprocess (no NMS)'
    summary.update(
        AP=scores['AP'], AP50=scores['AP50'], AP_small=scores['APs'],
        all_thesis_metrics=scores, metric_units='percent; differences in percentage points',
        latency_mean_ms=float(np.mean([t['latency_ms'] for t in timings])),
        measured_images=len(timings), runtime=read_json(out/'runtime.json'),
        latency_includes=f'source JPEG read/decode + live CPU repair + preprocessing/transfers/inference/{postprocess}; H4 also includes mask statistics/selection; CUDA synchronized',
        latency_excludes='synthetic corruption/mask generation; H0-H3 statistics for logging; model loading, warmup, metric filtering, prediction conversion/serialization; known-mask acquisition',
        pipeline_wall_note='Sum of per-pair wall segments including synthetic setup and statistics; excludes time spent on other pairs. No defective/repaired images cached on disk.',
        note=('SeaDronesSee reduced design uses defect seed 401 only.' if sds_gt is not None else
              'Single seed. Arithmetic mean of metrics over 401/502/603; do not pool seeds as independent images.'),
    )
    for field, key in (
        ('latency_median_ms', 'latency_ms'), ('repair_wall_median_ms', 'repair_wall_ms'),
        ('repair_cpu_median_ms', 'repair_cpu_ms'), (inference_median, inference_field),
    ):
        summary[field] = float(np.median([t[key] for t in timings]))
    publish_json(out/'summary.json', summary)
    return summary


def run(args, log):
    version = importlib.metadata.version('ultralytics')
    if version != '8.4.135':
        raise RuntimeError('Expected ultralytics 8.4.135')
    if args.dataset == 'sds':
        rows, gt, dataset_hashes = sds_inputs()
    else:
        rows, gt, dataset_hashes = inventory([args.split])[args.split], None, {}
    # Amendment 3 timing pass: fixed systematic subset (every Nth image in sorted order). Claude, 2026-11-18.
    rows = rows[::args.every][:args.limit]
    if gt is not None:
        # Keep contiguous result IDs for the existing COCO bootstrap cache.
        rows = [dict(row, image_id=i) for i, row in enumerate(rows, 1)]
    manifest = dict(split=args.split, condition=args.condition, seed=args.seed, images=rows)
    pairs = configurations(args, manifest, dataset_hashes)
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
    append_runs(completed, args.runs_csv, args.detector)
    print(f'{len(completed)}/{len(pairs)} pairs already complete', file=log, flush=True)
    if not unfinished:
        return

    chunks = [rows[start:start + CHUNK_SIZE] for start in range(0, len(rows), CHUNK_SIZE)]
    pending = [[key for key, (out, _) in unfinished.items()
                if not chunk_path(out, index).is_file()] for index in range(len(chunks))]
    active = {key for keys in pending for key in keys}
    print(f'{sum(map(len, pending))} pair chunks pending', file=log, flush=True)
    if active:
        model_class, synchronize, runtime = detector_runtime(version, args.detector)
        for key, (out, _) in unfinished.items():
            if key in active:
                publish_json(out/'runtime.json', runtime)
        active_names = {name for name, _ in active}
        models = {name: model_class(str(path)) for name, path in args.models.items()
                  if name in active_names}
        if gt is not None:
            expected = dict(enumerate(SDS_CLASSES))
            for name, model in models.items():
                if model.names != expected:
                    raise ValueError(f'{name}: class indices/names {model.names} do not match {expected}')
        spec = condition_spec(args.condition)
        warmup_targets = {handling: list(models) for handling in args.handlings}
        for row in rows[:WARMUP_IMAGES]:
            for _ in pipeline(row, args, spec, models, warmup_targets, synchronize):
                pass
        print(f'Warm-up complete: {min(len(rows), WARMUP_IMAGES)} unrecorded images', file=log, flush=True)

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
        summary = finalize(out, config, chunks, gt)
        append_runs([(summary, out)], args.runs_csv, args.detector)
        print(f'Complete: {out}', file=log, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('visdrone', 'sds'), default='visdrone')
    parser.add_argument('--detector', choices=('yolo', 'rtdetr'), default='yolo')
    parser.add_argument('--split', choices=('val', 'test-dev', 'test'), required=True)
    parser.add_argument('--condition', choices=CONDITIONS, required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--models', nargs='+', metavar='NAME=PATH', required=True)
    parser.add_argument('--handlings', nargs='+', choices=HANDLINGS, required=True)
    parser.add_argument('--imgsz', type=int, choices=(640, 960), default=960)
    parser.add_argument('--out-root', type=Path, required=True)
    parser.add_argument('--runs-csv', type=Path, required=True)
    parser.add_argument('--every', type=int, default=1, help='use every Nth image (timing pass, Amendment 3)')
    parser.add_argument('--limit', type=int, help='maximum image count for smoke checks')
    args = parser.parse_args()
    if args.every < 1 or (args.limit is not None and args.limit < 1):
        parser.error('--every and --limit must be positive')
    if args.dataset == 'sds' and (args.split != 'test' or args.detector != 'yolo' or args.seed != 401):
        parser.error('SeaDronesSee uses --split test --detector yolo --seed 401')
    if args.dataset == 'visdrone' and args.split == 'test':
        parser.error('VisDrone uses --split val or test-dev')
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
    args.runs_csv = args.runs_csv.resolve()
    protected = (allowed_root/'test-dev', allowed_root/'timing', HERE/'results', HERE/'runs')
    if any(args.out_root.is_relative_to(path) or args.runs_csv.is_relative_to(path) for path in protected):
        parser.error('Use dedicated outputs outside the legacy results and training directories')
    if args.runs_csv.suffix.lower() != '.csv' or not args.runs_csv.is_relative_to(HERE):
        parser.error('--runs-csv must name a CSV inside the code directory')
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
