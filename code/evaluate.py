"""Amendment 1: batch-one, in-memory defects/repair, resumable image records.
No defective test images are stored. Outputs remain under code/results.
"""
import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import os
import time
import uuid
from pathlib import Path
import numpy as np
from study_io import HERE, image_read, read_json
from defects import (CONDITIONS, SEEDS, condition_spec, test_seed,
                     generate_mask, apply_defects, drop_units)
from repairs_thesis import repair_image
from metrics_thesis import ignore_map, ignored, evaluate as coco_evaluate
from selector import mask_statistics, select_handling


def raw_rows(path):
    return [[float(x) for x in line.strip().rstrip(',').split(',')]
            for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def prepare_gt_and_filter(manifest, predictions):
    """Adapter to unchanged thesis category0 prefilter, including valid GT removal."""
    gt = dict(info={'description':'Thesis pinned VisDrone category0 prefilter + COCO bbox; not full official VisDrone evaluator'},
              images=[],annotations=[],categories=[dict(id=i,name=str(i)) for i in range(1,11)])
    by_image = {r['image_id']:[] for r in manifest['images']}
    for detection in predictions:
        by_image[detection['image_id']].append(detection)
    filtered,audit = [],[]
    aid = 0
    for row in manifest['images']:
        iid = row['image_id']
        gt['images'].append(dict(id=iid,file_name=row['file_name'],width=row['width'],height=row['height']))
        rows = raw_rows(row['annotation'])
        _,integral = ignore_map(rows,row['height'],row['width'])
        annotations = []
        for v in rows:
            x,y,w,h,score,cat = v[:6]
            if score > 0 and int(cat) in range(1,11):
                if w <= 0 or h <= 0:
                    raise ValueError(f'Invalid GT size in {row["annotation"]}')
                aid += 1
                annotations.append(dict(id=aid,image_id=iid,category_id=int(cat),bbox=[x,y,w,h],area=w*h,iscrowd=0))
        gt_bad,gt_fraction = ignored([v['bbox'] for v in annotations],integral)
        gt['annotations'].extend(v for v,bad in zip(annotations,gt_bad) if not bad)
        pred = by_image[iid]
        pred_bad,pred_fraction = ignored([v['bbox'] for v in pred],integral)
        filtered.extend(v for v,bad in zip(pred,pred_bad) if not bad)
        audit.append(dict(image_id=iid,GT_before=len(annotations),GT_removed=int(gt_bad.sum()),
                          predictions_before=len(pred),prediction_removed_indices=np.flatnonzero(pred_bad).tolist(),
                          prediction_removed_fractions=pred_fraction[pred_bad].tolist()))
    return gt,filtered,audit


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def publish_json(path, value):
    """Atomic completion marker. Never overwrite an existing experiment file.

    An interrupted .pending file is ignored on resume; complete target JSONs
    are published by a same-volume rename only after flush/fsync.
    """
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f'Resume artifact differs: {path}')
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    pending = path.with_name(path.name+'.pending-'+uuid.uuid4().hex)
    with pending.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        stream.flush()
        os.fsync(stream.fileno())
    os.rename(pending,path)  # Windows rename refuses an existing destination.


CSV_FIELDS = ('run_id','split','condition','seed','handling','imgsz','weights',
              'weights_sha256','AP','AP50','AP_small','latency_median_ms',
              'latency_mean_ms','repair_wall_median_ms','repair_cpu_median_ms',
              'inference_nms_median_ms','measured_images','output')


def append_run(summary, out):
    """Atomically update the named results/runs.csv, preserving previous rows.

    Run sequentially on the single timing GPU. If interrupted before the CSV
    replace, summary.json lets the next invocation reconcile this run's row.
    """
    path = HERE/'results'/'runs.csv'
    path.parent.mkdir(parents=True,exist_ok=True)
    row = {k:str(summary[k]) for k in CSV_FIELDS if k != 'output'}
    row['output'] = str(out)
    previous = []
    if path.exists():
        with path.open('r',encoding='utf-8',newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(CSV_FIELDS):
                raise RuntimeError(f'Unexpected CSV header: {path}')
            previous = list(reader)
        for old in previous:
            if None in old or any(v is None for v in old.values()):
                raise RuntimeError(f'Incomplete CSV row; inspect {path}')
            if old['run_id'] == row['run_id']:
                if old != row:
                    raise RuntimeError(f'Conflicting CSV run: {row["run_id"]}')
                return
    pending = path.with_name(path.name+'.pending-'+uuid.uuid4().hex)
    with pending.open('x',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(previous+[row])
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending,path)


def run(args, out, log):
    if importlib.metadata.version('ultralytics') != '8.4.135':
        raise RuntimeError('Expected ultralytics 8.4.135')
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    if args.handling == 'H4':
        from selector import RULE_AMENDMENT
        if RULE_AMENDMENT is None:
            raise NotImplementedError('H4 requires a dated val-only rule freeze')
    # Metadata only: original JPEG headers and raw annotations, no preview files.
    from make_conditions import inventory
    rows = inventory([args.split])[args.split]
    manifest = dict(split=args.split,condition=args.condition,seed=args.seed,images=rows)
    assets = [dict(file_name=r['file_name'],size=Path(r['source']).stat().st_size,
                   mtime_ns=Path(r['source']).stat().st_mtime_ns,
                   annotation_sha256=sha256(r['annotation'])) for r in rows]
    implementation = {n:sha256(HERE/n) for n in
                      ('evaluate.py','defects.py','repairs_thesis.py','metrics_thesis.py',
                       'selector.py','study_io.py','make_conditions.py')}
    config = dict(schema=2,protocol='PROTOCOL Amendment 1 (2026-11-18)',
        protocol_sha256=sha256(HERE.parent/'PROTOCOL.md'),
        weights=str(args.weights.resolve()),weights_sha256=sha256(args.weights),
        split=args.split,condition=args.condition,seed=args.seed,handling=args.handling,
        imgsz=args.imgsz,batch=1,warmup_images=20,inference_conf=.001,
        inference_nms_iou=.7,inference_max_det=3000,coco_maxDets=[1,10,100],
        implementation_sha256=implementation,manifest=manifest,assets=assets)
    run_id = hashlib.sha256(json.dumps(config,sort_keys=True,ensure_ascii=False).encode('utf-8')).hexdigest()
    config['run_id'] = run_id
    publish_json(out/'config.json',config)
    if (out/'summary.json').exists():
        summary = read_json(out/'summary.json')
        if summary['run_id'] != run_id:
            raise RuntimeError('Completed summary/config mismatch')
        append_run(summary,out)
        print('Already complete; runs.csv reconciled',file=log,flush=True)
        return

    records = {}
    for row in rows:
        path = out/'records'/f'{row["image_id"]:06}.json'
        if path.exists():
            rec = read_json(path)
            if rec['run_id'] != run_id or rec['timing']['image_id'] != row['image_id'] or rec['timing']['file_name'] != row['file_name']:
                raise RuntimeError(f'Record identity mismatch: {path}')
            records[row['image_id']] = rec
    pending = [row for row in rows if row['image_id'] not in records]
    print(f'Resume: {len(records)}/{len(rows)} images complete; {len(pending)} pending',file=log,flush=True)

    if pending:
        from study_io import local_runtime, disable_ultralytics_installs
        local_runtime()
        import torch
        import torchvision
        cpu_nms = torchvision.ops.nms
        def nms_on_cpu(boxes,scores,iou_threshold):
            return cpu_nms(boxes.cpu(),scores.cpu(),iou_threshold).to(boxes.device)
        torchvision.ops.nms = nms_on_cpu
        from ultralytics import YOLO
        disable_ultralytics_installs()
        if not torch.cuda.is_available() or '2070 SUPER' not in torch.cuda.get_device_name(0):
            raise RuntimeError('Protocol timing requires RTX 2070 SUPER device 0')
        runtime = dict(device=torch.cuda.get_device_name(0),torch_threads=torch.get_num_threads(),
            torch=torch.__version__,torchvision=torchvision.__version__,
            ultralytics=importlib.metadata.version('ultralytics'))
        publish_json(out/'runtime.json',runtime)
        model = YOLO(str(args.weights))
        morph,coverage = condition_spec(args.condition)

        def pipeline(row):
            torch.cuda.synchronize()
            pipeline_start = time.perf_counter()
            start = time.perf_counter()
            image = image_read(row['source'])
            read_ms = (time.perf_counter()-start)*1000
            if image.shape[:2] != (row['height'],row['width']):
                raise ValueError(f'Image/header shape mismatch: {row["source"]}')
            start = time.perf_counter()
            mask,values,units = generate_mask(row['height'],row['width'],morph,coverage,
                                               test_seed(row['file_name'],args.condition,args.seed))
            supplied = drop_units(mask,units,.1,test_seed(row['file_name'],args.condition,args.seed,True)) if args.condition.endswith('_maskerr') else mask
            image = apply_defects(image,mask,values)
            generation_ms = (time.perf_counter()-start)*1000
            start = time.perf_counter()
            statistics = mask_statistics(supplied)
            statistics_ms = (time.perf_counter()-start)*1000
            chosen = args.handling
            selector_ms = 0.
            if chosen == 'H4':
                start = time.perf_counter()
                chosen = select_handling(statistics)
                selector_ms = (time.perf_counter()-start)*1000
                if chosen not in ('H0','H1','H3'):
                    raise ValueError(f'H4 selected invalid handling {chosen}')
            repair_ms = repair_cpu_ms = 0.
            if chosen != 'H0':
                start,cpu = time.perf_counter(),time.process_time()
                image,_ = repair_image(image,supplied,chosen)
                repair_cpu_ms = (time.process_time()-cpu)*1000
                repair_ms = (time.perf_counter()-start)*1000
            start = time.perf_counter()
            result = model.predict(source=image,imgsz=args.imgsz,batch=1,device=0,
                conf=.001,iou=.7,max_det=3000,verbose=False,save=False)[0]
            torch.cuda.synchronize()
            inference_ms = (time.perf_counter()-start)*1000
            pipeline_wall_ms = (time.perf_counter()-pipeline_start)*1000
            # Known-mask protocol cost: read + CPU repair + inference/NMS.
            # Synthetic corruption is experiment setup. Statistics are logging
            # overhead for H0-H3, and an ONLINE part of handling for H4.
            latency_ms = read_ms+repair_ms+inference_ms
            if args.handling == 'H4':
                latency_ms += statistics_ms+selector_ms
            boxes = result.boxes.data.cpu().numpy()
            pred = [dict(image_id=row['image_id'],category_id=int(c)+1,
                bbox=[float(x1),float(y1),float(x2-x1),float(y2-y1)],score=float(score))
                for x1,y1,x2,y2,score,c in boxes]
            timing = dict(image_id=row['image_id'],file_name=row['file_name'],group=row['group'],
                latency_ms=latency_ms,pipeline_wall_ms=pipeline_wall_ms,read_ms=read_ms,
                defect_generation_ms=generation_ms,repair_wall_ms=repair_ms,repair_cpu_ms=repair_cpu_ms,
                inference_nms_ms=inference_ms,mask_statistics_ms=statistics_ms,selector_ms=selector_ms,
                selected_handling=chosen,mask_statistics=statistics,
                true_pixels=int(mask.sum()),supplied_pixels=int(supplied.sum()),generated_units=int(units.max()))
            return dict(run_id=run_id,predictions=pred,timing=timing)

        for row in rows[:20]:
            pipeline(row)
        print('Warm-up complete: 20 unrecorded images (also on resume)',file=log,flush=True)
        for j,row in enumerate(pending,1):
            rec = pipeline(row)
            publish_json(out/'records'/f'{row["image_id"]:06}.json',rec)
            records[row['image_id']] = rec
            if j % 20 == 0 or j == len(pending):
                print(f'inference complete {len(records)}/{len(rows)}',file=log,flush=True)
        del model

    predictions,timings = [],[]
    for row in rows:
        rec = records[row['image_id']]
        predictions.extend(rec['predictions'])
        timings.append(rec['timing'])
    gt,filtered,audit = prepare_gt_and_filter(manifest,predictions)
    scores,_ = coco_evaluate(gt,filtered)
    publish_json(out/'predictions.json',predictions)
    publish_json(out/'predictions_filtered.json',filtered)
    publish_json(out/'ground_truth.json',gt)
    publish_json(out/'ignore_filter_audit.json',audit)
    publish_json(out/'images.json',timings)
    summary = dict(run_id=run_id,AP=scores['AP'],AP50=scores['AP50'],AP_small=scores['APs'],
        all_thesis_metrics=scores,metric_units='percent; differences in percentage points',
        latency_median_ms=float(np.median([t['latency_ms'] for t in timings])),
        latency_mean_ms=float(np.mean([t['latency_ms'] for t in timings])),
        repair_wall_median_ms=float(np.median([t['repair_wall_ms'] for t in timings])),
        repair_cpu_median_ms=float(np.median([t['repair_cpu_ms'] for t in timings])),
        inference_nms_median_ms=float(np.median([t['inference_nms_ms'] for t in timings])),
        warmup_images=20,measured_images=len(rows),handling=args.handling,imgsz=args.imgsz,batch=1,
        weights=config['weights'],weights_sha256=config['weights_sha256'],
        split=args.split,condition=args.condition,seed=args.seed,runtime=read_json(out/'runtime.json'),
        latency_includes='source JPEG read/decode + live CPU repair + preprocessing/transfers/inference/CPU NMS; H4 also includes mask statistics/selection; CUDA synchronized',
        latency_excludes='synthetic corruption/mask generation; H0-H3 statistics for logging; model loading, warmup, metric filtering, prediction conversion/serialization; known-mask acquisition',
        pipeline_wall_note='images.json also stores pipeline_wall_ms including synthetic setup and statistics; no defective/repaired images cached on disk',
        note='Single seed. Arithmetic mean of metrics over 401/502/603; do not pool seeds as independent images.')
    publish_json(out/'summary.json',summary)
    append_run(summary,out)
    print('Metrics and timing saved; results/runs.csv updated',file=log,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights',type=Path)
    p.add_argument('--split',choices=('val','test-dev'),required=True)
    p.add_argument('--condition',choices=CONDITIONS,required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--handling',choices=('H0','H1','H2','H3','H4'),required=True)
    p.add_argument('--imgsz',type=int,choices=(640,960),default=960)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    out = a.output.resolve()
    results = (HERE/'results').resolve()
    if not out.is_relative_to(results) or out == results:
        raise ValueError('Evaluation output must be a subdirectory of code/results')
    out.mkdir(parents=True,exist_ok=True)
    # Unique session logs preserve earlier attempts and record resume progress.
    with (out/f'progress_{time.time_ns()}.log').open('x',encoding='utf-8') as log:
        with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            run(a,out,log)


if __name__ == '__main__':
    main()
