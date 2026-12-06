"""Paired sequence-prefix bootstrap: 2,000 resamples, seed 20261117.
Inputs are evaluate.py result directories (one or matched seed lists).
AP is recomputed from thesis per-image COCO match caches, never averaged
from per-image AP. All images in a resampled prefix are retained together.
"""
import argparse
import contextlib
import copy
from pathlib import Path
import numpy as np
from metrics_thesis import evaluate, cache, cached_ap
from study_io import HERE, read_json, write_json

RESAMPLES = 2000
BOOTSTRAP_SEED = 20261117


def metric_cache(folder):
    gt = read_json(folder/'ground_truth.json')
    pred = read_json(folder/'predictions_filtered.json')
    timing = read_json(folder/'images.json')
    images = sorted(gt['images'],key=lambda x:x['id'])
    if [x['id'] for x in images] != list(range(1,len(images)+1)):
        raise ValueError('Image IDs must be contiguous 1..N for the thesis cache adapter')
    if [x['image_id'] for x in timing] != [x['id'] for x in images]:
        raise ValueError('Timing/image order mismatch')
    for im,t in zip(images,timing):
        if im['file_name'] != t['file_name'] or t['group'] != im['file_name'].split('_')[0]:
            raise ValueError('Pairing filename or sequence-prefix mismatch')
    met,ev = evaluate(gt,pred)
    cc = cache(ev)
    # Reuse the unchanged thesis cached_ap for AP50 by supplying threshold
    # .50 as all ten identical IoU rows; only the all-area cache is needed.
    cc50 = [[dict(c,tp=np.repeat(c['tp'][:1],10,axis=0),
                       ignore=np.repeat(c['ignore'][:1],10,axis=0)) for c in cc[0]]]
    weights = np.ones(len(images),np.int64)
    got = np.r_[cached_ap(cc,weights),cached_ap(cc50,weights)]
    expected = [met['AP'],met['APs'],met['AP50']]
    if not np.allclose(got,expected,atol=1e-9,equal_nan=True):
        raise RuntimeError(f'Thesis cache parity failed: {got} versus {expected}')
    return dict(gt=gt,images=images,timing=timing,cc=cc,cc50=cc50,
                latency=np.array([r['latency_ms'] for r in timing]), point=got)


def score(item,weights):
    return np.r_[cached_ap(item['cc'],weights),cached_ap(item['cc50'],weights)]


def latency_stat(a,b,weights):
    ids = np.repeat(np.arange(len(weights)),weights)
    ma,mb = float(np.median(a[ids])),float(np.median(b[ids]))
    aa,bb = float(np.mean(a[ids])),float(np.mean(b[ids]))
    return np.array([ma-mb,ma/mb,aa-bb,aa/bb])


def percentile(samples,point,names):
    out = {}
    for j,name in enumerate(names):
        values = samples[:,j]
        finite = values[np.isfinite(values)]
        out[name] = dict(point=float(point[j]) if np.isfinite(point[j]) else None,
                         low95=float(np.percentile(finite,2.5)) if len(finite) else None,
                         high95=float(np.percentile(finite,97.5)) if len(finite) else None,
                         finite_resamples=len(finite), undefined_resamples=RESAMPLES-len(finite))
    return out


def bootstrap(a_paths,b_paths,out,log):
    if len(a_paths) != len(b_paths) or not a_paths:
        raise ValueError('Pass matched nonempty seed lists')
    aa,bb = [],[]
    for pa,pb in zip(a_paths,b_paths):
        a,b = metric_cache(pa),metric_cache(pb)
        if a['gt'] != b['gt']:
            raise ValueError('A/B ground truth differs; image pairing is invalid')
        if aa and a['images'] != aa[0]['images']:
            raise ValueError('All seed sets must use the same images')
        sa,sb = read_json(pa/'summary.json'),read_json(pb/'summary.json')
        if sa['seed'] != sb['seed'] or sa['imgsz'] != sb['imgsz']:
            raise ValueError('Pair matched defect seeds and inference sizes')
        aa.append(a);bb.append(b)
        print(f'cached {pa} and {pb}; unweighted parity passed',file=log,flush=True)
    groups = [im['file_name'].split('_')[0] for im in aa[0]['images']]
    names = sorted(set(groups))
    group_index = np.array([names.index(g) for g in groups])
    if len(names) < 2:
        raise ValueError('Need at least two sequence-prefix clusters')
    one = np.ones(len(groups),np.int64)
    point = np.mean([a['point']-b['point'] for a,b in zip(aa,bb)],axis=0)
    latpoint = np.mean([latency_stat(a['latency'],b['latency'],one) for a,b in zip(aa,bb)],axis=0)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.empty((RESAMPLES,3))
    times = np.empty((RESAMPLES,4))
    for rep in range(RESAMPLES):
        chosen = rng.integers(len(names),size=len(names))
        weights = np.bincount(chosen,minlength=len(names))[group_index]
        samples[rep] = np.mean([score(a,weights)-score(b,weights) for a,b in zip(aa,bb)],axis=0)
        times[rep] = np.mean([latency_stat(a['latency'],b['latency'],weights) for a,b in zip(aa,bb)],axis=0)
        if (rep+1) % 20 == 0:
            print(f'bootstrap {rep+1}/{RESAMPLES}',file=log,flush=True)
    with (out/'resamples.npz').open('xb') as f:
        np.savez_compressed(f,metric_differences=samples,latency_comparisons=times)
    write_json(out/'summary.json',dict(resamples=RESAMPLES,seed=BOOTSTRAP_SEED,clusters=len(names),
        images=len(groups),paired_seed_sets=len(aa),A=[str(p) for p in a_paths],B=[str(p) for p in b_paths],
        direction='A minus B; latency ratios A/B; accuracy in percentage points',
        metrics=percentile(samples,point,['AP_difference','AP_small_difference','AP50_difference']),
        latency=percentile(times,latpoint,['median_ms_difference','median_latency_ratio','mean_ms_difference','mean_latency_ratio']),
        resampling='Uniform sampling of sequence prefixes with replacement; every image in each drawn cluster replicated; same draws for both arms and all seeds; arithmetic mean across matched seeds',
        undefined='Resamples without any valid GT for a metric are undefined, excluded from its percentile, and counted explicitly'))


def selftest():
    """Synthetic tied-score/duplicate-image check against explicit COCO re-evaluation."""
    gt = dict(info={},images=[dict(id=i,file_name=f'{i}_a.jpg',width=100,height=100) for i in (1,2,3)],
              categories=[dict(id=1,name='one')],annotations=[
                  dict(id=i,image_id=i,category_id=1,bbox=[10,10,10,10],area=100,iscrowd=0) for i in (1,2)])
    pred = [dict(image_id=i,category_id=1,bbox=box,score=.9)
            for i,box in [(1,[10,10,10,10]),(1,[50,50,10,10]),(2,[50,50,10,10]),(2,[10,10,10,10])]]
    _,ev = evaluate(gt,pred)
    cc = cache(ev)
    for counts in ([1,1,1],[2,1,0],[0,3,1],[1,2,2],[3,3,3]):
        gg = dict(gt,images=[],annotations=[])
        pp = []
        for im,count in zip(gt['images'],counts):
            for _ in range(count):
                iid = len(gg['images'])+1
                gg['images'].append(dict(im,id=iid))
                for ann in gt['annotations']:
                    if ann['image_id'] == im['id']:
                        gg['annotations'].append(dict(ann,id=len(gg['annotations'])+1,image_id=iid))
                pp.extend(dict(p,image_id=iid) for p in pred if p['image_id']==im['id'])
        met,_ = evaluate(gg,pp)
        assert np.allclose(cached_ap(cc,np.array(counts)),[met['AP'],met['APs']],atol=1e-9)
    print('PASS: generalized thesis cache equals explicit replicated-image COCO evaluation with tied scores')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a',nargs='+',type=Path)
    p.add_argument('--b',nargs='+',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--selftest',action='store_true')
    args = p.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.a or not args.b or not args.output:
        p.error('--a, --b and --output are required without --selftest')
    out = args.output.resolve()
    if not out.is_relative_to(HERE):
        raise ValueError('Bootstrap output must stay in code workdir')
    out.mkdir(parents=True,exist_ok=False)
    with (out/'progress.log').open('x',encoding='utf-8') as log:
        with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            bootstrap(args.a,args.b,out,log)


if __name__ == '__main__':
    main()
