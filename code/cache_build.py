"""Build one reusable COCO match cache per VisDrone test-dev result."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
from functools import cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile

import bootstrap_gz
from study_cfg import CACHE_ROOT, MODELS, ROOT, SEEDS, STUDY, T0, T1, TEST_DEV
from study_io import HERE

TASK_DIR = Path('F:/codex_tasks/2026-11-20_cstats')
FIXED = ('H0', 'H1', 'H3') if STUDY == 'rtdetr_adamw' else ('H0', 'H1', 'H2', 'H3')  # A14: no H2
HANDLINGS = FIXED + ('H4',)
CONDITIONS = (
    'dots_0.1', 'dots_1', 'col1_0.1', 'col1_1', 'col7_0.1', 'col7_1',
    'clu3_0.1', 'clu3_1', 'clu9_0.1', 'clu9_1', 'row3_1', 'mixed_1',
    'dots_1_maskerr', 'clu3_1_maskerr',
)


def result_path(model, condition, seed, handling):
    return TEST_DEV / model / condition / f's{seed}' / handling


def cache_path(folder):
    relative = folder.relative_to(TEST_DEV)
    return CACHE_ROOT / relative.with_name(relative.name + '.pkl.gz')


def result_folders():
    for model in MODELS:
        yield result_path(model, 'clean', 401, 'H0')
        for condition in CONDITIONS:
            for seed in SEEDS:
                for handling in HANDLINGS:
                    yield result_path(model, condition, seed, handling)


def require_summaries(parser):
    if STUDY == 'yolo':
        return
    missing = [folder / 'summary.json' for folder in result_folders()
               if not (folder / 'summary.json').is_file()]
    if missing:
        parser.error(f'{STUDY}: {len(missing)} required result summaries missing; '
                     f'first missing: {missing[0]}')


def progress_log(prefix):
    return tempfile.NamedTemporaryFile(
        mode='w', encoding='utf-8', newline='\n', dir=TASK_DIR,
        prefix=prefix + '_', suffix='.log', delete=False,
    )


@cache
def sds_groups():
    return bootstrap_gz.read_json(HERE / 'sds_test_groups.json')


def make_cache(folder):
    summary = bootstrap_gz.read_json(folder / 'summary.json')
    if STUDY == 'sds':
        import bootstrap_sds

        item = bootstrap_sds.metric_cache(folder, sds_groups())
    else:
        item = bootstrap_gz.bootstrap.metric_cache(folder)
    gt_json = json.dumps(item['gt'], sort_keys=True, separators=(',', ':'),
                         ensure_ascii=False, allow_nan=False)
    payload = {key: item[key] for key in ('cc', 'cc50', 'point', 'latency')}
    # AP50 shares several arrays with AP. Pickle preserves those references.
    arrays = {id(array): array for cache in (payload['cc'], payload['cc50'])
              for area in cache for category in area for array in category.values()}
    arrays.update({id(payload[key]): payload[key] for key in ('point', 'latency')})
    header = dict(
        gt_sha256=hashlib.sha256(gt_json.encode('utf-8')).hexdigest(),
        images=item['images'], groups=[row['group'] for row in item['timing']],
        seed=summary['seed'], imgsz=summary['imgsz'],
        array_bytes=sum(array.nbytes for array in arrays.values()),
    )
    return header, payload


def write_pickles(stream, header, payload):
    pickle.dump(header, stream, protocol=pickle.HIGHEST_PROTOCOL)
    pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)


def build(folder):
    destination = cache_path(folder)
    if destination.exists():
        return folder, 'skipped'
    header, payload = make_cache(folder)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.tmp',
                                     delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        with gzip.open(temp_path, 'wb', compresslevel=3) as stream:
            write_pickles(stream, header, payload)
        try:
            # Windows rename publishes the closed file atomically and fails
            # when the destination already exists.
            os.rename(temp_path, destination)
        except FileExistsError:
            return folder, 'already published'
    finally:
        temp_path.unlink(missing_ok=True)
    return folder, 'built'


def mem_check(folder):
    try:
        import psutil
    except ImportError:
        psutil = None
        import tracemalloc
        tracemalloc.start()

    try:
        with progress_log('cache_mem_check') as log:
            print(f'Building and serializing {folder}', file=log, flush=True)
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                header, payload = make_cache(folder)
                # Exercise the normal serialization and compression path, even
                # if this cache already exists. Gzip tell() counts pickle bytes.
                with open(os.devnull, 'wb') as sink:
                    with gzip.GzipFile(fileobj=sink, mode='wb', compresslevel=3) as stream:
                        write_pickles(stream, header, payload)
                        pickled_bytes = stream.tell()
        if psutil is None:
            peak_bytes = tracemalloc.get_traced_memory()[1]
            peak_label = 'Peak traced allocations (tracemalloc, RSS unavailable)'
        else:
            peak_bytes = psutil.Process().memory_info().peak_wset
            peak_label = 'Peak RSS (psutil, Windows peak working set)'
    finally:
        if psutil is None:
            tracemalloc.stop()

    print(f'{folder}: {pickled_bytes:,} pickled bytes ({pickled_bytes / 2**20:.1f} MiB)')
    print(f'{peak_label}: {peak_bytes:,} bytes ({peak_bytes / 2**20:.1f} MiB)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--mem-check', action='store_true',
                        help='measure one fresh T0s42 clean s401 H0 cache build')
    parser.add_argument('--dry-run', action='store_true',
                        help='list required result folders without starting any builds')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')

    os.chdir(HERE)
    if args.dry_run:
        for folder in result_folders():
            print(folder)
        return
    require_summaries(parser)
    if args.mem_check:
        mem_check(result_path(T0[0], 'clean', 401, 'H0'))
        return
    folders = list(result_folders())
    with progress_log('cache_build') as log:
        print(f'{len(folders)} folders, {args.workers} workers', file=log, flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(build, folder): folder for folder in folders}
            failures = []
            for index, job in enumerate(as_completed(jobs), 1):
                folder = jobs[job]
                try:
                    _, status = job.result()
                except Exception as error:
                    failures.append(folder)
                    status = f'{type(error).__name__}: {error}'
                print(f'{index}/{len(folders)} {folder}: {status}', file=log, flush=True)
        if failures:
            raise RuntimeError(f'{len(failures)} cache builds failed. See {log.name}')


if __name__ == '__main__':
    main()
