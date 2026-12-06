"""Precompute paired-bootstrap score draws for each needed VisDrone cache."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import tempfile

import numpy as np

import bootstrap
from cache_build import CACHE_ROOT, cache_path, require_summaries
import cstats
import fast_ap
import fast_ap2
from study_cfg import SCORE_ROOT, STUDY
from study_io import HERE

DRAWS_PATH = SCORE_ROOT / '_draws.npz'
TASK_DIR = Path('F:/codex_tasks/2026-11-21_fastboot')


def progress_log(prefix):
    return tempfile.NamedTemporaryFile(
        mode='w', encoding='utf-8', newline='\n', dir=TASK_DIR,
        prefix=prefix + '_', suffix='.log', delete=False,
    )


def score_path(folder):
    relative = cache_path(folder).relative_to(CACHE_ROOT)
    return SCORE_ROOT / relative.with_suffix('').with_suffix('.npz')


def preflight(specs):
    """Validate each header once and retain the original pairing checks."""
    folders = dict.fromkeys(folder for _, a_paths, b_paths in specs
                            for paths in (a_paths, b_paths) for folder in paths)
    headers = {}
    groups = names = images = None
    for folder in folders:
        header = cstats.read_header(folder)
        cache_groups = header.pop('groups')
        cache_names = sorted(set(cache_groups))
        if groups is None:
            groups, names, images = cache_groups, cache_names, header['images']
        if cache_names != names or cache_groups != groups:
            raise ValueError(f'Cluster names or ordered groups differ: {cache_path(folder)}')
        if header['images'] == images:
            header['images'] = images
        headers[folder] = header

    if names is None or len(names) < 2:
        if STUDY == 'sds':
            raise ValueError('Need at least two video clusters')
        raise ValueError('Need at least two sequence-prefix clusters')
    for name, a_paths, b_paths in specs:
        if not a_paths or len(a_paths) != len(b_paths):
            raise ValueError(f'{name}: pass matched nonempty seed lists')
        pair_images = headers[a_paths[0]]['images']
        for pa, pb in zip(a_paths, b_paths):
            a, b = headers[pa], headers[pb]
            if a['images'] != pair_images or b['images'] != pair_images:
                raise ValueError(f'{name}: image mismatch for {pa} and {pb}')
            if a['gt_sha256'] != b['gt_sha256']:
                raise ValueError(f'A/B ground truth differs: {pa} and {pb}')
            if (a['seed'], a['imgsz']) != (b['seed'], b['imgsz']):
                raise ValueError(f'Pair matched defect seeds and inference sizes: {pa} and {pb}')
    return folders, groups, names


def write_npz_once(destination, **arrays):
    """Publish a closed archive atomically on Windows."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.tmp',
                                     delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **arrays)
        try:
            os.rename(temporary, destination)
        except FileExistsError:
            return False
    finally:
        temporary.unlink(missing_ok=True)
    return True


def verified_draws(groups, names, *, create=False):
    rng = np.random.default_rng(bootstrap.BOOTSTRAP_SEED)
    draws = np.empty((bootstrap.RESAMPLES, len(names)), np.int64)
    for rep in range(bootstrap.RESAMPLES):
        chosen = rng.integers(len(names), size=len(names))
        draws[rep] = np.bincount(chosen, minlength=len(names))

    if create and not DRAWS_PATH.exists():
        write_npz_once(DRAWS_PATH, draws=draws, groups=groups, names=names)

    with np.load(DRAWS_PATH, allow_pickle=False) as stored:
        counts = stored['draws']
        if (counts.dtype != draws.dtype or not np.array_equal(counts, draws)
                or not np.array_equal(stored['groups'], groups)
                or not np.array_equal(stored['names'], names)):
            raise ValueError(f'Cluster layout or regenerated draws differ: {DRAWS_PATH}')
    group_index = np.array([names.index(group) for group in groups])
    return draws, group_index


def build_score(folder, draws, group_index, engine='v1'):
    destination = score_path(folder)
    if destination.is_file():
        return 'skipped'
    item = cstats.load_payload(folder)
    if engine == 'v2':
        scores = fast_ap2.score_all(item, draws[:, group_index])
    else:
        scores = np.empty((bootstrap.RESAMPLES, 3), np.float64)
        for rep, counts in enumerate(draws):
            scores[rep] = bootstrap.score(item, counts[group_index])
    return 'built' if write_npz_once(destination, S=scores, point=item['point']) else 'already published'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--engine', choices=('v1', 'v2'), default='v1')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')

    os.chdir(HERE)
    require_summaries(parser)
    with progress_log('score_table') as log:
        print('Checking all needed cache headers', file=log, flush=True)
        folders, groups, names = preflight(list(cstats.comparisons()))
        if not DRAWS_PATH.exists() and any(score_path(folder).exists() for folder in folders):
            raise FileNotFoundError(f'Existing score files require their original {DRAWS_PATH}')
        draws, group_index = verified_draws(groups, names, create=True)
        pending = [folder for folder in folders if not score_path(folder).is_file()]
        # Claude 2026-11-21: clean folders first, so the C4_clean parity check can run early.
        pending.sort(key=lambda folder: 'clean' not in Path(folder).parts)
        print(f'{len(folders)} caches, {len(groups)} images, {len(names)} clusters, '
              f'{len(pending)} pending, {args.workers} workers', file=log, flush=True)
        if not pending:
            return
        with ProcessPoolExecutor(max_workers=args.workers, initializer=fast_ap.install) as pool:
            jobs = {pool.submit(build_score, folder, draws, group_index, args.engine): folder
                    for folder in pending}
            failures = 0
            for index, job in enumerate(as_completed(jobs), 1):
                try:
                    status = job.result()
                except Exception as error:
                    failures += 1
                    status = f'{type(error).__name__}: {error}'
                print(f'{index}/{len(pending)} {cache_path(jobs[job])}: {status}',
                      file=log, flush=True)
        if failures:
            raise RuntimeError(f'{failures} score builds failed. See {log.name}')


if __name__ == '__main__':
    main()
