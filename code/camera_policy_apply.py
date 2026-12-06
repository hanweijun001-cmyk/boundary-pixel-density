"""Apply the frozen camera policy to the evaluated images in each defect run."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from math import fsum
import os

from bootstrap_gz import read_json
from cache_build import CONDITIONS, result_path
import camera_policy
from defects import condition_spec, drop_units, generate_mask, test_seed
from score_table import progress_log
from study_cfg import SEEDS, SKIP_PATH, T1
from study_io import HERE, write_json


def image_jobs(folder, condition, seed, limit):
    rows = read_json(folder / 'images.json')[:limit]
    if not rows:
        raise ValueError(f'No evaluated images: {folder}')
    sizes = {image['id']: image for image in read_json(folder / 'ground_truth.json')['images']}
    jobs = []
    for row in rows:
        image = sizes[row['image_id']]
        name = row['file_name']
        if image['file_name'] != name:
            raise ValueError(f'Image filename mismatch for ID {row["image_id"]}: {folder}')
        jobs.append((name, image['height'], image['width'], condition, seed))
    return jobs


def image_density(job):
    name, height, width, condition, seed = job
    mask, _, units = generate_mask(height, width, *condition_spec(condition),
                                   test_seed(name, condition, seed))
    supplied = mask
    if condition.endswith('_maskerr'):
        supplied = drop_units(mask, units, .1, test_seed(name, condition, seed, True))
    return camera_policy.boundary_density(supplied)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--limit', type=int, help='use the first N evaluated images per camera')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')

    os.chdir(HERE)
    output = SKIP_PATH
    if args.limit is not None:
        output = output.with_name(f'{output.stem}_limit{args.limit}.json')
    if output.exists():
        raise FileExistsError(output)

    entries = []
    with progress_log('camera_policy_apply') as log:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for condition in CONDITIONS:
                for seed in SEEDS:
                    folder = result_path(T1[0], condition, seed, 'H0')
                    jobs = image_jobs(folder, condition, seed, args.limit)
                    print(f'Computing {condition} s{seed}: {len(jobs)} images',
                          file=log, flush=True)
                    mean_density = fsum(pool.map(image_density, jobs)) / len(jobs)
                    handling = camera_policy.camera_handling(mean_density)
                    entries.append(dict(condition=condition, seed=seed, mean_density=mean_density,
                                        images=len(jobs), handling=handling))
                    print(f'{len(entries)}/{len(CONDITIONS) * len(SEEDS)} '
                          f'{condition} s{seed}: {mean_density:.8f} -> {handling}',
                          file=log, flush=True)
        write_json(output, dict(rule=camera_policy.RULE_AMENDMENT,
                                threshold=camera_policy.BOUNDARY_THRESHOLD, entries=entries))
        print(f'Wrote {output}', file=log, flush=True)


if __name__ == '__main__':
    main()
