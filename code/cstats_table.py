"""Run the VisDrone comparisons from precomputed bootstrap score draws."""

import argparse
from functools import cache
import os
from pathlib import Path
import tempfile

import numpy as np

import bootstrap
from cache_build import require_summaries
import cstats
from score_table import preflight, progress_log, score_path, verified_draws
from study_cfg import CLUSTER_UNIT, STUDY, TABLE_OUTPUT as OUTPUT
from study_io import HERE, read_json, write_json


def read_arm(folder):
    path = score_path(folder)
    with np.load(path, allow_pickle=False) as table:
        scores, point = table['S'], table['point']
    if (scores.shape != (bootstrap.RESAMPLES, 3) or point.shape != (3,)
            or scores.dtype != np.float64 or point.dtype != np.float64):
        raise ValueError(f'Unexpected score table shape or dtype: {path}')
    latency = cstats.load_payload(folder)['latency']
    return scores, point, latency


def run_pairwise(a_paths, b_paths, groups, draws, group_index, read, out):
    reps, n_clusters = draws.shape
    n_pairs = len(a_paths)
    one = np.ones(len(groups), np.int64)

    pair_points = np.empty((n_pairs, 3))
    pair_latpoints = np.empty((n_pairs, 4))
    pair_samples = np.empty((reps, n_pairs, 3))
    pair_times = np.empty((reps, n_pairs, 4))
    for index, (pa, pb) in enumerate(zip(a_paths, b_paths)):
        sa, point_a, latency_a = read(pa)
        sb, point_b, latency_b = read(pb)
        pair_points[index] = point_a - point_b
        pair_latpoints[index] = bootstrap.latency_stat(latency_a, latency_b, one)
        pair_samples[:, index] = sa - sb
        for rep, counts in enumerate(draws):
            weights = counts[group_index]
            pair_times[rep, index] = bootstrap.latency_stat(latency_a, latency_b, weights)

    # Reduce the same contiguous (pairs, metrics) slices as cstats.run_pairwise.
    point = np.mean(pair_points, axis=0)
    latpoint = np.mean(pair_latpoints, axis=0)
    samples = np.array([np.mean(values, axis=0) for values in pair_samples])
    times = np.array([np.mean(values, axis=0) for values in pair_times])
    with (out / 'resamples.npz').open('xb') as stream:
        np.savez_compressed(stream, metric_differences=samples, latency_comparisons=times)
    write_json(out / 'summary.json', dict(
        resamples=reps, seed=bootstrap.BOOTSTRAP_SEED, clusters=n_clusters,
        images=len(groups), paired_seed_sets=n_pairs,
        A=[str(p) for p in a_paths], B=[str(p) for p in b_paths],
        direction='A minus B; latency ratios A/B; accuracy in percentage points',
        metrics=bootstrap.percentile(samples, point,
                                     ['AP_difference', 'AP_small_difference', 'AP50_difference']),
        latency=bootstrap.percentile(times, latpoint, ['median_ms_difference',
                  'median_latency_ratio', 'mean_ms_difference', 'mean_latency_ratio']),
        resampling=f'Uniform sampling of {CLUSTER_UNIT} with replacement; every image in each drawn cluster replicated; same draws for both arms and all seeds; arithmetic mean across matched seeds',
        undefined='Resamples without any valid GT for a metric are undefined, excluded from its percentile, and counted explicitly',
    ))


def compare_summaries(actual_path, expected_path):
    actual = dict(cstats.numeric_fields(read_json(actual_path)))
    expected = dict(cstats.numeric_fields(read_json(expected_path)))
    differences = sorted('.'.join(map(str, key))
                         for key in actual.keys() | expected.keys()
                         if key not in actual or key not in expected
                         or actual[key] != expected[key])
    if differences:
        raise ValueError(f'{expected_path}: differs in {", ".join(differences)}')


def compare_resamples(actual_path, expected_path):
    with np.load(actual_path, allow_pickle=False) as actual:
        with np.load(expected_path, allow_pickle=False) as expected:
            if set(actual.files) != set(expected.files):
                raise ValueError(f'{expected_path}: resample array names differ')
            differences = [key for key in actual.files
                           if not np.array_equal(actual[key], expected[key])]
            if differences:
                raise ValueError(f'{expected_path}: arrays differ in {", ".join(differences)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1, help='accepted for CLI compatibility')
    parser.add_argument('--parity', action='store_true')
    parser.add_argument('--parity-cstats', action='store_true')
    args = parser.parse_args()
    if (args.parity or args.parity_cstats) and STUDY != 'yolo':
        parser.error('--parity and --parity-cstats are only supported for UAV_STUDY=yolo')
    if args.workers < 1:
        parser.error('--workers must be positive')

    os.chdir(HERE)
    require_summaries(parser)
    specs = list(cstats.comparisons())
    with progress_log('cstats_table') as log:
        print('Checking all needed cache headers and draws', file=log, flush=True)
        _, groups, names = preflight(specs)
        draws, group_index = verified_draws(groups, names)
        # Keep score and latency arrays across comparisons, freeing each bulky
        # match payload immediately after extracting the latency.
        read = cache(read_arm)
        if args.parity or args.parity_cstats:
            name, a_paths, b_paths = next(spec for spec in specs if spec[0] == cstats.PARITY_NAME)
            expected = cstats.OUTPUT / name
            have_cstats = (expected / 'summary.json').is_file()
            if args.parity_cstats and not have_cstats:
                message = f'SKIP: Missing original cstats reference {expected / "summary.json"}'
                print(message, file=log, flush=True)
                print(message)
                if not args.parity:
                    return
            if args.parity and not cstats.REFERENCE.is_file():
                parser.exit(1, f'FAIL: Missing parity reference {cstats.REFERENCE}\n')
            OUTPUT.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=OUTPUT.resolve(), prefix=f'.{name}-') as work:
                staged = Path(work)
                print(f'Computing fresh {name}', file=log, flush=True)
                run_pairwise(a_paths, b_paths, groups, draws, group_index, read, staged)
                try:
                    if args.parity:
                        compare_summaries(staged / 'summary.json', cstats.REFERENCE)
                    if args.parity_cstats and have_cstats:
                        compare_summaries(staged / 'summary.json', expected / 'summary.json')
                        compare_resamples(staged / 'resamples.npz', expected / 'resamples.npz')
                except (FileNotFoundError, ValueError) as error:
                    parser.exit(1, f'FAIL: {name}: {error}\n')
                if not (OUTPUT / name).exists():
                    os.rename(staged, OUTPUT / name)
            if args.parity:
                print(f'PASS: {name} numeric fields match {cstats.REFERENCE} exactly')
            if args.parity_cstats and have_cstats:
                print(f'PASS: {name} numeric fields and resample arrays match {expected} exactly')
            return

        OUTPUT.mkdir(parents=True, exist_ok=True)
        for extension in ('csv', 'md'):
            table = OUTPUT / f'cstats_table.{extension}'
            if table.exists():
                raise FileExistsError(table)
        for name, a_paths, b_paths in specs:
            output = OUTPUT / name
            if (output / 'summary.json').is_file() and (output / 'resamples.npz').is_file():
                print(f'Reusing completed {output}', file=log, flush=True)
                continue
            if output.exists():
                raise FileExistsError(f'Incomplete output directory: {output}')
            print(f'Running {name}', file=log, flush=True)
            with tempfile.TemporaryDirectory(dir=OUTPUT.resolve(), prefix=f'.{name}-') as work:
                staged = Path(work)
                run_pairwise(a_paths, b_paths, groups, draws, group_index, read, staged)
                os.rename(staged, output)
            print(f'Completed {name}', file=log, flush=True)

        # The existing table writer resolves both input and output via OUTPUT.
        original_output = cstats.OUTPUT
        cstats.OUTPUT = OUTPUT
        try:
            cstats.write_comparison_table(specs)
        finally:
            cstats.OUTPUT = original_output


if __name__ == '__main__':
    main()
