"""Run the VisDrone C1–C6 and mask-error comparisons from match caches."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import os
from pathlib import Path
import pickle
import tempfile

from cache_build import (
    CONDITIONS, FIXED, MODELS, ROOT, SEEDS, T0, T1, cache_path, progress_log,
    result_path,
)
import numpy as np
import bootstrap
from study_cfg import CLUSTER_UNIT, OUTPUT, STUDY
from study_io import HERE, read_json, write_json

PARITY_NAME = 'C4_clean'
REFERENCE = ROOT / 'bootstrap' / 'C4_clean_reference' / 'summary.json'


def comparisons():
    def paths(models, conditions, handling, seeds):
        return [result_path(model, condition, seed, handling)
                for condition in conditions for model in models for seed in seeds]

    def comparison(name, models_a, models_b, conds_a, conds_b, ha, hb, seeds=SEEDS):
        return (name, paths(models_a, conds_a, ha, seeds),
                paths(models_b, conds_b, hb, seeds))

    for condition in ('dots_0.1', 'dots_1'):
        yield comparison(f'C1_{condition}', T0, T0, [condition], [condition], 'H1', 'H3')

    for condition in CONDITIONS:
        only = [condition]
        for handling in FIXED[1:]:
            yield comparison(f'C2_{condition}_vs_{handling}', T1, T0, only, only,
                             'H0', handling)
        yield comparison(f'C3_{condition}', T1, T1, only, only, 'H1', 'H0')
        yield comparison(f'C3b_{condition}', T1, T0, only, only, 'H1', 'H1')

    yield comparison('C4_clean', T1, T0, ['clean'], ['clean'], 'H0', 'H0', (401,))

    for condition in CONDITIONS:
        for handling in FIXED:
            yield comparison(f'C6_{condition}_vs_{handling}', MODELS, MODELS,
                             [condition], [condition], 'H4', handling)
    for handling in FIXED:
        yield comparison(f'C6_pooled_vs_{handling}', MODELS, MODELS,
                         CONDITIONS, CONDITIONS, 'H4', handling)

    for base in ('dots_1', 'clu3_1'):
        for arm, models in (('T0', T0), ('T1', T1)):
            for handling in FIXED[1:]:
                yield comparison(f'MaskErr_{arm}_{handling}_{base}', models, models,
                                 [base + '_maskerr'], [base], handling, handling)


def read_header(folder):
    with gzip.open(cache_path(folder), 'rb') as stream:
        return pickle.load(stream)


def load_payload(folder):
    with gzip.open(cache_path(folder), 'rb') as stream:
        pickle.load(stream)  # Skip the validated header.
        return pickle.load(stream)


def run_comparison(comparison):
    name, a_paths, b_paths = comparison
    if not a_paths or len(a_paths) != len(b_paths):
        raise ValueError('Pass matched nonempty seed lists')
    output = OUTPUT / name
    with progress_log(name) as log:
        if (output / 'summary.json').is_file() and (output / 'resamples.npz').is_file():
            print(f'Reusing completed {output}', file=log, flush=True)
            return
        if output.exists():
            raise FileExistsError(f'Incomplete output directory: {output}')

        # Preflight only the headers. Retain one shared image list and drop the
        # rest of the per-folder metadata before reading any match arrays.
        array_bytes = largest_pair = 0
        images = None
        for pa, pb in zip(a_paths, b_paths):
            a, b = read_header(pa), read_header(pb)
            if a['gt_sha256'] != b['gt_sha256']:
                raise ValueError(f'A/B ground truth differs: {pa} and {pb}')
            if images is None:
                images, groups = a['images'], a['groups']
            for folder, header in ((pa, a), (pb, b)):
                if header['images'] != images or header['groups'] != groups:
                    raise ValueError(f'Image or sequence-prefix mismatch: {folder}')
                array_bytes += header['array_bytes']
            largest_pair = max(largest_pair, a['array_bytes'] + b['array_bytes'])
            if (a['seed'], a['imgsz']) != (b['seed'], b['imgsz']):
                raise ValueError(f'Pair matched defect seeds and inference sizes: {pa} and {pb}')
        del a, b, header, images
        reps = bootstrap.RESAMPLES
        draw_bytes = (reps * len(set(groups)) + 7 * (reps + 1) * len(a_paths)) * 8
        retained_bytes = largest_pair + draw_bytes
        print(f'{name}: {2 * len(a_paths)} caches, {array_bytes / 2**30:.2f} GiB '
              f'total arrays, {retained_bytes / 2**20:.1f} MiB estimated peak retained arrays '
              'and draw buffers, plus Python objects and scoring scratch space',
              file=log, flush=True)

        with tempfile.TemporaryDirectory(dir=OUTPUT.resolve(), prefix=f'.{name}-') as work:
            staged = Path(work)
            run_pairwise(a_paths, b_paths, groups, staged, log)
            os.rename(staged, output)


def run_pairwise(a_paths, b_paths, groups, out, log):
    """Transpose the original loops so only one matched pair is loaded at once."""
    names = sorted(set(groups))
    group_index = np.array([names.index(g) for g in groups])
    if len(names) < 2:
        if STUDY == 'sds':
            raise ValueError('Need at least two video clusters')
        raise ValueError('Need at least two sequence-prefix clusters')

    n_pairs = len(a_paths)
    reps = bootstrap.RESAMPLES
    rng = np.random.default_rng(bootstrap.BOOTSTRAP_SEED)
    one = np.ones(len(groups), np.int64)
    draws = np.empty((reps, len(names)), np.int64)
    for rep in range(reps):
        chosen = rng.integers(len(names), size=len(names))
        draws[rep] = np.bincount(chosen, minlength=len(names))

    pair_points = np.empty((n_pairs, 3))
    pair_latpoints = np.empty((n_pairs, 4))
    pair_samples = np.empty((reps, n_pairs, 3))
    pair_times = np.empty((reps, n_pairs, 4))
    for index, (pa, pb) in enumerate(zip(a_paths, b_paths)):
        a, b = load_payload(pa), load_payload(pb)
        print(f'Loaded pair {index + 1}/{n_pairs}: {pa} and {pb}', file=log, flush=True)
        pair_points[index] = a['point'] - b['point']
        pair_latpoints[index] = bootstrap.latency_stat(a['latency'], b['latency'], one)
        for rep, counts in enumerate(draws):
            weights = counts[group_index]
            pair_samples[rep, index] = bootstrap.score(a, weights) - bootstrap.score(b, weights)
            pair_times[rep, index] = bootstrap.latency_stat(a['latency'], b['latency'], weights)
            if (rep + 1) % 20 == 0:
                print(f'Pair {index + 1}/{n_pairs}, bootstrap {rep + 1}/{reps}',
                      file=log, flush=True)
        del a, b

    # Each draw is a contiguous float64 (pairs, metrics) slice. This matches
    # the array NumPy builds from the original list before reducing axis 0.
    point = np.mean(pair_points, axis=0)
    latpoint = np.mean(pair_latpoints, axis=0)
    samples = np.array([np.mean(values, axis=0) for values in pair_samples])
    times = np.array([np.mean(values, axis=0) for values in pair_times])
    with (out / 'resamples.npz').open('xb') as stream:
        np.savez_compressed(stream, metric_differences=samples, latency_comparisons=times)
    write_json(out / 'summary.json', dict(
        resamples=reps, seed=bootstrap.BOOTSTRAP_SEED, clusters=len(names),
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


def write_tables(stem, columns, rows):
    with (OUTPUT / f'{stem}.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(columns)
        writer.writerows(rows)
    with (OUTPUT / f'{stem}.md').open('x', encoding='utf-8', newline='\n') as stream:
        for row in (columns, ['---'] * len(columns), *rows):
            cells = [str(value).replace('|', '&#124;') for value in row]
            print('| ' + ' | '.join(cells) + ' |', file=stream)


def describe(paths):
    unique = lambda values: ', '.join(dict.fromkeys(values))
    return ' / '.join(unique(path.parts[index] for path in paths) for index in range(2, 6))


def format_ci(result):
    def number(value):
        return 'NA' if value is None else f'{value:.6f}'

    return f"{number(result['point'])} [{number(result['low95'])}, {number(result['high95'])}]"


def write_comparison_table(specs, stem='cstats_table'):
    columns = ('name', 'A', 'B', 'n pairs', 'AP_small diff [95% CI]',
               'AP diff [95% CI]', 'AP50 diff [95% CI]')
    rows = []
    for name, a_paths, b_paths in specs:
        summary = read_json(OUTPUT / name / 'summary.json')
        metrics = summary['metrics']
        rows.append([name, describe(a_paths), describe(b_paths), summary['paired_seed_sets'],
                     *(format_ci(metrics[key]) for key in
                       ('AP_small_difference', 'AP_difference', 'AP50_difference'))])
    write_tables(stem, columns, rows)


def numeric_fields(value, path=()):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from numeric_fields(child, (*path, key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from numeric_fields(child, (*path, index))
    elif value is None or type(value) in (int, float):
        yield path, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--parity', action='store_true')
    args = parser.parse_args()
    if args.parity and STUDY != 'yolo':
        parser.error('--parity is only supported for UAV_STUDY=yolo')
    if args.workers < 1:
        parser.error('--workers must be positive')

    os.chdir(HERE)
    specs = list(comparisons())
    if args.parity:
        try:
            expected = dict(numeric_fields(read_json(REFERENCE)))
        except FileNotFoundError:
            parser.exit(1, f'FAIL: Missing parity reference {REFERENCE}\n')
        OUTPUT.mkdir(parents=True, exist_ok=True)
        run_comparison(next(spec for spec in specs if spec[0] == PARITY_NAME))
        actual = dict(numeric_fields(read_json(OUTPUT / PARITY_NAME / 'summary.json')))
        differences = sorted('.'.join(map(str, key))
                             for key in actual.keys() | expected.keys()
                             if key not in actual or key not in expected
                             or actual[key] != expected[key])
        if differences:
            parser.exit(1, f'FAIL: {PARITY_NAME} differs in {", ".join(differences)}\n')
        print(f'PASS: {PARITY_NAME} numeric fields match {REFERENCE} exactly')
        return

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for extension in ('csv', 'md'):
        table = OUTPUT / f'cstats_table.{extension}'
        if table.exists():
            raise FileExistsError(table)
    with progress_log('cstats') as log:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(run_comparison, spec): spec[0] for spec in specs
                    if not spec[0].startswith('C6_pooled_')}
            for job in as_completed(jobs):
                name = jobs[job]
                print(f'Resolving {name}', file=log, flush=True)
                job.result()
                print(f'Completed {name}', file=log, flush=True)
        # Run pooled jobs one at a time, after parallel workers have exited.
        for spec in specs:
            if spec[0].startswith('C6_pooled_'):
                print(f'Running {spec[0]}', file=log, flush=True)
                run_comparison(spec)
                print(f'Completed {spec[0]}', file=log, flush=True)
        write_comparison_table(specs)


if __name__ == '__main__':
    main()
