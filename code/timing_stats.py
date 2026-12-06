"""Summarize the separate, paired VisDrone timing pass."""
import os

import numpy as np

import bootstrap
from bootstrap_gz import read_json
from cache_build import CONDITIONS, FIXED, HANDLINGS, ROOT, progress_log
from cstats import OUTPUT, write_tables
from study_io import HERE

MODELS = ('T0s42', 'T1s42')
TIMING = ROOT / 'timing_v2'  # PROTOCOL Amendment 7: timing_v2, with timing_v2b for the 22 repeated units
TIMING_B = ROOT / 'timing_v2b'


def read_latency(folder):
    values = {}
    for record in read_json(folder / 'images.json'):
        name = record['file_name']
        group = record['group']
        latency = float(record['latency_ms'])
        if name in values or group != name.split('_')[0] or not np.isfinite(latency):
            raise ValueError(f'Invalid timing record for {name}: {folder}')
        values[name] = latency
    if len(values) != 403:
        raise ValueError(f'Expected 403 distinct measured images: {folder}')
    return values


def main():
    os.chdir(HERE)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for extension in ('csv', 'md'):
        table = OUTPUT / f'timing_table.{extension}'
        if table.exists():
            raise FileExistsError(table)
    with progress_log('timing_stats') as log:
        rows = timing_rows(log)
        columns = ('statistic', 'condition', 'A model', 'A handling', 'B model', 'B handling',
                   'images', 'clusters', 'median latency (ms)', 'mean or mean difference (ms)',
                   'low95 (ms)', 'high95 (ms)')
        write_tables('timing_table', columns, rows)
        print(f'Wrote {len(rows)} timing rows', file=log, flush=True)


def timing_rows(log):
    keys = [(model, condition, handling)
            for model in MODELS for condition in ('clean', *CONDITIONS)
            for handling in (('H0',) if condition == 'clean' else HANDLINGS)]
    files = None
    latencies = []
    for model, condition, handling in keys:
        folder = (TIMING_B if condition in ('clean', 'dots_0.1', 'dots_1') else TIMING) / model / condition / 's401' / handling
        values = read_latency(folder)
        if files is None:
            files = tuple(values)
            expected = values.keys()
        if values.keys() != expected:
            raise ValueError(f'Timing image pairing mismatch: {folder}')
        latencies.append([values[name] for name in files])
        print(f'Loaded {folder}', file=log, flush=True)
    latencies = np.asarray(latencies)
    groups = [name.split('_')[0] for name in files]
    names = sorted(set(groups))
    group_index = np.array([names.index(group) for group in groups])
    if len(names) < 2:
        raise ValueError('Need at least two sequence-prefix clusters')
    medians = np.median(latencies, axis=1)
    means = np.mean(latencies, axis=1)
    rng = np.random.default_rng(bootstrap.BOOTSTRAP_SEED)
    draws = np.empty((bootstrap.RESAMPLES, len(keys)))
    image_index = np.arange(len(files))
    for rep in range(bootstrap.RESAMPLES):
        chosen = rng.integers(len(names), size=len(names))
        weights = np.bincount(chosen, minlength=len(names))[group_index]
        indices = np.repeat(image_index, weights)
        draws[rep] = latencies.take(indices, axis=1).mean(axis=1)

    def row(kind, condition, model_a, ha, model_b, hb, median, mean, samples):
        ci = bootstrap.percentile(samples[:, None], [mean], ['mean'])['mean']
        return [kind, condition, model_a, ha, model_b, hb, len(files), len(names),
                median, ci['point'], ci['low95'], ci['high95']]

    rows = [
        row('latency', condition, model, handling, '', '', float(medians[i]),
            means[i], draws[:, i])
        for i, (model, condition, handling) in enumerate(keys)
    ]
    index = {key: i for i, key in enumerate(keys)}

    def paired(condition, model_a, ha, model_b, hb):
        a = index[model_a, condition, ha]
        b = index[model_b, condition, hb]
        return row('A minus B', condition, model_a, ha, model_b, hb, '',
                   means[a] - means[b], draws[:, a] - draws[:, b])

    t0, t1 = MODELS
    rows.append(paired('clean', t1, 'H0', t0, 'H0'))
    for condition in CONDITIONS:
        for handling in FIXED:
            rows.extend(paired(condition, model, 'H4', model, handling) for model in MODELS)
            rows.append(paired(condition, t1, 'H0', t0, handling))
    return rows


if __name__ == '__main__':
    main()