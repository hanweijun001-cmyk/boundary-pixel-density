"""Run the Amendment 8 camera-policy comparisons from bootstrap score tables."""

import argparse
from functools import cache
from math import fsum, isfinite
import os
from pathlib import Path
import tempfile

from cache_build import CONDITIONS, result_path
import camera_policy
import cstats
from cstats_table import read_arm, run_pairwise
from score_table import preflight, progress_log, verified_draws
from study_cfg import OUTPUT, SEEDS, SKIP_PATH, STUDY, T0, T1
from study_io import HERE, read_json, write_json


def read_choices():
    policy = read_json(SKIP_PATH)
    if (policy['rule'], policy['threshold']) != (
            camera_policy.RULE_AMENDMENT, camera_policy.BOUNDARY_THRESHOLD):
        raise ValueError(f'Unexpected camera policy rule or threshold: {SKIP_PATH}')
    choices = {}
    for entry in policy['entries']:
        key = entry['condition'], entry['seed']
        handling = entry['handling']
        density = entry['mean_density']
        if (key in choices or not 0 <= density <= 1 or entry['images'] < 1
                or handling != camera_policy.camera_handling(density)):
            raise ValueError(f'Invalid or duplicate camera policy entry {key}: {SKIP_PATH}')
        choices[key] = handling
    if choices.keys() != {(condition, seed) for condition in CONDITIONS for seed in SEEDS}:
        raise ValueError(f'Expected one camera policy entry per condition and seed: {SKIP_PATH}')
    return choices


def comparison(name, models, conditions, choose):
    a_paths, b_paths = [], []
    for condition in conditions:
        for model in models:
            for seed in SEEDS:
                a_paths.append(result_path(model, condition, seed, choose(condition, seed)))
                b_paths.append(result_path(model, condition, seed, 'H4'))
    return name, a_paths, b_paths


def comparisons(choices):
    def choose(condition, seed):
        return choices[condition, seed]

    for condition in CONDITIONS:
        yield comparison(f'C7_{condition}', T1, (condition,), choose)
    yield comparison('C7_pooled', T1, CONDITIONS, choose)
    yield comparison('C7T0_pooled', T0, CONDITIONS, choose)


def oracle(choices, read):
    entries = []
    for condition in CONDITIONS:
        for seed in SEEDS:
            points = {}
            for handling in ('H0', 'H4'):
                values = [float(read(result_path(model, condition, seed, handling))[1][1])
                          for model in T1]
                if not all(map(isfinite, values)):
                    raise ValueError(f'Undefined AP_small for {condition} s{seed} {handling}')
                points[handling] = fsum(values) / len(values)
            chosen = choices[condition, seed]
            best = max(points, key=points.__getitem__)
            entries.append(dict(condition=condition, seed=seed, AP_small=points,
                                chosen_handling=chosen, oracle_handling=best,
                                regret=points[best] - points[chosen]))
    return dict(study=STUDY, entries=entries,
                pooled_mean_regret=fsum(entry['regret'] for entry in entries) / len(entries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    os.chdir(HERE)
    oracle_path = OUTPUT / 'c7_oracle.json'
    for path in (OUTPUT / 'c7_table.csv', OUTPUT / 'c7_table.md', oracle_path):
        if path.exists():
            raise FileExistsError(path)

    choices = read_choices()
    specs = list(comparisons(choices))
    oracle_spec = comparison('C7_oracle', T1, CONDITIONS, lambda condition, seed: 'H0')
    with progress_log('c7_table') as log:
        print('Checking camera comparisons, oracle arms and draws', file=log, flush=True)
        _, groups, names = preflight([*specs, oracle_spec])
        draws, group_index = verified_draws(groups, names)
        read = cache(read_arm)
        OUTPUT.mkdir(parents=True, exist_ok=True)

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

        oracle_result = oracle(choices, read)
        cstats.write_comparison_table(specs, stem='c7_table')
        write_json(oracle_path, oracle_result)
        print(f'Wrote C7 tables and {oracle_path}', file=log, flush=True)


if __name__ == '__main__':
    main()
