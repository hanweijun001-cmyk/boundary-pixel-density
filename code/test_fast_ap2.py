"""Check exact batched AP parity on synthetic and optionally stored draws."""

import argparse
from collections import Counter
from time import perf_counter
from unittest.mock import patch

import numpy as np

import fast_ap2
from fast_ap import cached_ap_fast
from fast_ap2 import score_all


def _category(scores, images, pos, ng, tp, ignore):
    return {
        'scores': np.array(scores, np.float64),
        'images': np.array(images, np.int64),
        'pos': np.array(pos, np.int64),
        'ng': np.array(ng, np.int64),
        'tp': np.broadcast_to(np.asarray(tp, bool), (10, len(scores))).copy(),
        'ignore': np.broadcast_to(np.asarray(ignore, bool), (10, len(scores))).copy(),
    }


def _check_equal(label, expected, actual):
    if not np.array_equal(expected, actual, equal_nan=True):
        if expected.shape == actual.shape:
            equal = (expected == actual) | (np.isnan(expected) & np.isnan(actual))
            index = tuple(np.argwhere(~equal)[0])
            raise AssertionError(f'{label} at {index}: {expected[index]!r} != {actual[index]!r}')
        raise AssertionError(f'{label}: shape {expected.shape} != {actual.shape}')


def synthetic():
    from metrics_thesis import cached_ap

    tied = _category(
        [.9, .9, .9, .9, .9, .9, .9, .8, .7, .7, .7, .6],
        [1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 0, 3],
        [2, 3, 2, 0, 1, 1, 0, 0, 2, 0, 1, 0], [3, 2, 3, 1, 1],
        [0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0],
        [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0],
    )
    differing = dict(tied, tp=tied['tp'].copy(), ignore=tied['ignore'].copy())
    differing['tp'][9, 0] = True
    differing['ignore'][4, 4] = True

    no_detections = _category([], [], [], [1, 0, 0, 0, 0], [], [])
    no_gt = dict(tied, ng=np.zeros(5, np.int64))
    no_weight_tps = _category([1, 0], [0, 3], [0, 0], [0, 0, 0, 1, 1], [1, 0], [0, 0])
    nan_scores = dict(tied, scores=tied['scores'].copy())
    nan_scores['scores'][[1, 4, 6]] = np.nan
    recall_edges = _category([1., .5], [0, 1], [0, 0], [100, 0, 0, 0, 0],
                             [1, 1], [0, 0])
    huge_ng = dict(recall_edges, ng=np.array([2**53 + 1, 0, 0, 0, 0], np.int64))
    precision_one = _category([1.], [0], [0], [1, 0, 0, 0, 0], [1], [0])

    rng = np.random.default_rng(20261122)
    n = 90
    random_categories = [
        _category(rng.integers(4, size=n), rng.integers(5, size=n), rng.permutation(n),
                  rng.integers(1, 16, size=5), rng.random((10, n)) < p,
                  rng.random((10, n)) < .25)
        for p in (.02, .15, .5, .95)
    ]
    items = [
        {'cc': [[differing, no_detections, nan_scores], [no_weight_tps, no_gt]],
         'cc50': [[tied]]},
        {'cc': [[recall_edges, precision_one, huge_ng], []], 'cc50': [[no_gt]]},
        {'cc': [random_categories[:2], random_categories[2:]], 'cc50': [[precision_one]]},
    ]
    weights = np.vstack((
        [[0, 0, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [1, 0, 0, 0, 0],
         [1, 1, 1, 1, 1], [3, 2, 0, 0, 0], [0, 2, 1, 3, 1]],
        rng.integers(0, 6, size=(150, 5), dtype=np.int64),
    ))
    weights[:, 4] = weights[:, 2]
    weights[2] = [0, 0, 1, 0, 1]

    expected_fallbacks = ({'NaN scores': 1},
                          {'counts outside exact nonnegative integer range': 1}, {})
    for index, item in enumerate(items):
        references = [
            np.array([np.r_[scorer(item['cc'], w), scorer(item['cc50'], w)] for w in weights])
            for scorer in (cached_ap, cached_ap_fast)
        ]
        _check_equal(f'synthetic {index} v1 versus original', *references)
        for slab_size in (fast_ap2._EVENTS, 11):
            fallback = Counter()
            with patch.object(fast_ap2, '_EVENTS', slab_size):
                actual = score_all(item, weights, fallback_counts=fallback)
            _check_equal(f'synthetic {index} with slab size {slab_size}', references[0], actual)
            assert fallback == expected_fallbacks[index], fallback
    print(f'PASS synthetic: {len(items)} items, {len(weights)} draws each, '
          'two slab sizes, two fallback categories per run', flush=True)


def real(limit):
    import cstats
    from cache_build import TEST_DEV
    from score_table import SCORE_ROOT, score_path, verified_draws

    paths = sorted(SCORE_ROOT.rglob('H*.npz'))[:limit]
    if len(paths) != limit:
        raise FileNotFoundError(f'Requested {limit} score files, found {len(paths)} in {SCORE_ROOT}')

    total_fallback = Counter()
    total_categories = 0
    for path in paths:
        folder = TEST_DEV / path.relative_to(SCORE_ROOT).with_suffix('')
        if score_path(folder) != path:
            raise ValueError(f'Cannot map {path} to a cache folder')
        groups = cstats.read_header(folder)['groups']
        draws, group_index = verified_draws(groups, sorted(set(groups)))
        item = cstats.load_payload(folder)
        categories = sum(map(len, [*item['cc'], *item['cc50']]))
        fallback = Counter()
        start = perf_counter()
        actual = score_all(item, draws[:, group_index], fallback_counts=fallback)
        seconds = perf_counter() - start
        point = score_all(item, np.ones((1, len(group_index)), np.int64))[0]
        with np.load(path, allow_pickle=False) as stored:
            _check_equal(f'{path} S', stored['S'], actual)
            _check_equal(f'{path} payload point', stored['point'], item['point'])
            _check_equal(f'{path} recomputed point', stored['point'], point)
        total_fallback.update(fallback)
        total_categories += categories
        print(f'PASS {path}: {len(draws)} draws, {seconds:.3f} s, '
              f'fallback {sum(fallback.values())}/{categories} {dict(fallback)}', flush=True)
        del item
    print(f'PASS {limit} real caches, fallback {sum(total_fallback.values())}/'
          f'{total_categories} {dict(total_fallback)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real', type=int, metavar='N')
    args = parser.parse_args()
    if args.real is None:
        synthetic()
    elif args.real > 0:
        real(args.real)
    else:
        parser.error('--real N requires a positive N')


if __name__ == '__main__':
    main()
