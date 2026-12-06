"""Check exact AP parity and report call times on two VisDrone caches."""

from time import perf_counter

import numpy as np

import bootstrap
from cache_build import result_path
from cstats import load_payload, read_header
from fast_ap import cached_ap_fast, install
from metrics_thesis import cached_ap


def weight_cases(groups):
    names = sorted(set(groups))
    group_index = np.array([names.index(group) for group in groups])
    rng = np.random.default_rng(20261117)
    for rep in range(30):
        chosen = rng.integers(len(names), size=len(names))
        yield f'resample {rep + 1}', np.bincount(chosen, minlength=len(names))[group_index]

    yield 'all ones', np.ones(len(groups), np.int64)
    smallest_cluster = np.bincount(group_index).argmin()
    sparse = np.zeros(len(names), np.int64)
    sparse[smallest_cluster] = len(names)
    yield 'sparse', sparse[group_index]


def check_iou_rows():
    for differing in (None, 'tp', 'ignore'):
        category = dict(scores=np.array([.9, .8]), images=np.array([0, 1]),
                        pos=np.array([0, 0]), ng=np.ones(2, np.int64),
                        tp=np.ones((10, 2), bool), ignore=np.zeros((10, 2), bool))
        if differing is not None:
            category[differing][9, 0] ^= True
        cc = [[category]]
        for weights in (np.array([1, 1]), np.array([2, 1])):
            expected = cached_ap(cc, weights)
            actual = cached_ap_fast(cc, weights)
            assert np.array_equal(expected, actual), (differing, expected, actual)
            assert category['_identical_iou_rows'] == (differing is None), differing


def main():
    check_iou_rows()
    old_seconds = new_seconds = 0.
    calls = 0
    mismatch = None
    for condition in ('clean', 'dots_1'):
        folder = result_path('T0s42', condition, 401, 'H0')
        groups = read_header(folder)['groups']
        item = load_payload(folder)
        for label, weights in weight_cases(groups):
            for key in ('cc', 'cc50'):
                cc = item[key]
                start = perf_counter()
                expected = cached_ap(cc, weights)
                old_seconds += perf_counter() - start
                start = perf_counter()
                actual = cached_ap_fast(cc, weights)
                new_seconds += perf_counter() - start
                calls += 1
                if not np.array_equal(expected, actual, equal_nan=True):
                    mismatch = (f'{condition}/{key}, {label}: '
                                f'old={expected.tolist()!r}, fast={actual.tolist()!r}')
                    break
            if mismatch is not None:
                break
        if mismatch is not None:
            break

    print(f'{calls} calls per implementation: old={old_seconds / calls:.6f} s/call, '
          f'fast={new_seconds / calls:.6f} s/call, speedup={old_seconds / new_seconds:.2f}x')
    if mismatch is not None:
        print(f'FAIL: {mismatch}')
        return 1

    install()
    try:
        bootstrap.selftest()
    except Exception:
        print('FAIL: bootstrap.selftest() with fast AP installed', flush=True)
        raise
    print(f'PASS: {calls} cached AP comparisons match exactly (NaNs treated as equal)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
