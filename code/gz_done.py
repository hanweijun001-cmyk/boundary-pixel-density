"""Gzip large JSONs of COMPLETED evaluation folders (summary.json present). Claude 2026-11-25.

Same layout as the 2026-11-20 compression (bootstrap_gz.py reads PATH.gz when PATH is missing).
Each file: write PATH.gz.tmp -> decompress and compare SHA-256 with the original -> rename -> delete original.
Usage: python gz_done.py ROOT [ROOT ...]   (searches ROOT/**/summary.json)
"""
import gzip
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

KEEP = {'config.json', 'runtime.json', 'summary.json'}


def sha(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b''):
        h.update(block)
    return h.hexdigest()


def squeeze(path):
    path = Path(path)
    gz, tmp = path.with_name(path.name + '.gz'), path.with_name(path.name + '.gz.tmp')
    with path.open('rb') as src:
        want = sha(src)
    with path.open('rb') as src, gzip.open(tmp, 'wb', compresslevel=3) as dst:
        for block in iter(lambda: src.read(1 << 20), b''):
            dst.write(block)
    with gzip.open(tmp, 'rb') as check:
        if sha(check) != want:
            tmp.unlink()
            raise RuntimeError(f'gzip check failed: {path}')
    os.replace(tmp, gz)
    path.unlink()
    return 1


def targets(root):
    for summary in Path(root).rglob('summary.json'):
        folder = summary.parent
        for f in folder.glob('*.json'):
            if f.name not in KEEP:
                yield f
        rec = folder / 'records'
        if rec.is_dir():
            yield from rec.glob('*.json')


def main():
    files = [f for r in sys.argv[1:] for f in targets(r)]
    with ProcessPoolExecutor(4) as pool:
        done = sum(pool.map(squeeze, files, chunksize=8))
    print(f'gzipped {done} files under {sys.argv[1:]}')


if __name__ == '__main__':
    main()
