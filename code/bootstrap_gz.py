"""Run bootstrap.py unchanged on results whose large JSONs were gzipped on 2026-11-20 (disk full).
Only read_json is wrapped: if PATH is missing, PATH.gz is read. (Claude)"""
import gzip, json, sys
from pathlib import Path
import study_io, bootstrap

_orig = study_io.read_json
def read_json(path):
    path = Path(path)
    if not path.exists() and path.with_name(path.name + '.gz').exists():
        with gzip.open(path.with_name(path.name + '.gz'), 'rt', encoding='utf-8') as f:
            return json.load(f)
    return _orig(path)
study_io.read_json = read_json
bootstrap.read_json = read_json
if __name__ == '__main__':
    bootstrap.main()
