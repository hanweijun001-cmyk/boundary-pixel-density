"""Move COMPLETED RAW-check condition folders off F: and leave a junction (Claude 2026-11-25, after disk-full).

The engine's audit hook only allows writes whose real path is under code/, so a folder that will still be
written must stay on F:. A condition folder raw_<det>/<model>/<cond> is moved only when every handling in it
has summary.json (finished; later steps only read it, and reads through a junction are fine).

  python offload.py out DET COND       gzip must be done first; moves raw_<det>/*/<COND> to the emptier of E:/C:
  python offload.py back SRC DET       SRC = an offload folder holding <model>/<cond>: finished conditions get a
                                       junction under raw_<det>/<model>/, unfinished ones are moved back to F:
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'results_multi'
DRIVES = (Path('E:/UAV缺陷SCI_offload/raw'), Path('C:/UAV缺陷SCI_offload/raw'))
MARGIN = 8 << 30   # keep 8 GB free on the target drive


def complete(cond_dir):
    hs = [h for h in (cond_dir / 's401').glob('H*') if h.is_dir()]
    return bool(hs) and all((h / 'summary.json').is_file() for h in hs) and \
        not any(p.name.endswith('.json') for h in hs for p in h.iterdir() if p.name not in
                ('config.json', 'runtime.json', 'summary.json'))


def junction(link, target):
    r = subprocess.run(['cmd', '/c', 'mklink', '/J', str(link), str(target)], capture_output=True)
    if r.returncode != 0 or not link.exists():
        raise RuntimeError(f'mklink failed: {link} -> {target}: {r.stderr!r}')


def is_junction(p):
    try:
        return p.exists() and p.resolve() != p.absolute()
    except OSError:
        return False


def out(det, cond):
    for model in sorted((ROOT / f'raw_{det}').glob('T*')):
        src = model / cond
        if not src.is_dir() or is_junction(src):
            continue
        if not complete(src):
            raise RuntimeError(f'not complete or not gzipped: {src}')
        free = {d: shutil.disk_usage(d.anchor).free for d in DRIVES}
        drive = max(free, key=free.get)
        if free[drive] < MARGIN:
            raise RuntimeError(f'no offload space: {free}')
        dst = drive / f'raw_{det}' / model.name / cond
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        junction(src, dst)
        print(f'{src} -> {dst}')


def back(src_root, det):
    for model in sorted(Path(src_root).glob('T*')):
        home = ROOT / f'raw_{det}' / model.name
        home.mkdir(parents=True, exist_ok=True)
        for cond in sorted(p for p in model.iterdir() if p.is_dir()):
            link = home / cond.name
            if link.exists():
                raise RuntimeError(f'already exists: {link}')
            if complete(cond):
                junction(link, cond)
                print(f'junction {link} -> {cond}')
            else:
                shutil.move(str(cond), str(link))
                print(f'moved back {cond} -> {link}')


if __name__ == '__main__':
    if sys.argv[1] == 'out':
        out(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'back':
        back(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
