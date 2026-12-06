"""Local paths and lossless Unicode-safe image I/O; no network access."""
import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
DATASET = Path('F:/\u5171\u4eab\u8d44\u4ea7/UAV_SOD_\u65e0\u4eba\u673a\u5c0f\u76ee\u6807/datasets/visdrone')
WEIGHTS = DATASET.parent.parent / 'yolov8s.pt'
TRAIN_DATA = STUDY / 'train' / 'visdrone_local.yaml'
CONDITION_ROOT = STUDY / 'data'


def split_paths(split):
    if split not in ('val', 'test-dev'):
        raise ValueError(split)
    image_split = 'test' if split == 'test-dev' else 'val'
    return DATASET / 'images' / image_split, DATASET / 'raw' / ('VisDrone2019-DET-' + split) / 'annotations'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation: existing experiment records are never overwritten.
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def jpeg_shape(path):
    """Read JPEG frame header only, without decoding pixels or importing OpenCV."""
    with Path(path).open('rb') as f:
        if f.read(2) != b'\xff\xd8':
            raise ValueError(f'Not JPEG: {path}')
        while True:
            b = f.read(1)
            if not b:
                raise ValueError(f'No JPEG frame: {path}')
            if b != b'\xff':
                continue
            while b == b'\xff':
                b = f.read(1)
            marker = b[0]
            if marker in (0xd8, 0xd9):
                continue
            size = struct.unpack('>H', f.read(2))[0]
            if marker in (0xc0, 0xc1, 0xc2, 0xc3):
                _, h, w = struct.unpack('>BHH', f.read(5))
                return h, w
            f.seek(size - 2, 1)


def image_read(path):
    import cv2
    import numpy as np
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot decode {path}')
    return image


def png_bytes(image):
    import cv2
    ok, encoded = cv2.imencode('.png', image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError('PNG encoding failed')
    return encoded.tobytes()


def image_write_new(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with path.open('xb') as f:
        f.write(png_bytes(image))


def local_runtime():
    """Process-local guard for third-party imports: no network/install/asset writes.

    Does not edit environment variables, settings or installed libraries.
    Missing required local assets cause a failure instead of a download.
    """
    import os
    import sys
    if getattr(local_runtime, '_active', False):
        return
    local_runtime._active = True
    sys.dont_write_bytecode = True
    def guard(event, args):
        if event in ('socket.connect', 'socket.getaddrinfo'):
            raise ConnectionError('Offline study: network access is forbidden')
        if event == 'subprocess.Popen':
            command = str(args[1]).lower()
            if 'pip' in command or 'conda' in command or 'install' in command:
                raise PermissionError('Study forbids package installation')
        paths = []
        if event == 'open':
            path, mode, flags = args
            if (mode and any(c in mode for c in 'wax+')) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                paths = [path]
        elif event in ('os.remove', 'os.rmdir', 'os.mkdir'):
            if event != 'os.mkdir' or not Path(args[0]).exists():
                paths = [args[0]]
        elif event in ('os.rename', 'os.link', 'os.symlink'):
            paths = list(args[:2])
        for path in paths:
            if isinstance(path, (str, bytes, os.PathLike)) and not Path(os.fsdecode(path)).resolve().is_relative_to(HERE):
                raise PermissionError(f'Read-only asset/config outside workdir: {path}')
    sys.addaudithook(guard)


def disable_ultralytics_installs():
    # Call after import, without persisting any Ultralytics setting.
    import ultralytics.utils.checks as checks
    checks.AUTOINSTALL = False
    checks.ONLINE = False
