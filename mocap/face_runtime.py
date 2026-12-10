"""Verified, optional CPU Face Landmarker overlay for the base ExMR interpreter."""
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from uuid import uuid4

from .paths import HOME, ROOT

MODEL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
         '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff')
CANONICAL = ('https://raw.githubusercontent.com/google-ai-edge/mediapipe/v0.10.32/mediapipe/modules/face_geometry/data/canonical_face_model.obj',
             '8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618')
LOCK = ROOT / 'installer/face-windows.lock'
# Expression Model (optional Track Face option): HSEmotion enet_b0_8_va_mtl ONNX from
# sb-ai-lab/EmotiEffLib, pinned to a commit. Kept in its own cache folder, outside the
# lock-hashed runtime folder, so turning it on never re-downloads MediaPipe.
EXPRESSION_MODEL_URL = ('https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/'
                        'c018fcf96c79c3bd9184f1c9438fe2095c9f1943/models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx')
EXPRESSION_MODEL_SIZE = 16_049_834
EXPRESSION_MODEL_SHA256 = 'c43e056ad388d4a8dc911832b8291435b2af537f967e5870ebd731574ec7e812'
EXPRESSION_MODEL_FOLDER = 'cache/face_expression_model'
EXPRESSION_ADVICE = ' Untick Expression Model to track faces without it.'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def command(args):
    python = ROOT / 'runtime_exmr/python.exe'
    if not python.is_file():
        raise RuntimeError('Run install.cmd to prepare the base runtime for Track Face.')
    return [str(python), '-B', '-I', '-X', 'utf8', '-u', str(ROOT/'face_worker_boot.py'), *map(str, args)]


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def megabytes(size):
    return f'{size/1e6:.0f} MB'


def expression_model(emit, folder=None, opener=urlopen):
    """Path of the verified Expression Model file, downloaded into the app cache on first use.

    A present file is reused when its size and SHA-256 match. Otherwise the
    pinned URL is streamed into a temporary file in the same folder, checked and
    moved into place, so a failed or partial download never replaces anything.
    """
    from .face_expression_model import FILE
    expected, size = EXPRESSION_MODEL_SHA256, EXPRESSION_MODEL_SIZE
    folder = HOME/EXPRESSION_MODEL_FOLDER if folder is None else Path(folder)
    target = folder/FILE
    try:
        if target.is_file() and target.stat().st_size == size and file_sha(target) == expected:
            return target
    except OSError:
        pass
    message = f'Downloading the Expression Model ({megabytes(size)})'
    emit('progress', current=0, total=size, message=message)
    temp = folder/('.'+uuid4().hex+'.partial')
    try:
        folder.mkdir(parents=True, exist_ok=True)
        digest, received = hashlib.sha256(), 0
        with opener(EXPRESSION_MODEL_URL, timeout=40) as response, temp.open('wb') as stream:
            while True:
                # Read at most one byte past the expected size, so an oversized answer is caught.
                block = response.read(min(1 << 20, size + 1 - received))
                if not block:
                    break
                received += len(block)
                if received > size:
                    raise ValueError(f'the server sent more than the expected {size} bytes')
                digest.update(block)
                stream.write(block)
                emit('progress', current=received, total=size, message=message)
        if received != size:
            raise ValueError(f'received {received} of {size} bytes')
        if digest.hexdigest() != expected:
            raise ValueError('the file failed SHA-256 verification')
        os.replace(temp, target)
    except (OSError, ValueError, HTTPException) as error:  # HTTPException: e.g. IncompleteRead.
        detail = str(error) or type(error).__name__
        raise RuntimeError(f'Could not download the Expression Model: {detail}.' + EXPRESSION_ADVICE) from error
    finally:
        temp.unlink(missing_ok=True)
    return target


def setup(emit):
    base = HOME / 'cache/face_runtime'
    cache = base / sha(LOCK.read_bytes())[:16]

    def ready():
        return ((cache/'packages/mediapipe').is_dir() and all(
            (cache/name).is_file() and sha((cache/name).read_bytes()) == spec[1]
            for name, spec in [('face_landmarker.task', MODEL), ('canonical.obj', CANONICAL)]))

    if not ready():
        emit('progress', current=0, total=0, message='Preparing the optional Face Landmarker CPU runtime')
        base.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='prepare-', dir=base) as term:
            staging = Path(term)/'runtime'
            staging.mkdir()
            subprocess.run([sys.executable, '-B', '-I', '-m', 'pip', 'install',
                '--disable-pip-version-check', '--no-input', '--no-cache-dir', '--only-binary=:all:',
                '--index-url', 'https://pypi.org/simple', '--require-hashes',
                '--target', str(staging/'packages'), '-r', str(LOCK)], check=True,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            for name, (url, expected) in [('face_landmarker.task', MODEL), ('canonical.obj', CANONICAL)]:
                with urlopen(url, timeout=40) as response:
                    data = response.read(8*1024**2)
                if sha(data) != expected:
                    raise ValueError('MediaPipe file verification failed: '+name)
                (staging/name).write_bytes(data)
            try:
                staging.rename(cache)
            except OSError:
                if not ready():
                    raise
    os.environ.setdefault('MPLCONFIGDIR', str(base/'matplotlib'))
    sys.path.insert(0, str(cache/'packages'))
    return cache
