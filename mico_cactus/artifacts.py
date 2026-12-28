"""Pinned Cactus artifacts. Only ``fetch`` accesses the network.

Model pins: cactus-compute/cactus@6712734, cactus/agent/fetch.py (Apache-2.0).
Runtime: Cactus-Compute/cactus releases/4.2.2/manifest.json, Linux x86-64.
"""

import hashlib
import io
import os
import platform
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path


DEFAULT_CACHE = Path('data/cactus')
ENGINE_VERSION = '4.2.2'
_WHEEL = f'releases/{ENGINE_VERSION}/python/cactus_runtime-{ENGINE_VERSION}-py3-none-manylinux2014_x86_64.whl'
_WHEEL_SHA = 'b4dd0d35c755825046cb35590f340d55acdae2b1521dccc571349049446a5944'
_WHEEL_BYTES = 977019


@dataclass(frozen=True)
class Artifact:
    repo: str
    revision: str
    filename: str
    size: int
    sha256: str

    @property
    def url(self):
        remote = _WHEEL if self.repo == 'cactus' else self.filename
        return f'https://huggingface.co/Cactus-Compute/{self.repo}/resolve/{self.revision}/{remote}'


PINS = {
    'needle3': Artifact('needle3', 'd6c7d6a2e9655505e0f8e23339356dd1705900eb',
                        'needle3.cact', 35335380,
                        'c9d915eca282ed42d1a09b143b592adb4cc6744ffe2d294adf5cfc5548170c38'),
    'whistle': Artifact('whistle', '88cb00eeb8928ddbcd410b491584f938ba030b07',
                        'whistle.cact', 16919407,
                        'b6e02f048568ac5d01a2042556c658061e699acbc0aa2a1439f52f3d461dffeb'),
    'mirage': Artifact('mirage', '76c1e9e53381aca8fc3843c636216c96ff220122',
                       'mirage.cact', 21611043,
                       '4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237'),
    'engine': Artifact('cactus', '7a7cdaecce37d83bea9060a1b8be81daba02c00c',
                       'libcactus.so', 2158144,
                       '239f2e5d2b7b58c82a6b2a6b2d226847db05b526394b5abe2fa732f798f7f1c9'),
}

# Keep the optional training checkpoints out of the original fetch/verify all.
# These are the LFS SHA-256 digests at the same pinned model revisions.
BASE_ARTIFACTS = tuple(PINS)
PINS.update({
    'needle3-master': Artifact('needle3', PINS['needle3'].revision,
                               'checkpoints/needle3.safetensors', 242047978,
                               'c234c70dccc7a9115e7c41ac2e41d3655fea3b85c245dd898b46179fb90c6c0c'),
    'whistle-master': Artifact('whistle', PINS['whistle'].revision,
                               'checkpoints/whistle.safetensors', 220618620,
                               '5fd58c246f522ecee2b568b306598a3befdc274c225e3a7376abce277ab3d107'),
    'mirage-master': Artifact('mirage', PINS['mirage'].revision,
                              'mirage.safetensors', 216370504,
                              '6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd'),
})


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def check_host():
    if (platform.system() != 'Linux' or platform.machine() != 'x86_64'
            or platform.libc_ver()[0] != 'glibc'):
        raise RuntimeError('Official engine currently pinned for Linux x86-64 glibc only')


def _path(name, root):
    path = Path(root) / PINS[name].filename
    if name == 'needle3' and Path(root) == DEFAULT_CACHE:
        # Same default as the native examples, Python tests and host Makefile.
        return Path('data/needle/needle3.cact')
    return path


def verify(name, root=DEFAULT_CACHE):
    pin, path = PINS[name], _path(name, root)
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path} ({pin.repo}@{pin.revision}); fetch {name} first')
    if path.stat().st_size != pin.size or file_sha256(path) != pin.sha256:
        raise ValueError(f'{path}: size or SHA-256 mismatch for {name}@{pin.revision}')
    return path


def fetch(name, root=DEFAULT_CACHE):
    """Download a missing pinned file. Do not silently replace a corrupt local file."""
    pin, path = PINS[name], _path(name, root)
    if path.exists():
        return verify(name, root)
    if os.getenv('HF_HUB_OFFLINE', '').upper() in ('1', 'ON', 'YES', 'TRUE'):
        raise RuntimeError(f'HF_HUB_OFFLINE is set; cannot fetch {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        staged = _path(name, scratch)
        staged.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(pin.url, timeout=60) as response, staged.open('xb') as dst:
            if name == 'engine':
                wheel = response.read(_WHEEL_BYTES + 1)
                if len(wheel) != _WHEEL_BYTES or hashlib.sha256(wheel).hexdigest() != _WHEEL_SHA:
                    raise ValueError('Cactus runtime wheel size or SHA-256 mismatch')
                with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
                    dst.write(archive.read('cactus/libcactus.so'))
            else:
                for chunk in iter(lambda: response.read(1024 * 1024), b''):
                    if dst.tell() + len(chunk) > pin.size:
                        raise ValueError(f'Download exceeds expected size for {name}')
                    dst.write(chunk)
        verify(name, scratch)
        # Same filesystem, atomic and no clobber even if another writer wins.
        try:
            os.link(staged, path)
        except FileExistsError:
            return verify(name, root)
    return path
