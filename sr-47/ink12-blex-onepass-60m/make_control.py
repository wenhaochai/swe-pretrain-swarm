"""Build a matched no-projection control from the pinned treatment archive (no data access)."""
import gzip
import hashlib
import io
import sys
import tarfile
from pathlib import Path

TREATMENT = 'c93ab561bd46a0961d52886b433ed0cf6ee6db2e71a71dd977a547c067486bf7'
OLD = b'ap.add_argument("--lexmix_mode", type=str, default="boundary8")'
NEW = OLD.replace(b'boundary8', b'none')


def build(source, output):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TREATMENT:
        raise ValueError('unexpected treatment archive')
    packed = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as src, gzip.GzipFile(fileobj=packed, mode='wb', mtime=0) as gz, tarfile.open(fileobj=gz, mode='w') as dst:
        for entry in src:
            assert entry.isfile()
            data = src.extractfile(entry).read()
            if entry.name == 'train.py':
                assert data.count(OLD) == 1
                data = data.replace(OLD, NEW)
                compile(data, entry.name, 'exec')
            info = tarfile.TarInfo(entry.name)
            info.size = len(data)
            info.mode = entry.mode
            dst.addfile(info, io.BytesIO(data))
    result = packed.getvalue()
    with output.open('xb') as f:
        f.write(result)
    print(hashlib.sha256(result).hexdigest(), output)


if __name__ == '__main__':
    build(Path(sys.argv[1]), Path(sys.argv[2]))
