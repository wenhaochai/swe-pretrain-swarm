"""Rebuild the exact job archive from checked-in source, without data or a GPU."""
import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path


def rebuild():
    root = Path(__file__).resolve().parent
    expected = json.loads((root / 'attempt.json').read_text())['submission_sha256']
    sources = sorted((root / 'job').glob('*.py')) + [root / 'job' / 'budget.json']
    raw = io.BytesIO()
    with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as z:
        with tarfile.open(fileobj=z, mode='w') as t:
            for path in sorted(sources):
                data = path.read_bytes()
                m = tarfile.TarInfo(path.name)
                m.size = len(data)
                m.mode = 0o644
                t.addfile(m, io.BytesIO(data))
    data = raw.getvalue()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f'rebuilt archive {actual} does not match {expected}')
    return data


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    data = rebuild()
    with args.output.open('xb') as f:
        f.write(data)
    print(hashlib.sha256(data).hexdigest())
