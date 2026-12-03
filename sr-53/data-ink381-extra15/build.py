"""Build the half-strength extra-mixture screen from the exact job 3 archive."""
import gzip
import hashlib
import io
import sys
import tarfile
from pathlib import Path


def build(control):
    data = control.read_bytes()
    if hashlib.sha256(data).hexdigest() != '7fe6ac6640883a43928695d8ba2e57712386e943a47445502e18a79f805e56c5':
        raise ValueError('not the job 3 control')
    buf = io.BytesIO()
    anchor = b'"--extra_p_max", type=float, default=0.30'
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as src, gzip.GzipFile(fileobj=buf, mode='wb', mtime=0, filename='') as z, tarfile.open(fileobj=z, mode='w') as dst:
        for m in src:
            body = src.extractfile(m).read()
            if m.name == 'train.py':
                if body.count(anchor) != 1:
                    raise ValueError('unexpected extra probability default')
                body = body.replace(anchor, anchor.replace(b'0.30', b'0.15'))
                compile(body, m.name, 'exec')
            dst.addfile(m, io.BytesIO(body))
    return buf.getvalue()


if __name__ == '__main__':
    result = build(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('xb') as f:
        f.write(result)
    print(hashlib.sha256(result).hexdigest())
