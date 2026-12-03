"""Build selective clearing from the exact /381 job 3 control archive."""
import gzip
from hashlib import sha256
import io
from pathlib import Path
import sys
import tarfile

CONTROL = '7fe6ac6640883a43928695d8ba2e57712386e943a47445502e18a79f805e56c5'
OPT = 'f481ea8e62ec6ef1a00fdcce62ba76ed8fb45412948340ffbdc02cf584a4fb45'


def render(src):
    if sha256(src).hexdigest() != OPT:
        raise ValueError('not the /381 v1 optimizer')
    for old, new in [(b'                self.g_tot_buf[key].zero_()\n', b'                self.g_tot_buf[key][len(idx):].zero_()\n'),
                     (b'                elif not self.has_padding[key]:\n', b'                else:\n')]:
        if src.count(old) != 1:
            raise ValueError('ambiguous pack loop')
        src = src.replace(old, new)
    compile(src, 'optim_zero1.py', 'exec')
    return src


def build(data):
    if sha256(data).hexdigest() != CONTROL:
        raise ValueError('not the job 3 archive')
    out = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as src, gzip.GzipFile(fileobj=out, mode='wb', filename='', mtime=0) as z, tarfile.open(fileobj=z, mode='w') as dst:
        for m in src:
            body = src.extractfile(m).read()
            if m.name == 'optim_zero1.py':
                body = render(body)
                m.size = len(body)
            dst.addfile(m, io.BytesIO(body))
    return out.getvalue()


if __name__ == '__main__':
    result = build(Path(sys.argv[1]).read_bytes())
    with Path(sys.argv[2]).open('xb') as f:
        f.write(result)
    print(sha256(result).hexdigest())
