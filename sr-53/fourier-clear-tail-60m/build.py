"""Build the optimizer-only /399 transfer from its judged source tar, without extracting or importing it."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import runpy
import tarfile

PARENT = '74ed244abf6ac5c9fb4849f700f546ac1c7ff29402f8537632d2d26d05ce620d'
OPT = '47aff3757e9429acf2bf7e91f022a0f5f8d159e43850b00bfbf846017144d442'


def build(parent):
    raw = parent.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PARENT:
        raise ValueError('expected judged nanotb/399 archive')
    render = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'inkling-stage-checkpoint/emit_selective_pack.py'))['render']
    out = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as src, gzip.GzipFile(filename='', fileobj=out, mode='wb', mtime=0) as z, tarfile.open(fileobj=z, mode='w') as dst:
        for member in src:
            if not member.isfile() or Path(member.name).name != member.name:
                raise ValueError(member.name)
            data = src.extractfile(member).read()
            if member.name == 'optim_zero1.py':
                data = render(data)
                assert hashlib.sha256(data).hexdigest() == OPT
            elif member.name == 'budget.json':
                data = b'{"seconds":3600,"test_time_adaptation":false}\n'
            m = tarfile.TarInfo(member.name)
            m.size = len(data)
            dst.addfile(m, io.BytesIO(data))
    return out.getvalue()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    data = build(a.parent)
    with a.output.open('xb') as f:
        f.write(data)
    print(hashlib.sha256(data).hexdigest())
