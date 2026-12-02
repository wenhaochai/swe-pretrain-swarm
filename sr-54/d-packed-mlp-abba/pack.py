"""Build a reproducible source-only archive and check the judge's entry-point contract."""
import argparse
import ast
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

JOB = Path(__file__).resolve().parent / 'job'
FILES = sorted(('train.py', 'model.py', 'nanotb_common.py', 'inkling_attnres.py', 'inkling_sconv.py',
                'inkling_ckpt.py', 'inkling_attn_fused.py', 'inkling_packed_mlp_control.py', 'budget.json'))


def build():
    actual = sorted(p.name for p in JOB.iterdir() if p.name != '__pycache__')
    if actual != FILES:
        raise ValueError(f'Unexpected archive contents: {actual}')
    files = {}
    for name in FILES:
        p = JOB / name
        if p.is_symlink() or not p.is_file():
            raise ValueError(name)
        data = p.read_bytes()
        if name.endswith('.py'):
            ast.parse(data, filename=name)
            if b'/data/dev' in data:
                raise ValueError(f'Dev path in {name}')
        files[name] = data
    assert json.loads(files['budget.json']) == {'test_time_adaptation': False}
    sys.path.append('/task')
    from nanotb.judge import check_submission
    check_submission(JOB)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode='wb', filename='', mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode='w', format=tarfile.USTAR_FORMAT) as tar:
            for name, data in files.items():
                member = tarfile.TarInfo(name)
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
    raw = buf.getvalue()
    assert len(raw) <= 64 * 1024**2
    with tarfile.open(mode='r:gz', fileobj=io.BytesIO(raw)) as tar:
        assert tar.getnames() == FILES
        assert all(m.isfile() and tar.extractfile(m).read() == files[m.name] for m in tar)
    return raw


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out', type=Path)
    args = ap.parse_args()
    raw = build()
    with args.out.open('xb') as f:
        f.write(raw)
    print(json.dumps(dict(submission_sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), files=FILES)))
