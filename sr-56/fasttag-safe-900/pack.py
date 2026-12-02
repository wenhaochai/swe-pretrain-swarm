"""Validate with the official packer; normalize archive timestamps for reproducibility."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

src, archive = [Path(s).resolve() for s in sys.argv[1:]]
allow={name+'.py' for name in ('train','model','atomic_tagger','cuda_kernels','fit_pointer','optim_zero1','pointer','triton_kernels')}
sha=lambda data:hashlib.sha256(data).hexdigest()
assert set(p.name for p in src.iterdir())==allow
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp);payload=tmp/'src';payload.mkdir()
    for name in sorted(allow):
        p=src/name;assert p.is_file() and not p.is_symlink();q=payload/name;q.write_bytes(p.read_bytes());q.chmod(0o644);os.utime(q,(0,0))
    packed=tmp/'packed.tar.gz';subprocess.run([sys.executable,'-IB','/task/helpers/pack.py',str(payload),str(packed)],cwd=tmp,check=True,stdout=subprocess.DEVNULL)
    with archive.open('xb') as f, gzip.GzipFile(filename='',fileobj=f,mode='wb',compresslevel=9,mtime=0) as g:
        g.write(gzip.decompress(packed.read_bytes()))
assert archive.stat().st_size<=64*1024*1024
with tarfile.open(archive) as t:
    members=t.getmembers();assert len(members)==len(allow) and {m.name for m in members}==allow and all(m.isfile() for m in members)
    hashes={m.name:sha(t.extractfile(m).read()) for m in members};assert all(hashes[k]==sha((src/k).read_bytes()) for k in allow)
print(json.dumps(dict(sha256=sha(archive.read_bytes()),bytes=archive.stat().st_size,members=hashes),indent=2))
