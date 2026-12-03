"""Materialize candidate from the SHA-pinned local control tree into a new payload directory."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

src,dst=map(Path,sys.argv[1:]); manifest=json.loads((src.parents[1]/'tests/sr-50/data-v2-control15/checked.json').read_bytes()); assert manifest['archive_sha256']=='696c7d609f1d8292a704d2a80a4a42bbc610d6f3d4940016bac22b8d35bf1498'
dst.mkdir(parents=True,exist_ok=False);names=sorted(manifest['members']);assert len(names)==14
for name in names:
    data=(src/name).read_bytes();assert hashlib.sha256(data).hexdigest()==manifest['members'][name]['archive_sha256']
    if name=='train.py':
        for old,new in [(b'self.pb = tok.pb\n',b'self.pb = tok.pb\n        self.pb_obj = np.asarray(tok.pb, dtype=object)\n'),(b'b"".join(pb[int(t)] for t in body_ids)',b'b"".join(self.pb_obj[body_ids].tolist())')]:
            assert data.count(old)==1;data=data.replace(old,new)
        compile(data,name,'exec')
    (dst/name).write_bytes(data)
raw=subprocess.check_output(['tar','--format=ustar','--owner=0','--group=0','--numeric-owner','--mtime=@0','--mode=0644','-C',str(dst),'-cf','-',*names]);archive=subprocess.check_output(['gzip','-n','-9'],input=raw);(dst/'submission.tar.gz').write_bytes(archive);print(hashlib.sha256(archive).hexdigest(),len(archive))
