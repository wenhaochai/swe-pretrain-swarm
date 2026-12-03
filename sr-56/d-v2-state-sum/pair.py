"""Derive a matched stock-reduction control from the checked-in v2 treatment, without extracting an archive."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

here=Path(__file__).resolve().parent
short_hash='ad6cf40fccee2a714ea5a7e034fc49c704d23a1645d1c15a5a89e3cc84f2ec71'
kernel='inkling_attnres_v2.py'
flag=b'\nBATCH_STATE_SUM = True\n'


def members(path):
    with tarfile.open(path,'r:gz') as tf:
        ms=tf.getmembers();assert len(ms)==len({m.name for m in ms})==15 and all(m.isfile() and '/' not in m.name for m in ms)
        return {m.name:tf.extractfile(m).read() for m in ms}


def sources(treatment):
    assert hashlib.sha256(treatment.read_bytes()).hexdigest()==short_hash
    a=members(treatment);assert a=={p.name:p.read_bytes() for p in (here/'job').iterdir() if p.is_file()}
    ref=Path('/opt/start/data_ref');manifest={k:h for h,k in (s.split() for s in (here/'base.sha256').read_text().splitlines())}
    assert set(manifest)=={p.name for p in ref.glob('*.py')}|{'budget.json'} and set(a)==set(manifest)|{'state_gate.py'}
    assert all(hashlib.sha256((ref/k).read_bytes()).hexdigest()==h for k,h in manifest.items())
    assert a[kernel].count(flag)==1
    return a|{kernel:a[kernel].replace(flag,b'\nBATCH_STATE_SUM = False\n')}


if __name__=='__main__':
    mode,short,out=sys.argv[1:];out=Path(out);control=sources(Path(short));assert mode in ('make','verify')
    if mode=='make':
        if out.exists():raise FileExistsError(out)
        with tempfile.TemporaryDirectory() as t:
            # Write our own checked-in sources, not members of an unknown submission.
            for k in control:
                data=(here/'job'/k).read_bytes();p=Path(t)/k
                p.write_bytes(data.replace(flag,b'\nBATCH_STATE_SUM = False\n') if k==kernel else data)
            subprocess.run([sys.executable,'-IB','/task/helpers/pack.py',t,str(out.resolve())],check=True)
    assert members(out)==control
    print(json.dumps(dict(control_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),files=len(control),only_delta='BATCH_STATE_SUM = False')))
