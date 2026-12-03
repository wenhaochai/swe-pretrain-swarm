"""Check the timed payload against the owner reference without extracting anything."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

HERE=Path(__file__).resolve().parent

def main(archive):
    root=Path('/opt/start/data_ref');expected={p.name:p.read_bytes() for p in root.glob('*.py')}
    assert {'train.py','model.py','inkling_attn_fused.py'}<=expected.keys()
    for name,data in expected.items():compile(data,name,'exec')
    budget=(HERE/'recipe/budget.json').read_bytes();assert json.loads(budget)==dict(seconds=900,test_time_adaptation=False)
    assert json.loads((root/'budget.json').read_bytes())==dict(test_time_adaptation=False)
    expected['budget.json']=budget
    assert {p.name:p.read_bytes() for p in (HERE/'recipe').iterdir()}==expected
    with tarfile.open(archive) as tf:
        ms=tf.getmembers();assert len(ms)==len(expected) and all(m.isfile() for m in ms)
        assert {m.name:tf.extractfile(m).read() for m in ms}==expected
    digest=lambda data:hashlib.sha256(data).hexdigest()
    size=archive.stat().st_size;assert size<=64*2**20
    print(json.dumps(dict(bytes=size,sha256=digest(archive.read_bytes()),files={k:digest(v) for k,v in sorted(expected.items())},seconds=900),indent=2))

if __name__=='__main__':main(Path(sys.argv[1]))
