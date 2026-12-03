"""Verify one constructor argument changes in the timed recipe; never extract archives."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
CONTROL=HERE.parent/'data-ref-v2-15m'

def main(archive):
    manifest=json.loads((CONTROL/'check.json').read_text());files={p.name:p.read_bytes() for p in (CONTROL/'recipe').iterdir()};digest=lambda b:hashlib.sha256(b).hexdigest()
    assert {k:digest(v) for k,v in files.items()}==manifest['files'] and {p.name:p.read_bytes() for p in Path('/opt/start/data_ref').glob('*.py')}=={k:v for k,v in files.items() if k.endswith('.py')}
    old=b'                    max_queue=40,\n';new=old.replace(b'40',b'12');assert files['train.py'].count(old)==1;files['train.py']=files['train.py'].replace(old,new)
    assert {p.name:p.read_bytes() for p in (HERE/'recipe').iterdir()}==files and json.loads(files['budget.json'])=={'seconds':900,'test_time_adaptation':False}
    with tarfile.open(archive) as f:
        members=f.getmembers();assert len(members)==len(files) and all(m.isfile() and m.name in files and f.extractfile(m).read()==files[m.name] for m in members) and len({m.name for m in members})==len(files)
    for name,src in files.items():
        if name.endswith('.py'):compile(src,name,'exec')
    calls=[n for n in ast.walk(ast.parse(files['train.py'])) if isinstance(n,ast.Call) and ast.unparse(n.func)=='ES.ExtraWindowStream'];assert len(calls)==1;args={k.arg:k.value for k in calls[0].keywords};cap=ast.literal_eval(args['max_queue']);assert cap==12 and ast.unparse(args['target_T'])=='cur_T'
    spec=importlib.util.spec_from_file_location('candidate_es',HERE/'recipe/extra_stream.py');es=importlib.util.module_from_spec(spec);spec.loader.exec_module(es)
    s=es.ExtraWindowStream('/data/train',SimpleNamespace(bos_id=0,eos_id=1),None,rank=0,world=8,discovered_info={'weights':[]},max_queue=cap,target_T=16384);assert s._win_q.maxlen==12 and s._target_T==16384;s.set_target_T(32768);assert s._target_T==32768
    size=archive.stat().st_size;assert size<=64*2**20
    print(json.dumps(dict(sha256=digest(archive.read_bytes()),bytes=size,files=len(files),control_sha256=manifest['sha256'],delta='train.py ES.ExtraWindowStream max_queue 40 -> 12 only',seconds=900,smoke='constructor capacity and 16K -> 32K setter, no workers launched',dispatched=False),indent=2))

if __name__=='__main__':main(Path(sys.argv[1]))
