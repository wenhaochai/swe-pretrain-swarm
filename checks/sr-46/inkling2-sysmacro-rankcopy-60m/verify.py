"""Check exact archive ancestry, entire lookup replacement, and untouched readout."""
from pathlib import Path
import hashlib,json,sys,tarfile
ws=Path('/workspace');h=lambda b:hashlib.sha256(b).hexdigest()
def read(name,pin):
    p=ws/name;assert h(p.read_bytes())==pin
    with tarfile.open(p,'r:gz') as t:
        ms=t.getmembers();assert len(ms)==len({m.name for m in ms})==10 and all(m.isfile() and Path(m.name).name==m.name for m in ms)
        return {m.name:t.extractfile(m).read() for m in ms}
a=read('inkling2-sysmacro-copy-60m.tar.gz','60d8bdd65baa1d06ce647319d5fc44ff7a0340afb4a6680805f5c2eb2c7dd661');b=read('inkling2-sysmacro-rankcopy-60m.tar.gz','4ae4344bd826a1b02e412a51f1763f626941d44254e169f11ed4b55857f5a321')
assert not sys.flags.optimize and a.keys()==b.keys() and [k for k in a if a[k]!=b[k]]==['model.py']
src=ws/'inkling2-sysmacro-rankcopy46';assert all((src/k).read_bytes()==v for k,v in b.items())
pre,remainder=a['model.py'].decode().split('def _copy_candidates(');_,post=remainder.split('def _copy_mix_(');rank=(ws/'hydra-copyrank46/rank.py').read_text().split('def ranked(')[1];assert b['model.py'].decode()==pre+'def _copy_candidates('+rank+'\n\ndef _copy_mix_('+post
assert json.loads(b['budget.json'])=={'seconds':3600,'test_time_adaptation':True};print('10 archive members verified, only candidate lookup body differs; mixture and training unchanged.')
