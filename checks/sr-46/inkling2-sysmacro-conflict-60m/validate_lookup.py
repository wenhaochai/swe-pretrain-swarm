"""Independent online group parity including longer-order overrides, EOS and high token IDs."""
import ast,itertools,hashlib,json,tarfile
import numpy as np
from pathlib import Path
w=Path('/workspace');a=w/'inkling2-sysmacro-rankcopy-60m.tar.gz';b=w/'inkling2-sysmacro-conflict-60m.tar.gz'; h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert h(a)=='4ae4344bd826a1b02e412a51f1763f626941d44254e169f11ed4b55857f5a321' and h(b)=='6173ac873e7fb434fd4c902f025a7368e8198aa86b9229837fc06224084285e2'
def members(p):
    with tarfile.open(p,'r:gz') as t:
        files=t.getmembers();assert len(files)==len({m.name for m in files})==10 and all(m.isfile() and Path(m.name).name==m.name for m in files);return {m.name:t.extractfile(m).read() for m in files}
x,y=members(a),members(b);assert set(x)==set(y) and [k for k in x if x[k]!=y[k]]==['model.py'];assert all((w/'inkling2-sysmacro-conflict46'/k).read_bytes()==v for k,v in y.items());assert json.loads(y['budget.json'])=={'test_time_adaptation':True,'seconds':3600}
ref=w/'hydra-copyagree46/run.py';assert h(ref)=='5041186e29c2518345cdc8f4da352633811d7ed9e6123ea046a8ed39ee2e874c'
for src,name in [(y['model.py'],'_copy_candidates'),(ref.read_bytes(),'choices')]:
    t=ast.parse(src);t.body=[n for n in t.body if getattr(n,'name',None)==name];exec(compile(t,name,'exec'))
rng=np.random.default_rng(5221);eos=65534;seen=set();rows=0
for n in range(10):
    for row in itertools.product([0,3,eos],repeat=n):
        cand,flag=_copy_candidates(row,eos);expected=list(choices(row,eos));assert cand.tolist()==[x[0] for x in expected] and flag.tolist()==[x[2]==3 for x in expected];rows+=1
for n in [128,512,32768]:
    row=rng.choice([7,65535,0,8,eos],size=n);row[:120]=np.tile([0,65535,7,0,65535,8],20);a,f=_copy_candidates(row,eos);triples=list(choices(row,eos));assert np.array_equal(a,[x[0] for x in triples]) and np.array_equal(f,[x[2]==3 for x in triples]);seen.update((k,c) for _,k,c in triples);cut=n//3;row[cut:]=42;b,g=_copy_candidates(row,eos);assert np.array_equal(a[:cut],b[:cut]) and np.array_equal(f[:cut],g[:cut]);
for k in (2,4,8):
    key=list(range(80,80+k)); row=[]
    for i,successor in enumerate([11,11,12,13]):
        row += [51+i]+key+[successor]
    picks,flags=_copy_candidates(row,eos);triples=list(choices(row,eos));assert np.array_equal(picks,[x[0] for x in triples]) and np.array_equal(flags,[x[2]==3 for x in triples]);seen.update((order,conf) for _,order,conf in triples)
assert {(k,c) for k in (2,4,8) for c in (1,2,3)}<=seen
print('Ten-member archive diff verified; only model.py changes. Online parity:',rows,'exhaustive rows plus three random/periodic rows up to 32K; all orders and evidence classes covered.')
