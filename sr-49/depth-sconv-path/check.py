"""Audit packaged source without executing archives; exercise matching worktree model on CPU."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import torch

HERE=Path(__file__).resolve().parent
RECIPE=HERE.parent/'ink18-system-macro-60m'/'recipe'
sys.path.insert(0,str(RECIPE))
import model


def audit(archive):
    with tarfile.open(archive) as tar:
        src={Path(m.name).name:tar.extractfile(m).read() for m in tar if m.isfile() and m.name.endswith('.py')}
    def definition(source):
        return ast.dump(next(f for f in ast.parse(source).body if isinstance(f,ast.FunctionDef) and f.name=='static_sconv'))
    assert definition(src['model.py'])==definition((RECIPE/'model.py').read_bytes())
    refs=[k for k,s in src.items() if k!='inkling_static_sconv.py' and b'inkling_static_sconv' in s]
    assert not refs and 'inkling_static_sconv.py' in src
    calls={}
    for f in ast.parse(src['model.py']).body:
        if isinstance(f,ast.FunctionDef):
            n=sum(isinstance(a,ast.Call) and isinstance(a.func,ast.Name) and a.func.id=='static_sconv' for a in ast.walk(f))
            if n:calls[f.name]=n
    assert sum(calls.values())==4 and model.static_sconv.__module__=='model'
    return dict(file=archive.name,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),static_calls=calls)


def case(lengths,dtype,tail_only):
    torch.manual_seed(49);n=sum(lengths);d=17
    x=torch.randn(n,d).to(dtype).requires_grad_();w=torch.randn(4,1,d).requires_grad_()
    doc=torch.arange(len(lengths)).repeat_interleave(torch.tensor(lengths));same=[(doc[lag:]==doc[:-lag]).float().unsqueeze(1) for lag in (1,2,3)]
    scale=5**-.5;y=model.static_sconv(x,w,*same,scale)
    g=torch.randn_like(y)
    if tail_only:g[:-1]=0
    dx,dw=torch.autograd.grad(y,(x,w),g)
    xr=x.detach().double().requires_grad_();wr=w.detach().double().requires_grad_();rows=[]
    for sub in xr.split(lengths):
        for i in range(len(sub)):
            rows.append((sub[i]+sum(sub[i-k]*wr[k,0] for k in range(min(i+1,4))))*scale)
    ref=torch.stack(rows);rx,rw=torch.autograd.grad(ref,(xr,wr),g.double())
    errors={}
    for key,a,b in [('y',y,ref),('dx',dx,rx),('dw',dw,rw)]:
        b=b.detach().to(a.dtype);errors[key]=float((a.detach()-b).abs().max());torch.testing.assert_close(a,b,rtol=1e-5,atol=3e-6)
    if tail_only:assert all(float(dw[k].abs().sum())>0 for k in range(4))
    return dict(dtype=str(dtype),lengths=lengths,tail_only=tail_only,max_abs=errors)


if __name__=='__main__':
    torch.set_num_threads(1);archives=[audit(Path(p)) for p in sys.argv[1:]];assert len(archives)==3
    print(json.dumps(dict(archives=archives,cases=[case(l,d,t) for d in (torch.float32,torch.bfloat16) for l,t in [([1,2,1],False),([1,2,63,1,65],False),([1,2,63,1,65],True)]]),indent=2))
