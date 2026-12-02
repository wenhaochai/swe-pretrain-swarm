"""Identical post-reduction gradients, controlled synthetic rank clocks, actual submitted optimizer."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

SHA='6187eace7666dcd684761f2a819f473b4ad81d50e69459fef635be54ccc2c8ca'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'d-packed-mlp-abba'))
from smoke_test import CFG


def main(job,out,seed):
    src=(job/'train.py').read_bytes()
    assert hashlib.sha256(src).hexdigest()==SHA
    sys.path.insert(0,str(job))
    import train
    tree=ast.parse(src)
    matches=[n.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='t_eff' for t in n.targets)]
    expr,=matches
    code=compile(ast.Expression(expr),'<submitted effective step>','eval')
    args=SimpleNamespace(steps=4959,train_seconds=320.)
    def factor(step,t):
        return train.lr_factor(eval(code,dict(step=step,args=args,clock=SimpleNamespace(total=lambda:t))),args.steps)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(seed)
    initial=train.M.Inkling2Mini(dict(train.M.CONFIG,**CFG));initial.init_weights(seed)
    rows=[]
    for method,delta in [('local',0.),('local',.001),('local',1.),('shared_time',1.),('step_only',1.)]:
        a,b=copy.deepcopy(initial),copy.deepcopy(initial)
        opts=[train.MuonH(a),train.MuonH(b)]
        gen=torch.Generator().manual_seed(seed+1)
        updates=[]
        for j,t in enumerate((20.,160.,161.,162.)):
            step=100+j
            local=[t,t+delta]; factors=[factor(step,x) for x in local]
            if method=='shared_time': factors=[factors[0]]*2
            if method=='step_only': factors=[train.lr_factor(step,args.steps)]*2
            for x,y in zip(a.parameters(),b.parameters(),strict=True):
                g=torch.randn(x.shape,generator=gen); x.grad=g; y.grad=g.clone()
            for opt,f in zip(opts,factors): opt.step(.01*f,.004*f)
            bad=0; elems=0; maxabs=0.; clipped_bad=0
            for x,y in zip(a.parameters(),b.parameters(),strict=True):
                assert torch.isfinite(x).all() and torch.isfinite(y).all()
                clipped_bad+=int(not torch.equal(x.grad,y.grad))
                diff=(x.detach()-y.detach()).abs(); cnt=(diff!=0).sum().item()
                bad+=int(cnt>0); elems+=cnt; maxabs=max(maxabs,diff.max().item())
            assert clipped_bad==0
            updates.append(dict(step=step,local_clocks=local,used_factors=factors,changed_tensors=bad,
                                changed_elements=elems,max_abs=maxabs,different_clipped_gradients=clipped_bad))
        flags=[r['changed_tensors']!=0 for r in updates]
        assert flags==([False,True,True,True] if method=='local' and delta else [False]*4),(method,delta,flags)
        rows.append(dict(method=method,delta_seconds=delta,updates=updates))
    with out.open('x') as f: json.dump(dict(scope='single-process optimizer replica test; imposed clocks and shared synthetic gradients',
            seed=seed,torch=str(torch.__version__),train_sha256=SHA,parameters=len(list(initial.parameters())),rows=rows),f,indent=1)
    for r in rows: print(r['method'],r['delta_seconds'],[(u['changed_tensors'],u['max_abs']) for u in r['updates']],flush=True)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('requires assertions enabled')
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]),int(sys.argv[3]))
