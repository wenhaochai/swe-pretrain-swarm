"""CPU MuonH product-reuse parity, including a single-op rounding control."""
import copy
import inspect
import json
from pathlib import Path
import sys
import textwrap

import torch

PARENT = Path(__file__).resolve().parents[1] / 'd-packed-mlp-abba'
sys.path.insert(0, str(PARENT))
import smoke_test
sys.path.insert(0, str(PARENT / 'job'))
import model as M
PRODUCTION = dict(M.CONFIG)
smoke_test.setup_model()
import train


def stock(g,buf,m):
    return torch._foreach_add(g, torch._foreach_mul(buf, m))


def scratch(g,buf,m):
    upd = torch._foreach_mul(buf,m)
    torch._foreach_add_(upd,g)
    return upd


def alpha(g,buf,m):
    return torch._foreach_add(g,buf,alpha=m)


def changed(a,b):
    return sum((x!=y).sum().item() for x,y in zip(a,b,strict=True))


def modified_step():
    source = textwrap.dedent(inspect.getsource(train.MuonH.step))
    old = 'upd = torch._foreach_add(g, torch._foreach_mul(self.buf, self.m))'
    assert source.count(old)==1
    local = {}
    exec(source.replace(old,'upd = scratch(g, self.buf, self.m)'),dict(vars(train),scratch=scratch),local)
    return local['step']


def state(a,b):
    if isinstance(a,torch.Tensor):
        assert a.dtype==b.dtype and torch.isfinite(a).all() and torch.equal(a,b)
        return 1
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return sum(state(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return sum(state(x,y) for x,y in zip(a,b,strict=True))
    assert a==b
    return 0


def trajectory():
    a=M.Inkling2Mini(M.CONFIG)
    a.init_weights(54)
    b=copy.deepcopy(a)
    x,y=train.MuonH(a),train.MuonH(b)
    step=modified_step()
    rows=[]
    for i in range(6):
        ids=torch.randint(M.CONFIG['vocab']-2,(32,))
        ids[5]=M.EOS_ID
        cu,_=M.doc_boundaries(ids.view(1,-1))
        losses=[]
        for m in (a,b):
            h=m.hidden(ids,cu,32)
            gw=torch.empty_like(m.lm_head.weight)
            w=torch.ones(32)
            w[-1]=0
            loss=train.ChunkedCE.apply(h,m.lm_head.weight,ids.roll(-1),w,17,gw)
            loss.backward()
            m.lm_head.weight.grad=gw
            losses.append(loss.detach())
        state(*losses)
        state([p.grad for p in a.parameters()],[p.grad for p in b.parameters()])
        sx=x.step(.02,.008)
        sy=step(y,.02,.008)
        state(sx,sy)
        rows.append(dict(loss=losses[0].item(),model=state(a.state_dict(),b.state_dict()),
                         optimizer=state(x.state_dict(),y.state_dict())))
        a.zero_grad(set_to_none=True)
        b.zero_grad(set_to_none=True)
    return rows


def main(path):
    torch.manual_seed(54)
    g=[torch.randn(128,97),torch.randn(64,128).T]
    buf=[torch.randn_like(p) for p in g]
    ref=stock(g,buf,.95)
    g0,b0=[p.clone() for p in g],[p.clone() for p in buf]
    res=scratch(g,buf,.95)
    state(res,ref)
    state(g,g0)
    state(buf,b0)
    assert not {p.data_ptr() for p in res} & {p.data_ptr() for p in g+buf}
    neg=changed(alpha(g,buf,.95),ref)
    # Count shapes from the production configuration without allocating weights.
    cfg=PRODUCTION
    with torch.device('meta'):
        model=M.Inkling2Mini(cfg)
    mats=[p for block in model.layers for p in block.parameters() if p.ndim==2]
    out=dict(torch=str(torch.__version__),scratch_differences=changed(res,ref),alpha_differences=neg,
             probe_elements=sum(p.numel() for p in g),matrix_count=len(mats),
             production_hidden=cfg['hidden'],production_layers=cfg['layers'],
             one_list_bytes=sum(p.numel()*p.element_size() for p in mats),trajectory=trajectory())
    print(json.dumps(out),flush=True)
    with path.open('x') as f: json.dump(out,f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('requires assertions')
    main(Path(sys.argv[1]))
