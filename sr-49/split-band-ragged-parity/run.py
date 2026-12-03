"""CPU FP32 parity of the unmodified donor split function, not a CUDA dispatch test."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile

os.environ['TRITON_INTERPRET'] = '1'
import torch

DONOR = 'e24b083e:sr-32/exp08a-b60m-ink16-dsir-sysmacro/inkling_attn_fused.py'


def dense(xs, lengths, rel):
    q,k,v,r,p,s = xs
    outs = []
    for Q,K,V,R,S in zip(*(x.double().split(lengths) for x in (q,k,v,r,s))):
        t,h,d = Q.shape
        K,V = (x.repeat_interleave(h//x.shape[1], dim=1) for x in (K,V))
        idx = torch.arange(t)
        lag = idx[:,None] - idx
        scores = torch.einsum('qhd,khd->hqk', Q,K) / d**.5
        bias = (R @ p.double().T).transpose(0,1).gather(-1, lag.clamp(0,rel-1).expand(h,-1,-1))
        scores = (scores + bias * (lag < rel)).masked_fill(lag < 0, -torch.inf)
        probs = torch.cat((scores, S.T.unsqueeze(-1)), dim=-1).softmax(-1)[:,:,:-1]
        outs.append(torch.einsum('hqk,khd->qhd', probs,V))
    return torch.cat(outs)


def test(mod, lengths, rel, seed):
    n,h,kv,d,dr = sum(lengths),4,2,32,16
    torch.manual_seed(seed)
    shapes = [(n,h,d),(n,kv,d),(n,kv,d),(n,h,dr),(rel,dr),(n,h)]
    xs = [(torch.randn(shape)*scale).requires_grad_() for shape,scale in zip(shapes,[1,1,1,.5,.3,1])]
    lens = torch.tensor(lengths, dtype=torch.int32)
    end = lens.cumsum(0,dtype=torch.int32)
    ds,de = ((x.repeat_interleave(lens)) for x in (end-lens,end))
    meta = mod.precompute_attn_bounds(ds,de,n,rel,True,rel,max(lengths))[2]
    far = sum(max(0,i-rel) for i in lengths)
    if far:
        fq,fk,cu,mx = meta[1]
        assert fq.numel()==fk.numel()==cu[-1].item()==far and mx==max(lengths)-rel
    else:
        assert meta[1] is None
    out = mod.SplitBandInklingAttn.apply(*xs,ds,de,rel,meta)
    ref = dense(xs,lengths,rel)
    upstream = torch.randn_like(out)
    got = [out,*torch.autograd.grad(out,xs,upstream)]
    expected = [ref,*torch.autograd.grad(ref,xs,upstream.double())]
    err = {}
    for name,a,b in zip(('out','dq','dk','dv','dr','dp','dsink'),got,expected):
        b = b.float(); torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5,msg=lambda msg: name+': '+msg)
        err[name] = float((a.detach()-b.detach()).abs().max())
    return dict(lengths=lengths,rel=rel,far_rows=far,max_abs_error=err)


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/'inkling_attn_fused.py'; p.write_bytes(subprocess.check_output(['git','show',DONOR]))
        spec = importlib.util.spec_from_file_location('inkling_attn_fused',p)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        # Triton 3.6's interpreter calls int(array([x])) for scalar loop bounds;
        # NumPy 2.5 rejects that. Only unwrap singleton interpreted range arguments.
        mod.range = lambda *args: range(*(int(a.handle.data.item()) if hasattr(a,'handle') else a for a in args))
        cases =[([1,31,32,17],32),([33,1,63,64,65],32),([64,65,129,1],64),([3,1025,1],1024)]
        rows = [test(mod,l,r,4900+i) for i,(l,r) in enumerate(cases)]
        print(json.dumps(dict(donor=DONOR,torch=str(torch.__version__),rows=rows),indent=2))


if __name__=='__main__': main()
