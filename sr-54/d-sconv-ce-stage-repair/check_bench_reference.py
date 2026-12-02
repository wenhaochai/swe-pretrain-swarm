"""Compare benchmark-only CE reference against the old dense expression."""
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE/'job'))
from bench_h100 import bf16_max_ulp,ce_reference,NONFINITE_ULP


def main(out):
    torch.manual_seed(54);torch.set_num_threads(1);rows=[]
    for n,v in ((1,1),(32,513),(33,513),(65,128256),(91,128)):
        lf=torch.randn(n,v).bfloat16();w=torch.rand(n);w[::7]=0;t=torch.randint(v,(n,));t[0]=v-1
        z=lf.float();lse=torch.logsumexp(z,-1);inv=1./n
        grad=((torch.exp(z-lse[:,None])-F.one_hot(t,v).float())*(w*inv)[:,None]).bfloat16()
        loss=((lse-z.gather(1,t[:,None]).squeeze(1))*w).sum()
        for k in (1,32):
            g,l=ce_reference(lf,t,w,inv,k);gdiff=int((g.view(torch.int16)!=grad.view(torch.int16)).sum());ldiff=float((l-loss).abs());rows.append(dict(n=n,v=v,chunk=k,grad_bits_different=gdiff,loss_abs=ldiff));assert gdiff==0 and ldiff==0,rows[-1]
    vals=torch.arange(65536).short().view(torch.bfloat16);f=vals[torch.isfinite(vals)];f=f[torch.argsort(f.float())];assert bf16_max_ulp(f[:-1,None],f[1:,None])==1
    assert bf16_max_ulp(vals[~torch.isfinite(vals)][:,None],vals[~torch.isfinite(vals)][:,None])==NONFINITE_ULP
    for bits,expected in [((0,32768),0),((32769,1),2),((32639,65407),65278)]:assert bf16_max_ulp(vals[bits[0]].view(1,1),vals[bits[1]].view(1,1))==expected
    a=torch.zeros(1025,1025,dtype=torch.bfloat16);b=a.clone();b[-1,-1]=vals[17];assert bf16_max_ulp(a.T,b.T)==17
    with out.open('x') as f:json.dump(dict(ce=rows,ulp='finite adjacency, nonfinite collection, signed zero, opposite signs, strided chunk tail passed'),f,indent=1)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    main(Path(sys.argv[1]))
