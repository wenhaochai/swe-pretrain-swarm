"""Check held memory layout, packed-document isolation, gradients and paired timings."""
import argparse,sys
from pathlib import Path
from statistics import median
from time import perf_counter
import torch
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--seed',type=int,default=56);a=p.parse_args()
sys.path.insert(0,str(Path(a.source).resolve()));import model
sys.path.insert(0,str(Path(__file__).resolve().parent));from tap_major import dynamic_sconv_tap_major
ops=(model.dynamic_sconv,dynamic_sconv_tap_major); torch.set_num_threads(1);torch.manual_seed(a.seed)
for n in (1,2,3,4,128,2048,8192):
    h,d,c=2,512,128
    args=[torch.randn(shape,dtype=dt).requires_grad_() for shape,dt in (((n,c),torch.bfloat16),((n,d),torch.bfloat16),((4,1,c),torch.float32),((4*h,d),torch.float32))];v=torch.randn_like(args[0]);docs=torch.arange(n)//max(1,n//7);mask=[(docs[k:]==docs[:-k]).float().unsqueeze(-1) for k in (1,2,3)]
    def run(k,back):
        with torch.set_grad_enabled(back):
            y=ops[k](*args,*mask,h)
            if back:return y,torch.autograd.grad(y,args,v,allow_unused=False)
            return y
    y,g=run(0,True);z,j=run(1,True);assert torch.equal(y,z)
    err=[(u.float()-v.float()).norm().item()/max(u.float().norm().item(),1e-12) for u,v in zip(g,j)]
    print('n',n,'grad rel L2 x,dyn,static,proj',err,flush=True)
    # Segmented forward must reproduce the joint reference including tiny documents.
    pieces=[]
    for seg in docs.unique_consecutive():
        sel=docs==seg; xx,dd=args[0][sel],args[1][sel];mm=[torch.ones(max(0,len(xx)-i),1) for i in (1,2,3)]
        pieces.append(ops[1](xx,dd,*args[2:],*mm,h))
    assert torch.equal(torch.cat(pieces),y)
    if n<128:continue
    for back in (False,True):
        times=[[],[]];run(0,back);run(1,back)
        for r in range(8):
            for k in ((0,1) if r%2==0 else (1,0)):
                t=perf_counter()
                for _ in range(3):run(k,back)
                times[k].append((perf_counter()-t)/3)
        print(n,'fwd+bwd' if back else 'fwd','pairs',list(zip(*times)),'ms',*[median(x)*1000 for x in times],'paired_speedup',median(x/y for x,y in zip(*times)),flush=True)
