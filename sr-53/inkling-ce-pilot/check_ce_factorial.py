"""Same-input factorial; time complete loss and backward, not an optimizer step."""
import json,statistics,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from bounded_ce import bounded_ce

torch.set_num_threads(1);torch.manual_seed(5318);n,v,d=513,128256,32
W=(torch.randn(v,d)*.1).requires_grad_();orders=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1));times=[]
for order in ((0,1,2,3),)+orders:
    h=torch.randn(n,d).bfloat16().requires_grad_();y=torch.randint(v,(n,));dt=[0.]*4;base=None
    for arm in order:
        start=time.perf_counter();l=bounded_ce(h,W,y,arm//2,share_cast=bool(arm%2));dh,dw=torch.autograd.grad(l,(h,W));dt[arm]=time.perf_counter()-start
        if base is None:base=(l.detach(),dh,dw)
        else:assert all(torch.equal(a,b) for a,b in zip(base,(l,dh,dw)))
        del l,dh,dw
    times.append(dt)
rows=times[1:];print(json.dumps(dict(seconds=rows,medians=list(map(statistics.median,zip(*rows))),comparisons={name:dict(median_ratio=statistics.median(r[a]/r[b] for r in rows),wins=sum(r[b]<r[a] for r in rows)) for name,a,b in [('retain_fresh',0,2),('retain_shared',1,3),('share_K0',0,1),('share_K1',2,3),('combined',0,3)]})))
