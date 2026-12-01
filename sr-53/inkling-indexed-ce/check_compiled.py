"""Compare the two compiled CPU CE kernels. Pass the pinned CE pilot directory."""
import json,statistics,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
from paired_ce import reference,ce_chunk

torch.set_num_threads(1);torch.manual_seed(5303)
n,v,d=256,128256,64
W=torch.randn(v,d).bfloat16();out=[torch.empty(n,v,dtype=torch.bfloat16) for _ in range(3)]
backend=sys.argv[2] if len(sys.argv)>2 else 'inductor';assert backend in ('inductor','eager-control')
fns=[(torch.compile(f,backend='inductor',fullgraph=True,dynamic=False) if backend=='inductor' else f) for f in (reference,ce_chunk)]
times=[[],[]];first=[None,None];eager_drift=[]
for rep in range(5):
    h=torch.randn(n,d).bfloat16();y=torch.randint(v,(n,));y[::3]=v-1
    w=torch.ones(n);args=(h,W,y,w,w.sum().reciprocal());loss=[None,None]
    for k in ((0,1) if rep in (0,1,4) else (1,0)):
        start=time.perf_counter();loss[k]=fns[k](*args,out[k]);dt=time.perf_counter()-start
        if rep==0:first[k]=dt
        else:times[k].append(dt)
    assert torch.equal(loss[0],loss[1]) and torch.equal(out[0],out[1]),f'compiled parity failed at batch {rep}'
    eager=reference(*args,out[2]);eager_drift.append(dict(loss_delta=(loss[0]-eager).item(),changed_buffer_entries=(out[0]!=out[2]).sum().item()))
print(json.dumps(dict(backend=backend,first_s=first,warm_median_s=list(map(statistics.median,times)),warm_s=times,eager_reference_vs_selected_reference=eager_drift)))
