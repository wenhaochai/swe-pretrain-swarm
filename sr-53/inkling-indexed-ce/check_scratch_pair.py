"""Same-input paired timing; use check_scratch.py for separate-process RSS."""
import statistics,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from indexed_ce import ce_chunk
from scratch_ce import ce_chunk_scratch

torch.set_num_threads(1);torch.manual_seed(5350);n,v,d=256,128256,64
W=torch.randn(v,d).bfloat16();buf=[torch.empty(n,v,dtype=torch.bfloat16) for _ in range(2)];pairs=[]
for i in range(9):
    h=torch.randn(n,d).bfloat16();y=torch.randint(v,(n,));y[::3]=v-1;w=torch.rand(n);w[::5]=0;inv=1/w.sum();loss=[None,None];dt=[0,0]
    for k in ((0,1) if i%2 else (1,0)):
        start=time.perf_counter();loss[k]=(ce_chunk,ce_chunk_scratch)[k](h,W,y,w,inv,buf[k]);dt[k]=time.perf_counter()-start
    assert torch.equal(loss[0],loss[1]) and torch.equal(*buf)
    if i:pairs.append(dt[0]/dt[1])
print('indexed/scratch paired times:',pairs,'median:',statistics.median(pairs))
