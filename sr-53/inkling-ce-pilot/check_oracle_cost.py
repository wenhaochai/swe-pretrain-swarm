"""Compare full-length synthetic oracle cost to the published native-gate parent."""
from pathlib import Path
import subprocess,sys,time
import torch
src=Path(__file__).resolve().parent;sys.path.insert(0,str(src))
from interior_gpu_gate import case,oracle

ref='6f0d4c55:sr-53/inkling-ce-pilot/interior_oracle.py';base={}
exec(compile(subprocess.check_output(['git','-C',str(src),'show',ref]),ref,'exec'),base)
torch.set_num_threads(1);total=[0.,0.]
for rank,w,first in ((0,0,0),(1,0,1),(0,1024,1),(1,1024,0)):
    args=case(rank);res={};times={}
    for i in (first,1-first):
        t=time.process_time();res[i]=(base['oracle'],oracle)[i](*args,w);times[i]=time.process_time()-t;total[i]+=times[i]
    assert all(torch.isfinite(x).all() and torch.equal(x,y) for x,y in zip(res[0],res[1]))
    print(rank,w,'baseline/candidate seconds',times[0],times[1],flush=True)
print('all outputs/LSE exact; summed CPU process ratio',total[0]/total[1])
