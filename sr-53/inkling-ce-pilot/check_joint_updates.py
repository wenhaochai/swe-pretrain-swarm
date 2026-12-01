"""Matched complete CPU updates with complementary arms and all-reference control."""
import hashlib,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));import train as P
from paired_ce import ExplicitCE,ce_chunk
from joint_ce import JointCE,subtile_ce

def digest(ts):
    d=hashlib.sha256()
    for v in ts:d.update(memoryview(v.detach().reshape(-1).contiguous().view(torch.uint8).numpy()).cast('B'))
    return d.hexdigest()

torch.set_num_threads(1);seed=5338;T=258;data=np.memmap('/data/train/tokens.bin',np.uint32,'r');xs=[torch.from_numpy(data[i:i+T].astype(np.int64))[None] for i in np.random.default_rng(seed).integers(len(data)-T+1,size=10)]
c=dict(P.M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
def replay(reverse,control=False):
    torch.manual_seed(seed);m=P.TrainNet(c);m.net.init_weights(seed);m.check=None;opt=P.MuonH(m.net);rows=[];dt=[]
    for i,ids in enumerate(xs):
        k=int(i%4 in (1,2))^reverse;P.ExplicitCE,m.fn=(ExplicitCE,ce_chunk) if control or not k else (JointCE,subtile_ce);cu,mx=P.M.doc_boundaries(ids)
        start=time.perf_counter();m.zero_grad(set_to_none=True);l=m(ids,cu,mx);l.backward();mid=time.perf_counter();rows.append((l.item(),digest(p.grad for p in m.parameters() if p.grad is not None)));start2=time.perf_counter();opt.step(.006,.002);dt.append((k,(mid-start)+(time.perf_counter()-start2)))
    return rows,digest(m.state_dict().values()),dt
x,control,y=replay(0),replay(0,True),replay(1);assert x[:2]==y[:2]==control[:2];ratios=[]
for (k,a),(j,b) in zip(x[2][2:],y[2][2:]):
    assert j!=k;ratios.append(b/a if k else a/b)
print('matched ratios',ratios,'median',statistics.median(ratios),'wins',sum(r>1 for r in ratios),'control label medians',[statistics.median(t for k,t in control[2][2:] if k==i) for i in range(2)],'model',x[1])
