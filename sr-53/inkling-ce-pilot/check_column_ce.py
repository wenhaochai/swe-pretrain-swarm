"""Layout sanity plus matched full-vocabulary update timings; stop on any parity failure."""
import hashlib,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));import train as P
from paired_ce import ExplicitCE,ce_chunk
from column_ce import ColumnCE,column_grad

torch.set_num_threads(1);seed=5335;torch.manual_seed(seed)
for n in (257,2047):
    W=torch.randn(2048,32).bfloat16();h=torch.randn(n,32).bfloat16();y=torch.randint(len(W),(n,));w=torch.ones(n);inv=1/w.sum();outs=[]
    for g in (h.new_empty(n,len(W)),column_grad(h,W,y)):
        loss=torch.zeros(())
        for i in range(0,n,256):
            sl=slice(i,i+256);loss+=ce_chunk(h[sl],W,y[sl],w[sl],inv,g[sl])
        outs.append((loss,g,g@W,g.t()@h))
    diffs=[(a!=b).sum().item() for a,b in zip(*outs)];print(n,'loss/g/dH/dW changed entries',diffs,flush=True);assert not any(diffs)

def digest(ts):
    d=hashlib.sha256()
    for v in ts:d.update(memoryview(v.detach().reshape(-1).contiguous().view(torch.uint8).numpy()).cast('B'))
    return d.hexdigest()
T=258;data=np.memmap('/data/train/tokens.bin',np.uint32,'r');xs=[torch.from_numpy(data[i:i+T].astype(np.int64))[None] for i in np.random.default_rng(seed).integers(len(data)-T+1,size=8)]
c=dict(P.M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
def replay(reverse):
    torch.manual_seed(seed);m=P.TrainNet(c);m.net.init_weights(seed);m.fn=ce_chunk;m.check=None;opt=P.MuonH(m.net);rows=[];dt=[]
    for i,ids in enumerate(xs):
        k=int(i%4 in (1,2))^reverse;P.ExplicitCE=(ExplicitCE,ColumnCE)[k];cu,mx=P.M.doc_boundaries(ids);start=time.perf_counter();m.zero_grad(set_to_none=True);loss=m(ids,cu,mx);loss.backward();mid=time.perf_counter();rows.append((loss.item(),digest(p.grad for p in m.parameters() if p.grad is not None)));begin=time.perf_counter();opt.step(.006,.002);dt.append((k,(mid-start)+(time.perf_counter()-begin)))
    return rows,digest(m.state_dict().values()),dt
x,y=replay(0),replay(1);print('first differing gradient step',next((i for i,(a,b) in enumerate(zip(x[0],y[0])) if a!=b),None),flush=True);assert x[:2]==y[:2];ratios=[b/a if k else a/b for (k,a),(_,b) in zip(x[2][2:],y[2][2:])];print('ratios',ratios,'median',statistics.median(ratios),'model',x[1])
