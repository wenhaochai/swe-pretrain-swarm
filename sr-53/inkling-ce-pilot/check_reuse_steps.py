"""Matched train crops with complementary baseline/reuse CE updates."""
import json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));import train as P
from check_deferred_ddp import digest
from indexed_ce import ce_chunk
from reuse_ce import reuse_ce

seed=5353;T=258;torch.set_num_threads(1)
c=dict(P.M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
data=np.memmap('/data/train/tokens.bin',np.uint32,'r');offsets=np.random.default_rng(seed).integers(len(data)-T+1,size=4)
def run(order):
    torch.manual_seed(seed);m=P.TrainNet(c);m.net.init_weights(seed);opt=P.MuonH(m.net);m.check=None;trace=[];times=[]
    for o,k in zip(offsets,order):
        ids=torch.from_numpy(data[o:o+T].astype(np.int64))[None];cu,mx=P.M.doc_boundaries(ids);m.fn=(ce_chunk,reuse_ce)[k]
        w=time.perf_counter();p=time.process_time();m.zero_grad(set_to_none=True);l=m(ids,cu,mx);l.backward();fb=(time.perf_counter()-w,time.process_time()-p)
        trace.append((l.item(),digest({n:v.grad for n,v in m.named_parameters()})))
        w=time.perf_counter();p=time.process_time();opt.step(.006,.002);times.append((fb[0]+time.perf_counter()-w,fb[1]+time.process_time()-p))
    return trace,(digest(m.state_dict()),digest(opt.state_dict())),times

order=(0,1,0,1);a,sa,ta=run(order);b,sb,tb=run([1-k for k in order]);assert a==b and sa==sb
for j,clock in enumerate(('wall','process')):
    pairs=[(x[j],y[j]) if not k else (y[j],x[j]) for k,x,y in zip(order,ta,tb)];print(json.dumps(dict(clock=clock,base_reuse_s=pairs,post_first_summed=sum(x for x,y in pairs[1:])/sum(y for x,y in pairs[1:]))))
print('equal losses and gradient hashes',len(a),'final model and optimizer',*sa)
