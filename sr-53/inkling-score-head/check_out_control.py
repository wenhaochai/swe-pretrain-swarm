"""Compact/compact/direct labels in all six orders on identical train excerpts."""
from itertools import permutations
from pathlib import Path
import json,statistics,sys,time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from score_head import score_head
from out_head import out_head
sys.path.insert(0,sys.argv[1]);sys.path.append('/task');import model as M
from nanotb import bpb

class Head(M._M):
    @torch.no_grad()
    def logits(self,ids):
        ids=ids.to(self.device,dtype=torch.long);cu,mx=M.doc_boundaries(ids);h=self.model.hidden(ids.flatten(),cu,mx,num_passes=self.num_passes)
        return self.fn(h,self.model.lm_head.weight,32).view(*ids.shape,-1)

torch.set_num_threads(1);m=M.load(sys.argv[2],'cpu').eval();nets=[]
for fn in (score_head,score_head,out_head):
    head=Head(m.model,m.tok,m.device,m.context,m.num_passes).eval();head.fn=fn;nets.append(head)
T=64;n=2*T+19;rng=np.random.default_rng(5350);data=Path('/data/train');tokens=np.memmap(data/'tokens.bin',np.uint32,'r');off=np.load(data/'offsets.npy');xs=[]
for lo,hi in off[rng.permutation(len(off))]:
    if hi-lo>=n:
        o=rng.integers(lo,hi-n+1);xs.append(tokens[o:o+n].astype(np.int64))
        if len(xs)==7:break
assert len(xs)==7
rows=[]
for i,(x,order) in enumerate(zip(xs,[(2,1,0),*permutations(range(3))])):
    bits=[None]*3;dt=[None]*3
    for k in order:
        w=time.perf_counter();p=time.process_time();bits[k]=bpb.token_bits(nets[k],x,'cpu',max_window=T);dt[k]=(time.perf_counter()-w,time.process_time()-p)
    assert np.isnan(bits[0][0]) and np.isfinite(bits[0][1:]).all() and all(np.array_equal(bits[0],v,equal_nan=True) for v in bits[1:])
    if i:rows.append(dt)
for a,b in ((0,1),(0,2),(1,2)):
    for j,name in enumerate(('wall','process')):
        ratios=[t[a][j]/t[b][j] for t in rows];print(json.dumps(dict(labels=[a,b],clock=name,median=statistics.median(ratios),summed=sum(t[a][j] for t in rows)/sum(t[b][j] for t in rows),wins=sum(v>1 for v in ratios),pairs=len(rows))))
print('finite predictions exact including warmup',len(xs)*(n-1))
