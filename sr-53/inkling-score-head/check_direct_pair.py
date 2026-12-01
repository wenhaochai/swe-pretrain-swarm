"""Paired CPU scoring test on four train excerpts, plus a native-vs-native control."""
import json,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from fp32_head import fp32_head
sys.path.insert(0,sys.argv[1]);sys.path.append('/task');import model as M
from nanotb import bpb

class Direct(M._M):
    @torch.no_grad()
    def logits(self,ids):
        ids=ids.to(self.device,dtype=torch.long);B,T=ids.shape;assert T<=self.context
        cu,mx=M.doc_boundaries(ids);h=self.model.hidden(ids.flatten(),cu,mx,num_passes=self.num_passes)
        return fp32_head(h,self.model.lm_head.weight).view(B,T,-1)

torch.set_num_threads(1);m=M.load(sys.argv[2],'cpu').eval();assert tuple(m.model.lm_head.weight.shape)==(128256,32)
alt=Direct(m.model,m.tok,m.device,m.context,m.num_passes).eval();T=128;n=T*2+19;data=Path('/data/train');rng=np.random.default_rng(5321)
toks=np.memmap(data/'tokens.bin',np.uint32,'r');offs=np.load(data/'offsets.npy');seqs=[]
for lo,hi in offs[rng.permutation(len(offs))]:
    if hi-lo<n:continue
    p=rng.integers(lo,hi-n+1);seqs.append(toks[p:p+n].astype(np.int64))
    if len(seqs)==4:break
assert len(seqs)==4
for net in (m,alt):bpb.token_bits(net,seqs[0][:T],'cpu',max_window=T)
rows={'mixed':[],'control':[]}
for i,ids in enumerate(seqs):
    base=None
    for mode in (('mixed','control') if i in (0,3) else ('control','mixed')):
        dt=[None,None]
        for k in ((0,1) if i%2==0 else (1,0)):
            net=alt if k and mode=='mixed' else m
            start=time.perf_counter();v=bpb.token_bits(net,ids,'cpu',max_window=T);dt[k]=time.perf_counter()-start
            assert np.isnan(v[0]) and np.isfinite(v[1:]).all()
            if base is None:base=v.copy()
            else:assert np.array_equal(base,v,equal_nan=True)
        rows[mode].append(dt)
print(json.dumps(dict(times=rows,median_ratio={mode:statistics.median(a/b for a,b in ts) for mode,ts in rows.items()},wins={mode:sum(b<a for a,b in ts) for mode,ts in rows.items()},predictions=sum(len(ids)-1 for ids in seqs))))
