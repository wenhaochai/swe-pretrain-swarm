"""One fresh-process arm of the full-width, train-only scoring factorial."""
import hashlib,json,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_head import score_head
from prepare_head import prepare_score_head
sys.path.insert(0,sys.argv[1]);sys.path.append('/task')
import model as M
from nanotb import bpb

class Compact(M._M):
    @torch.no_grad()
    def logits(self,ids):
        ids=ids.to(self.device,dtype=torch.long);B,T=ids.shape;assert T<=self.context
        cu,mx=M.doc_boundaries(ids);h=self.model.hidden(ids.flatten(),cu,mx,num_passes=self.num_passes)
        return score_head(h,self.model.lm_head.weight).view(B,T,-1)

torch.set_num_threads(1);ckpt,arm=sys.argv[2:4];assert arm in ('reference','prepared','compact','both')
T=256;n=2*T+15;root=Path('/data/train');toks=np.memmap(root/'tokens.bin',np.uint32,'r');off=np.load(root/'offsets.npy');rng=np.random.default_rng(5360)
for lo,hi in off[rng.permutation(len(off))]:
    if hi-lo>=n:
        p=rng.integers(lo,hi-n+1);ids=toks[p:p+n].astype(np.int64);break
assert len(bpb.plan(n,T,None,int(ids[0])))==4
start=time.perf_counter();m=M.load(ckpt,'cpu').eval();assert tuple(m.model.lm_head.weight.shape)==(128256,512)
if arm in ('prepared','both'):prepare_score_head(m)
if arm in ('compact','both'):m=Compact(m.model,m.tok,m.device,m.context,m.num_passes).eval()
times=[];hashes=[]
for rep in range(3):
    s=time.perf_counter();bits=bpb.token_bits(m,ids,'cpu',max_window=T);end=time.perf_counter();times.append(end-s)
    if rep==0:first=end-start
    assert np.isnan(bits[0]) and np.isfinite(bits[1:]).all() and len(bits)==n
    hashes.append(hashlib.sha256(bits[1:].tobytes()).hexdigest())
assert len(set(hashes))==1
print(json.dumps(dict(arm=arm,start_through_first_s=first,scoring_s=times,steady_s=statistics.median(times[1:]),predictions=n-1,sha256=hashes[0])))
