"""Single process of a counterbalanced checkpoint scoring test. Training input only."""
import hashlib,json,resource,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_head import score_head
from fp32_head import fp32_head
sys.path.insert(0,sys.argv[1]);sys.path.append('/task')
import model as M
from nanotb import bpb

class Compact(M._M):
    project=staticmethod(score_head)
    @torch.no_grad()
    def logits(self,ids):
        ids=ids.to(self.device,dtype=torch.long); B,T=ids.shape; assert T<=self.context
        cu,mx=M.doc_boundaries(ids); h=self.model.hidden(ids.flatten(),cu,mx,num_passes=self.num_passes)
        return self.project(h,self.model.lm_head.weight).view(B,T,-1)

class Direct(Compact):
    project=staticmethod(fp32_head)


torch.set_num_threads(1); ckpt,arm=sys.argv[2:4]; assert arm in ('reference','compact','direct')
m=M.load(ckpt,'cpu').eval();assert m.model.c['vocab']==128256
if arm!='reference': m={'compact':Compact,'direct':Direct}[arm](m.model,m.tok,m.device,m.context,m.num_passes).eval()
T=128; n=2*T+19; data=Path('/data/train'); toks=np.memmap(data/'tokens.bin',np.uint32,'r'); offs=np.load(data/'offsets.npy'); rng=np.random.default_rng(5353)
seqs=[]
for lo,hi in offs[rng.permutation(len(offs))]:
    if hi-lo<n: continue
    pos=rng.integers(lo,hi-n+1); seqs.append(toks[pos:pos+n].astype(np.int64))
    if len(seqs)==3: break
# Separate warmup at the same T and vocabulary, not part of the timed sample.
w=bpb.token_bits(m,seqs[0][:T],'cpu',max_window=T);assert np.isfinite(w[1:]).all()
rows=[]; timings=[]
for rep in range(3):
    digest=hashlib.sha256(); start=time.perf_counter()
    for ids in seqs:
        bits=bpb.token_bits(m,ids,'cpu',max_window=T);assert np.isnan(bits[0]) and np.isfinite(bits[1:]).all()
        assert len(bpb.plan(n,T,None,int(ids[0])))==4; digest.update(bits[1:].tobytes())
    timings.append(time.perf_counter()-start);rows.append(digest.hexdigest())
assert len(set(rows))==1
print(json.dumps(dict(arm=arm,per_token_sha256=rows[0],predictions=3*(n-1),seconds=timings,median_s=statistics.median(timings),peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
