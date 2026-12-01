"""Exercise judge stateless helpers and interleaved full-logit replay using train windows."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from prepare_head import prepare_score_head
from score_head import score_head
sys.path.insert(0,sys.argv[1]);sys.path.append('/task');import model as M
from nanotb import bpb

class Compact(M._M):
    @torch.no_grad()
    def logits(self,ids):
        ids=ids.to(self.device,dtype=torch.long);B,T=ids.shape;assert T<=self.context
        cu,mx=M.doc_boundaries(ids);h=self.model.hidden(ids.flatten(),cu,mx,num_passes=self.num_passes)
        return score_head(h,self.model.lm_head.weight).view(B,T,-1)

def digest(x):return hashlib.sha256(memoryview(x.detach().contiguous().reshape(-1).view(torch.uint8).numpy()).cast('B')).digest()
def state(m):return hashlib.sha256(b''.join(digest(x) for x in m.model.state_dict().values())).hexdigest()

torch.set_num_threads(1);ckpt=sys.argv[2];rng=np.random.default_rng(5313);root=Path('/data/train');tok=np.memmap(root/'tokens.bin',np.uint32,'r');off=np.load(root/'offsets.npy');seq=[]
for lo,hi in off[rng.permutation(len(off))]:
    n=(73,109,151)[len(seq)]
    if hi-lo<n:continue
    p=rng.integers(lo,hi-n+1);seq.append(tok[p:p+n].astype(np.int64))
    if len(seq)==3:break
assert len(seq)==3

def logits(m,i):return digest(m.logits(torch.from_numpy(seq[i])[None]).float())
expected=None
for arm in ('reference','compact','prepared_compact'):
    m=M.load(ckpt,'cpu').eval();assert tuple(m.model.lm_head.weight.shape)==(128256,32)
    if arm=='prepared_compact':prepare_score_head(m)
    if arm!='reference':m=Compact(m.model,m.tok,m.device,m.context,m.num_passes).eval()
    before=state(m);probe=bpb.stateless_probe_init(m,seq[0].tolist(),'cpu',max_window=96)
    assert probe['T']==73 and len(probe['idx'])==64
    first=[logits(m,i) for i in (0,1)];bits=[]
    for i in (2,1,0):
        values=bpb.token_bits(m,seq[i],'cpu',max_window=96);assert np.isnan(values[0]) and np.isfinite(values[1:]).all();bits.append(hashlib.sha256(values[1:].tobytes()).digest())
    after=[logits(m,i) for i in (1,0)];res=bpb.stateless_probe_check(m,probe,'cpu');assert res['ok'] and not res['skipped'] and res['max_diff']==0
    assert first==after[::-1] and before==state(m)
    if expected is None:expected=first+bits
    else:assert first+bits==expected
    print(json.dumps(dict(arm=arm,probe=res,whole_logits_and_bits=hashlib.sha256(b''.join(first+bits)).hexdigest(),state_unchanged=True)),flush=True)
    del m,probe
