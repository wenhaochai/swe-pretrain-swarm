"""Paired CPU scoring test. No fitted weights, tokenizer, or dev data."""
import hashlib, statistics, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_head import score_head
sys.path.insert(0,sys.argv[1]); sys.path.append('/task')
import train as ref
from nanotb import bpb
M=ref.M; torch.set_num_threads(1); torch.manual_seed(53); rev=int(sys.argv[2]); order=(1,0) if rev else (0,1)


@torch.no_grad()
def base_head(h,weight,chunk=4096):
    W=weight.to(torch.bfloat16); out=torch.empty(h.shape[0],W.shape[0],device=h.device,dtype=torch.float32)
    for i in range(0,h.shape[0],chunk):out[i:i+chunk]=(h[i:i+chunk]@W.t()).float()
    return out


def timed(f):
    t=time.perf_counter(); f(); return time.perf_counter()-t


for n,v,d in [(256,32768,128),(4099,2048,64)]:
    h=torch.randn(n,d).bfloat16(); W=torch.randn(v,d); y=torch.randint(v,(n,)); functions=(base_head,score_head); a,b=[f(h,W) for f in functions]
    assert a.dtype==torch.float32 and b.dtype==torch.bfloat16 and torch.equal(a,b.float()); del a,b
    times=[[],[]]; judge=[[],[]]; pos=torch.arange(n//2,n)
    for rep in range(8):
        for k in (order if rep%2==0 else order[::-1]):
            f=functions[k];times[k].append(timed(lambda:f(h,W)));judge[k].append(timed(lambda:bpb._bits_of(f(h,W).index_select(0,pos),y[pos])))
    print('N,V,D',n,v,d,'median ms head / head+judge',*[list(np.round(np.median(t,axis=1)*1000,3)) for t in (times,judge)],flush=True)


class Compact(M._M):
    @torch.no_grad()
    def logits(self,ids):
        ids=ids.to(self.device,dtype=torch.long); B,T=ids.shape; assert T<=self.context
        cu,mx=M.doc_boundaries(ids);h=self.model.hidden(ids.flatten(),cu,mx,num_passes=self.num_passes)
        return score_head(h,self.model.lm_head.weight).view(B,T,-1)


cfg=dict(M.CONFIG,hidden=64,vocab=2048,inter=96,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
rows=torch.randint(2048,(5,65)); seq=torch.randint(2048,(173,));prefix=rows[0,:64][None];future=prefix.clone();future[:,32:]=rows[1,32:64]

def run(cls):
    net=M.Inkling2Mini(cfg);net.init_weights(53);opt=torch.optim.SGD(net.parameters(),lr=.003);gw=torch.empty_like(net.lm_head.weight); m=cls(net,None,torch.device('cpu'),64); losses=[]
    for row in rows:
        opt.zero_grad(set_to_none=True); cu,mx=M.doc_boundaries(row[:-1][None]); h=net.hidden(row[:-1],cu,mx); loss=ref.ChunkedCE.apply(h,net.lm_head.weight,row[1:],torch.ones(64),17,gw);loss.backward();net.lm_head.weight.grad=gw;opt.step();losses.append(loss.item()); m.logits(prefix)
    out=m.logits(prefix);assert torch.equal(m.logits(future)[:,:32],out[:,:32]);assert torch.equal(out,m.logits(prefix))
    bits=bpb.token_bits(m,seq.numpy(),'cpu');times=[timed(lambda:bpb.token_bits(m,seq.numpy(),'cpu')) for _ in range(4)]
    sha=hashlib.sha256();
    for p in net.state_dict().values(): sha.update(p.contiguous().numpy().tobytes())
    return (losses,sha.hexdigest()),out,bits,statistics.median(times)

res={k:run((M._M,Compact)[k]) for k in order}; a,b=res[0],res[1]; assert a[0]==b[0] and torch.equal(a[1],b[1].float()); np.testing.assert_array_equal(a[2],b[2]); print('training losses and digest',a[0],'judge session s ref/compact',a[3],b[3],flush=True)
