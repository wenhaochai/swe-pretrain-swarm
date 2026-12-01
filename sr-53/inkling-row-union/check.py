"""Train-only CPU loader and optimizer equivalence screen (no background prefetch)."""
import hashlib, math, statistics, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from row_union import host_batch
sys.path.insert(0, sys.argv[1]); sys.path.append('/task')
import train as ref
M = ref.M
torch.set_num_threads(1)


def loader(toks, T, B, rank, world):
    l = object.__new__(ref.Loader)
    l.toks, l.T, l.B, l.bl = toks, T, B, B//world
    l.n, l.lo = len(toks)//T, rank*l.bl
    rng = np.random.default_rng(42)
    while True:
        l.a = int(rng.integers(1,l.n))
        if math.gcd(l.a,l.n)==1: break
    l.b = int(rng.integers(0,l.n)); return l


def original(l, step, vocab, boundaries):
    allw = [l.window(step*l.B+j) for j in range(l.B)]
    ids = np.stack(allw[l.lo:l.lo+l.bl]); uniq = torch.from_numpy(np.unique(np.concatenate(allw)))
    t = torch.from_numpy(ids); cu,mx = boundaries(t)
    return t.flatten(),cu,mx,uniq


def eq(x,y):
    for a,b in zip(x,y):
        if isinstance(a,torch.Tensor): assert a.dtype==b.dtype and torch.equal(a,b)
        else: assert a==b


l = loader(ref.load_tokens('/data/train'),32768,16,5,8); v = M.CONFIG['vocab']; times=[[],[]]
for s in range(24):
    args=(l,s,v,M.doc_boundaries)
    # Touch both arms' input pages before timing, and check all returned tensors.
    eq(original(*args),host_batch(*args))
    for k in ((0,1) if (s+int(sys.argv[2]))%2==0 else (1,0)):
        start=time.perf_counter(); (original,host_batch)[k](*args); times[k].append(time.perf_counter()-start)
rates=[1/statistics.median(a) for a in times];print('host batches/s',rates,'ratio',rates[1]/rates[0],flush=True)

v=1024; toks=np.random.default_rng(53).integers(v,size=64*31,dtype=np.uint32); toks[::11]=0; toks[::13]=v-1
l=loader(toks,64,4,1,2)
cfg=dict(M.CONFIG,hidden=64,vocab=v,inter=96,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)

def run(fn):
    net=M.Inkling2Mini(cfg);net.init_weights(53);opt=torch.optim.SGD(net.parameters(),lr=.003);gw=torch.empty_like(net.lm_head.weight); losses=[];times=[]
    for s in range(9):
        start=time.perf_counter(); ids,cu,mx,idx=fn(l,s,v,M.doc_boundaries); target=ids.roll(-1); w=torch.ones_like(ids,dtype=torch.float32);w[cu[1:].long()-1]=0
        opt.zero_grad(set_to_none=True);h=net.hidden(ids,cu,mx);loss=ref.ChunkedCE.apply(h,net.lm_head.weight,target,w,32,gw);loss.backward();net.lm_head.weight.grad=gw
        grad=net.embed.weight.grad; restored=torch.zeros_like(grad).index_copy_(0,idx,grad.index_select(0,idx)); assert torch.equal(grad,restored); net.embed.weight.grad=restored
        opt.step();losses.append(loss.item());times.append(time.perf_counter()-start)
    digest=hashlib.sha256();
    for p in net.state_dict().values():digest.update(p.contiguous().numpy().tobytes())
    return losses,digest.hexdigest(),times[1:]

order=(original,host_batch) if int(sys.argv[2])==0 else (host_batch,original)
r=[run(f) for f in order]; assert r[0][:2]==r[1][:2]; print('losses/checksum',r[0][:2],'full steps/s in arm order',[1/statistics.median(q[2]) for q in r],flush=True)
