"""CPU eager numerical and timing checks. Only imports trainer/model definitions; no dev reads."""
import hashlib, statistics, sys, time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from indexed_ce import ce_chunk
sys.path.insert(0,sys.argv[1]); sys.path.append('/task')
import train as ref
M=ref.M; base=ref._ce_chunk; torch.set_num_threads(1); torch.manual_seed(5300)

def median(xs): return statistics.median(xs)
for n,v,d in [(1,1,8),(19,33,16),(256,32768,64)]:
    h=torch.randn(n,d).bfloat16(); W=torch.randn(v,d).bfloat16(); y=torch.randint(v,(n,)); y[::2]=v-1
    weights=torch.rand(n); weights[::3]=0; inv=1/weights.sum().clamp(min=1)
    out=torch.empty(n,v,dtype=torch.bfloat16); other=torch.empty_like(out)
    assert torch.equal(base(h,W,y,weights,inv,out),ce_chunk(h,W,y,weights,inv,other)); assert torch.equal(out,other)
    if v<1000:continue
    times=[[],[]]
    for order in ((0,1),(1,0),(1,0),(0,1)):
        for k in order:
            start=time.perf_counter(); (base,ce_chunk)[k](h,W,y,weights,inv,out); times[k].append(time.perf_counter()-start)
    print('CE seconds',times,'speedup',median(times[0])/median(times[1]),flush=True)

# Reduced whole trunk: same input stream and fresh optimizer initialization each run.
cfg=dict(M.CONFIG,hidden=64,vocab=2048,inter=96,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
rows=torch.randint(2048,(9,65)); cu=torch.tensor([0,13,64],dtype=torch.int32); w=torch.ones(64);w[12]=0

def run(kernel):
    ref._ce_chunk_c=kernel; net=M.Inkling2Mini(cfg);net.init_weights(53); opt=torch.optim.SGD(net.parameters(),lr=.003); gw=torch.empty_like(net.lm_head.weight); loss_seq=[]; timings=[]
    for ids in rows:
        start=time.perf_counter();opt.zero_grad(set_to_none=True);h=net.hidden(ids[:-1],cu,51);loss=ref.ChunkedCE.apply(h,net.lm_head.weight,ids[1:],w,17,gw);loss.backward();net.lm_head.weight.grad=gw;opt.step(); timings.append(time.perf_counter()-start); loss_seq.append(loss.item())
    digest=hashlib.sha256()
    for v in net.state_dict().values(): digest.update(v.contiguous().numpy().tobytes())
    return loss_seq,digest.hexdigest(),timings[1:]

runs=[run(k) for k in (base,ce_chunk,ce_chunk,base)]
assert all(r[:2]==runs[0][:2] for r in runs); rates=[1/median(runs[i][2]+runs[j][2]) for i,j in [(0,3),(1,2)]]
print('losses',runs[0][0],'checkpoint sha256',runs[0][1],'full CPU steps/s',rates,'ratio',rates[1]/rates[0],flush=True)
