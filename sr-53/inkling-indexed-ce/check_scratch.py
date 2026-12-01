"""One process per arm and mode. Use identical seeds for comparing output digests."""
import hashlib,json,resource,statistics,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from indexed_ce import ce_chunk
from scratch_ce import ce_chunk_scratch

torch.set_num_threads(1);torch.manual_seed(5334)
refdir,arm,mode=sys.argv[1:];kernel={'indexed':ce_chunk,'scratch':ce_chunk_scratch}[arm]
digest=hashlib.sha256();losses=[];dt=[]
def hash_tensor(x):digest.update(memoryview(x.detach().contiguous().view(torch.uint8).numpy()).cast('B'))
if mode=='operator':
    n,v,d=256,128256,64;W=torch.randn(v,d).bfloat16();g=torch.empty(n,v,dtype=torch.bfloat16)
    for _ in range(6):
        h=torch.randn(n,d).bfloat16();y=torch.randint(v,(n,));y[::3]=v-1;w=torch.rand(n);w[::5]=0;inv=w.sum().reciprocal()
        t=time.perf_counter();loss=kernel(h,W,y,w,inv,g);dt.append(time.perf_counter()-t);losses.append(loss.item());hash_tensor(g)
elif mode=='training':
    sys.path.insert(0,refdir);sys.path.append('/task');import train as ref
    M=ref.M;ref._ce_chunk_c=kernel;c=dict(M.CONFIG,hidden=64,vocab=2048,inter=96,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
    rows=torch.randint(2048,(12,65));cu=torch.tensor([0,13,64],dtype=torch.int32);w=torch.ones(64);w[12]=0
    net=M.Inkling2Mini(c);net.init_weights(53);opt=torch.optim.SGD(net.parameters(),lr=.003);gw=torch.empty_like(net.lm_head.weight)
    for ids in rows:
        t=time.perf_counter();opt.zero_grad(set_to_none=True);h=net.hidden(ids[:-1],cu,51);loss=ref.ChunkedCE.apply(h,net.lm_head.weight,ids[1:],w,17,gw);loss.backward();net.lm_head.weight.grad=gw;opt.step();dt.append(time.perf_counter()-t);losses.append(loss.item())
    for x in net.state_dict().values():hash_tensor(x.reshape(-1))
else:raise ValueError(mode)
print(json.dumps(dict(mode=mode,arm=arm,losses=losses,digest=digest.hexdigest(),median_s=statistics.median(dt[1:]),peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
