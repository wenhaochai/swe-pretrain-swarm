import argparse,copy,hashlib,json,os,sys,tempfile
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
sys.path[:0]=[str(Path(__file__).resolve().parent),str(a.source.resolve())];from control_word import ControlWord
import train

def run(rank,store,seed):
    torch.set_num_threads(1);torch.manual_seed(seed);dist.init_process_group('gloo',init_method='file://'+store,rank=rank,world_size=2)
    try:
        word=ControlWord('cpu',rank)
        def ref(cp,st):
            t=torch.tensor([cp,st],dtype=torch.int32);dist.broadcast(t,src=0);return int(t[0].item()),int(t[1].item())
        funcs=(ref,word.broadcast)
        def args(i):
            code=i%4 if not rank else (i%4)^3
            return code&1,code>>1
        expected=[(i%2,(i%4)>>1) for i in range(128)]
        for f in funcs:assert [f(*args(i)) for i in range(128)]==expected
        pairs=[]
        for i in range(8):
            row=[None,None]
            for k in ((0,1) if (seed+i)%2==0 else (1,0)):
                dist.barrier();t=perf_counter()
                for j in range(128):funcs[k](*args(j))
                dt=torch.tensor(perf_counter()-t,dtype=torch.float64);dist.all_reduce(dt,op=dist.ReduceOp.MAX);row[k]=dt.item()
            pairs.append(row)
        M=train.M;c=dict(M.CONFIG,vocab=256,hidden=48,inter=64,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2)
        base=M.Inkling2Mini(c);base.init_weights(seed);nets=[base,copy.deepcopy(base)];opts=[train.MuonH(n) for n in nets];rng=np.random.default_rng(seed+rank);tok=np.memmap('/data/train/tokens.bin',np.uint32,'r');steps=[];losses=[];actions=[]
        for i in range(8):
            start=int(rng.integers(len(tok)-33));ids=torch.from_numpy(np.array(tok[start:start+33]%256,dtype=np.int64));cu=torch.tensor([0,32],dtype=torch.int32);row=[None,None];ls=[None,None];acts=[None,None]
            for k in ((0,1) if (seed+i)%2==0 else (1,0)):
                net=nets[k];dist.barrier();t=perf_counter();net.zero_grad(set_to_none=True);h=net.hidden(ids[:-1],cu,32);loss=F.cross_entropy(F.linear(h,net.lm_head.weight.bfloat16()).float(),ids[1:]);loss.backward()
                # Same flat collective/averaging in both arms (not the owner's overlapped hook schedule).
                g=torch.cat([p.grad.flatten() for p in net.parameters()]);dist.all_reduce(g);g.mul_(.5);off=0
                for p in net.parameters():p.grad.copy_(g[off:off+p.numel()].view_as(p));off+=p.numel()
                opts[k].step(.01,.004);acts[k]=funcs[k](int((i==3 or i==7) != bool(rank)),int((i==7) != bool(rank)));dt=torch.tensor(perf_counter()-t,dtype=torch.float64);dist.all_reduce(dt,op=dist.ReduceOp.MAX);row[k]=dt.item();ls[k]=loss.item()
            assert ls[0]==ls[1] and acts[0]==acts[1]==(int(i in (3,7)),int(i==7)); assert all(torch.equal(x,y) for x,y in zip(*[n.parameters() for n in nets]));losses.append(ls[0]);actions.append(acts[0]);steps.append(row)
        hashes=[None,None];dist.all_gather_object(hashes,hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in base.parameters())).hexdigest());assert hashes[0]==hashes[1];all_losses=[None,None];dist.all_gather_object(all_losses,losses)
        if not rank:print(json.dumps(dict(seed=seed,helper=pairs,step=steps,helper_ratio=median(x/y for x,y in pairs),step_ratio=median(x/y for x,y in steps),actions=actions,losses=all_losses,final_hash=hashes[0])))
    finally:dist.destroy_process_group()

if __name__=='__main__':
    # Fork before model creation or tensor computation. File rendezvous avoids a fixed port.
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:torch.multiprocessing.start_processes(run,args=(str(Path(tmp)/'store'),a.seed),nprocs=2,start_method='fork')
