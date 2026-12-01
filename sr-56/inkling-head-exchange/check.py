"""Two-rank, synchronous CPU diagnostic. No training or scoring entrypoint."""
import hashlib,json,os,sys,tempfile,time
from pathlib import Path
from statistics import median
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def same(a,b):
    if torch.is_tensor(a):return a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def avg(g,mode,rank):
    if mode==0:
        dist.all_reduce(g);g.mul_(.5)
    elif mode==1:
        b=g.bfloat16();dist.all_reduce(b);g.copy_(b.mul_(.5))
    else:
        b=g.bfloat16();peer=torch.empty_like(b);other=1-rank
        ops=[dist.P2POp(dist.irecv,peer,other),dist.P2POp(dist.isend,b,other)]
        for w in dist.batch_isend_irecv(ops):w.wait()
        g.add_(peer).mul_(.5)


def worker(rank,path,owner):
    torch.set_num_threads(1);dist.init_process_group('gloo',init_method='file://'+path+'/rdv',rank=rank,world_size=2)
    sys.path.insert(0,str(owner));import train
    tok=np.memmap('/data/train/tokens.bin',np.uint32,'r');off=np.load('/data/train/offsets.npy',allow_pickle=False);rows=[]
    for seed in (56,57):
        torch.manual_seed(seed); cfg=dict(train.M.CONFIG,vocab=256,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2,checkpoint_loop=True)
        nets=[train.M.Inkling2Mini(cfg) for _ in range(3)];nets[0].init_weights(seed)
        for m in nets[1:]:m.load_state_dict(nets[0].state_dict())
        opts=[train.MuonH(m) for m in nets];rng=np.random.default_rng([seed,rank]);cu=torch.tensor([0,32,64],dtype=torch.int32);mask=torch.ones(64);mask[31::32]=0;steps=[]
        for step in range(6):
            ids=[]
            while len(ids)<2:
                lo,hi=off[rng.integers(len(off))];
                if hi-lo<32:continue
                a=rng.integers(lo,hi-31);ids.append(tok[a:a+32]%256)
            x=torch.from_numpy(np.concatenate(ids).astype(np.int64));res=[]
            for k,(m,opt) in enumerate(zip(nets,opts)):
                m.zero_grad(set_to_none=True);h=m.hidden(x,cu,32,num_passes=2+step%2);buf=torch.empty_like(m.lm_head.weight);loss=train.ChunkedCE.apply(h,m.lm_head.weight,x.roll(-1),mask,17,buf);assert torch.equal(buf,buf.bfloat16().float());avg(buf,k,rank);loss.backward();m.lm_head.weight.grad=buf
                # Common synchronous dense trunk reduction, not the owner's overlapped hooks.
                ps=[p for p in m.parameters() if p is not m.lm_head.weight];v=torch.cat([p.grad.flatten() for p in ps]);avg(v,0,rank);torch._foreach_copy_([p.grad for p in ps],[t.view_as(p) for p,t in zip(ps,v.split([p.numel() for p in ps]))]);res.append((loss.item(),buf.clone()));opt.step(.01,.004)
            assert res[0][0]==res[2][0] and torch.equal(res[0][1],res[2][1]) and same(nets[0].state_dict(),nets[2].state_dict()) and same(opts[0].state_dict(),opts[2].state_dict()) and same([p.grad for p in nets[0].parameters()],[p.grad for p in nets[2].parameters()]);steps.append(dict(step=step+1,naive_head_diff=int((res[0][1]!=res[1][1]).sum()),naive_param_tensors=sum(not torch.equal(a,b) for a,b in zip(nets[0].parameters(),nets[1].parameters())),naive_optimizer_equal=same(opts[0].state_dict(),opts[1].state_dict())))
        rows.append(dict(seed=seed,steps=steps))
    timing=[];torch.manual_seed(111+rank)
    for v in (4096,32768):
        base=torch.randn(v,128).bfloat16().float();pairs=[]
        for i in range(10):
            z=[None,None];walls=[None,None]
            for k in (i%2,1-i%2):
                z[k]=base.clone();dist.barrier();t=time.perf_counter();avg(z[k],2*k,rank);walls[k]=time.perf_counter()-t
            assert torch.equal(*z);wall=torch.tensor(walls,dtype=torch.float64);dist.all_reduce(wall,op=dist.ReduceOp.MAX)
            if i>=2:pairs.append(wall.tolist())
        timing.append(dict(shape=[v,128],pairs=pairs,ratio=median(a/b for a,b in pairs)))
    Path(path,f'{rank}.json').write_text(json.dumps(dict(rank=rank,training=rows,timing=timing)));dist.destroy_process_group()

if __name__=='__main__':
    owner=Path(sys.argv[1]).resolve();assert hashlib.sha256((owner/'train.py').read_bytes()).hexdigest()=='cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5' and hashlib.sha256((owner/'model.py').read_bytes()).hexdigest()=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf';os.environ['GLOO_SOCKET_IFNAME']='lo'
    with tempfile.TemporaryDirectory() as path:
        mp.start_processes(worker,args=(path,owner),nprocs=2,start_method='fork');rows=[json.loads(Path(path,f'{r}.json').read_text()) for r in (0,1)];assert rows[0]['timing']==rows[1]['timing'] and rows[0]['training']==rows[1]['training'];print(json.dumps(rows[0],indent=2))
