"""Global active rows vs an explicit two-rank bitwise union on CPU."""
import hashlib,json,os,sys,tempfile,time,math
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


def union(windows,vocab):
    seen=np.zeros(vocab,np.bool_)
    for w in windows:seen[w]=True
    bits=torch.from_numpy(np.packbits(seen));dist.all_reduce(bits,op=dist.ReduceOp.BOR)
    return np.flatnonzero(np.unpackbits(bits.numpy(),count=vocab)).astype(np.int64,copy=False)


def worker(rank,path,owner):
    torch.set_num_threads(1);dist.init_process_group('gloo',init_method='file://'+path+'/rdv',rank=rank,world_size=2);sys.path.insert(0,str(owner));import train
    sys.path.insert(0,str(Path(__file__).resolve().parent));from active_rows import active_rows
    tok=np.memmap('/data/train/tokens.bin',np.uint32,'r');off=np.load('/data/train/offsets.npy',allow_pickle=False);rows=[]
    for seed in (56,57):
        torch.manual_seed(seed);vocab=259;cfg=dict(train.M.CONFIG,vocab=vocab,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2,checkpoint_loop=True)
        nets=[train.M.Inkling2Mini(cfg) for _ in range(2)];nets[0].init_weights(seed);nets[1].load_state_dict(nets[0].state_dict());opts=[train.MuonH(m) for m in nets];rng=np.random.default_rng(seed);cu=torch.tensor([0,32,64],dtype=torch.int32);mask=torch.ones(64);mask[31::32]=0;activity=[]
        for step in range(6):
            docs=[]
            while len(docs)<4:
                a,b=off[rng.integers(len(off))];
                if b-a<32:continue
                st=rng.integers(a,b-31);docs.append((tok[st:st+32]%vocab).astype(np.int64))
            local=docs[rank*2:rank*2+2];idx=union(local,vocab);assert np.array_equal(idx,active_rows(docs,vocab)) and np.array_equal(idx,np.unique(np.concatenate(docs)));x=torch.tensor(np.concatenate(local));losses=[]
            for k,(m,opt) in enumerate(zip(nets,opts)):
                m.zero_grad(set_to_none=True);h=m.hidden(x,cu,32,num_passes=2+step%2);buf=torch.empty_like(m.lm_head.weight);loss=train.ChunkedCE.apply(h,m.lm_head.weight,x.roll(-1),mask,17,buf);loss.backward();m.lm_head.weight.grad=buf;emb=m.embed.weight.grad
                if k:
                    ii=torch.from_numpy(idx);rr=emb.index_select(0,ii);dist.all_reduce(rr);emb.index_copy_(0,ii,rr*.5)
                else:dist.all_reduce(emb);emb.mul_(.5)
                ps=[p for p in m.parameters() if p is not m.embed.weight];v=torch.cat([p.grad.flatten() for p in ps]);dist.all_reduce(v);v.mul_(.5);torch._foreach_copy_([p.grad for p in ps],[a.view_as(p) for a,p in zip(v.split([p.numel() for p in ps]),ps)]);losses.append(loss.item());opt.step(.01,.004)
            assert losses[0]==losses[1] and same(nets[0].state_dict(),nets[1].state_dict()) and same(opts[0].state_dict(),opts[1].state_dict()) and same([p.grad for p in nets[0].parameters()],[p.grad for p in nets[1].parameters()]);activity.append(len(idx))
        rows.append(dict(seed=seed,active=activity))
    timing=[]
    for seed in (56,57):
        T,B,V=32768,16,train.M.CONFIG['vocab'];n=len(tok)//T;rng=np.random.default_rng(42+seed)
        while True:
            a=int(rng.integers(1,n))
            if math.gcd(a,n)==1:break
        b=int(rng.integers(0,n));pairs=[];counts=[]
        for i in range(14):
            ws=[((a*((i*B+j)%n)+b)%n)*T for j in range(B)];oracle=np.unique(np.concatenate([tok[p:p+T] for p in ws]));walls=[None,None]
            for k in ((seed+i)%2,(seed+i+1)%2):
                dist.barrier();t=time.perf_counter();which=ws[rank*8:rank*8+8] if k else ws;arrays=[np.asarray(tok[p:p+T],np.int64) for p in which];idx=(union if k else active_rows)(arrays,V);walls[k]=time.perf_counter()-t;assert idx.dtype==np.int64 and np.array_equal(idx,oracle)
            wall=torch.tensor(walls,dtype=torch.float64);dist.all_reduce(wall,op=dist.ReduceOp.MAX)
            if i>=2:pairs.append(wall.tolist());counts.append(len(oracle))
        timing.append(dict(seed=seed,pairs=pairs,active=counts,ratio=median(a/b for a,b in pairs)))
    Path(path,f'{rank}.json').write_text(json.dumps(dict(training=rows,timing=timing)));dist.destroy_process_group()

if __name__=='__main__':
    owner=Path(sys.argv[1]).resolve();assert hashlib.sha256((owner/'train.py').read_bytes()).hexdigest()=='cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5' and hashlib.sha256((owner/'model.py').read_bytes()).hexdigest()=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf';assert hashlib.sha256(Path(__file__).with_name('active_rows.py').read_bytes()).hexdigest()=='fc8023e64d20bacd89d58b19aebade378bf485d47dcd057c56de06eb52e9ebcd';os.environ['GLOO_SOCKET_IFNAME']='lo'
    with tempfile.TemporaryDirectory() as p:
        mp.start_processes(worker,args=(p,owner),nprocs=2,start_method='fork');rows=[json.loads(Path(p,f'{r}.json').read_text()) for r in range(2)];assert rows[0]==rows[1];print(json.dumps(rows[0],indent=2))
