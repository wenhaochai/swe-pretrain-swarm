"""Compare per-gradient hooks with one late FP32 Adam bucket."""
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


class Reducer:
    def __init__(self,m,opt,bucket):
        self.bucket=bucket;self.emb=m.embed.weight;self.works={k:[] for k in ('adam','muon','head')};self.groups={p:'muon' for p in opt.muon};self.groups.update({p:'adam' for p in opt.adam_params});self.small=[p for p in opt.adam_params if p is not self.emb];self.count=0;self.elements=0
        self.hooks=[p.register_post_accumulate_grad_hook(self.hook) for p in self.groups if not (bucket and self.groups[p]=='adam' and p is not self.emb)]

    def send(self,k,x):
        self.count+=1;self.elements+=x.numel();self.works[k].append((dist.all_reduce(x,async_op=True),x))

    def hook(self,p):
        if p is self.emb:
            self.rows=p.grad.index_select(0,self.idx);self.send('adam',self.rows)
        else:self.send(self.groups[p],p.grad)

    def after_backward(self):
        if self.bucket:
            self.flat=torch.cat([p.grad.flatten() for p in self.small]);self.send('adam',self.flat)

    def wait(self,k):
        for work,x in self.works[k]:work.wait();x.mul_(.25)
        self.works[k].clear()
        if k=='adam':
            self.emb.grad.index_copy_(0,self.idx,self.rows)
            if self.bucket:torch._foreach_copy_([p.grad for p in self.small],[v.view_as(p) for p,v in zip(self.small,self.flat.split([p.numel() for p in self.small]))])
            self.before_clip=torch.cat([p.grad.flatten() for p in self.small])



def worker(rank,path,owner):
    torch.set_num_threads(1);dist.init_process_group('gloo',init_method='file://'+path+'/rdv',rank=rank,world_size=4);sys.path.insert(0,str(owner));import train
    tok=np.memmap('/data/train/tokens.bin',np.uint32,'r');off=np.load('/data/train/offsets.npy',allow_pickle=False);rows=[]
    for seed in (56,57):
        torch.manual_seed(seed);cfg=dict(train.M.CONFIG,vocab=256,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2,checkpoint_loop=True)
        nets=[train.M.Inkling2Mini(cfg) for _ in range(2)];nets[0].init_weights(seed);nets[1].load_state_dict(nets[0].state_dict());opts=[train.MuonH(m) for m in nets];reds=[Reducer(m,opt,k) for k,(m,opt) in enumerate(zip(nets,opts))];rng=np.random.default_rng(seed);cu=torch.tensor([0,32,64],dtype=torch.int32);mask=torch.ones(64);mask[31::32]=0;pairs=[];bufs=[torch.empty_like(m.lm_head.weight) for m in nets]
        for i in range(6):
            docs=[]
            while len(docs)<8:
                a,b=off[rng.integers(len(off))];
                if b-a<32:continue
                s=rng.integers(a,b-31);docs.append(tok[s:s+32]%256)
            x=torch.tensor(np.concatenate(docs[rank*2:rank*2+2]).astype(np.int64));idx=torch.tensor(np.unique(np.concatenate(docs)).astype(np.int64));wall=[None,None];losses=[None,None];counts=[None,None];elems=[None,None]
            for k in ((i+seed)%2,(i+seed+1)%2):
                m=nets[k];red=reds[k];red.idx=idx;red.count=red.elements=0;buf=bufs[k];dist.barrier();t=time.perf_counter();m.zero_grad(set_to_none=True);h=m.hidden(x,cu,32,num_passes=2+i%2);loss=train.ChunkedCE.apply(h,m.lm_head.weight,x.roll(-1),mask,17,buf);red.send('head',buf);loss.backward();m.lm_head.weight.grad=buf;red.after_backward();opts[k].step(.01,.004,red.wait);wall[k]=time.perf_counter()-t;losses[k]=loss.item();counts[k]=red.count;elems[k]=red.elements;assert not any(red.works.values())
            assert elems[0]==elems[1] and counts[0]-counts[1]==len(reds[0].small)-1;da=(reds[0].before_clip-reds[1].before_clip).abs();dp=[(p.detach()-q.detach()).abs() for p,q in zip(nets[0].parameters(),nets[1].parameters())];wall=torch.tensor(wall,dtype=torch.float64);dist.all_reduce(wall,op=dist.ReduceOp.MAX);pairs.append(dict(walls=wall.tolist(),calls=counts,elements=elems[0],losses=losses,adam_diff=int(torch.count_nonzero(da)),adam_max=da.max().item(),param_diff=sum(torch.count_nonzero(t).item()>0 for t in dp),param_max=max(t.max().item() for t in dp),opt_equal=same(opts[0].state_dict(),opts[1].state_dict())))
        rows.append(dict(seed=seed,pairs=pairs,small=len(reds[0].small),bucket_bytes=sum(p.numel()*p.element_size() for p in reds[0].small),paired_ratio=median(a['walls'][0]/a['walls'][1] for a in pairs[2:])));
        for red in reds:
            for hook in red.hooks:hook.remove()
    Path(path,f'{rank}.json').write_text(json.dumps(rows));dist.destroy_process_group()

if __name__=='__main__':
    owner=Path(sys.argv[1]).resolve();assert hashlib.sha256((owner/'train.py').read_bytes()).hexdigest()=='cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5' and hashlib.sha256((owner/'model.py').read_bytes()).hexdigest()=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf';os.environ['GLOO_SOCKET_IFNAME']='lo'
    with tempfile.TemporaryDirectory() as path:
        mp.start_processes(worker,args=(path,owner),nprocs=4,start_method='fork');rows=[json.loads(Path(path,f'{r}.json').read_text()) for r in range(4)];print(json.dumps(dict(ranks=rows),indent=2))
