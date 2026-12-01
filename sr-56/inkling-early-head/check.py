"""Compare earlier vs ordinary async head launch with identical gradient hooks."""
import hashlib,importlib.util,json,os,sys,tempfile,time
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
    def __init__(self,m,opt):
        self.emb=m.embed.weight; self.works={k:[] for k in ('adam','muon','head')}
        self.groups={p:'muon' for p in opt.muon}; self.groups.update({p:'adam' for p in opt.adam_params})
        self.hooks=[p.register_post_accumulate_grad_hook(self.hook) for p in self.groups]

    def send(self,k,x):
        self.count+=1;self.elements+=x.numel();self.works[k].append((dist.all_reduce(x,async_op=True),x))

    def hook(self,p):
        if p is self.emb:
            self.rows=p.grad.index_select(0,self.idx);self.send('adam',self.rows)
        else:self.send(self.groups[p],p.grad)

    def wait(self,k):
        for work,x in self.works[k]:work.wait();x.mul_(.5)
        self.works[k].clear()
        if k=='adam':
            self.emb.grad.index_copy_(0,self.idx,self.rows)


def apply(k,mods,args,send):
    if k:
        return mods[1].ChunkedCE.apply(*args,send)
    loss=mods[0].ChunkedCE.apply(*args)
    send(args[-1])
    return loss


def worker(rank,path,owner,patched):
    torch.set_num_threads(1);dist.init_process_group('gloo',init_method='file://'+path+'/rdv',rank=rank,world_size=2);sys.path.insert(0,str(owner));import train
    spec=importlib.util.spec_from_file_location('early',patched); cand=importlib.util.module_from_spec(spec);spec.loader.exec_module(cand);mods=(train,cand)
    torch.manual_seed(19+rank); heads=[]
    for n,v in [(128,4096),(512,8192)]:
        h=torch.randn(n,128).bfloat16();w=torch.randn(v,128);y=torch.randint(v,(n,));mask=torch.rand(n);pairs=[]
        for i in range(8):
            outs=[None,None];walls=[None,None]
            for k in (i%2,1-i%2):
                x=h.clone().requires_grad_();buf=torch.empty_like(w);works=[]
                def send(b): works.append(dist.all_reduce(b,async_op=True))
                dist.barrier();start=time.perf_counter();loss=apply(k,mods,(x,w,y,mask,64,buf),send);loss.backward();assert len(works)==1;works.pop().wait();buf.mul_(.5);walls[k]=time.perf_counter()-start;outs[k]=(loss.detach(),x.grad,buf)
            assert same(*outs);t=torch.tensor(walls,dtype=torch.float64);dist.all_reduce(t,op=dist.ReduceOp.MAX)
            if i>=2:pairs.append(t.tolist())
        heads.append(dict(shape=[n,v,128],pairs=pairs,ratio=median(a/b for a,b in pairs)))
    tok=np.memmap('/data/train/tokens.bin',np.uint32,'r');off=np.load('/data/train/offsets.npy',allow_pickle=False);rows=[]
    for seed in (56,57):
        torch.manual_seed(seed);cfg=dict(train.M.CONFIG,vocab=256,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2,checkpoint_loop=True)
        nets=[train.M.Inkling2Mini(cfg) for _ in range(2)];nets[0].init_weights(seed);nets[1].load_state_dict(nets[0].state_dict());opts=[train.MuonH(m) for m in nets];reds=[Reducer(m,opt) for m,opt in zip(nets,opts)];rng=np.random.default_rng(seed);cu=torch.tensor([0,32,64],dtype=torch.int32);mask=torch.ones(64);mask[31::32]=0;pairs=[];bufs=[torch.empty_like(m.lm_head.weight) for m in nets]
        for i in range(10):
            docs=[]
            while len(docs)<4:
                a,b=off[rng.integers(len(off))];
                if b-a<32:continue
                s=rng.integers(a,b-31);docs.append(tok[s:s+32]%256)
            x=torch.tensor(np.concatenate(docs[rank*2:rank*2+2]).astype(np.int64));idx=torch.tensor(np.unique(np.concatenate(docs)).astype(np.int64));wall=[None,None];losses=[None,None];counts=[None,None];elems=[None,None]
            for k in ((i+seed)%2,(i+seed+1)%2):
                m=nets[k];red=reds[k];red.idx=idx;red.count=red.elements=0;buf=bufs[k];dist.barrier();t=time.perf_counter();m.zero_grad(set_to_none=True);h=m.hidden(x,cu,32,num_passes=2+i%2);loss=apply(k,mods,(h,m.lm_head.weight,x.roll(-1),mask,17,buf),lambda b:red.send('head',b));loss.backward();m.lm_head.weight.grad=buf;opts[k].step(.01,.004,red.wait);wall[k]=time.perf_counter()-t;losses[k]=loss.item();counts[k]=red.count;elems[k]=red.elements;assert not any(red.works.values())
            assert elems[0]==elems[1] and counts[0]==counts[1];assert losses[0]==losses[1] and same(nets[0].state_dict(),nets[1].state_dict()) and same(opts[0].state_dict(),opts[1].state_dict()) and same([p.grad for p in nets[0].parameters()],[p.grad for p in nets[1].parameters()]);wall=torch.tensor(wall,dtype=torch.float64);dist.all_reduce(wall,op=dist.ReduceOp.MAX);pairs.append(dict(walls=wall.tolist(),calls=counts,elements=elems[0]))
        rows.append(dict(seed=seed,pairs=pairs,paired_ratio=median(a['walls'][0]/a['walls'][1] for a in pairs[2:])));
        for red in reds:
            for hook in red.hooks:hook.remove()
    Path(path,f'{rank}.json').write_text(json.dumps(dict(steps=rows,heads=heads)));dist.destroy_process_group()

if __name__=='__main__':
    owner=Path(sys.argv[1]).resolve();assert hashlib.sha256((owner/'train.py').read_bytes()).hexdigest()=='cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5' and hashlib.sha256((owner/'model.py').read_bytes()).hexdigest()=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf';os.environ['GLOO_SOCKET_IFNAME']='lo'
    patched=Path(sys.argv[2]).resolve();assert hashlib.sha256(patched.read_bytes()).hexdigest()=='8c1277a49ef2d1c2ee99c321541980ddfa03b2d9d15f347fcdcb12b43edc0d97'
    with tempfile.TemporaryDirectory() as path:
        mp.start_processes(worker,args=(path,owner,patched),nprocs=2,start_method='fork');rows=[json.loads(Path(path,f'{r}.json').read_text()) for r in range(2)];assert rows[0]==rows[1];Path(sys.argv[3]).write_text(json.dumps(rows[0],indent=2)+"\n")
