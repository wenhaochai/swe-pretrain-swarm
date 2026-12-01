"""Capture raw gradients before owner-style hooks, replay reductions off the training path."""
import hashlib,json,os,sys,tempfile
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank,path,owner):
    sys.path.insert(0,str(owner));import train
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling-bucket-four'));from check import Reducer
    torch.set_num_threads(1);dist.init_process_group('gloo',init_method='file://'+path+'/rdv',rank=rank,world_size=4)
    src=np.memmap('/data/train/tokens.bin',np.uint32,'r');off=np.load('/data/train/offsets.npy',allow_pickle=False);rows=[]
    for seed in (56,57):
        torch.manual_seed(seed);cfg=dict(train.M.CONFIG,vocab=256,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2,checkpoint_loop=True)
        m=train.M.Inkling2Mini(cfg);m.init_weights(seed);opt=train.MuonH(m);small=[p for p in opt.adam_params if p is not m.embed.weight];indices={p:i for i,p in enumerate(small)};raw={}
        def save(p):
            i=indices[p];assert i not in raw;raw[i]=p.grad.detach().clone()
        hooks=[p.register_post_accumulate_grad_hook(save) for p in small];red=Reducer(m,opt,False);rng=np.random.default_rng(seed);cu=torch.tensor([0,32,64],dtype=torch.int32);mask=torch.ones(64);mask[31::32]=0;steps=[]
        for step in range(3):
            docs=[]
            while len(docs)<8:
                a,b=off[rng.integers(len(off))];
                if b-a<32:continue
                s=rng.integers(a,b-31);docs.append(src[s:s+32]%256)
            x=torch.tensor(np.concatenate(docs[rank*2:rank*2+2]).astype(np.int64));red.idx=torch.tensor(np.unique(np.concatenate(docs)).astype(np.int64));raw.clear();m.zero_grad(set_to_none=True);h=m.hidden(x,cu,32,num_passes=2+step%2);buf=torch.empty_like(m.lm_head.weight);loss=train.ChunkedCE.apply(h,m.lm_head.weight,x.roll(-1),mask,17,buf);red.send('head',buf);loss.backward();m.lm_head.weight.grad=buf;opt.step(.01,.004,red.wait);live=red.before_clip;order=list(raw);assert sorted(order)==list(range(len(small))) and order!=sorted(order)
            def flat(xs):return torch.cat([xs[i].flatten() for i in range(len(xs))])
            def replay(seq):
                xs=[raw[i].clone() for i in range(len(small))];jobs=[dist.all_reduce(xs[i],async_op=True) for i in seq];[w.wait() for w in jobs];return flat(xs)*.25
            hook=replay(order);ordered=replay(sorted(order));local=flat(raw);pack=local.clone();dist.all_reduce(pack);pack.mul_(.25);hi=local.double();dist.all_reduce(hi);hi.mul_(.25);ref=hi.float();assert torch.equal(live,hook) and torch.equal(hook,ordered)
            def err(t):return dict(different_from_fp64_rounded=int((t!=ref).sum()),max_error_fp64=(t.double()-hi).abs().max().item(),sum_squared_error_fp64=(t.double()-hi).square().sum().item())
            steps.append(dict(step=step+1,entries=local.numel(),hook_vs_late=int((hook!=live).sum()),late_vs_reordered=int((ordered!=hook).sum()),per_tensor_vs_pack=int((ordered!=pack).sum()),max_delta=(ordered-pack).abs().max().item(),per_tensor=err(ordered),packed=err(pack)))
        for handle in hooks+red.hooks:handle.remove()
        rows.append(dict(seed=seed,steps=steps))
    Path(path,f'{rank}.json').write_text(json.dumps(rows));dist.destroy_process_group()

if __name__=='__main__':
    owner=Path(sys.argv[1]).resolve();assert hashlib.sha256((owner/'train.py').read_bytes()).hexdigest()=='cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5' and hashlib.sha256((owner/'model.py').read_bytes()).hexdigest()=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf';os.environ['GLOO_SOCKET_IFNAME']='lo'
    with tempfile.TemporaryDirectory() as p:
        mp.start_processes(worker,args=(p,owner),nprocs=4,start_method='fork');rows=[json.loads(Path(p,f'{r}.json').read_text()) for r in range(4)];assert all(x==rows[0] for x in rows);print(json.dumps(dict(rows=rows[0]),indent=2))
