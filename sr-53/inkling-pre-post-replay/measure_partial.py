"""Exact CE/grad/update parity and two *CPU surrogate* costs of replay placement."""
import argparse
import contextlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parent))
from partial_replay import prefix_kernel


class Ops(TorchDispatchMode):
    def __init__(self, counts):
        super().__init__()
        self.counts = counts

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.mm.default,torch.ops.aten.bmm.default):
            a,b=args[:2]
            self.counts[0]+=1
            self.counts[1]+=2*a.numel()*b.shape[-1]
        elif func == torch.ops.aten.addmm.default:
            a,b=args[1:3]
            self.counts[0]+=1
            self.counts[1]+=2*a.numel()*b.shape[-1]
        return func(*args,**(kwargs or {}))


def run(m, mode, seed, dim, nt, steps):
    cfg=dict(m.CONFIG, vocab=512,hidden=dim,inter=3*dim,heads=dim//32,kv_heads=dim//128,
             head_dim=32,layers=12,loop_num_passes=1,loop_start=3,loop_end=9,d_rel=16,
             rel_extent=64,sliding_window_size=64,seq_len=nt,emb_drop=.1,
             checkpoint_loop=True,split_checkpoint_loop=True)
    torch.manual_seed(seed)
    net=m.Inkling2Mini(cfg);net.init_weights(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    counts=[0,0]
    if mode!='stock':
        placement, _, depth = mode.partition(':')
        if placement=='pre+post-at' and not depth: raise ValueError('pre+post-at requires a layer index')
        start,end=cfg['loop_start'],cfg['loop_end']
        depth=int(depth) if depth else end-start
        meter=lambda:(contextlib.nullcontext(),Ops(counts))
        if placement == 'pre+post-at':
            # Absolute zero-based layer index, not prefix depth. Keep all six pre sites.
            if not start <= depth < end: raise ValueError(mode)
            from partial_replay import kernel
            pre_only,both=(kernel(m,k,meter) for k in ('pre','both'))
            m.split_checkpoint_block=lambda blk,*xs:(both if blk.layer_idx==depth else pre_only)(blk,*xs)
        else:
            pre,post={'pre+one':(end-start,1),'both':(depth,depth),'pre':(depth,0),
                      'post':(0,depth),'none':(0,0)}[placement]
            m.split_checkpoint_block=prefix_kernel(m,start,end,pre,post,meter)
    raw=np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32); g=np.random.default_rng(seed)
    records=[]; snapshots=[]
    for step in range(steps):
        counts[:]=[0,0];offset=g.integers(len(raw)-nt-1)
        tok=torch.from_numpy(np.array(raw[offset:offset+nt+1],dtype=np.int64))%512
        cu=torch.tensor([0,nt//3,nt],dtype=torch.int32)
        ignored={p.untyped_storage().data_ptr() for p in net.parameters()};saved={}
        def pack(x):
            ptr=x.untyped_storage().data_ptr()
            if ptr not in ignored: saved[ptr]=x.untyped_storage().nbytes()
            return x
        # Count distinct non-parameter storages saved during trunk forward (not
        # CPU RSS, peak memory, recompute scratch, head activations or CUDA HBM).
        opt.zero_grad(set_to_none=True);torch.manual_seed(seed+step+20)
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x):
            h=net.hidden(tok[:-1],cu,nt-nt//3)
        logits=F.linear(h.float(),net.lm_head.weight);loss=F.cross_entropy(logits,tok[1:]);loss.backward();opt.step()
        obs=[logits.detach().clone(),loss.detach().clone(),torch.get_rng_state()]
        for p in net.parameters():
            obs.append(p.detach().clone());obs.append(None if p.grad is None else p.grad.detach().clone())
        snapshots.append(obs)
        records.append(dict(step=step+1, loss=loss.item(), saved_bytes=sum(saved.values()),
                            replay_mm=counts[0],replay_gemm_flops=counts[1]))
    return records,snapshots


def main(root,dim,nt,steps,seeds,modes):
    sys.path.insert(0,str(root));s=importlib.util.spec_from_file_location('measure_ink',root/'model.py')
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);original=m.split_checkpoint_block
    for seed in seeds:
        m.split_checkpoint_block=original;ref,expected=run(m,'stock',seed,dim,nt,steps)
        print(json.dumps(dict(seed=seed,mode='stock',D=dim,N=nt,records=ref)),flush=True)
        for mode in modes:
            rows,actual=run(m,mode,seed,dim,nt,steps)
            for i,(a,b) in enumerate(zip(actual,expected,strict=True)):
                for j,(x,y) in enumerate(zip(a,b,strict=True)):
                    assert x is y is None or torch.equal(x,y),(mode,seed,i,j)
            assert mode!='both' or all(r['saved_bytes']==v['saved_bytes'] for r,v in zip(rows,ref))
            print(json.dumps(dict(seed=seed,mode=mode,D=dim,N=nt,records=rows,exact=True)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--dim',type=int,default=128);p.add_argument('--nt',type=int,default=192);p.add_argument('--steps',type=int,default=3);p.add_argument('--seeds',type=int,nargs='+',default=[53,54]);p.add_argument('--modes',nargs='+',default=['both','none','pre','post','both:2','pre:3','post:3','pre+one']);a=p.parse_args();main(a.root,a.dim,a.nt,a.steps,a.seeds,a.modes)
