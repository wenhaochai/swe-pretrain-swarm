"""Replay trimmed StageLoader slots and multi-step updates on synthetic data only."""
import json
from pathlib import Path
import sys
import tempfile

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),'/opt/start/data_ref']
import numpy as np
import torch
import torch.nn.functional as F
import model as M
import optim_zero1 as OZ
import train as stock
from trim_loader import build,doc_cu_np


def make_pack(toks,eos,n_bins=12):
    def pack(T,ep):
        rng=np.random.default_rng((901,T,ep));bins=[];costs=np.empty(n_bins,dtype=np.float64)
        for i in range(n_bins):
            pos=0;segs=[]
            while pos+7<T and len(segs)<4:
                ln=int(rng.integers(5,min(22,T-pos)+1));lo=int(rng.integers(0,len(toks)-ln));sf=int(rng.integers(0,min(4,ln)))
                segs.append((i%3-1,lo,lo+ln,sf));pos+=ln
            bins.append(segs);costs[i]=float(pos+1)
        return bins,[0,n_bins//2,n_bins],costs
    return pack


def run(tmp):
    torch.set_num_threads(1);alt=build(tmp);eos=127;bos=126;dev=torch.device('cpu')
    boundary_cases=offsets=0
    for b,t in ((0,5),(2,0),(1,1),(2,16),(2,16384),(1,32768)):
        x=np.arange(b*t,dtype=np.int64).reshape(b,t)
        for arr in (np.where(x<0,eos,3),np.where(x>=0,eos,3),np.where(x%9<2,eos,5)):
            ref,*_=M.doc_boundaries_and_pos_np(arr,eos);got=doc_cu_np(arr,eos)
            assert got.dtype==np.int32 and np.array_equal(got,ref)
            boundary_cases+=1;offsets+=len(got)

    rng=np.random.default_rng(5607);toks=rng.integers(0,120,size=512,dtype=np.int64);toks[11::19]=eos;cats=(rng.integers(0,8,size=512,dtype=np.uint8));pack=make_pack(toks,eos)
    batch_elems=slot_delta=0
    for T,B in ((32,4),(64,2)):
        c0={};c1={}
        l0=stock.StageLoader(toks,cats,T,B,1,2,77,bos,eos,2,c0,pack,start_ep=0,start_frac=0.25)
        l1=alt.StageLoader(toks,cats,T,B,1,2,77,bos,eos,2,c1,pack,start_ep=0,start_frac=0.25)
        try:
            s0=sum(v.numel()*v.element_size() for sl in l0._slots for v in sl.values() if torch.is_tensor(v))
            s1=sum(v.numel()*v.element_size() for sl in l1._slots for v in sl.values() if torch.is_tensor(v))
            d=s0-s1;assert d==l0.RING_DEPTH*l0.N_loc*9;slot_delta+=d
            for _ in range(9):
                a=l0.next(dev);b=l1.next(dev);assert len(a)==len(b)==8 and b[2]==0 and b[3] is None and b[4] is None
                assert a[3].shape==(l0.N_loc,) and a[4].shape==(l0.N_loc,)
                for idx in (0,1,5,6,7):
                    assert a[idx].dtype==b[idx].dtype and torch.equal(a[idx],b[idx]);batch_elems+=b[idx].numel()
            assert l0.cursor_state(9)==l1.cursor_state(9)
        finally:
            l0.stop();l1.stop()

    cfg=dict(M.CONFIG,vocab=128,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=16,d_rel=4,rel_extent=16,sliding_window_size=8,seq_len=64,eos_id=eos,checkpoint_loop=False)
    def run_arm(mod):
        torch.manual_seed(5611);net=M.Inkling2Mini(cfg);net.init_weights(5611);net.train();opt=OZ.ShardedInklingMuonH(net,world=1,emb_wd=0.04,head_row_eq=0.15);ld=mod.StageLoader(toks,cats,32,2,0,1,99,bos,eos,2,{},pack)
        snaps=[]
        try:
            for step in range(3):
                ids,cu,mx,pos_ids,doc_keep,tgt,cat_tgt,valid=ld.next(dev)
                assert (pos_ids is None)==(mod is alt) and (doc_keep is None)==(mod is alt)
                opt.zero_grads();net.lm_head.weight.grad=None;h=net.hidden(ids,cu,mx);logits=net.lm_head(h)
                vf=valid.float();loss=(F.cross_entropy(logits,tgt,reduction='none')*vf).sum()/vf.sum().clamp(min=1.0);loss.backward()
                grads=[(k,p.grad.detach().clone()) for k,p in sorted(net.named_parameters()) if p.grad is not None]
                opt.step(2e-3,8e-4,net.lm_head.weight.grad,[],mom_cd_frac=0.0,batch_mult=1.0);assert opt.t==step+1
                params=[(k,p.detach().clone()) for k,p in sorted(net.named_parameters())]
                snaps.append((loss.detach().clone(),h.detach().clone(),logits.detach().clone(),grads,params,opt.head_act.detach().clone()))
            return snaps
        finally:
            ld.stop()
    s_ref,s_alt=run_arm(stock),run_arm(alt);train_elems=0
    for (l0,h0,z0,g0,p0,w0),(l1,h1,z1,g1,p1,w1) in zip(s_ref,s_alt):
        for x,y in ((l0,l1),(h0,h1),(z0,z1),(w0,w1)):
            assert torch.equal(x.view(torch.int32) if x.dtype==torch.float32 else x.view(torch.int16),y.view(torch.int32) if y.dtype==torch.float32 else y.view(torch.int16));train_elems+=x.numel()
        for (_,x),(_,y) in [*zip(g0,g1),*zip(p0,p1)]:
            assert x.dtype==y.dtype and torch.equal(x.view(torch.int32),y.view(torch.int32));train_elems+=x.numel()
    # Production per-rank slot/H2D sizes from formula only; not a throughput claim.
    prod_n=32768;assert 4*prod_n*9==1179648 and prod_n*9==294912
    print(json.dumps(dict(boundary_cases=boundary_cases,exact_offsets=offsets,loader_steps=18,exact_batch_elements=batch_elems,cpu_slot_bytes_removed=slot_delta,train_steps=3,exact_train_elements=train_elems,prod_n32768_pinned_slot_bytes_per_rank=1179648,prod_n32768_h2d_bytes_per_step_per_rank=294912)))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:run(Path(tmp))
