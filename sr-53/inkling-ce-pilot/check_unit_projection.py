"""Check full-attention preprojection forward/VJP, stage timing, and train-only optimizer replay."""
from functools import partial
from pathlib import Path
import statistics,sys,time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));import train as P
from check_deferred_ddp import digest
from paired_ce import ce_chunk

M=P.M;torch.set_num_threads(1);seed=5342;torch.manual_seed(seed);native=M._full_attn_pre
c=dict(M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
def stage(c,n,floor,pairs):
    blk=M.Block(c,5);H,KV,hd,r=blk.H,blk.KV,blk.hd,blk.d_rel
    qs=[torch.randn(n,c['hidden'],dtype=torch.bfloat16,requires_grad=True) for _ in range(3)]
    params=[blk.q_proj.weight,blk.q_scale,blk.k_proj.weight,blk.k_sconv_static,blk.k_sconv_proj.weight,blk.v_proj.weight,blk.v_sconv_static,blk.v_sconv_proj.weight,blk.sink_proj.weight,blk.rel_linear.weight,blk.rel_scale]
    cu=torch.tensor([0,n],dtype=torch.int32);_,_,ls,*masks=M.build_doc_meta(cu,n,floor,c['log_scaling_alpha']);assert (ls[-1].item()>1)==(n>floor)
    args=(*qs,*params,ls,*masks,H,KV,hd,r,blk.qk_clip,blk.rel_clip,blk.eps);fns=(native,partial(native,unit_scale_floor=floor));up=[torch.randn_like(v) for v in native(*args)]
    def run(fn):
        out=fn(*args);return (*out,*torch.autograd.grad(out,qs+params,up))
    a,b=(run(f) for f in fns);assert all(torch.equal(x,y) for x,y in zip(a,b));del a,b
    times=[[],[]]
    for i in range(pairs+2):
        for k in ((0,1) if i%2 else (1,0)):
            t=time.perf_counter();run(fns[k]);times[k].append(time.perf_counter()-t)
    rs=[x/y for x,y in zip(times[0][2:],times[1][2:])];print('N D floor',n,c['hidden'],floor,'median ms',[1000*statistics.median(x[2:]) for x in times],'paired ratio',statistics.median(rs),'wins',sum(r>1 for r in rs),'/',pairs,flush=True)
stage(c,65,64,8);stage(M.CONFIG,2048,M.CONFIG['log_scaling_n_floor'],8)
T=64;data=np.memmap('/data/train/tokens.bin',np.uint32,'r');xs=[torch.from_numpy(data[i:i+T].astype(np.int64))[None] for i in np.random.default_rng(seed).integers(len(data)-T+1,size=6)]
def trajectory(fn):
    M._FULL_PRE=fn;torch.manual_seed(seed);m=P.TrainNet(c);m.net.init_weights(seed);m.fn=ce_chunk;m.check=None;opt=P.MuonH(m.net);rows=[]
    for x in xs:
        cu,mx=M.doc_boundaries(x);m.zero_grad(set_to_none=True);l=m(x,cu,mx);l.backward();rows.append((l.item(),digest({n:p.grad for n,p in m.named_parameters()})));opt.step(.006,.002)
    return rows,digest(m.state_dict()),digest(opt.state_dict())
a=trajectory(native);b=trajectory(partial(native,unit_scale_floor=c['log_scaling_n_floor']));assert a==b;print('six updates exact',a[1:])
