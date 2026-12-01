"""Stock-width full-attention prep only (includes both dynamic convolutions)."""
import argparse,sys,types,torch
from pathlib import Path
from statistics import median
from time import perf_counter
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--seed',type=int,default=56);a=p.parse_args();sys.path.insert(0,str(Path(a.source).resolve()));import model as M
sys.path.insert(0,str(Path(__file__).resolve().parent));from tap_major import dynamic_sconv_tap_major
torch.set_num_threads(1);torch.manual_seed(a.seed);blk=M.Block(M.CONFIG,5);N=2048;d=M.CONFIG['hidden'];H,KV,hd,dr=blk.H,blk.KV,blk.hd,blk.d_rel
orig=M._full_attn_pre;candidate=types.FunctionType(orig.__code__,dict(orig.__globals__,dynamic_sconv=dynamic_sconv_tap_major));ops=(orig,candidate)
trainables=[torch.randn(N,d,dtype=torch.bfloat16).requires_grad_() for _ in range(3)]+[blk.q_proj.weight,blk.q_scale,blk.k_proj.weight,blk.k_sconv_static,blk.k_sconv_proj.weight,blk.v_proj.weight,blk.v_sconv_static,blk.v_sconv_proj.weight,blk.sink_proj.weight,blk.rel_linear.weight,blk.rel_scale]
cu=torch.tensor([0,673,1400,N],dtype=torch.int32);_,_,ls,m1,m2,m3=M.build_doc_meta(cu,N,M.CONFIG['log_scaling_n_floor'],M.CONFIG['log_scaling_alpha']);args=(*trainables,ls,m1,m2,m3,H,KV,hd,dr,blk.qk_clip,blk.rel_clip,blk.eps)
x=orig(*args);grad=tuple(torch.randn_like(t) for t in x);del x

def run(k):
    z=ops[k](*args);return z,torch.autograd.grad(z,trainables,grad)
x,g=run(0);y,j=run(1);assert all(torch.equal(u,v) for u,v in zip(x,y));print('per-input relative L2 gradient errors',[(u.float()-v.float()).norm().item()/max(u.float().norm().item(),1e-12) for u,v in zip(g,j)],flush=True);del x,g,y,j
wall=[[],[]]
for r in range(8):
    for k in ((0,1) if r%2==0 else (1,0)):
        t=perf_counter();run(k);wall[k].append(perf_counter()-t)
print('pairs',list(zip(*wall)),'medians',*[median(s) for s in wall],'paired_speedup',median(x/y for x,y in zip(*wall)),flush=True)
