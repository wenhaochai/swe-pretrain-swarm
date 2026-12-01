"""Paired full-attention prep: AOT capture smoke or compiled CUDA diagnostic."""
import argparse, json, sys, types
from pathlib import Path
from statistics import median
from time import perf_counter
import torch

p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--device',choices=('cpu','cuda'),required=True);p.add_argument('--backend',choices=('aot_eager','inductor'),required=True);p.add_argument('--tokens',type=int,default=2048);p.add_argument('--seed',type=int,default=56);p.add_argument('--candidate-first',action='store_true');p.add_argument('--pairs',type=int,default=10);a=p.parse_args()
sys.path.insert(0,str(Path(a.source).resolve()));import model as M
sys.path.insert(0,str(Path(__file__).resolve().parent));from tap_major import dynamic_sconv_tap_major
assert a.tokens>=3 and a.pairs>=2
if a.device=='cuda' and not torch.cuda.is_available():sys.exit('CUDA unavailable; no GPU timing was taken')
torch.set_num_threads(1);torch.manual_seed(a.seed);dev=torch.device(a.device);n=a.tokens
blk=M.Block(M.CONFIG,5).to(dev);orig=M._full_attn_pre
# Dynamo installs generated functions in the owning module, not a copied globals dict.
import importlib.util
spec=importlib.util.spec_from_file_location('inkling_tapmajor_candidate',M.__file__)
cm=importlib.util.module_from_spec(spec);sys.modules[spec.name]=cm;spec.loader.exec_module(cm)
cm.dynamic_sconv=dynamic_sconv_tap_major;cand=cm._full_attn_pre
inputs=[torch.randn(n,M.CONFIG['hidden'],dtype=torch.bfloat16,device=dev).requires_grad_() for _ in range(3)]+[blk.q_proj.weight,blk.q_scale,blk.k_proj.weight,blk.k_sconv_static,blk.k_sconv_proj.weight,blk.v_proj.weight,blk.v_sconv_static,blk.v_sconv_proj.weight,blk.sink_proj.weight,blk.rel_linear.weight,blk.rel_scale]
cu=torch.tensor([0,n//3,2*n//3,n],dtype=torch.int32,device=dev);_,_,ls,m1,m2,m3=M.build_doc_meta(cu,n,M.CONFIG['log_scaling_n_floor'],M.CONFIG['log_scaling_alpha']);args=(*inputs,ls,m1,m2,m3,blk.H,blk.KV,blk.hd,blk.d_rel,blk.qk_clip,blk.rel_clip,blk.eps)
grad=tuple(torch.randn_like(z) for z in orig(*args));sync=torch.cuda.synchronize if a.device=='cuda' else lambda:None

def run(fn):
    z=fn(*args);gs=torch.autograd.grad(z,inputs,grad);return tuple(t.detach() for t in (*z,*gs))

def errors(ref,got):
    rs=[]
    for u,v in zip(ref,got,strict=True):
        assert u.shape==v.shape and u.dtype==v.dtype and torch.isfinite(v).all()
        rs.append(float((u.float()-v.float()).norm()/u.float().norm().clamp(min=1e-12)))
    return rs

print(json.dumps(dict(device=str(dev),hardware=torch.cuda.get_device_name() if a.device=='cuda' else 'CPU',torch_version=torch.__version__,backend=a.backend,tokens=n,seed=a.seed)),flush=True)
eager=run(orig); order=(1,0) if a.candidate_first else (0,1); compiled={};vals={}
for k in order:
    sync();t=perf_counter();compiled[k]=torch.compile((orig,cand)[k],fullgraph=True,backend=a.backend);vals[k]=run(compiled[k]);sync();print('first_call_wall_seconds_including_wrapper',k,perf_counter()-t,flush=True)
for label,ref,val in [('compiled_ref_vs_eager',eager,vals[0]),('compiled_candidate_vs_eager',eager,vals[1]),('compiled_candidate_vs_compiled_ref',vals[0],vals[1])]:
    e=errors(ref,val);print(label,'forward_and_gradient_relative_L2',json.dumps(e),flush=True)
    if a.backend=='aot_eager':assert max(e)<1e-5
    else:assert max(e)<0.025, 'compiled numerics need investigation before timing'
del eager,vals
if a.backend=='aot_eager' or a.device!='cuda':sys.exit(0)
for k in order:run(compiled[k]);run(compiled[k]);sync()
cuda=[[],[]];wall=[[],[]]
for r in range(a.pairs):
    for k in (order if r%2==0 else order[::-1]):
        beg,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)];sync();t=perf_counter();beg.record();run(compiled[k]);end.record();end.synchronize();wall[k].append((perf_counter()-t)*1000);cuda[k].append(beg.elapsed_time(end))
print(json.dumps(dict(cuda_ms=cuda,wall_ms=wall,paired_cuda_speedup=median(x/y for x,y in zip(*cuda)),paired_wall_speedup=median(x/y for x,y in zip(*wall)))),flush=True)
