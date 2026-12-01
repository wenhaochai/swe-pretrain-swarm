"""Isolate block-matrix updates; clone step globals so head AdamH is unchanged."""
import argparse,copy,sys,types
from pathlib import Path
from statistics import median
from time import perf_counter,process_time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent));from matrix_norm_update import norm_preserving_scratch
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--seed',type=int,default=56);a=p.parse_args();sys.path.insert(0,str(Path(a.source).resolve()));import train
M=train.M;torch.set_num_threads(1);torch.manual_seed(a.seed)
orig=train.MuonH.step.__wrapped__; changed=types.FunctionType(orig.__code__,dict(orig.__globals__,norm_preserving=norm_preserving_scratch),orig.__name__,orig.__defaults__,orig.__closure__)
class Candidate(train.MuonH):
    step=torch.no_grad()(changed)

def timing(name,funcs,reps):
    wall=[[],[]]; cpu=[[],[]]
    for f in funcs:f();f()
    for r in range(8):
        for k in ((0,1) if r%2==0 else (1,0)):
            t=perf_counter(); c=process_time()
            for _ in range(reps):funcs[k]()
            wall[k].append((perf_counter()-t)/reps);cpu[k].append((process_time()-c)/reps)
    print(name,'wall',wall,'process',cpu,'median_wall_ms',*[1e3*median(s) for s in wall],'speedup',median(wall[0])/median(wall[1]),flush=True)

def compare_state(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:compare_state(x[k],y[k])
    elif isinstance(x,(list,tuple)):
        assert len(x)==len(y)
        for i,j in zip(x,y):compare_state(i,j)
    elif torch.is_tensor(x): assert torch.equal(x,y)
    else:assert x==y

for shape in ((1,1,1),(8,16,512),(12,512,672)):
    for transpose in (False,True):
        P=torch.randn(shape);U=torch.randn_like(P)
        if transpose:P=P.mT;U=U.mT
        for z,v in ((P,U),(P,P),(0*P,U),(P,0*U),(P,U*1e-17)):
            saved=(z.clone(),v.clone()); ref=train.norm_preserving(z,v,0.01);res=norm_preserving_scratch(z,v,0.01)
            assert torch.equal(res,ref) and torch.equal(z,saved[0]) and torch.equal(v,saved[1]);assert res.data_ptr() not in {z.data_ptr(),v.data_ptr()}
    P=torch.randn(shape);U=torch.randn_like(P)
    if shape[0]>1:timing(str(shape),[lambda:train.norm_preserving(P,U,0.01),lambda:norm_preserving_scratch(P,U,0.01)],3)
print('input and output equality checks passed',flush=True)
c=dict(M.CONFIG,vocab=256,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,loop_num_passes=3,n_layers_per_attn_res_block=2,checkpoint_loop=True)
base=M.Inkling2Mini(c);base.init_weights(a.seed);nets=(base,copy.deepcopy(base));opts=[cls(z) for cls,z in zip((train.MuonH,Candidate),nets)]
tok=np.memmap('/data/train/tokens.bin',np.uint32,'r');ofs=np.load('/data/train/offsets.npy');rng=np.random.default_rng(a.seed);cu=torch.tensor([0,32,64],dtype=torch.int32)
for j in range(8):
    rows=[]
    for _ in range(2):
        lo,hi=ofs[rng.integers(len(ofs))];pos=rng.integers(lo,hi-32);rows.append(np.array(tok[pos:pos+33]%256,dtype=np.int64))
    b=torch.from_numpy(np.stack(rows));ls=[]
    for net,opt in zip(nets,opts):
        net.zero_grad(set_to_none=True);h=net.hidden(b[:,:-1].reshape(-1),cu,32);loss=F.cross_entropy(F.linear(h,net.lm_head.weight.bfloat16()).float(),b[:,1:].reshape(-1));loss.backward();opt.step(.01,.004);ls.append(loss.item())
    assert ls[0]==ls[1];compare_state(nets[0].state_dict(),nets[1].state_dict());compare_state(opts[0].state_dict(),opts[1].state_dict());print('step',j,'matched',ls[0],flush=True)
# Reuse matched last gradients; identical count of full optimizer steps in both arms.
timing('full_reduced_optimizer',[lambda o=o:o.step(.01,.004) for o in opts],3);compare_state(nets[0].state_dict(),nets[1].state_dict())
