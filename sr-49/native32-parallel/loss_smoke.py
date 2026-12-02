"""Small CPU loss-descent smoke. Run separately for each recipe to isolate module imports."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

p=argparse.ArgumentParser(description=__doc__); p.add_argument('recipe',type=Path); p.add_argument('out',type=Path); a=p.parse_args()
sys.path[:0]=[str(a.recipe.resolve()),'/task']
import train as trainer
import model as M

torch.set_num_threads(1); torch.manual_seed(0); start=time.monotonic(); n=64
cfg=dict(M.CONFIG,hidden=32,inter=64,layers=2,heads=4,kv_heads=4,head_dim=8)
net=M.Qwen3(cfg); net.init_weights(0); opt=trainer.MuonH(net); weight=net.lm_head.weight
rng=np.random.default_rng(50); src=trainer.load_tokens('/data/train'); offsets=np.load('/data/train/offsets.npy'); windows=[]
for i in rng.choice(np.flatnonzero(np.diff(offsets,axis=1)[:,0]>=n),4,replace=False):
    lo,hi=map(int,offsets[i]); at=int(rng.integers(lo,hi-n+1)); windows.append(torch.from_numpy(np.array(src[at:at+n],dtype=np.int64)))
ident=hashlib.sha256(torch.stack(windows).numpy().tobytes()).hexdigest(); co,si=M.rope_tables(n,8,cfg['rope_theta'],'cpu'); w=torch.ones(n); w[-1]=0; gw=torch.empty_like(weight)

def loss(x):
    cu,mx=M.doc_boundaries(x[None]); h=net.hidden(x,co,si,cu,mx); return trainer.ChunkedCE.apply(h,weight,x.roll(-1),w,16,gw)

@torch.no_grad()
def evaluate(): return float(torch.stack([loss(x) for x in windows]).mean())

curve=[evaluate()]
for step in range(32):
    net.zero_grad(set_to_none=True); v=loss(windows[step%4]); assert v.isfinite(); v.backward(); weight.grad=gw
    f=trainer.lr_factor(step,32); opt.step(.01*f,.004*f)
    if (step+1)%8==0: curve.append(evaluate())
assert np.isfinite(curve).all() and curve[-1]<curve[0],curve
result=dict(updates=32,input_tokens=32*n,distinct_target_positions=4*(n-1),window_digest=ident,steps=[0,8,16,24,32],mean_train_ce_nats=curve,cpu_elapsed_s=time.monotonic()-start)
with a.out.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
print(result,flush=True)
