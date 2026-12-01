"""Compare whole initialization, global RNG, all model state bytes and reduced CE replay."""
import argparse, hashlib, json, sys
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F

p=argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('--seed',type=int,default=56); p.add_argument('--stock',action='store_true'); a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parent)); from direct_init import init_weights
sys.path.insert(0,str(Path(a.source).resolve())); import train
M=train.M; torch.set_num_threads(1)
c=dict(M.CONFIG)
if not a.stock: c.update(vocab=256,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2)

def digest(net):
    h=hashlib.sha256()
    for name,t in net.state_dict().items():
        h.update(name.encode()); h.update(t.detach().numpy().tobytes() if not t.is_contiguous() else memoryview(t.detach().numpy()).cast('B'))
    return h.hexdigest()

def new():
    torch.manual_seed(a.seed); start=perf_counter(); net=M.Inkling2Mini(c); return net,perf_counter()-start

fns=(M.Inkling2Mini.init_weights,init_weights); wall=[[],[]]; ctor=[]
# Use only one stock model at a time. Constructors are also reset for the untimed parity pass.
nets=[]; hashes=[]
for k in (0,1):
    net,dt=new(); ctor.append(dt); state=torch.get_rng_state(); fns[k](net,a.seed); assert torch.equal(state,torch.get_rng_state()); hashes.append(digest(net))
    if not a.stock: nets.append(net)
    del net
assert hashes[0]==hashes[1],hashes
if a.stock:
    net,_=new()
    for i in range(4):
        for k in ((0,1) if (i+a.seed)%2==0 else (1,0)):
            t=perf_counter(); fns[k](net,a.seed+i); wall[k].append(perf_counter()-t)
    print(json.dumps(dict(mode='stock',seed=a.seed,constructor_seconds=ctor,init_seconds=wall,paired=median(x/y for x,y in zip(*wall)),model_sha256=hashes[0],global_rng_unchanged=True)),flush=True); sys.exit()
opts=[train.MuonH(net) for net in nets]; tok=np.memmap('/data/train/tokens.bin',np.uint32,'r'); off=np.load('/data/train/offsets.npy'); rng=np.random.default_rng(a.seed); cu=torch.tensor([0,64],dtype=torch.int32); losses=[]
while len(losses)<8:
    u,v=off[rng.integers(len(off))]
    if v-u<65: continue
    i=rng.integers(u,v-64); ids=torch.from_numpy((tok[i:i+65]%256).astype(np.int64)); pair=[]
    for net,opt in zip(nets,opts):
        net.zero_grad(set_to_none=True); h=net.hidden(ids[:-1],cu,64); ce=F.cross_entropy(F.linear(h,net.lm_head.weight.bfloat16()).float(),ids[1:]); ce.backward(); opt.step(.01,.004); pair.append(ce.item())
    assert pair[0]==pair[1]; losses.append(pair[0])
final=list(map(digest,nets)); assert final[0]==final[1]
print(json.dumps(dict(mode='reduced',seed=a.seed,global_rng_unchanged=True,initial_sha256=hashes[0],final_sha256=final[0],eight_equal_losses=losses)),flush=True)
