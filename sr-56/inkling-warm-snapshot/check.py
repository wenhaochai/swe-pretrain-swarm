"""CPU stock-shape copy phase and separate reduced end-to-end warmup replay."""
import argparse, copy, json, sys
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent)); from warm_snapshot import snapshot,restore
p=argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('--seed',type=int,default=56); p.add_argument('--stock',action='store_true'); p.add_argument('--fused',action='store_true'); a=p.parse_args()
sys.path.insert(0,str(Path(a.source).resolve())); import train
M=train.M; torch.set_num_threads(1); torch.manual_seed(a.seed)

def save(m,adam,k):
    return snapshot(m,adam) if k else {n:t.clone() for n,t in m.state_dict().items()}

def load(m,sd,k):
    if k: restore(m,sd)
    else: m.load_state_dict(sd)

def same(x,y):
    return x.shape==y.shape and x.dtype==y.dtype and torch.equal(x.contiguous().view(-1).view(torch.uint8),y.contiguous().view(-1).view(torch.uint8))

def changed(m,sd):
    return [n for n,t in m.state_dict().items() if not same(t,sd[n])]

if a.stock:
    # Stock module and actual storage, no optimizer buffers required for a copy-only phase.
    m=M.Inkling2Mini(M.CONFIG); adam=[m.embed.weight]+[p for p in m.parameters() if p.ndim!=2]
    def phase(k):
        t=perf_counter(); sd=save(m,adam,k); load(m,sd,k); elapsed=perf_counter()-t
        return elapsed,len(sd),sum(x.numel()*x.element_size() for x in sd.values())
    info=[phase(k) for k in range(2)]; wall=[[],[]]
    for i in range(6):
        for k in ((0,1) if (a.seed+i)%2==0 else (1,0)): wall[k].append(phase(k)[0])
    print(json.dumps(dict(mode='stock-copy',seed=a.seed,keys_bytes=[x[1:] for x in info],seconds=wall,paired=median(x/y for x,y in zip(*wall))))); sys.exit(0)

c=dict(M.CONFIG,vocab=256,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2)
m=M.Inkling2Mini(c); m.init_weights(a.seed); nets=[m,copy.deepcopy(m)]; opts=[train.MuonH(n) for n in nets]; initial=save(m,[],0)
tok=np.memmap('/data/train/tokens.bin',np.uint32,'r'); off=np.load('/data/train/offsets.npy'); rng=np.random.default_rng(a.seed)
batches=[]; cu=torch.tensor([0,64],dtype=torch.int32)
while len(batches)<10:
    u,v=off[rng.integers(len(off))];
    if v-u<65: continue
    i=rng.integers(u,v-64); batches.append(torch.from_numpy((tok[i:i+65]%256).astype(np.int64)))

def step(m,opt,ids,lr,alr,clear=True):
    if clear:m.zero_grad(set_to_none=True)
    h=m.hidden(ids[:-1],cu,64); ce=F.cross_entropy(F.linear(h,m.lm_head.weight.bfloat16()).float(),ids[1:]); ce.backward(); opt.step(lr,alr); return ce.item()

def fresh_adam(opt):
    return torch.optim.Adam(opt.adam_params,lr=0.,betas=(opt.b1,opt.b2),eps=opt.eps,weight_decay=0.,fused=a.fused)
if a.fused:
    for opt in opts: opt.adam=fresh_adam(opt)
warm=[]; drift=[]
for k in ((0,1) if a.seed%2==0 else (1,0)):
    net,opt=nets[k],opts[k]; t=perf_counter(); sd=save(net,opt.adam_params,k)
    for ids in batches[:2]:step(net,opt,ids,0.,0.,clear=False)
    warm_elapsed=perf_counter()-t; before=changed(net,initial); drift.append([k,len(before),before[:4]])
    t=perf_counter(); load(net,sd,k)
    for b in opt.buf:b.zero_()
    opt.h_mu.zero_(); opt.h_nu.zero_(); opt.t=0
    opt.adam=fresh_adam(opt)
    net.zero_grad(set_to_none=True); del sd; warm.append([k,warm_elapsed+perf_counter()-t]); assert not changed(net,initial),changed(net,initial)
loss=[]
for ids in batches[2:]:
    pair=[step(net,opt,ids,.01,.004) for net,opt in zip(nets,opts)]; assert pair[0]==pair[1]; loss.append(pair[0])
assert not changed(nets[1],nets[0].state_dict())
print(json.dumps(dict(mode='reduced',seed=a.seed,pre_restore_drift=drift,post_restore_exact=True,eight_losses=loss,final_parameters_bitwise=True,warmup_and_reset_seconds=warm)))
