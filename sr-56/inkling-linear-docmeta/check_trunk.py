"""Equal-step reduced Inkling CE with the starter's actual matrix optimizer."""
import argparse, copy, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent));from linear_meta import build_doc_meta
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--seed',type=int,default=56);p.add_argument('--control',action='store_true');p.add_argument('--vs-sr54',action='store_true');a=p.parse_args()
sys.path.insert(0,str(Path(a.source).resolve()));import train
M=train.M;reference=M.build_doc_meta;torch.set_num_threads(1);c=dict(M.CONFIG,vocab=256,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,loop_num_passes=3,n_layers_per_attn_res_block=2,checkpoint_loop=True)
base=M.Inkling2Mini(c);base.init_weights(a.seed);nets=(base,copy.deepcopy(base));opts=[train.MuonH(z) for z in nets];tok=np.memmap('/data/train/tokens.bin',np.uint32,'r');off=np.load('/data/train/offsets.npy');rng=np.random.default_rng(a.seed);cu=torch.tensor([0,32,64],dtype=torch.int32);deltas=[]
if a.vs_sr54:
    from single_doc import with_single_doc
    from sr54_docmeta import build_doc_meta as reference
    build_doc_meta=with_single_doc(reference);cu=torch.tensor([0,64],dtype=torch.int32)
from time import perf_counter
from statistics import median
import json
wall=[[],[]]
for j in range(8):
    rows=[]
    for _ in range(1 if a.vs_sr54 else 2):
        T=64 if a.vs_sr54 else 32
        lo,hi=off[rng.integers(len(off))]; s=rng.integers(lo,hi-T); rows.append(np.asarray(tok[s:s+T+1]%256,dtype=np.int64))
    b=torch.from_numpy(np.stack(rows));pair=[None,None]
    for k in ((0,1) if (a.seed+j)%2 == 0 else (1,0)):
        net,opt=nets[k],opts[k];M.build_doc_meta=reference if k==0 or a.control else build_doc_meta
        t=perf_counter();net.zero_grad(set_to_none=True);h=net.hidden(b[:,:-1].reshape(-1),cu,T);logits=F.linear(h,net.lm_head.weight.bfloat16()).float();loss=F.cross_entropy(logits,b[:,1:].reshape(-1));loss.backward();opt.step(0.01,0.004);wall[k].append(perf_counter()-t);pair[k]=loss.item()
    deltas.append(pair[1]-pair[0]); print(j,pair,'delta',deltas[-1],flush=True)
print('max final parameter diff',max((x-y).abs().max().item() for x,y in zip(nets[0].parameters(),nets[1].parameters())),flush=True)
print('max abs CE delta',max(map(abs,deltas)),flush=True)
assert max(map(abs,deltas)) == 0 and all(torch.equal(x,y) for x,y in zip(nets[0].parameters(),nets[1].parameters()))
print(json.dumps(dict(seed=a.seed,reference_seconds=wall[0],candidate_seconds=wall[1],steps_per_s=[len(v)/sum(v) for v in wall],paired_ratio=median(x/y for x,y in zip(*wall)))))
