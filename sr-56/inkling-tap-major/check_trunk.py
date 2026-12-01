"""Equal-step reduced Inkling CE with the starter's actual matrix optimizer."""
import argparse, copy, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent));from tap_major import dynamic_sconv_tap_major
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--seed',type=int,default=56);p.add_argument('--control',action='store_true');a=p.parse_args()
sys.path.insert(0,str(Path(a.source).resolve()));import train
M=train.M;reference=M.dynamic_sconv;torch.set_num_threads(1);c=dict(M.CONFIG,vocab=256,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,loop_num_passes=3,n_layers_per_attn_res_block=2,checkpoint_loop=True)
base=M.Inkling2Mini(c);base.init_weights(a.seed);nets=(base,copy.deepcopy(base));opts=[train.MuonH(z) for z in nets];tok=np.memmap('/data/train/tokens.bin',np.uint32,'r');off=np.load('/data/train/offsets.npy');rng=np.random.default_rng(a.seed);cu=torch.tensor([0,32,64],dtype=torch.int32);deltas=[]
for j in range(8):
    rows=[]
    for _ in range(2):
        lo,hi=off[rng.integers(len(off))]; s=rng.integers(lo,hi-32); rows.append(np.asarray(tok[s:s+33]%256,dtype=np.int64))
    b=torch.from_numpy(np.stack(rows));pair=[]
    for net,opt,fn in zip(nets,opts,(reference,reference if a.control else dynamic_sconv_tap_major)):
        M.dynamic_sconv=fn; net.zero_grad(set_to_none=True);h=net.hidden(b[:,:-1].reshape(-1),cu,32);logits=F.linear(h,net.lm_head.weight.bfloat16()).float();loss=F.cross_entropy(logits,b[:,1:].reshape(-1));loss.backward();opt.step(0.01,0.004);pair.append(loss.item())
    deltas.append(pair[1]-pair[0]); print(j,pair,'delta',deltas[-1],flush=True)
print('max final parameter diff',max((x-y).abs().max().item() for x,y in zip(nets[0].parameters(),nets[1].parameters())),flush=True)
print('max abs CE delta',max(map(abs,deltas)),flush=True)
if a.control: assert max(map(abs,deltas))==0
