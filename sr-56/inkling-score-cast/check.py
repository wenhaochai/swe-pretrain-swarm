"""From-scratch, train-only equal-logit and timing screen. No submitted checkpoint."""
import argparse,copy,sys
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent));from score_cast import prepare_trunk
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--seed',type=int,default=56);p.add_argument('--trained',action='store_true');p.add_argument('--tokens',type=int,default=128);a=p.parse_args();sys.path.insert(0,str(Path(a.source).resolve()));import train
M=train.M;torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);c=dict(M.CONFIG);t=a.tokens
if a.trained:c.update(vocab=1024,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2)
base=M.Inkling2Mini(c);base.init_weights(a.seed);tok=np.memmap('/data/train/tokens.bin',np.uint32,'r');offs=np.load('/data/train/offsets.npy')
def draw(n):
    while True:
        u,v=offs[rng.integers(len(offs))]
        if v-u>=n:break
    i=rng.integers(u,v-n+1);return torch.tensor((tok[i:i+n]%c['vocab']).astype(np.int64)).view(1,-1)
if a.trained:
    opt=train.MuonH(base)
    for j in range(8):
        y=draw(65);cu=torch.tensor([0,64],dtype=torch.int32);base.zero_grad(set_to_none=True);h=base.hidden(y[0,:-1],cu,64);loss=F.cross_entropy(F.linear(h,base.lm_head.weight.bfloat16()).float(),y[0,1:]);loss.backward();opt.step(.01,.004)
    del opt; base.zero_grad(set_to_none=True);print('trained steps',j+1,flush=True)
base.eval();cand=copy.deepcopy(base);tic=perf_counter();prepare_trunk(cand);cast_t=perf_counter()-tic
converted=[(k,v) for k,v in cand.named_parameters() if v.dtype==torch.bfloat16];print('cast_seconds',cast_t,'tensors',len(converted),'elements',sum(v.numel() for k,v in converted),flush=True)
s=[M._M(m,None,'cpu',c['seq_len']) for m in (base,cand)];x=draw(t);alt=draw(t);past=t//2;mut=torch.cat([x[:,:past],alt[:,past:]],dim=1)
@torch.no_grad()
def checked():
    y=s[0].logits(x);z=s[1].logits(x);assert torch.equal(y,z);del y
    changed=s[1].logits(mut);assert torch.equal(z[:,:past],changed[:,:past]);del changed
    s[1].logits(alt);assert torch.equal(z,s[1].logits(x));print('exact full-logit, prefix and repeat-call checks passed',flush=True)
checked();times=[[],[]]
for r in range(6):
    ids=draw(t); result=[]
    for k in ((0,1) if r%2==0 else (1,0)):
        tic=perf_counter();z=s[k].logits(ids);times[k].append(perf_counter()-tic);result.append(z)
    assert torch.equal(*result);del z,result
print('times',times,'medians',*[median(v) for v in times],'paired_speedup',median(x/y for x,y in zip(*times)),'six_call_wall_including_cast_ratio',sum(times[0])/(cast_t+sum(times[1])),flush=True)
