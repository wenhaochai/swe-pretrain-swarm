import argparse,itertools,json,sys,importlib.util
from pathlib import Path
from statistics import median
from time import perf_counter
import torch
import numpy as np
from torch.nn import functional as F
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('patched',type=Path);p.add_argument('--seed',type=int,required=True);p.add_argument('--trained',action='store_true');a=p.parse_args();sys.path[:0]=[str(Path(__file__).resolve().parent),str(a.source.resolve())]
from score_mlp import prepare,project
import train
spec=importlib.util.spec_from_file_location('alt_inkling',a.patched);M=importlib.util.module_from_spec(spec);sys.modules[spec.name]=M;spec.loader.exec_module(M)
assert 'score_project' in M._MLP_POST.__code__.co_names
R=train.M;torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
@torch.no_grad()
def helper():
    h=torch.randn(1024,512,dtype=torch.bfloat16);w=torch.randn(1344,512,dtype=torch.bfloat16);ref=project(h,w,False);can=project(h,w,True);assert all(torch.equal(x,y) for x,y in zip(ref,can));rows=[]
    for i in range(8):
        row=[None,None]
        for k in ((0,1) if (a.seed+i)%2 else (1,0)):
            t=perf_counter()
            for j in range(8):project(h,w,bool(k))
            row[k]=perf_counter()-t
        rows.append(row)
    return dict(seconds=rows,paired_ratio=median(x/y for x,y in rows))
iso=helper();c=dict(R.CONFIG,vocab=1024)
if a.trained:c.update(hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2)
net=R.Inkling2Mini(c);net.init_weights(a.seed);tok=np.memmap('/data/train/tokens.bin',np.uint32,'r');off=np.load('/data/train/offsets.npy')
def draw(n):
    while True:
        lo,hi=off[rng.integers(len(off))];
        if hi-lo>=n:break
    i=rng.integers(lo,hi-n+1);return torch.from_numpy(np.array(tok[i:i+n]%c['vocab'],dtype=np.int64)).view(1,-1)
if a.trained:
    opt=train.MuonH(net)
    for i in range(8):
        ids=draw(65);net.zero_grad(set_to_none=True);h=net.hidden(ids[0,:-1],torch.tensor([0,64],dtype=torch.int32),64);loss=F.cross_entropy(F.linear(h,net.lm_head.weight.bfloat16()).float(),ids[0,1:]);loss.backward();opt.step(.01,.004)
    del opt;net.zero_grad(set_to_none=True)
net.eval();sc=[R._M(net,None,'cpu',c['seq_len'])];prep=[0.];nbytes=[]
for k in (False,True):
    m=M.Inkling2Mini(c);m.load_state_dict(net.state_dict());m.eval();t=perf_counter();nbytes.append(prepare(m,k));prep.append(perf_counter()-t);sc.append(M._M(m,None,'cpu',c['seq_len']))
x=draw(128);alt=draw(128);mut=torch.cat((x[:,:64],alt[:,64:]),dim=1);y=sc[0].logits(x)
for s in sc[1:]:
    assert torch.equal(s.logits(x),y);assert torch.equal(s.logits(mut)[:,:64],y[:,:64]);s.logits(alt);assert torch.equal(s.logits(x),y)
rows=[]
for order in list(itertools.permutations(range(3)))[::1 if a.seed%2==0 else -1]:
    ids=draw(128);row=[None]*3;out=[None]*3
    for k in order:
        t=perf_counter();out[k]=sc[k].logits(ids);row[k]=perf_counter()-t
    assert all(torch.equal(out[0],v) for v in out[1:]);rows.append(row)
print(json.dumps(dict(seed=a.seed,trained=a.trained,helper=iso,seconds=rows,prep=prep,bytes=nbytes,split_over_packed=median(y/z for x,y,z in rows),stock_over_packed=sum(r[0] for r in rows)/(prep[2]+sum(r[2] for r in rows)))))
