"""python -I -B boundaries_check.py /opt/start/arch/inkling_2_mini/model.py"""
import importlib.util,itertools,json,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from host_boundaries import host_boundaries
s=importlib.util.spec_from_file_location('owner',sys.argv[1]);M=importlib.util.module_from_spec(s);s.loader.exec_module(M)
rng=np.random.default_rng(55);torch.manual_seed(55);torch.set_num_threads(1)
def ref(ids):return M.doc_boundaries(torch.from_numpy(ids))
def host(ids):return host_boundaries(ids,M.EOS_ID)
def check(ids):
    a,m=ref(ids);b,n=host(ids);assert torch.equal(a,b) and a.dtype==b.dtype and m==n
count=0
for shape in [(1,1),(3,1),(1,6),(2,4),(3,3)]:
    for values in itertools.product([0,M.EOS_ID],repeat=np.prod(shape)):
        check(np.array(values).reshape(shape));count+=1
for _ in range(80):
    ids=rng.choice([0,M.EOS_ID],size=(3,2*int(rng.integers(2,128))));check(ids[:,::2]);count+=1
net=M.Inkling2Mini(dict(M.CONFIG,hidden=64,vocab=256,inter=96,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=32,sliding_window_size=64));net.init_weights(55)
ids=rng.integers(0,255,size=(2,64));ids[:,[1,13,14,63]]=255;reference_eos=M.EOS_ID;M.EOS_ID=255;rows=[]
for fn in (ref,host):
    net.zero_grad(set_to_none=True);cu,mx=fn(ids);x=torch.from_numpy(ids).flatten();h=net.hidden(x,cu,mx);loss=F.cross_entropy(net.lm_head(h.float())[:-1],x[1:]);loss.backward();rows.append((loss.item(),[p.grad.clone() for p in net.parameters()]))
assert rows[0][0]==rows[1][0] and all(torch.equal(a,b) for a,b in zip(rows[0][1],rows[1][1]));M.EOS_ID=reference_eos
tokens=np.memmap('/data/train/tokens.bin',dtype='uint32',mode='r');metrics=[]
for b,t in [(1,2048),(1,32768),(8,2048)]:
    batches=[tokens[i:i+b*t].astype(np.int64).reshape(b,t) for i in rng.integers(len(tokens)-b*t+1,size=128)];times={}
    for ids in batches:check(ids)
    for arm,fn in [('ref',ref),('host',host),('host',host),('ref',ref)]*2:
        start=time.perf_counter()
        for ids in batches:fn(ids)
        times.setdefault(arm,[]).append((time.perf_counter()-start)/len(batches)*1e6)
    metrics.append(dict(b=b,t=t,us={k:statistics.median(v) for k,v in times.items()}))
print(json.dumps(dict(edge_cases=count,real_batches=384,exact_grads=len(rows[0][1]),loss=rows[0][0],timings=metrics)))
