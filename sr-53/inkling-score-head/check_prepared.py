"""One fresh-process test of the prepared immutable head. Uses training input only."""
import hashlib,json,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from prepare_head import prepare_score_head
sys.path.insert(0,sys.argv[1]);sys.path.append('/task');import model as M
from nanotb import bpb

torch.set_num_threads(1);ckpt,arm=sys.argv[2:4];assert arm in ('reference','prepared')
toks=np.memmap('/data/train/tokens.bin',np.uint32,'r');off=np.load('/data/train/offsets.npy');rng=np.random.default_rng(5360);T=64;n=2*T+15
for lo,hi in off[rng.permutation(len(off))]:
    if hi-lo>=n:
        p=rng.integers(lo,hi-n+1);ids=toks[p:p+n].astype(np.int64);break
x=torch.tensor(ids[:T])[None];start=time.perf_counter();m=M.load(ckpt,'cpu').eval();after_load=time.perf_counter()
if arm=='prepared':prepare_score_head(m)
after_prep=time.perf_counter();out=[m.logits(x[:,i:]) for i in range(3)];after_three=time.perf_counter();h=hashlib.sha256()
for y in out: assert y.dtype==torch.float32;h.update(memoryview(y.numpy()).cast('B'))
del out,y
rates=[];bits_hash=[]
for rep in range(4):
    s=time.perf_counter();b=bpb.token_bits(m,ids,'cpu',max_window=T);rates.append(time.perf_counter()-s);assert np.isnan(b[0]) and np.isfinite(b[1:]).all();bits_hash.append(hashlib.sha256(b[1:].tobytes()).hexdigest())
assert len(set(bits_hash))==1
print(json.dumps(dict(arm=arm,load_s=after_load-start,prep_s=after_prep-after_load,through_three_s=after_three-start,median_scoring_s=statistics.median(rates),scoring_s=rates,complete_logits=h.hexdigest(),bits=bits_hash[0],windows=len(bpb.plan(n,T,None,int(ids[0]))),predictions=len(b)-1)))
