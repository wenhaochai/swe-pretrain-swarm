"""One fresh-process static inference context ablation; no dev input."""
import hashlib,json,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from static_logits import static_logits
sys.path.insert(0,sys.argv[1]);sys.path.append('/task');import model as M
from nanotb import bpb

torch.set_num_threads(1);ckpt,arm=sys.argv[2:4];assert arm in ('reference','inference')
m=M.load(ckpt,'cpu').eval();v,d=m.model.lm_head.weight.shape;assert v==128256
if arm=='inference':static_logits(m)
T=64;n=2*T+15;data=Path('/data/train');tokens=np.memmap(data/'tokens.bin',np.uint32,'r');off=np.load(data/'offsets.npy');rng=np.random.default_rng(5391)
for lo,hi in off[rng.permutation(len(off))]:
    if hi-lo>=n:
        p=rng.integers(lo,hi-n+1);ids=tokens[p:p+n].astype(np.int64);break
x=torch.tensor(ids[:T])[None];y=m.logits(x);assert y.dtype==torch.float32 and y.is_inference()==(arm=='inference')
h=hashlib.sha256(memoryview(y.numpy()).cast('B')).hexdigest();z=x.clone();z[:,T//2:]=(z[:,T//2:]+1)%v
assert torch.equal(y[:,:T//2],m.logits(z)[:,:T//2]) and torch.equal(y,m.logits(x));del y
bits_digest=[];dt=[]
for _ in range(4):
    start=time.perf_counter();bits=bpb.token_bits(m,ids,'cpu',max_window=T);dt.append(time.perf_counter()-start)
    assert np.isnan(bits[0]) and np.isfinite(bits[1:]).all();bits_digest.append(hashlib.sha256(bits[1:].tobytes()).hexdigest())
assert len(set(bits_digest))==1
print(json.dumps(dict(arm=arm,width=d,logits=h,bits=bits_digest[0],seconds=dt,median_s=statistics.median(dt),predictions=n-1)))
