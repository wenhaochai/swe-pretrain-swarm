"""Order-balanced multi-tile head and overlapping train-window scoring checks."""
import statistics,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from out_head import out_head
from score_head import score_head
sys.path.insert(0,sys.argv[1]);sys.path.append('/task');import model as M
from nanotb import bpb

seed=5349;torch.set_num_threads(1);torch.manual_seed(seed)
def compare(fns,inputs,check):
    times=[]
    for i,args in enumerate(inputs):
        dt=[None,None];out=[None,None]
        for k in ((0,1) if i%2==0 else (1,0)):
            w=time.perf_counter();p=time.process_time();out[k]=fns[k](*args);dt[k]=(time.perf_counter()-w,time.process_time()-p)
        check(*out);del out;times.append(dt)
    for j in (0,1):
        rs=[a[j]/b[j] for a,b in times[2:]];print(('wall','process')[j],'median baseline/direct',statistics.median(rs),'wins',sum(r>1 for r in rs),'/',len(rs),flush=True)

def equal(x,y):assert x.dtype==y.dtype==torch.bfloat16 and torch.equal(x,y)
for n,v,d,chunk in ((4099,2048,64,4096),(257,128256,32,128)):
    h=torch.randn(n,d).bfloat16();W=torch.randn(v,d);print('shape',n,v,d,chunk,flush=True);compare((score_head,out_head),[(h,W,chunk)]*10,equal)

class Head(M._M):
    @torch.no_grad()
    def logits(self,ids):
        ids=ids.to(self.device,dtype=torch.long);cu,mx=M.doc_boundaries(ids);h=self.model.hidden(ids.flatten(),cu,mx,num_passes=self.num_passes)
        return self.fn(h,self.model.lm_head.weight,32).view(*ids.shape,-1)
m=M.load(sys.argv[2],'cpu').eval();nets=[Head(m.model,m.tok,m.device,m.context,m.num_passes).eval() for _ in range(2)]
for net,f in zip(nets,(score_head,out_head)):net.fn=f
T=64;n=2*T+19;data=Path('/data/train');tokens=np.memmap(data/'tokens.bin',np.uint32,'r');offsets=np.load(data/'offsets.npy');rng=np.random.default_rng(seed);crops=[]
for lo,hi in offsets[rng.permutation(len(offsets))]:
    if hi-lo>=n:
        o=rng.integers(lo,hi-n+1);crops.append((tokens[o:o+n].astype(np.int64),))
        if len(crops)==8:break
assert len(crops)==8
def bits(net):return lambda x:bpb.token_bits(net,x,'cpu',max_window=T)
def equal_bits(x,y):assert np.isnan(x[0]) and np.isfinite(x[1:]).all() and np.array_equal(x,y,equal_nan=True)
print('train predictions including warmups',len(crops)*(n-1),flush=True);compare(tuple(map(bits,nets)),crops,equal_bits)
