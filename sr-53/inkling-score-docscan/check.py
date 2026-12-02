import collections,hashlib,importlib.util,os,sys,time,itertools
from pathlib import Path
import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
p=Path(__file__).resolve().parent;sys.path.insert(0,str(p));import model as B
path=p.parent/'inkling-score-lse/model.py';assert hashlib.sha256(path.read_bytes()).hexdigest()=='2a113d2fd50b3a209cc15fbce5550c2ea6db9fae0ca9ffe037c631a5f7a42e1d';sp=importlib.util.spec_from_file_location('baseline',path);A=importlib.util.module_from_spec(sp);sys.modules[sp.name]=A;sp.loader.exec_module(A)
torch.set_num_threads(1);torch.manual_seed(5389);rng=np.random.default_rng(5389)
def old(x):
    cu,_=A.doc_boundaries(x);return (*A.build_doc_meta(cu,x.numel(),8,.1),cu)
def new(x):return B.score_doc_meta(x,8,.1)
def check(x):
    a,b=old(x),new(x);assert b[1] is b[6] is None
    for i in (0,2,3,4,5):assert torch.equal(a[i],b[i]) and a[i].dtype==b[i].dtype and b[i].is_contiguous()
for batch in (1,2,5):
    for t in (1,2,3,4,65,129):
        for thresh in (0,.1,1):
            x=torch.randint(0,100,(t,batch)).mT;x[torch.rand(x.shape)<thresh]=B.EOS_ID;check(x)
data=np.memmap('/data/train/tokens.bin',dtype=np.uint32,mode='r');seen=0
for _ in range(64):
    n=32768;off=int(rng.integers(len(data)-n+1));x=torch.tensor(data[off:off+n].astype(np.int64)).view(1,n);check(x);seen+=int((x==B.EOS_ID).sum())
class Count(TorchDispatchMode):
    def __init__(self):super().__init__();self.ops=collections.Counter()
    def __torch_dispatch__(self,fn,types,args=(),kwargs=None):self.ops[fn._schema.name]+=1;return fn(*args,**(kwargs or {}))
for name,fn in [('owner',old),('scan',new)]:
    with Count() as c:fn(x)
    k=[c.ops['aten::nonzero'],c.ops['aten::_local_scalar_dense']];assert k==([1,1] if name=='owner' else [0,0]);print(name,'nonzero / scalar',k)
print('54 constructed + 64 real windows, train EOS',seen)
# Exercise the refactored trunk and head on CPU. Only the CPU attention fallback needs real cu.
c=dict(B.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=16,log_scaling_n_floor=8,log_scaling_alpha=.1,checkpoint_loop=False);na=A.Inkling2Mini(c);na.init_weights(5389);nb=B.Inkling2Mini(c);nb.load_state_dict(na.state_dict());x=torch.randint(0,300,(2,19));x[:,6:8]=B.EOS_ID
with torch.no_grad():
    ma=A._M(na,None,torch.device('cpu'),64);mb=B._M(nb,None,torch.device('cpu'),64);ref=ma.logits(x);assert torch.equal(ref,mb.logits(x));meta=new(x);cu,_=A.doc_boundaries(x);h=nb._hidden_with_meta(x.flatten(),(*meta[:-1],cu),None);res=(h@nb.lm_head.weight.bfloat16().T).float().view_as(ref);assert torch.equal(ref,res) and torch.isfinite(ref).all();print('matched logits',ref.numel())
for n in (2048,32768):
    x=torch.tensor(data[off:off+n].astype(np.int64)).view(1,n);fns=(old,old,new);times=torch.zeros(6,3,dtype=torch.float64)
    for f in fns:f(x)
    for i,order in enumerate(itertools.permutations(range(3))):
        for j in order:
            t=time.perf_counter()
            for _ in range(32):fns[j](x)
            times[i,j]=(time.perf_counter()-t)/32
    a,aa,b=times.sum(0);print(n,'mean us',times.mean(0).mul(1e6).tolist(),'scan/A',float(b/a),'A2/A',float(aa/a),flush=True)
