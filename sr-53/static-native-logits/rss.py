"""Fresh-process overlapping token_bits RSS. Real wrapper and normalization, synthetic hidden rows and head."""
import hashlib
import json
import resource
import sys
import time
from pathlib import Path
import torch

recipe, seed, vocab, rows = sys.argv[1:]; sys.path.insert(0,str(Path(recipe).resolve()))
import model as M
sys.path.append('/task')
from nanotb.bpb import token_bits

torch.set_num_threads(1);torch.manual_seed(int(seed));D=64;T=int(rows);V=int(vocab)
class Trunk:
    c=dict(head_dim=32,eos_id=2,rope_dim=32,rope_theta=1e6)
    def __init__(self):
        self.lm_head=torch.nn.Linear(D,V,bias=False)
        self.hidden_rows=torch.randn(T,D).bfloat16()
    def hidden(self,*args,**kwargs):return self.hidden_rows[:args[0].numel()]
class Tokenizer:
    def token_to_id(self,name):return None
m=M._M(Trunk(),Tokenizer(),'cpu',T)
ids=(torch.arange(T+T//2+1) % V).tolist()
with torch.no_grad():
    _=(m.model.hidden_rows[:1] @ m.model.lm_head.weight[:16].bfloat16().T); del _
    before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start=time.perf_counter(); bits=token_bits(m,ids,'cpu',max_window=T); dt=time.perf_counter()-start
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    import numpy as np
    assert np.isnan(bits[0]) and np.isfinite(bits[1:]).all()
    digest=hashlib.sha256(bits[1:].tobytes()).hexdigest()
print(json.dumps(dict(seed=int(seed),V=V,T=T,D=D,tokens=len(ids),before_KiB=before,peak_KiB=peak,growth_KiB=peak-before,seconds=dt,bits_digest=digest)))
