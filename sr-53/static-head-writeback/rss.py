"""Fresh-process one-tile scorer RSS diagnostic. Actual wrapper; synthetic hidden and head only."""
import hashlib
import json
import resource
import sys
import time
from pathlib import Path
import torch

recipe, seed, vocab = sys.argv[1:]; sys.path.insert(0,str(Path(recipe).resolve()))
import model as M

torch.set_num_threads(1);torch.manual_seed(int(seed));D=64;T=4096;V=int(vocab)
class Trunk:
    c=dict(head_dim=32,eos_id=2,rope_dim=32,rope_theta=1e6)
    def __init__(self):
        self.lm_head=torch.nn.Linear(D,V,bias=False)
        self.hidden_rows=torch.randn(T,D).bfloat16()
    def hidden(self,*args,**kwargs):return self.hidden_rows
class Tokenizer:
    def token_to_id(self,name):return None
m=M._M(Trunk(),Tokenizer(),'cpu',T)
ids=torch.full((1,T),3,dtype=torch.int64)
with torch.no_grad():
    _=(m.model.hidden_rows[:1] @ m.model.lm_head.weight[:16].bfloat16().T); del _
    before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start=time.perf_counter(); y=m.logits(ids); dt=time.perf_counter()-start
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert y.shape==(1,T,V) and y.dtype==torch.float32 and y.is_contiguous()
    # Use a view, after sampling RSS; do not create a second full logits buffer to hash.
    digest=hashlib.sha256(memoryview(y.numpy()).cast('B')).hexdigest()
print(json.dumps(dict(seed=int(seed),V=V,T=T,D=D,before_KiB=before,peak_KiB=peak,growth_KiB=peak-before,seconds=dt,digest=digest)))
