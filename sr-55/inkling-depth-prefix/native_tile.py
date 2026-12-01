"""Native CPU head only: does a smaller fixed projection tile reduce tail cost?"""
import json,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from blend_head import blend_head

torch.set_num_threads(1);torch.manual_seed(55);v,d=128256,512
w=torch.randn(v,d).mul_(d**-.5);a,b=(torch.randn(129,d).bfloat16() for _ in range(2));rows=[]
for n in (129,92):
    ref=blend_head(a[:n],b[:n],w,.375,128)
    for tile in (128,32,32,128):
        t=time.perf_counter();out=blend_head(a[:n],b[:n],w,.375,tile);sec=time.perf_counter()-t
        rows.append(dict(n=n,tile=tile,seconds=sec,changed=int((ref!=out).sum()),max_delta=(ref-out).abs().max().item()));del out
print(json.dumps(rows))
