"""Exact blended prefix check across short calls and tile boundaries, CPU."""
import json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from blend_head import blend_head
torch.set_num_threads(1);torch.manual_seed(0);d,v,tile=64,32768,64
a,b=(torch.randn(65,d).bfloat16() for _ in range(2));w=torch.randn(v,d)/d**.5
# A tile of size 1 reproduces the old single-row call's unpadded projection.
old=blend_head(a[:1],b[:1],w,.375,1);ref=blend_head(a,b,w,.375,tile)
delta=(old-ref[:1]).abs();lengths=[1,2,3,7,16,31,63,64,65]
for n in lengths:assert torch.equal(ref[:n],blend_head(a[:n],b[:n],w,.375,tile))
print(json.dumps(dict(prefixes=lengths,old_changed=int(delta.count_nonzero()),old_max_delta=delta.max().item(),fixed_max_delta=0)))
