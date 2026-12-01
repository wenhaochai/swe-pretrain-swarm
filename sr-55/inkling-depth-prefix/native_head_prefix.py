"""Native Inkling head geometry only: exact CPU prefix/replay at the default tile."""
import hashlib,json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from blend_head import blend_head

torch.set_num_threads(1);torch.manual_seed(55);d,v,n=512,128256,129
w=torch.randn(v,d).mul_(d**-.5);a,b=(torch.randn(n,d).bfloat16() for _ in range(2));ref=blend_head(a,b,w,.375)
assert ref.shape==(n,v) and torch.isfinite(ref).all()
# Separate short scoring calls, not slices of a precomputed result.
lengths=(1,2,63,127,128,129)
for k in lengths:assert torch.equal(ref[:k],blend_head(a[:k],b[:k],w,.375))
c=b.clone();c[127:].neg_();changed=blend_head(a,c,w,.375)
assert torch.equal(ref[:127],changed[:127]) and not torch.equal(ref[127:],changed[127:])
assert torch.equal(ref,blend_head(a,b,w,.375))
print(json.dumps(dict(shape=list(ref.shape),width=d,tile=128,lengths=lengths,modified_suffix_entries=int((ref[127:]!=changed[127:]).sum()),sha256=hashlib.sha256(ref.numpy()).hexdigest())))
