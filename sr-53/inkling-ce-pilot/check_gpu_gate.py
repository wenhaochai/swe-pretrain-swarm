"""CPU checks for input packing, timing accounting and fail-closed gate entry."""
from pathlib import Path
import sys,torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from interior_gpu_gate import case,gate,report,oracle

torch.set_num_threads(1)
for rank in range(8):
    q,k,v,r,s,ds=case(rank,131);assert ds.tolist()==([0]*65+[65]*66 if rank%2 else [0]*131)
    assert (q.shape,k.shape,r.shape)==((131,6,64),(131,2,64),(131,6,1024));assert torch.equal(q,case(rank,131)[0])
    o,l=oracle(q,k,v,r,s,ds,1024);assert o.dtype==torch.bfloat16 and torch.isfinite(o).all() and torch.isfinite(l).all()
x=torch.tensor([[4.,4.,2.]]*6);d=report(x);assert d['A/A']['summed']==1 and d['A/B']['median']==d['A2/B']['summed']==2
for bad in (x[:5],x*0,x*float('nan')):
    try:report(bad)
    except ValueError:pass
    else:raise AssertionError('invalid durations accepted')
try:gate()
except RuntimeError as e:assert 'eight initialized NCCL' in str(e)
else:raise AssertionError('native gate accepted CPU-only invocation')
print('eight synthetic packs + oracle, timing summaries, invalid inputs and launch precondition passed; no GPU launch')
