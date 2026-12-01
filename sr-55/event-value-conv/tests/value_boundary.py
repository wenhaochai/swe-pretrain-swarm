"""Check learned causal value filter against a literal per-document reference."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import model as M
import torch

torch.manual_seed(55)
b = M.MHGAULayer(dict(M.CONFIG,value_conv=True),0)
v = torch.randn(13,b.KV,b.hd)
keep = torch.tensor([False,False,True,True,True,False,True,True,False,True,True,True,True]); sink = ~keep.clone(); sink[10] = True
with torch.no_grad():
    assert torch.equal(b.attention_value(v,keep,sink),v)
    b.value_lags.normal_()
    expected = v.clone()
    for i in range(len(v)):
        if not keep[i]: first = i
        if b.k_sink is not None and sink[i]: continue
        for lag in range(1,min(3,i-first)+1):
            expected[i] += v[i-lag]*b.value_lags[lag-1]
    got = b.attention_value(v,keep,sink)
    assert torch.equal(got,expected) and not torch.equal(got,v)
    for cut in range(1,len(v)):
        x=v.clone(); x[cut:] *= -2
        assert torch.equal(b.attention_value(x,keep,sink)[:cut],got[:cut])
print('PASS: identity, active weights, scalar document oracle, 12 suffix changes')
