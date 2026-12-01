"""Train-only checkpoint and controlled perturbation checks for the lag-1 branch."""
import sys
from pathlib import Path
import torch
code, root = sys.argv[1:]; sys.path.insert(0, code); import train as tr
from nanotb.score import load_model
root = Path(root)
with torch.inference_mode():
    for seed in (0,1):
        m = load_model(code, str(root/f'tap{seed}'), 'cpu')
        b = m.model.layers[0]; w = b.value_tap.detach(); assert w.abs().min()>0
        assert all(x.value_tap is None for x in m.model.layers[1:])
        v = torch.randn(9,len(w),4,generator=torch.Generator().manual_seed(5319))
        keep = torch.tensor([0,1,1,0,1,0,0,1,1],dtype=torch.bool)
        expected = v.clone(); expected[keep] += v[keep.nonzero().flatten()-1] * w[:,None]
        assert torch.equal(expected,b.attention_values(v,keep))
        ids = torch.arange(1,97)[None]; ids[0,31]=m.eos_id
        ref = m.logits(ids); assert torch.isfinite(ref).all()
        future = ids.clone(); future[:,52:]+=1
        prev = ids.clone(); prev[:,:31]+=1
        diffs = [(ref[:,:52]-m.logits(future)[:,:52]).abs().max().item(),
                 (ref[:,32:]-m.logits(prev)[:,32:]).abs().max().item(),
                 (ref-m.logits(ids)).abs().max().item()]
        assert max(diffs)<1e-6
        print('seed',seed,'tap',w.tolist(),'prefix, doc reset, repeat max differences',diffs)
