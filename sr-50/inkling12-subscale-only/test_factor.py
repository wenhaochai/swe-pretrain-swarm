"""Compare the gain-only architecture with the exact judged parent. No corpus I/O."""
from pathlib import Path
import importlib.util as imp
import sys
import torch


def load(path, name):
    spec = imp.spec_from_file_location(name, path)
    mod = imp.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    parent, child = [load(Path(p).resolve(), n) for p,n in zip(sys.argv[1:], ('baseline','trial'))]
    cfg=dict(parent.CONFIG, vocab=128, hidden=32, inter=96, heads=2, kv_heads=1, head_dim=16,
             d_rel=4, rel_extent=16, sliding_window_size=16, loop_num_passes=1)
    base=parent.Inkling2Mini(cfg); model=child.Inkling2Mini(cfg)
    base.init_weights(53); model.init_weights(53)
    a=base.state_dict(); b=model.state_dict(); assert all(torch.equal(v,b[k]) for k,v in a.items())
    gains=[(k,p) for k,p in model.named_parameters() if k not in a]
    assert len(gains)==2*cfg['layers']
    ids=torch.arange(24); cu=torch.tensor([0,9,24],dtype=torch.int32)
    base.eval(); model.eval()
    with torch.no_grad():
        expected=base.hidden(ids,cu,15)
        for k,p in gains:
            assert torch.all(p==(2. if k.endswith('post_attn_scale') else .5)); p.fill_(1.)
        actual=model.hidden(ids,cu,15); assert torch.equal(expected,actual)
        for k,p in gains: p.fill_(2. if k.endswith('post_attn_scale') else .5)
    model.train(); output=model.hidden(ids,cu,15)
    loss=(output.float()*torch.arange(32)).mean();loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum()>0 and p.grad.isfinite().all() for k,p in gains)
    print('Unit-gain hidden states bitwise identical; same parent draws; all',len(gains),'gains receive finite nonzero gradients.')

if __name__=='__main__': main()
