"""Interleave outstanding split/SAC graphs and compare against the unpatched model."""
import importlib.util
import json
from pathlib import Path
import sys
import torch


def load(i):
    s = importlib.util.spec_from_file_location('m'+str(i), Path(sys.argv[i])/'model.py')
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


torch.set_num_threads(1); torch.manual_seed(55)
base, candidate = load(1), load(2)
# Observe the cache before backward consumes it. Numerical parity alone
# would also pass if every policy silently fell back to split checkpointing.
stores = []
make_contexts = candidate.create_selective_checkpoint_contexts
def observed_contexts(*args, **kwargs):
    pair = make_contexts(*args, **kwargs)
    stores.append(pair[0].storage)
    return pair
candidate.create_selective_checkpoint_contexts = observed_contexts
cfg = dict(hidden=64, inter=192, heads=4, kv_heads=2, head_dim=16, d_rel=4,
           rel_extent=32, sliding_window_size=32, loop_num_passes=1, vocab=256, eos_id=255)
a,b = [m.Inkling2Mini(cfg) for m in (base,candidate)]
a.init_weights(55); b.load_state_dict(a.state_dict(),strict=True)
opts = [torch.optim.AdamW(m.parameters(),lr=.001) for m in (a,b)]
for step in range(2):
    ids = torch.randint(0,240,(3,2,32)); ids[:,0,13+step] = 255
    targets = torch.randint(0,240,(3,64)); losses = []
    for model,opt in zip((a,b),opts):
        opt.zero_grad(set_to_none=True); graphs = []
        for j,policy in enumerate(('down','all','down_square')):
            if model is b:
                model.c['post_cache'] = policy
            cu,mx = base.doc_boundaries(ids[j],255)
            h = model.hidden(ids[j].flatten(),cu,mx)
            graphs.append(torch.nn.functional.cross_entropy(model.lm_head(h),targets[j]))
            if model is b:
                counts = [len(s.get(torch.ops.aten.mm.default, ())) for s in stores]
                assert counts == [dict(down=1, all=5, down_square=3)[policy]] * 6, (policy, counts)
                stores.clear()
        # Deliberately change config before replay: each graph must keep its own policy.
        model.c['post_cache'] = 'split'
        for j in (1,2,0):
            graphs[j].backward()
        opt.step(); losses.append(torch.stack(graphs).detach())
    grad = weight = 0.
    for p,q in zip(a.parameters(),b.parameters()):
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            grad = max(grad,(p.grad-q.grad).abs().max().item())
        weight = max(weight,(p-q).detach().abs().max().item())
    assert torch.equal(*losses) and grad == weight == 0
    print(json.dumps(dict(step=step,max_loss_delta=0,max_gradient_delta=grad,max_weight_delta=weight)))
