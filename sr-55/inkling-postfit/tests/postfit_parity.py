"""Compare split vs post retention on packed documents, with reference Inkling ops."""
import importlib.util
import json
from pathlib import Path
import sys
import torch

spec = importlib.util.spec_from_file_location('judge_model', Path(sys.argv[1])/'model.py')
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
torch.set_num_threads(1)
torch.manual_seed(55)
config = dict(hidden=64, inter=192, heads=4, kv_heads=2, head_dim=16, d_rel=4,
              rel_extent=32, sliding_window_size=32, loop_num_passes=1, vocab=256,
              loop_gate_rank=8, bos_id=254, eos_id=255)
a, b = [M.Inkling2Mini(config) for _ in range(2)]
a.init_weights(55)
b.load_state_dict(a.state_dict())
options = [torch.optim.AdamW(m.parameters(), lr=1e-3) for m in (a,b)]
results = []
for step, (bs, ts) in enumerate([(2,32),(1,64),(2,64)]*2):
    ids = torch.randint(0, 240, (bs,ts)); ids[:,ts//3] = 255
    target = torch.randint(0,240,(bs*ts,))
    cu, mx = M.doc_boundaries(ids,eos_id=255)
    losses = []
    for m, opt in zip((a,b),options):
        m.c['checkpoint_loop'] = True
        m.c['keep_post_layers'] = 0 if m is a else [3,6,0,6,3,6][step]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled='--bf16' in sys.argv[2:]):
            h = m.hidden(ids.flatten(),cu,mx)
            loss = torch.nn.functional.cross_entropy(m.lm_head(h),target)
        loss.backward(); opt.step(); losses.append(loss.item())
    gradients = []; weights = []
    for p,q in zip(a.parameters(), b.parameters()):
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            gradients.append((p.grad-q.grad).abs().max().item())
        weights.append((p-q).detach().abs().max().item())
    assert losses[0] == losses[1] and max(gradients) == max(weights) == 0
    results.append(dict(step=step, shape=[bs,ts], loss=losses[0], max_gradient_delta=max(gradients),max_weight_delta=max(weights)))
print(json.dumps(results))
