"""CPU eager post-GEMM save policy. Usage: screen.py SOURCE SELECTIVE_PY"""
import importlib.util
import json
from pathlib import Path
import runpy
import sys
import torch
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts


spec = importlib.util.spec_from_file_location('m', Path(sys.argv[1]) / 'model.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
DotWork = runpy.run_path(sys.argv[2])['DotWork']
torch.set_num_threads(1)
rows = []
ref = []
for mode in ('split', 'down', 'down_square', 'gemms', 'post'):
    torch.manual_seed(55)
    model = m.Inkling2Mini(dict(hidden=128, inter=384, heads=4, kv_heads=1, head_dim=32, d_rel=16,
        rel_extent=64, sliding_window_size=64, loop_num_passes=1, vocab=256, loop_gate_rank=16, eos_id=255))
    model.init_weights(55)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    def dispatch(fn, *args, **kwargs):
        if fn is m._block_post:
            if mode == 'post':
                return fn(*args)
            if mode != 'split':
                def policy(ctx, op, *inputs, **kw):
                    if op == torch.ops.aten.mm.default:
                        k, n = inputs[1].shape
                        if mode == 'gemms' or k > n or (mode == 'down_square' and k == n):
                            return CheckpointPolicy.MUST_SAVE
                    return CheckpointPolicy.PREFER_RECOMPUTE
                def contexts():
                    pair = create_selective_checkpoint_contexts(policy)
                    caches.append(pair[0].storage)
                    return pair
                kwargs['context_fn'] = contexts
        return checkpoint(fn, *args, **kwargs)
    m.grad_ckpt = dispatch
    for i in range(3):
        ids = torch.randint(0, 241, (2,128)); ids[0, 64] = 255
        tgt = torch.randint(0,241,(256,)); cu,mx = m.doc_boundaries(ids,255)
        exclude = {x.untyped_storage()._cdata for x in (*model.parameters(),ids,tgt,cu)}
        stores = {}; caches = []
        def record(x, table):
            s = x.untyped_storage()
            if s._cdata not in exclude:
                table[s._cdata] = s.nbytes()
        def save(x):
            record(x, stores); return x.detach()
        opt.zero_grad(set_to_none=True)
        with torch.autograd.graph.saved_tensors_hooks(save, lambda x:x):
            loss = torch.nn.functional.cross_entropy(model.lm_head(model.hidden(ids.flatten(),cu,mx)), tgt)
        cached = {}
        for cache in caches:
            for wrapped in cache[torch.ops.aten.mm.default]:
                record(wrapped.get_val(False), cached)
        cached_ops = sum(len(v[torch.ops.aten.mm.default]) for v in caches)
        with DotWork() as dots:
            loss.backward()
        opt.step()
        snapshot = [loss.detach().clone()] + [x.detach().clone() for p in model.parameters() for x in (p,p.grad) if x is not None]
        if mode == 'split':
            ref.append(snapshot)
        else:
            assert len(snapshot) == len(ref[i]) and all(torch.equal(a,b) for a,b in zip(snapshot,ref[i]))
        if i == 0:
            rows.append(dict(mode=mode, saved_union_bytes=sum((stores|cached).values()), cached_bytes=sum(cached.values()),
                             backward_mm_flops=dots.ops['flops'], cached_ops=cached_ops))
print(json.dumps(rows,indent=2))
