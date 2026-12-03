"""CPU-only study of which half of a 1-pass Inkling core to checkpoint."""
import argparse
import collections
import importlib.util
import json
from pathlib import Path
import time
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint


def install(module, mode):
    def split(blk, h, normed, messages, meta):
        ds, de, ls, same1, same2, same3, cu, sl, fl = meta
        qm, km, vm, mm = (None,) * 4 if messages is None else messages
        pre = (blk, h, normed, qm, km, vm, ls, same1, same2, same3)
        if mode in ('both', 'pre'):
            qi, q, k, v, r, sinks = checkpoint(module._block_pre, *pre, use_reentrant=False)
        else:
            qi, q, k, v, r, sinks = module._block_pre(*pre)
        attn = module._block_attn(blk, q, k, v, r, sinks, ds, de, cu, sl, fl)
        post = (blk, attn, qi, h, normed, mm, same1, same2, same3)
        if mode in ('both', 'post'):
            return checkpoint(module._block_post, *post, use_reentrant=False)
        return module._block_post(*post)
    module.split_checkpoint_block = split


class DotWork(TorchDispatchMode):
    def __init__(self):
        self.ops = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default):
            a, b = args[:2]
            self.ops['count'] += 1
            self.ops['flops'] += 2 * a.numel() * b.shape[-1]
        return func(*args, **(kwargs or {}))


def main(args):
    spec = importlib.util.spec_from_file_location('m', Path(args.model) / 'model.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    torch.set_num_threads(1); torch.manual_seed(55)
    d, n = args.width, args.rows
    c = dict(hidden=d, inter=d*3, heads=4, kv_heads=1, head_dim=d//4,
             d_rel=16, rel_extent=64, sliding_window_size=64, loop_num_passes=1,
             vocab=256, loop_gate_rank=16, eos_id=255)
    rows, state = [], None
    for mode in ('both', 'pre', 'post', 'neither'):
        model = m.Inkling2Mini(c); model.init_weights(55)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        rng = torch.Generator().manual_seed(55); losses = []
        install(m, mode)
        for step in range(4):
            ids = torch.randint(0, 241, (2, n//2), generator=rng)
            ids[0, n//4] = 255
            tgt = torch.randint(0, 241, (n,), generator=rng)
            cu, mx = m.doc_boundaries(ids, eos_id=255)
            optimizer.zero_grad(set_to_none=True)
            storages = {}
            exclude = {p.untyped_storage()._cdata for p in (*model.parameters(), ids, tgt, cu)}
            def save(x):
                s = x.untyped_storage(); k = s._cdata
                if k not in exclude:
                    storages[k] = s.nbytes()
                return x.detach()
            with DotWork() as forward, torch.autograd.graph.saved_tensors_hooks(save, lambda x: x):
                logits = model.lm_head(model.hidden(ids.flatten(), cu, mx))
                loss = torch.nn.functional.cross_entropy(logits, tgt)
            with DotWork() as backward:
                loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if step == 0:
                row = dict(mode=mode, end_forward_saved_bytes=sum(storages.values()), forward=forward.ops, backward=backward.ops)
        sd = model.state_dict()
        if state is None:
            state = sd; reference = losses
        row.update(last_loss=losses[-1], largest_weight_delta=max((v-state[k]).abs().max().item() for k,v in sd.items()), largest_loss_delta=max(abs(x-y) for x,y in zip(losses,reference)))
        assert row['largest_weight_delta'] == row['largest_loss_delta'] == 0
        rows.append(row)
    print(json.dumps(dict(width=d, rows=n, cases=rows), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('model'); parser.add_argument('--width', type=int, default=128); parser.add_argument('--rows', type=int, default=256)
    main(parser.parse_args())
