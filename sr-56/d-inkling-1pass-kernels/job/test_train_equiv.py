"""Short synthetic next-token training and isolation gate; not a dev BPB measurement."""
import argparse
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F


def load(name, path):
    import sys
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check(reference, candidate, passes, steps, device):
    cfg = dict(reference.CONFIG, vocab=96, hidden=64, inter=80, heads=4,
               kv_heads=2, head_dim=16, d_rel=16, rel_extent=64,
               sliding_window_size=64, loop_start=3, loop_end=6, layers=7,
               loop_num_passes=passes, checkpoint_loop=True)
    models = [m.Inkling2Mini(cfg).to(device) for m in (reference, candidate)]
    models[0].init_weights(123)
    models[1].load_state_dict(models[0].state_dict())
    opts = [torch.optim.SGD(m.parameters(), lr=.003) for m in models]
    gen = torch.Generator().manual_seed(5631)
    cu = torch.tensor([0, 17, 40], dtype=torch.int32, device=device)
    valid = torch.arange(39, device=device) != 16
    max_loss = max_grad = max_logit = 0.
    for step in range(steps):
        ids = torch.randint(0, cfg['vocab'], (40,), generator=gen).to(device)
        logits, losses = [], []
        for m, opt in zip(models, opts):
            opt.zero_grad(set_to_none=True)
            z = m.lm_head(m.hidden(ids, cu).float())
            loss = F.cross_entropy(z[:-1][valid], ids[1:][valid]); loss.backward()
            logits.append(z.detach()); losses.append(loss.detach())
        max_loss = max(max_loss, (losses[0]-losses[1]).abs().item())
        max_logit = max(max_logit, (logits[0]-logits[1]).abs().max().item())
        for (name,a),(other,b) in zip(models[0].named_parameters(), models[1].named_parameters(), strict=True):
            assert name == other and (a.grad is None) == (b.grad is None), name
            if a.grad is not None:
                max_grad = max(max_grad, (a.grad-b.grad).abs().max().item())
        for opt in opts:
            opt.step()
    # Same causal prefix, different suffix; separate document prefix changed too.
    m = models[1]
    with torch.no_grad():
        before = m.hidden(ids, cu); changed = ids.clone()
        changed[:17] = (changed[:17]+1)%cfg['vocab']; changed[30:] = (changed[30:]+1)%cfg['vocab']
        after = m.hidden(changed, cu)
        torch.testing.assert_close(before[17:30], after[17:30], atol=0, rtol=0)
        torch.testing.assert_close(m.hidden(ids, cu), before, atol=0, rtol=0)
    print(f'{device=} {passes=} {steps=} max_abs_loss={max_loss:g} max_abs_logits={max_logit:g} max_abs_grad={max_grad:g}', flush=True)
    if device == 'cpu':
        assert (max_loss, max_logit, max_grad) == (0., 0., 0.)
    else:
        assert max_loss < .01 and max_logit < .15 and max_grad < .05


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--reference', default='/opt/start/arch/inkling_2_mini/model.py')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--steps', type=int, default=4)
    a = p.parse_args(); torch.set_num_threads(1)
    reference = load('stock_inkling', a.reference); candidate = load('patched_inkling', a.reference)
    ar = load('inkling_attnres_v2', Path(__file__).with_name('inkling_attnres_v2.py'))
    ar.patch_inkling_attnres_v2(candidate, compile_mlp_normed=False)
    for passes in (1, 3):
        check(reference, candidate, passes, a.steps, a.device)
