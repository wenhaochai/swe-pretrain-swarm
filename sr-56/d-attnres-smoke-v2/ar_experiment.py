"""AttnRes benchmark arm selection and rank-local equivalence check."""
from contextlib import contextmanager

import torch

import inkling_attnres_v2 as ar


@contextmanager
def select_arm(mod, arm):
    if arm == 'stock':
        yield
        return
    if arm != 'fused':
        raise ValueError(arm)
    missing = object()
    targets = [(mod, '_BLOCK_AR'), (mod, 'message_attn_res_all'), (mod, '_MLP_POST_NORMED'),
               (mod.Block, 'forward'), (mod.Inkling2Mini, 'hidden'), (mod.Inkling2Mini, '_orig_hidden')]
    previous = [getattr(obj, key, missing) for obj, key in targets]
    try:
        ar.patch_inkling_attnres_v2(mod)
        yield
    finally:
        for (obj, key), value in zip(targets, previous):
            if value is not missing:
                setattr(obj, key, value)
            elif hasattr(obj, key):
                delattr(obj, key)


def verify_kernel(device):
    # FP32 inputs isolate the kernel's arithmetic from BF16 rounding noise.
    # Compare actual single-/three-query fused F/B against independently
    # stacked depth states. Production BF16 whole-step losses get a separate gate.
    gen = torch.Generator(device=device).manual_seed(5602)
    def make(*shape):
        return torch.randn(*shape, device=device, generator=gen).requires_grad_()
    n, d = 17, 512
    errors = torch.zeros(2, device=device)
    for k in (1, 3):
        x, b, q, w = make(n,d), make(n,d), make(k,d), make(k,d)
        if k == 1:
            out = ar.block_attn_res_rms_norm([b], x, q[0], w[0], out_dtype=torch.float32)[None]
        else:
            out = torch.stack(ar.block_attn_res_rms_norm_3way([b], x, q[:,None], *w.unbind(), out_dtype=torch.float32))
        p = torch.nn.functional.rms_norm(x, (d,), eps=1e-6)
        states = torch.stack([b,p]); scores = (states[None] * (q * d**-.5)[:,None,None]).sum(-1)
        mix = (scores.softmax(1)[...,None] * states[None]).sum(1)
        ref = torch.nn.functional.rms_norm(mix, (d,), eps=1e-6) * w[:,None]
        dy = torch.randn(out.shape, device=device, generator=gen)
        for a, z in zip((out, *torch.autograd.grad(out, (x,b,q,w), dy)),
                        (ref, *torch.autograd.grad(ref, (x,b,q,w), dy))):
            delta = (a.detach() - z.detach()).abs()
            errors = torch.maximum(errors, torch.stack([delta.max(), (delta / (5e-5 + 5e-5*z.detach().abs())).max()]))
    return errors
