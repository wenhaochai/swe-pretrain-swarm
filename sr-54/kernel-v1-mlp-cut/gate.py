"""Paired forward, backward and inference check for the scaled v1 MLP boundary."""
import torch
import torch.distributed as dist


def check(reference, candidate, device):
    g = torch.Generator(device=device).manual_seed(54)
    def rand(*shape):
        return torch.randn(shape, generator=g, device=device)

    n, d, i = 97, 128, 384
    params = [rand(n, d), 1 + .1 * rand(d), rand(i, d) / d**.5,
              rand(i, d) / d**.5, rand(d, i) / i**.5, .2 * rand(4, 1, d),
              .5 + .1 * rand(d)]
    for p in params:
        p.requires_grad_()
    seg = torch.arange(n, device=device) // 13
    masks = [(seg[k:] == seg[:-k]).float()[:, None] for k in (1, 2, 3)]
    args = (*params[:-1], *masks, 4., 25., 1e-6, params[-1])
    tangent = rand(n, d)
    def evaluate(fn):
        y = fn(*args)
        return [y.detach(), *torch.autograd.grad(y, params, tangent)]

    a, b = evaluate(reference), evaluate(candidate)
    with torch.inference_mode():
        inference_args = tuple(v.detach().clone() if isinstance(v, torch.Tensor) else v for v in args)
        a.append(reference(*inference_args))
        b.append(candidate(*inference_args))
    errors = torch.stack([(x-y).float().norm() / x.float().norm().clamp_min(1e-12) for x,y in zip(a,b)])
    errors = torch.where(torch.isfinite(errors), errors, torch.inf)
    if dist.is_initialized():
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)
    values = errors.tolist()
    if max(values) > .003:
        raise ValueError(f'v1 MLP relative-L2 gate failed: {values}')
    return values
