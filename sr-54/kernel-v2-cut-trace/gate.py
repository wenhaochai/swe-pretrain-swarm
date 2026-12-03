"""Numerical gate for two normalized v2 MLP callables, independent of model loading."""
import torch
import torch.distributed as dist


def check(reference, candidate, device):
    g = torch.Generator(device=device).manual_seed(54)
    def rand(*shape):
        return torch.randn(shape, generator=g, device=device, dtype=torch.float32)

    n, d, i = 97, 128, 384
    params = [rand(n, d).bfloat16(), rand(i, d) / d**.5, rand(i, d) / d**.5,
              rand(d, i) / i**.5, .2 * rand(4, 1, d), .5 + .1 * rand(d)]
    for p in params:
        p.requires_grad_()
    seg = torch.arange(n, device=device) // 13
    masks = [(seg[k:] == seg[:-k]).float()[:, None] for k in (1, 2, 3)]
    args = (*params[:-1], *masks, 4., 25., params[-1])
    tangent = rand(n, d)
    def evaluate(fn):
        y = fn(*args)
        grads = torch.autograd.grad(y, params, tangent, allow_unused=True)
        return [y.detach(), *grads]

    a, b = evaluate(reference), evaluate(candidate)
    with torch.inference_mode():
        inf_args = tuple(v.detach().clone() if isinstance(v, torch.Tensor) else v for v in args)
        a.append(reference(*inf_args))
        b.append(candidate(*inf_args))
    def relative(x, y):
        if x is None or y is None or x.shape != y.shape or x.dtype != y.dtype:
            return tangent.new_tensor(float('inf'))
        return (x.float() - y.float()).norm() / x.float().norm().clamp_min(1e-12)
    errors = torch.stack([relative(x, y) for x,y in zip(a,b)])
    errors = torch.where(torch.isfinite(errors), errors, torch.inf)
    if dist.is_initialized():
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)
    labels = ('out', 'hidden', 'gate', 'up', 'down', 'conv', 'scale', 'inference')
    result = dict(zip(labels, errors.tolist()))
    if max(result.values()) > .003:
        raise ValueError(f'normalized MLP relative-L2 gate failed: {result}')
    return result
