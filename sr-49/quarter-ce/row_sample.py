"""Fixed-size PPS samples for the weighted training CE. Every row still passes through the trunk."""
import torch


@torch.no_grad()
def two_of_eight(weight, generator, u=None):
    # Adjacent tokens of one long code block need not compete for the same two slots.
    n = weight.numel()
    if n == 0 or n % 8:
        return torch.arange(n, device=weight.device), weight, torch.ones_like(weight)
    groups = n // 8
    w = weight.view(8, groups).T.contiguous().double()
    if u is None:
        u = torch.rand(groups, 1, device=w.device, generator=generator)
    u = u.double()
    peak, imax = w.max(1, keepdim=True)
    rest = w.scatter(1, imax, 0.)
    rest_sum = rest.sum(1, keepdim=True)
    total = peak + rest_sum
    capped = peak >= rest_sum

    # If the largest inclusion probability saturates, include that row and choose one
    # more proportional to the remaining mass. Otherwise cut the CDF at u and u+1.
    tau = torch.where(capped, rest_sum, total * .5)
    cdf = torch.where(capped, rest, w).cumsum(1)
    cut = u * tau
    j0 = torch.where(capped, imax, (cdf <= cut).sum(1, keepdim=True))
    j1 = (cdf <= torch.where(capped, cut, cut + tau)).sum(1, keepdim=True)
    j1 = torch.where(rest_sum == 0, (imax + 1) % 8, j1)
    lanes = torch.cat([j0, j1], dim=1).clamp_max(7)
    selected = w.gather(1, lanes)
    adjusted = torch.where(selected > 0, torch.maximum(selected, tau), 0.)
    inv_p = torch.where(selected > 0, adjusted / selected.clamp_min(1e-30), 0.)
    idx = lanes * groups + torch.arange(groups, device=w.device)[:, None]
    return idx.flatten(), adjusted.flatten().float(), inv_p.flatten().float()
