"""Write one normalized shape-group to disjoint owner parameter storages."""
import torch


@torch.no_grad()
def writeback(params, transposed, new_group):
    destinations = [p.mT if t else p for p, t in zip(params, transposed, strict=True)]
    torch._foreach_copy_(destinations, new_group.unbind(0))
