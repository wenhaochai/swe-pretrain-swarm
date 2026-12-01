"""Materialize only the active shape group's oriented Nesterov matrix stack."""
import torch


def direction_stack(grads, buffers, momentum, indices, transpose):
    dirs = torch._foreach_mul([buffers[i] for i in indices], momentum)
    torch._foreach_add_(dirs, [grads[i] for i in indices])
    return torch.stack([d.mT if t else d for d, t in zip(dirs, transpose)])
