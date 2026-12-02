"""Finite FP32 MuonH directions, given already-updated momentum buffers."""
import torch


@torch.no_grad()
def directions(grads, buffers, momentum):
    update = torch._foreach_mul(buffers, momentum)
    torch._foreach_add_(update, grads)
    return update
