"""Clip the sole real-valued gradient in Inkling's output-head group."""
import torch


def clip_head_(grad, max_norm):
    grads = [grad]
    norm, = torch._foreach_norm(grads)
    torch._foreach_mul_(grads, torch.clamp(max_norm / norm, max=1.0))
    return norm
