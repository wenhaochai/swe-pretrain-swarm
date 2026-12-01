"""Form Inkling MuonH's fp32 Nesterov directions after updating momentum."""
import torch


def directions(grads, buffers, momentum):
    # Scale out-of-place: the momentum buffers survive to the next step.
    out = torch._foreach_mul(buffers, momentum)
    torch._foreach_add_(out, grads)
    return out
