"""Native FP32 scoring output with one widening write per BF16 projection."""
import torch


@torch.no_grad()
def fp32_head(h, weight, chunk=4096):
    W = weight.to(torch.bfloat16)
    out = torch.empty(h.shape[0], W.shape[0], dtype=torch.float32, device=h.device)
    for i in range(0, h.shape[0], chunk):
        out[i:i + chunk].copy_(h[i:i + chunk] @ W.t())
    return out
