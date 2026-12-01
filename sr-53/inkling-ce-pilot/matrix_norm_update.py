"""Norm-preserving update for no-grad Inkling block-matrix optimizer only."""
import torch


def norm_preserving_scratch(P, U, lr):
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp_(min=1e-10)
    out = lr * U
    out.mul_(pn).div_(un)
    torch.sub(P, out, out=out)
    denom = torch.linalg.matrix_norm(out, keepdim=True).clamp_(min=1e-10)
    return out.div_(denom).mul_(pn)
