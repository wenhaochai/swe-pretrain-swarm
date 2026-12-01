"""Eager Newton-Schulz for contiguous FP32 MuonH update stacks, no autograd."""
import torch


@torch.no_grad()
def newton_schulz(G, steps=5, eps=1e-5):
    X = G / (torch.linalg.matrix_norm(G, keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        C = A @ A
        A.mul_(-4.775).add_(C.mul_(2.0315))
        del C
        Y = A @ X
        X.mul_(3.4445).add_(Y)
        del A, Y
    return X
