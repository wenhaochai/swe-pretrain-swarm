"""Eager, no-grad Newton–Schulz on Inkling's orientation-normalized matrices."""
import torch


def newton_schulz(G, steps=5, eps=1e-5):
    X = G / (torch.linalg.matrix_norm(G, keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        AA = A @ A
        A.mul_(-4.7750).add_(AA.mul_(2.0315))
        del AA
        BX = A @ X
        X.mul_(3.4445).add_(BX)
        del A, BX
    return X
