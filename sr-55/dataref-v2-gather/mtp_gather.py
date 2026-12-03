"""Gather detached MTP embeddings without composing the full vocabulary."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gather(W, Rows, Targets, Pos, Out, K, D: tl.constexpr, Off: tl.constexpr,
            SW0: tl.constexpr, SW1: tl.constexpr, SR0: tl.constexpr, SR1: tl.constexpr,
            B: tl.constexpr, C: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.program_id(1) * C + tl.arange(0, C)
    pos = tl.load(Pos + i, i < K, other=0)
    token = tl.load(Targets + pos + Off, i < K, other=0)
    r = Rows + token * SR0
    lemma = tl.load(r)
    prefix = tl.load(r + SR1)
    suffix = tl.load(r + 2 * SR1)
    owner = tl.where(j[None, :] < D // 2, token[:, None],
                     tl.where(j[None, :] < 3 * D // 4, lemma[:, None],
                              tl.where(j[None, :] < 7 * D // 8, prefix[:, None], suffix[:, None])))
    mask = (i[:, None] < K) & (j[None, :] < D)
    val = tl.load(W + owner * SW0 + j[None, :] * SW1, mask, other=0)
    tl.store(Out + i[:, None] * D + j[None, :], val, mask)


def gather(weight, rows, targets, positions, offset=0):
    assert not weight.requires_grad and targets.ndim == positions.ndim == 1
    assert targets.is_contiguous() and positions.is_contiguous()
    k, d = positions.numel(), weight.shape[1]
    out = weight.new_empty((k, d))
    if k:
        _gather[(triton.cdiv(k, 8), triton.cdiv(d, 128))](
            weight, rows, targets, positions, out, k, d, offset,
            *weight.stride(), *rows.stride(), 8, 128)
    return out
