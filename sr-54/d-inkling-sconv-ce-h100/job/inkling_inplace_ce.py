"""Zero-scratch SM90 Triton in-place online-softmax `ChunkedCE` for Inkling 2 Mini (Group D, sr-54, issue #cf29eb9).

Drop-in replacement for `/opt/start/arch/inkling_2_mini/train.py::_ce_chunk` and `ChunkedCE`:
    import train as T, inkling_inplace_ce
    inkling_inplace_ce.patch(T)   # replaces T._ce_chunk and T._ce_chunk_c

Why:
1. Stock `_ce_chunk` allocates separate `[chunk, V]` buffers (`2.10 GiB` BF16 `mm` output under `torch.compile`,
   or `+23.1 GiB` eager across `float()`, `exp()`, and `int64/fp32 one_hot` at `chunk=8192, V=128,256`) and
   incurs `67.2 GiB` of HBM traffic across 8 chunks before `g.t() @ h` and `g @ W`.
2. Single-row SMEM softmax-CE kernels overflow Hopper's `228 KiB` SMEM ceiling at `V = 128,256` (`513 KiB` FP32/row),
   while row-streamed `gW` accumulation (`sr-56/inkling-stream-ce`) alters `g.t() @ h` BF16 rounding.
3. `ce_chunk_inplace` writes `torch.mm(h, W.t(), out=out)` directly into `g[i:i+chunk]` (`0 B` scratch logits) and
   overwrites each `256.5 KiB` BF16 row in place via a 2-pass L2-resident SM90 Triton online-softmax kernel
   (`BLOCK_V = 4096, num_warps = 16`, `STACK: 0`, `64 B` warp-reduce SMEM -> works at arbitrary `V`), preserving the exact
   single-GEMM `gW_out.copy_(g.t() @ h)` and `gh = g @ W` reductions.
"""
from __future__ import annotations

import os
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


SMALL_CFG = (256, 4, 2)     # (BLOCK_V, num_warps, num_stages) for V <= 512
LARGE_CFG = (4096, 16, 2)   # (BLOCK_V, num_warps, num_stages) for V > 512 on Hopper SM90 (4 CTAs/SM = 2048 thr/SM, 2x L2 retention)
INTERP_CFG = (512, 4, 1)    # Fast Python AST tile size when TRITON_INTERPRET=1


def _use_triton(t: torch.Tensor) -> bool:
    return _HAS_TRITON and (t.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


if _HAS_TRITON:
    @triton.jit
    def _inplace_ce_kernel(
        OUT_ptr, TGT_ptr, W_VEC_ptr, INV_N_ptr, LOSS_ptr,
        stride_om, stride_t, stride_w,
        V,
        BLOCK_V: tl.constexpr,
        N_TILES: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_ptr = OUT_ptr + row.to(tl.int64) * stride_om
        w_r = tl.load(W_VEC_ptr + row.to(tl.int64) * stride_w).to(tl.float32)
        tgt_r = tl.load(TGT_ptr + row.to(tl.int64) * stride_t).to(tl.int64)
        inv_n = tl.load(INV_N_ptr).to(tl.float32)
        scale = w_r * inv_n

        if w_r == 0.0:
            tl.store(LOSS_ptr + row, 0.0)
            for tile in tl.range(0, N_TILES, loop_unroll_factor=1):
                cols = tile * BLOCK_V + tl.arange(0, BLOCK_V)
                mask = cols < V
                z = tl.where(cols == tgt_r, -0.0, 0.0)
                tl.store(row_ptr + cols, z.to(OUT_ptr.dtype.element_ty), mask=mask)
        else:
            m = -float("inf")
            d = 0.0
            for tile in tl.range(0, N_TILES, loop_unroll_factor=1):
                cols = tile * BLOCK_V + tl.arange(0, BLOCK_V)
                mask = cols < V
                x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
                m_tile = tl.max(x, axis=0)
                m_new = tl.maximum(m, m_tile)
                alpha = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_new))
                beta = tl.where(m_new == -float("inf"), 0.0, tl.exp(x - m_new))
                d = d * alpha + tl.sum(tl.where(mask, beta, 0.0), axis=0)
                m = m_new

            lse = m + tl.log(d)
            tl_val = tl.load(row_ptr + tgt_r).to(tl.float32)
            tl.store(LOSS_ptr + row, (lse - tl_val) * w_r)

            for tile in tl.range(0, N_TILES, loop_unroll_factor=1):
                cols = tile * BLOCK_V + tl.arange(0, BLOCK_V)
                mask = cols < V
                x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                p = tl.exp(x - lse) - tl.where(cols == tgt_r, 1.0, 0.0)
                tl.store(row_ptr + cols, (p * scale).to(OUT_ptr.dtype.element_ty), mask=mask)


def _cpu_inplace_rows(
    out: torch.Tensor,
    tgt: torch.Tensor,
    w: torch.Tensor,
    inv_n_t: torch.Tensor,
    sub_rows: int = 512,
) -> torch.Tensor:
    """Exact FP32 row-tiled softmax + indexed target subtraction without int64 `one_hot` allocation."""
    M, V = out.shape
    loss_sum = torch.zeros((), dtype=torch.float32, device=out.device)
    inv_n_f = inv_n_t.float()
    for r0 in range(0, M, sub_rows):
        r1 = min(r0 + sub_rows, M)
        lg = out[r0:r1].float()
        t_sub = tgt[r0:r1].long()
        w_sub = w[r0:r1].float()
        lse = torch.logsumexp(lg, dim=-1)
        tl_val = lg.gather(1, t_sub[:, None]).squeeze(1)
        loss_sum = loss_sum + ((lse - tl_val) * w_sub).sum()
        lg.sub_(lse[:, None]).exp_()
        lg.scatter_add_(1, t_sub[:, None], torch.full((r1 - r0, 1), -1.0, dtype=torch.float32, device=out.device))
        lg.mul_((w_sub * inv_n_f)[:, None])
        out[r0:r1].copy_(lg.to(out.dtype))
    return loss_sum


def inplace_softmax_ce_(
    out: torch.Tensor,
    tgt: torch.Tensor,
    w: torch.Tensor,
    inv_n: torch.Tensor | float,
) -> torch.Tensor:
    """In-place overwrite `out` (`[M, V]` logits -> `d(loss)/d(logits)` in `out.dtype`), returning scalar FP32 loss sum."""
    M, V = out.shape
    if M == 0 or V == 0:
        return torch.zeros((), dtype=torch.float32, device=out.device)
    assert out.stride(-1) == 1, "out rows must be contiguous along vocabulary axis"
    inv_n_t = inv_n if isinstance(inv_n, torch.Tensor) else torch.tensor(float(inv_n), dtype=torch.float32, device=out.device)
    if inv_n_t.ndim > 0:
        inv_n_t = inv_n_t.reshape(())
    if not _use_triton(out):
        return _cpu_inplace_rows(out, tgt, w, inv_n_t)

    if V <= 512:
        bv, nw, ns = SMALL_CFG
    elif not out.is_cuda:
        bv, nw, ns = INTERP_CFG
    else:
        bv, nw, ns = LARGE_CFG
    n_tiles = triton.cdiv(V, bv)
    loss_vec = torch.empty((M,), dtype=torch.float32, device=out.device)
    _inplace_ce_kernel[(M,)](
        out, tgt, w, inv_n_t, loss_vec,
        out.stride(0), tgt.stride(0), w.stride(0),
        V,
        BLOCK_V=bv, N_TILES=n_tiles, num_warps=nw, num_stages=ns,
    )
    return loss_vec.sum()


def ce_chunk_inplace(
    h: torch.Tensor,
    W: torch.Tensor,
    tgt: torch.Tensor,
    w: torch.Tensor,
    inv_n: torch.Tensor | float,
    out: torch.Tensor,
) -> torch.Tensor:
    """Drop-in replacement for `train._ce_chunk(h, W, tgt, w, inv_n, out)` with zero `[chunk, V]` scratch buffers."""
    M = h.shape[0]
    if M == 0:
        return torch.zeros((), dtype=torch.float32, device=h.device)
    if h.dtype == out.dtype and W.dtype == out.dtype and out.stride(-1) == 1:
        torch.mm(h, W.t(), out=out)
        return inplace_softmax_ce_(out, tgt, w, inv_n)
    # Fallback when caller passes mixed dtypes (e.g., FP32 h/W into BF16 out)
    logits = (h @ W.t()).float()
    inv_n_f = inv_n.float() if isinstance(inv_n, torch.Tensor) else float(inv_n)
    w_f = w.float()
    t_l = tgt.long()
    lse = torch.logsumexp(logits, dim=-1)
    tl_val = logits.gather(1, t_l[:, None]).squeeze(1)
    loss = ((lse - tl_val) * w_f).sum()
    logits.sub_(lse[:, None]).exp_()
    logits.scatter_add_(1, t_l[:, None], torch.full((M, 1), -1.0, dtype=torch.float32, device=h.device))
    logits.mul_((w_f * inv_n_f)[:, None])
    out.copy_(logits.to(out.dtype))
    return loss


class InplaceChunkedCE(torch.autograd.Function):
    """Drop-in replacement for `train.ChunkedCE` using `ce_chunk_inplace` while preserving single-GEMM `gW` and `gh`."""

    @staticmethod
    def forward(ctx, h, W32, tgt, w, chunk, gW_out):
        W = W32.to(torch.bfloat16)
        inv_n = 1.0 / w.sum().clamp(min=1.0)
        g = torch.empty(h.shape[0], W.shape[0], dtype=torch.bfloat16, device=h.device)
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        for i in range(0, h.shape[0], chunk):
            loss += ce_chunk_inplace(h[i:i + chunk], W, tgt[i:i + chunk], w[i:i + chunk], inv_n, g[i:i + chunk])
        gW_out.copy_(g.t() @ h)
        gh = g @ W
        del g
        ctx.save_for_backward(gh)
        return loss * inv_n

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return gh * go.to(gh.dtype), None, None, None, None, None


def patch(T):
    """Patch `/opt/start/arch/inkling_2_mini/train.py` module `T` in place.

    Sets both `T._ce_chunk` and `T._ce_chunk_c` to `ce_chunk_inplace` (and `T.ChunkedCE = InplaceChunkedCE`),
    avoiding Inductor compilation of `_ce_chunk` while keeping identical `ChunkedCE.apply(...)` call sites.
    """
    T._ce_chunk = ce_chunk_inplace
    T._ce_chunk_c = ce_chunk_inplace
    T.ChunkedCE = InplaceChunkedCE
    return T
