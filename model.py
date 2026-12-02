"""Scaled Inkling 2 Mini (Clean Pure-Trunk Group C Architecture — Zero Pointer / Copy-Mixer / TTT).

Merges:
  - Group A: Inkling 2 Mini looped decoder (3 prelude + 3x6 weight-shared core + 3 coda = 24 logical visits,
    5:1 sliding-1024 : full attention, 4-tap causal short conv on K/V [static sliding, dynamic full] and
    post-attn/post-MLP, input-conditioned relative lag bias d_rel=16/rel_extent=1024, per-token sinks,
    sigmoid output gate, Block AttnRes, cross-pass rank-32 MessageGate, Softcapped SwiGLU) +
    IsoHomoCopyTikTok 32K + compile-away SurfaceEmbedding + training-only detached-head TF-MTP-2.
  - Group B: Cooldown-annealed dropout (`drop_emb`, `drop_mlp`, `drop_head`) applied outside compiled inner
    kernels (zero torch.compile recompilations when annealing dropout -> 0).
  - Group D: Dynamic `eos_id` in `doc_boundaries` (fixing stock hardcoded 128001), fused in-tile relative-bias
    Triton attention (`sr-72/d-inkling-attn@43e02d31`, eliminating dense `[N,H,rel_ext]` and cutting `sm_90`
    `dkv` spill `1,592B -> 24B`), fused Triton Block AttnRes (`sr-71/d-inkling-attnres@9ec3e13f`), and sr-55's
    verified ordered-`add_` `message_attn_res_all` (#0c3e47b).

Spec 8.2 interface: load(out_dir, device) -> _M with tokenize / detokenize / token_offsets / bos_id / context / logits.
Supports both single checkpoints and K-member ensembles (`models.json`) for seamless `[C][60m] -> [C][6h]` scaling.
"""
import contextlib
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import lexical as LEX
from tokenizer_util import CopyTikTok, ISO_HOMO_COPY_BPE_PAT, build_transducer_conjugate_tables

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

BOS_ID, EOS_ID = 32757, 32758

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    hidden=1024,
    inter=3072,
    layers=12,
    heads=12,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,     # 2 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,     # 2 * sqrt(d_rel=16)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=3,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=True,
    use_surface_emb=True,
    use_mtp2=True,
)


@contextlib.contextmanager
def _strict_fp32_mm(dev):
    """Disable TF32 on CUDA so FP32 GEMMs are strictly prefix-length-invariant across tile sizes."""
    _is_cuda = (dev is not None) and (torch.device(dev).type == "cuda")
    _prev = torch.backends.cuda.matmul.allow_tf32 if _is_cuda else None
    if _prev is not None:
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        if _prev is not None:
            torch.backends.cuda.matmul.allow_tf32 = _prev


# --------------------------------------------------------------------------------------------- norms & activations
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float() * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


# --------------------------------------------------------------------------------------------- document indexing
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID, compute_max: bool = False):
    """ids [B, T] -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and strictly after eos_id)."""
    B, T = ids_2d.shape
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max()) if (compute_max and B * T > 0) else 0
    return cu, max_len


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Precompute per-token document bounds, log-position scale, and 3-lag same-document masks without host sync."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    doc_end = cu_seqlens[seg + 1]
    doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


# --------------------------------------------------------------------------------------------- causal short convs
def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap causal depthwise conv + scaled residual `(conv(x) + x) / sqrt(5)`, isolated at document boundaries."""
    xf = x.float()
    wf = w3.squeeze(1).float()   # [4, C]
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


def dynamic_sconv(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
):
    """4-tap dynamic causal short conv `(dyn_conv(x, dyn_in) + x) / sqrt(9)` for full-attention K/V, isolated per doc."""
    N, C = x.shape
    hd = C // num_heads
    dt = x.dtype
    xf = x.float()
    dyn_w = F.linear(dyn_in.to(dt), w_proj.to(dt)).float().view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(dt)


# ----------------------------------------- Fused in-tile rel-bias Triton attention (sr-72/d-inkling-attn@43e02d31)
if _HAS_TRITON:
    @triton.jit
    def _inkling_tile_bias(
        r, P_ptr, m0, n0,
        REL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        # lag of (row mi, col ni) = m0 - n0 + mi - ni = base + (mi - ni + BN - 1)
        base = m0 - n0 - (BN - 1)
        lag = base + tl.arange(0, LAGW)
        pm = (lag >= 0) & (lag < REL)
        offs_c = tl.arange(0, DR)
        pseg = tl.load(P_ptr + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)   # [DR, LAGW]
        t = tl.dot(r, pseg.to(r.dtype))                                                            # [BM, LAGW] fp32
        idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)                    # [BM, BN]
        return tl.gather(t, idx, axis=1), pseg, pm

    @triton.jit
    def _inkling_attn_fwd_kernel(
        Q, K, V, R, P, SINK, DS, KVLO, OUT, LSE,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kvh = pid_h // GQA
        m0 = pid_m * BM
        offs_m = m0 + tl.arange(0, BM)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N
        ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
        q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + tl.arange(0, DR)[None, :],
                    mask=mask_m[:, None], other=0.0)
        m_i = tl.load(SINK + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(tl.float32)
        l_i = tl.full([BM], 1.0, dtype=tl.float32)
        acc = tl.zeros([BM, HD], dtype=tl.float32)
        lo = tl.load(KVLO + pid_m)
        hi = tl.minimum(N, m0 + BM)
        for n0 in range(lo, hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < hi
            k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            if n0 + BN > m0 - REL + 1:
                bias, _, _ = _inkling_tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
            qk = tl.where(valid, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij
        tl.store(OUT + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (acc / l_i[:, None]).to(q.dtype),
                 mask=mask_m[:, None])
        tl.store(LSE + offs_m.to(tl.int64) * ssn + pid_h, m_i + tl.log(l_i), mask=mask_m)

    @triton.jit
    def _inkling_attn_bwd_dq_kernel(
        Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kvh = pid_h // GQA
        m0 = pid_m * BM
        offs_m = m0 + tl.arange(0, BM)
        offs_d = tl.arange(0, HD)
        offs_c = tl.arange(0, DR)
        mask_m = offs_m < N
        ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
        q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
        lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
        delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
        dq = tl.zeros([BM, HD], dtype=tl.float32)
        dr = tl.zeros([BM, DR], dtype=tl.float32)
        inv = tl.arange(0, BM)[:, None] + (BN - 1) - tl.arange(0, LAGW)[None, :]                 # [BM, LAGW]
        inv_ok = (inv >= 0) & (inv < BN)
        inv_c = tl.minimum(tl.maximum(inv, 0), BN - 1)
        slot = (pid_m * tl.num_programs(1) + pid_h) % n_slots
        lo = tl.load(KVLO + pid_m)
        hi = tl.minimum(N, m0 + BM)
        for n0 in range(lo, hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < hi
            k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            dp = tl.dot(do, tl.trans(v))
            if n0 + BN > m0 - REL + 1:
                bias, pseg, pm = _inkling_tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
                dsb = tl.where(dist < REL, ds, 0.0)
                dt = tl.where(inv_ok & pm[None, :], tl.gather(dsb, inv_c, axis=1), 0.0)            # [BM, LAGW]
                dtc = dt.to(r.dtype)
                dr += tl.dot(dtc, tl.trans(pseg.to(r.dtype)))                                    # [BM, DR]
                dpseg = tl.dot(tl.trans(r), dtc)                                                 # [DR, LAGW] fp32
                lag = m0 - n0 - (BN - 1) + tl.arange(0, LAGW)
                tl.atomic_add(DPS + slot * (REL * DR) + lag[None, :] * DR + offs_c[:, None], dpseg, mask=pm[None, :])
            else:
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
        tl.store(DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (dq * sm_scale).to(q.dtype),
                 mask=mask_m[:, None])
        tl.store(DR_OUT + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :], dr.to(r.dtype),
                 mask=mask_m[:, None])

    @triton.jit
    def _inkling_attn_bwd_dkv_kernel(
        Q, K, V, R, P, DO, LSE, DELTA, DE, QHI, DK, DV,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)
        n0 = pid_n * BN
        offs_n = n0 + tl.arange(0, BN)
        offs_d = tl.arange(0, HD)
        offs_c = tl.arange(0, DR)
        mask_n = offs_n < N
        de_n = tl.load(DE + offs_n, mask=mask_n, other=0)
        k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        dk = tl.zeros([BN, HD], dtype=tl.float32)
        dv = tl.zeros([BN, HD], dtype=tl.float32)
        lo = (n0 // BM) * BM
        hi = tl.load(QHI + pid_n)
        for m0 in range(lo, hi, BM):
            offs_m = m0 + tl.arange(0, BM)
            mask_m = offs_m < hi
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] < de_n[None, :]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            band = n0 + BN > m0 - REL + 1
            for g in range(0, GQA):   # rolled: static unrolling spills on sm_90
                h = pid_kv * GQA + g
                q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
                delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
                qk = tl.dot(q, tl.trans(k)) * sm_scale
                if band:
                    r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
                    bias, _, _ = _inkling_tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                    qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dv += tl.dot(tl.trans(p.to(do.dtype)), do)
                dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
        tl.store(DK + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], (dk * sm_scale).to(k.dtype),
                 mask=mask_n[:, None])
        tl.store(DV + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], dv.to(v.dtype), mask=mask_n[:, None])


def _inkling_attn_block_bounds(doc_start, doc_end, N: int, is_sliding: bool, window: int, BM: int, BN: int):
    """Precompute per-block KV start (`kv_lo`) and query end (`q_hi`) bounds on host/device."""
    nb_m, nb_n = triton.cdiv(N, BM), triton.cdiv(N, BN)
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    lo_tok = doc_start.long()
    if is_sliding:
        lo_tok = torch.maximum(lo_tok, idx - (window - 1))
    lo_tok = F.pad(lo_tok, (0, nb_m * BM - N), value=N)
    kv_lo = (lo_tok.view(nb_m, BM).amin(1) // BN * BN).to(torch.int32).contiguous()
    hi_tok = doc_end.long()
    if is_sliding:
        hi_tok = torch.minimum(hi_tok, idx + window)
    hi_tok = F.pad(hi_tok, (0, nb_n * BN - N), value=0)
    q_hi = hi_tok.view(nb_n, BN).amax(1).clamp(max=N).to(torch.int32).contiguous()
    return kv_lo, q_hi


class _InklingTritonAttn(torch.autograd.Function):
    """Fused in-tile relative-bias Triton attention (Group D `sr-72/d-inkling-attn@43e02d31`).

    Computes relative lag bias in-tile via `tl.dot` + `tl.gather`, eliminating dense `[N, H, rel_ext]`
    materialization (bf16 fwd/bwd + fp32 grad) and reducing `sm_90` `dkv` register spill `1,592B -> 24B`.
    """
    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    N_SLOTS = 64

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int, rel_ext: int):
        N, H, HD = q.shape
        if N == 0:
            ctx.empty = True
            ctx.cfg = (rel_states.dtype, rel_proj_w.dtype, sinks.dtype, k.shape, v.shape, rel_states.shape, rel_proj_w.shape, sinks.shape)
            return q.new_empty((0, H, HD))
        ctx.empty = False
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        KV, DR = k.shape[1], r.shape[-1]
        BM, BN, NW, NST = _InklingTritonAttn.FWD_TILE
        kv_lo, _ = _inkling_attn_block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        _inkling_attn_fwd_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, sinks_f, doc_start, kv_lo, out, lse,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
            N, HD ** -0.5,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
            BM=BM, BN=BN, LAGW=triton.next_power_of_2(BM + BN),
            num_warps=NW, num_stages=NST,
        )
        ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end)
        ctx.cfg = (is_sliding, window, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
        ctx.tile = _InklingTritonAttn.BWD_TILE
        return out

    @staticmethod
    def backward(ctx, dout):
        if ctx.empty:
            r_dt, p_dt, s_dt, ks, vs, rs, ps, ss = ctx.cfg
            return (
                dout.new_empty(dout.shape), dout.new_empty(ks), dout.new_empty(vs),
                dout.new_empty(rs, dtype=r_dt), dout.new_zeros(ps, dtype=p_dt), dout.new_empty(ss, dtype=s_dt),
                None, None, None, None, None,
            )
        q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end = ctx.saved_tensors
        is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype = ctx.cfg
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        BM, BN, NW, NST = ctx.tile
        kv_lo, q_hi = _inkling_attn_block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
        NS = _InklingTritonAttn.N_SLOTS
        LAGW = triton.next_power_of_2(BM + BN)
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        dr = torch.empty_like(r)
        dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
        common = dict(
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
            BM=BM, BN=BN, LAGW=LAGW, num_warps=NW, num_stages=NST,
        )
        _inkling_attn_bwd_dq_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, HD ** -0.5, NS, **common,
        )
        _inkling_attn_bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
            q, k, v, r, P, do, lse, delta, doc_end, q_hi, dk, dv,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, HD ** -0.5, **common,
        )
        dP = dps.sum(0).to(p_dtype)
        return dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype), None, None, None, None, None


def inkling_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
) -> torch.Tensor:
    """Exact differentiable FP32 PyTorch reference (used on CPU and unit tests)."""
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_logits_all = F.linear(rel_states.float(), rel_proj_w.float())
    idx = torch.arange(N, device=q.device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    qs = q.float()
    ks = k.float().repeat_interleave(rep, dim=1)
    vs = v.float().repeat_interleave(rep, dim=1)
    scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale
    dist = idx[:, None] - idx[None, :]
    rl = rel_logits_all.permute(1, 0, 2)
    gather_idx = dist.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, N, N)
    pos_bias = rl.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= rel_ext), 0.0)
    scores = scores + pos_bias
    invalid = (dist < 0) | (idx[None, :] < doc_start[:, None])
    if is_sliding:
        invalid = invalid | (dist >= window)
    scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
    s_col = sinks.float().transpose(0, 1).unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    return torch.einsum("hqk,khd->qhd", probs, vs).to(q.dtype)


# ------------------------------------------------------------ Fused Triton Block AttnRes (sr-71/d-inkling-attnres@9ec3e13f) & Ordered Message AttnRes
def _block_attn_res_general(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    p_norm = unweighted_rms_norm_f32(partial, eps)
    D = p_norm.shape[-1]
    scale = D ** -0.5
    states = [*normed_blocks, p_norm]
    if query.ndim == 1:
        qf = query.float() * scale
        scores = torch.stack([(s.float() * qf).sum(dim=-1) for s in states], dim=-1)
        probs = F.softmax(scores, dim=-1)
        out = probs[:, 0:1] * states[0].float()
        for k in range(1, len(states)):
            out = out + probs[:, k:k + 1] * states[k].float()
        return out
    q2 = query.squeeze(1).float() * scale
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.unbind(1)


if _HAS_TRITON:
    @triton.jit
    def _ar_col(m, cols, j):
        return tl.sum(tl.where(cols[None, :] == j, m, 0.0), axis=1)

    @triton.jit
    def _ar_pick(T, k):
        base = T[0]
        for j in tl.static_range(1, len(T)):
            base = tl.where(k == j, T[j], base)
        return base

    @triton.jit
    def _ar_fwd_kernel(
        S, P, Qw, Out, Rstd, Probs,
        N, eps, scale,
        D: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr, KP: tl.constexpr, W: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        rbase = rows.to(tl.int64) * D
        cw = tl.arange(0, W)

        sc = tl.zeros([BLOCK_N, W], tl.float32)
        ss = tl.zeros([BLOCK_N], tl.float32)
        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            cmask = cols < D
            x = tl.load(P + rbase[:, None] + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0)
            x = x.to(tl.float32)
            ss += tl.sum(x * x, axis=1)
            for q in tl.static_range(NQ):
                qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                sc += tl.where(cw[None, :] == q * KP + NB, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
        r = tl.rsqrt(ss / D + eps)
        sc = sc * r[:, None]
        for k in range(NB):
            sk = _ar_pick(S, k)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                x = tl.load(sk + rbase[:, None] + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0)
                x = x.to(tl.float32)
                for q in tl.static_range(NQ):
                    qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                    sc += tl.where(cw[None, :] == q * KP + k, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
        kcol = cw % KP
        valid = (kcol <= NB) & (cw < NQ * KP)
        sc = tl.where(valid[None, :], sc * scale, float("-inf"))
        pr = tl.zeros([BLOCK_N, W], tl.float32)
        for q in tl.static_range(NQ):
            seg = (cw >= q * KP) & (cw < q * KP + KP)
            mx = tl.max(tl.where(seg[None, :], sc, float("-inf")), axis=1)
            e = tl.where(seg[None, :], tl.exp(sc - mx[:, None]), 0.0)
            pr += e / tl.sum(e, axis=1)[:, None]
        tl.store(Rstd + rows, r, mask=rmask)
        tl.store(Probs + rows.to(tl.int64)[:, None] * W + cw[None, :], pr, mask=rmask[:, None])

        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            cmask = cols < D
            m2 = rmask[:, None] & cmask[None, :]
            x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
            acc0 = _ar_col(pr, cw, NB)[:, None] * x
            if NQ > 1:
                acc1 = _ar_col(pr, cw, KP + NB)[:, None] * x
                acc2 = _ar_col(pr, cw, 2 * KP + NB)[:, None] * x
            for k in range(NB):
                x = tl.load(_ar_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                acc0 += _ar_col(pr, cw, k)[:, None] * x
                if NQ > 1:
                    acc1 += _ar_col(pr, cw, KP + k)[:, None] * x
                    acc2 += _ar_col(pr, cw, 2 * KP + k)[:, None] * x
            optr = Out + rbase[:, None] + cols[None, :]
            tl.store(optr, acc0, mask=m2)
            if NQ > 1:
                tl.store(optr + N * D, acc1, mask=m2)
                tl.store(optr + 2 * N * D, acc2, mask=m2)

    @triton.jit
    def _ar_bwd_kernel(
        S, P, Qw, G, Rstd, Probs, dS, dP, dQpart,
        N, scale,
        D: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr, KP: tl.constexpr, W: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, TILES: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cw = tl.arange(0, W)
        kcol = cw % KP
        for tile in range(TILES):
            rows = (pid * TILES + tile) * BLOCK_N + tl.arange(0, BLOCK_N)
            rmask = rows < N
            rbase = rows.to(tl.int64) * D

            r = tl.load(Rstd + rows, mask=rmask, other=0.0)
            pr = tl.load(Probs + rows.to(tl.int64)[:, None] * W + cw[None, :], mask=rmask[:, None], other=0.0)

            dp = tl.zeros([BLOCK_N, W], tl.float32)
            sp = tl.zeros([BLOCK_N, W], tl.float32)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                m2 = rmask[:, None] & cmask[None, :]
                gptr = G + rbase[:, None] + cols[None, :]
                g0 = tl.load(gptr, mask=m2, other=0.0).to(tl.float32)
                if NQ > 1:
                    g1 = tl.load(gptr + N * D, mask=m2, other=0.0).to(tl.float32)
                    g2 = tl.load(gptr + 2 * N * D, mask=m2, other=0.0).to(tl.float32)
                x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
                for q in tl.static_range(NQ):
                    qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                    sp += tl.where(cw[None, :] == q * KP + NB, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
                dp += tl.where(cw[None, :] == NB, tl.sum(g0 * x, axis=1)[:, None], 0.0)
                if NQ > 1:
                    dp += tl.where(cw[None, :] == KP + NB, tl.sum(g1 * x, axis=1)[:, None], 0.0)
                    dp += tl.where(cw[None, :] == 2 * KP + NB, tl.sum(g2 * x, axis=1)[:, None], 0.0)
                for k in range(NB):
                    x = tl.load(_ar_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    dp += tl.where(cw[None, :] == k, tl.sum(g0 * x, axis=1)[:, None], 0.0)
                    if NQ > 1:
                        dp += tl.where(cw[None, :] == KP + k, tl.sum(g1 * x, axis=1)[:, None], 0.0)
                        dp += tl.where(cw[None, :] == 2 * KP + k, tl.sum(g2 * x, axis=1)[:, None], 0.0)

            t = tl.zeros([BLOCK_N, W], tl.float32)
            for q in tl.static_range(NQ):
                seg = (cw >= q * KP) & (cw < q * KP + KP)
                tq = tl.sum(tl.where(seg[None, :], pr * dp, 0.0), axis=1)
                t += tl.where(seg[None, :], tq[:, None], 0.0)
            ds = pr * (dp - t)
            c = tl.sum(tl.where(kcol[None, :] == NB, pr * dp + ds * sp * scale, 0.0), axis=1) / D

            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                m2 = rmask[:, None] & cmask[None, :]
                gptr = G + rbase[:, None] + cols[None, :]
                g0 = tl.load(gptr, mask=m2, other=0.0).to(tl.float32)
                q0 = tl.load(Qw + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                if NQ > 1:
                    g1 = tl.load(gptr + N * D, mask=m2, other=0.0).to(tl.float32)
                    g2 = tl.load(gptr + 2 * N * D, mask=m2, other=0.0).to(tl.float32)
                    q1 = tl.load(Qw + D + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                    q2 = tl.load(Qw + 2 * D + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
                ds0 = _ar_col(ds, cw, NB)
                dx = _ar_col(pr, cw, NB)[:, None] * g0 + ds0[:, None] * q0[None, :]
                dq0 = tl.sum(ds0[:, None] * x, axis=0)
                if NQ > 1:
                    ds1 = _ar_col(ds, cw, KP + NB)
                    ds2 = _ar_col(ds, cw, 2 * KP + NB)
                    dx += _ar_col(pr, cw, KP + NB)[:, None] * g1 + ds1[:, None] * q1[None, :]
                    dx += _ar_col(pr, cw, 2 * KP + NB)[:, None] * g2 + ds2[:, None] * q2[None, :]
                    dq1 = tl.sum(ds1[:, None] * x, axis=0)
                    dq2 = tl.sum(ds2[:, None] * x, axis=0)
                dx = r[:, None] * (dx - x * c[:, None])
                tl.store(dP + rbase[:, None] + cols[None, :], dx.to(dP.dtype.element_ty), mask=m2)
                for k in range(NB):
                    x = tl.load(_ar_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    ds0 = _ar_col(ds, cw, k)
                    dx = _ar_col(pr, cw, k)[:, None] * g0 + ds0[:, None] * q0[None, :]
                    dq0 += tl.sum(ds0[:, None] * x, axis=0)
                    if NQ > 1:
                        ds1 = _ar_col(ds, cw, KP + k)
                        ds2 = _ar_col(ds, cw, 2 * KP + k)
                        dx += _ar_col(pr, cw, KP + k)[:, None] * g1 + ds1[:, None] * q1[None, :]
                        dx += _ar_col(pr, cw, 2 * KP + k)[:, None] * g2 + ds2[:, None] * q2[None, :]
                        dq1 += tl.sum(ds1[:, None] * x, axis=0)
                        dq2 += tl.sum(ds2[:, None] * x, axis=0)
                    dsk = _ar_pick(dS, k)
                    tl.store(dsk + rbase[:, None] + cols[None, :], dx.to(dsk.dtype.element_ty), mask=m2)
                dqptr = dQpart + pid * NQ * D + cols
                dq0 += tl.load(dqptr, mask=cmask & (tile > 0), other=0.0)
                tl.store(dqptr, dq0, mask=cmask)
                if NQ > 1:
                    dq1 += tl.load(dqptr + D, mask=cmask & (tile > 0), other=0.0)
                    dq2 += tl.load(dqptr + 2 * D, mask=cmask & (tile > 0), other=0.0)
                    tl.store(dqptr + D, dq1, mask=cmask)
                    tl.store(dqptr + 2 * D, dq2, mask=cmask)

    _AR_FWD_CFG = (8, 64, 4)
    _AR_BWD_CFG = (8, 64, 4)
    _AR_BWD_TILES = 16

    class _TritonBlockAttnRes(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, partial, eps, *blocks):
            nq = 1 if query.ndim == 1 else query.shape[0]
            D = partial.shape[-1]
            N = partial.numel() // D
            partial_c = partial.contiguous()
            blocks_c = tuple(b.contiguous() for b in blocks)
            qw = query.reshape(nq, D).contiguous()
            nb = len(blocks_c)
            kp = max(2, triton.next_power_of_2(nb + 1))
            w = triton.next_power_of_2(nq * kp)
            out = torch.empty((nq, N, D), device=partial.device, dtype=torch.float32)
            rstd = torch.empty((N,), device=partial.device, dtype=torch.float32)
            probs = torch.empty((N, w), device=partial.device, dtype=torch.float32)
            bn, bd, nw = _AR_FWD_CFG
            scale = D ** -0.5
            _ar_fwd_kernel[(triton.cdiv(N, bn),)](
                blocks_c or (partial_c,), partial_c, qw, out, rstd, probs, N, eps, scale,
                D=D, NB=nb, NQ=nq, KP=kp, W=w, BLOCK_N=bn, BLOCK_D=bd, num_warps=nw,
            )
            ctx.save_for_backward(qw, partial_c, rstd, probs, *blocks_c)
            ctx.meta = (nq, kp, w, N, D, scale, query.shape)
            return out

        @staticmethod
        def backward(ctx, gout):
            qw, partial, rstd, probs, *blocks = ctx.saved_tensors
            nq, kp, w, N, D, scale, qshape = ctx.meta
            g = gout.contiguous()
            bn, bd, nw = _AR_BWD_CFG
            grid = triton.cdiv(N, bn * _AR_BWD_TILES)
            d_blocks = tuple(torch.empty_like(b) for b in blocks)
            d_partial = torch.empty_like(partial)
            dq_part = torch.empty((grid, nq, D), device=partial.device, dtype=torch.float32)
            _ar_bwd_kernel[(grid,)](
                tuple(blocks) or (partial,), partial, qw, g, rstd, probs,
                d_blocks or (d_partial,), d_partial, dq_part,
                N, scale, D=D, NB=len(blocks), NQ=nq, KP=kp, W=w,
                BLOCK_N=bn, BLOCK_D=bd, TILES=_AR_BWD_TILES, num_warps=nw,
            )
            dq = (dq_part.sum(0) * scale).reshape(qshape)
            return (dq, d_partial, None, *d_blocks)


_FORCE_TRITON_AR = os.environ.get("TRITON_INTERPRET", "0") == "1"


def _block_attn_res(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    nb = len(normed_blocks)
    if (
        _HAS_TRITON
        and (partial.is_cuda or _FORCE_TRITON_AR)
        and partial.numel() > 0
        and nb <= 16
        and (query.ndim == 1 or query.shape[0] == 3)
        and len({b.dtype for b in normed_blocks}) <= 1
    ):
        out = _TritonBlockAttnRes.apply(query, partial, eps, *normed_blocks)
        return out[0] if query.ndim == 1 else out.unbind(0)
    return _block_attn_res_general(normed_blocks, partial, query, eps)


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    """Exact ordered-accumulator cross-pass message AttnRes (adapted from sr-55/inkling-message-mix #0c3e47b)."""
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out.add_(probs[:, :, k:k + 1] * states[k].float().unsqueeze(1))
    return out.to(prev_hidden.dtype).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def message_attn_res_probs(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    """Computes `[N, L_loop, Q_num, K]` depth probs once (~12 MB) without materializing `[N, L*4, D]` (11+ GB)."""
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1).view(-1, L_loop, Q_num, len(states))
    return states, probs


def _materialize_layer_msgs(states: list[torch.Tensor], probs_li: torch.Tensor, out_dtype: torch.dtype):
    """Materializes the 4 cross-pass messages for one loop layer (bit-identical to `message_attn_res_all`)."""
    out = probs_li[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out.add_(probs_li[:, :, k:k + 1] * states[k].float().unsqueeze(1))
    return out.to(out_dtype).permute(1, 0, 2).unbind(0)


def _run_loop_blk_with_msg_probs(blk, hidden_states, normed_blocks, prev_states, probs_li, meta):
    msgs_i = _materialize_layer_msgs(prev_states, probs_li, hidden_states.dtype)
    return blk(hidden_states, normed_blocks, msgs_i, meta)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    dt = m.dtype
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_MSG_GATE = _msg_gate_fn


class MessageGate(nn.Module):
    def __init__(self, hidden: int, gate_rank: int, eps: float):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * hidden, gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(gate_rank, hidden, bias=False)
        self.message_gate_proj = nn.Linear(gate_rank, hidden, bias=False)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return _MSG_GATE(
            h, m, self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight, self.eps
        )


# ------------------------------------------------------------------------------------------ Block pre/post & Decoder
def _sliding_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    wv: torch.Tensor,
    v_static_w: torch.Tensor,
    v_wproj: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    act_is_bf16: bool,
):
    dt = torch.bfloat16 if act_is_bf16 else torch.float32
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(dt)
    gate = F.linear(h, wg.to(dt)).float()
    up = F.linear(h, wu.to(dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv


def reset_compiled_blocks():
    """Restores eager stage references and clears TorchDynamo cache cleanly between K-member trainings."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    try:
        torch._dynamo.reset()
    except Exception:
        pass


def compile_blocks(**kw):
    """Compile all fixed-shape dense stages (Triton attention & Triton Block AttnRes run directly)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    try:
        torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
    except Exception:
        pass
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


@contextlib.contextmanager
def eager_blocks():
    """Temporarily swaps compiled fixed-shape stages to eager for variable-length eval without Dynamo recompiles."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    saved = (_SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE)
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    try:
        yield
    finally:
        _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE = saved


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % 6 != 0)
        self.is_loop_layer = (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.drop_mlp = 0.0

        if layer_idx > 0:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))

        if self.is_sliding:
            self.input_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.q_input_layernorm = nn.Parameter(torch.ones(D))
            self.k_input_layernorm = nn.Parameter(torch.ones(D))
            self.v_input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))

        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.q_scale = nn.Parameter(torch.ones(H * hd))
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        if self.is_sliding:
            self.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
        else:
            self.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
            self.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.sink_proj = nn.Linear(D, H, bias=False)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], messages, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else _block_attn_res(
                normed_blocks, hidden_states, self.attn_res_query, self.eps
            )
            if messages is None:
                q_in = k_in = v_in = rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                qm, km, vm, mm = messages
                q_in = rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                k_in = rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                v_in = rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _block_attn_res(normed_blocks, hidden_states, self.attn_res_query, self.eps)
            if messages is not None:
                qm, km, vm, mm = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )

        if _HAS_TRITON and q.is_cuda and self.d_rel >= 16 and self.hd >= 16:
            attn_out = _InklingTritonAttn.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        else:
            attn_out = inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )

        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3,
        )
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = _block_attn_res(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        m_f32 = _MLP_POST(
            m_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
            dtype == torch.bfloat16,
        )
        if self.training and self.drop_mlp > 0.0:
            m_f32 = F.dropout(m_f32, p=self.drop_mlp, training=True)
        return (residual + m_f32).to(dtype), normed_br


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(c)
        assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1
        D = self.c["hidden"]
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)

        # Training-only detached-head TF-MTP-2 (stripped at save -> zero inference cost)
        self.use_mtp2 = bool(self.c.get("use_mtp2", False))
        if self.use_mtp2:
            self.mtp2_proj = nn.Linear(D, D, bias=False)
            self.mtp2_norm = nn.Parameter(torch.ones(D))
        else:
            self.mtp2_proj = None
            self.register_parameter("mtp2_norm", None)

        # Compile-away SurfaceEmbedding index table (folded into embed.weight at save -> zero inference cost)
        self.register_buffer("surface_rows", None, persistent=False)

        # Cooldown-annealed dropout rates (outside compiled kernels -> zero recompiles)
        self.drop_emb = 0.0
        self.drop_head = 0.0

    def set_dropout(self, drop_emb: float = 0.0, drop_mlp: float = 0.0, drop_head: float = 0.0):
        self.drop_emb = float(drop_emb)
        self.drop_head = float(drop_head)
        for blk in self.layers:
            blk.drop_mlp = float(drop_mlp)

    def attach_surface_rows(self, tok):
        """Attaches compile-away lexical surface_rows table (zero extra params)."""
        if not self.c.get("use_surface_emb", False) or not isinstance(tok, CopyTikTok):
            self.surface_rows = None
            return
        _, _, canon_lut, _ = build_transducer_conjugate_tables(tok, self.c["vocab"])
        rows = LEX.surface_rows(tok.pb[:self.c["vocab"]], canon_lut, specials=tok.special_tokens.values())
        self.surface_rows = rows.to(self.embed.weight.device)

    @torch.no_grad()
    def fold_surface_rows(self):
        """Materializes shared SurfaceEmbedding channels into `embed.weight` permanently (zero scoring cost)."""
        if self.surface_rows is None:
            return
        rows = self.surface_rows.to(self.embed.weight.device)
        w = self.embed.weight.data
        d = w.shape[1]
        c1 = d // 2
        c2 = (3 * d) // 4
        c3 = (7 * d) // 8
        w[:, c1:c2].copy_(w[rows[:, 0], c1:c2])
        w[:, c2:c3].copy_(w[rows[:, 1], c2:c3])
        w[:, c3:].copy_(w[rows[:, 2], c3:])
        self.surface_rows = None
        self.c["use_surface_emb"] = False

    def export_inference_state_dict(self):
        """Returns clean FP32/BF16 inference state_dict with SurfaceEmbedding folded and training-only MTP stripped."""
        sd = {}
        rows = self.surface_rows
        for k, v in self.state_dict().items():
            if k.startswith("mtp2_") or k == "surface_rows":
                continue
            t = v.detach().clone()
            if k == "embed.weight" and rows is not None:
                r = rows.to(t.device)
                d = t.shape[1]
                c1, c2, c3 = d // 2, (3 * d) // 4, (7 * d) // 8
                t[:, c1:c2].copy_(t[r[:, 0], c1:c2])
                t[:, c2:c3].copy_(t[r[:, 1], c2:c3])
                t[:, c3:].copy_(t[r[:, 2], c3:])
            sd[k] = t
        return sd

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        self.message_queries.zero_()

        if self.mtp2_proj is not None:
            self.mtp2_proj.weight.copy_(tn(self.mtp2_proj.weight.shape) / math.sqrt(D))
            self.mtp2_norm.fill_(1.0)

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.is_sliding:
                blk.input_layernorm.fill_(1.0)
                blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
                blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
            else:
                blk.q_input_layernorm.fill_(1.0)
                blk.k_input_layernorm.fill_(1.0)
                blk.v_input_layernorm.fill_(1.0)
                blk.k_sconv_static.zero_()
                blk.v_sconv_static.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        mtp = sum(p.numel() for n, p in self.named_parameters() if n.startswith("mtp2_"))
        non_emb = total - emb - head - mtp
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        msg_gate_params = sum(
            p.numel()
            for blk in self.layers[loop_s:loop_e]
            for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
            for p in g.parameters()
        )
        logical_non_emb = (
            (non_emb - msg_gate_params - self.message_queries.numel())
            + max(0, n_passes - 1) * (loop_layer_params + self.message_queries.numel())
        )
        return dict(
            total_params=total,
            inference_params=total - mtp,
            embed_params=emb,
            lm_head_params=head,
            mtp_params=mtp,
            non_embed_params=non_emb,
            logical_non_embed_params=logical_non_emb,
        )

    def mtp2_hidden(self, h: torch.Tensor) -> torch.Tensor:
        """Projects final hidden state `h` -> `t+2` prediction hidden state (training-only detached head)."""
        assert self.mtp2_proj is not None
        dt = h.dtype
        z = F.linear(h, self.mtp2_proj.weight.to(dt))
        return rms_norm_f32(h.float() + z.float(), self.mtp2_norm, self.c["eps"]).to(dt)

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int | None = None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (CUDA) or fp32 (CPU)."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        act_dtype = torch.bfloat16 if ids.is_cuda else torch.float32
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        if self.surface_rows is not None:
            emb_raw = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            emb_raw = self.embed(ids)
        hidden_states = rms_norm(emb_raw, self.embed_norm, eps).to(act_dtype)
        if self.training and self.drop_emb > 0.0:
            hidden_states = F.dropout(hidden_states, p=self.drop_emb, training=True)

        normed_blocks: list[torch.Tensor] = []
        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
        grad_on = torch.is_grad_enabled()
        use_ckpt_loop = grad_on and bool(self.c.get("checkpoint_loop", True))
        use_ckpt_all = grad_on and bool(self.c.get("checkpoint_all", False))

        # Prelude layers
        for blk in self.layers[:loop_start]:
            if use_ckpt_all:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)

        # Pass 1 over looped core layers
        for blk in self.layers[loop_start:loop_end]:
            if use_ckpt_loop or use_ckpt_all:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        # Subsequent passes over looped core with per-layer cross-pass message materialization
        for _ in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            prev_states, msg_probs = message_attn_res_probs(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                p_li = msg_probs[:, li]
                if use_ckpt_loop or use_ckpt_all:
                    new_h, nbr = grad_ckpt(
                        _run_loop_blk_with_msg_probs, blk, hidden_states, normed_blocks,
                        prev_states, p_li, meta, use_reentrant=False,
                    )
                else:
                    msgs_i = _materialize_layer_msgs(prev_states, p_li, hidden_states.dtype)
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        # Post-loop coda layers
        for blk in self.layers[loop_end:]:
            if use_ckpt_all:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = _block_attn_res(normed_blocks, hidden_states, self.final_input_query, eps)
        out = rms_norm_f32(final_h, self.norm, eps).to(act_dtype)
        if self.training and self.drop_head > 0.0:
            out = F.dropout(out, p=self.drop_head, training=True)
        return out


# --------------------------------------------------------------------------------------------- Spec 8.2 Interface
class _M:
    """Strictly causal, strictly stateless Spec 8.2 model wrapper (single model or K-member linear/PoE hybrid ensemble)."""

    def __init__(
        self,
        models: list[Inkling2Mini],
        weights: list[float],
        tok: CopyTikTok,
        device: torch.device,
        context: int,
        beta_geo: float = 0.0,
    ):
        self.models = models
        w_sum = sum(weights)
        self.weights = [float(w) / w_sum for w in weights]
        self.beta_geo = min(max(float(beta_geo), 0.0), 1.0)
        self.tok = tok
        self.device = torch.device(device)
        # Training windows start anywhere in a session without a prepended BOS (window 0 begins with
        # the text's natural <|begin_of_text|>). Matching Inkling-2-Mini & starter references avoids
        # injecting an out-of-distribution BOS into mid-session windows k >= 1.
        self.bos_id = None
        self.eos_id = int(tok.eos_id)
        self.context = int(context)

    def eval(self):
        for m in self.models:
            m.eval()
        return self

    def tokenize(self, text: str) -> list[int]:
        return self.tok.encode(text)

    def detokenize(self, tokens) -> str:
        return self.tok.decode(tokens)

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        return self.tok.token_offsets(text)

    @torch.no_grad()
    def logits(self, tokens) -> torch.Tensor:
        ids = torch.as_tensor(tokens, dtype=torch.long, device=self.device)
        was_1d = ids.ndim == 1
        if was_1d:
            ids = ids.unsqueeze(0)
        assert ids.ndim == 2, f"Expected 1D or 2D token tensor, got shape {tuple(ids.shape)}"
        B, T = int(ids.shape[0]), int(ids.shape[1])
        assert T <= self.context, f"Sequence length {T} exceeds context {self.context}"
        V = int(self.models[0].c["vocab"])
        if B == 0 or T == 0:
            out = torch.empty((B, T, V), dtype=torch.float32, device=self.device)
            return out.squeeze(0) if was_1d else out

        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        flat_ids = ids.reshape(-1)
        N = B * T
        chunk = 4096

        if len(self.models) == 1:
            m = self.models[0]
            h = m.hidden(flat_ids, cu, mx)
            W = m.lm_head.weight.to(h.dtype)
            out = torch.empty((N, V), dtype=torch.float32, device=self.device)
            for i in range(0, N, chunk):
                out[i:i + chunk] = F.linear(h[i:i + chunk], W).float()
            out = out.view(B, T, V)
            return out.squeeze(0) if was_1d else out

        # K-member hybrid linear + geometric (PoE) log-probability mixture in chunked FP32
        # (strictly causal, strictly stateless, 0 extra forward passes)
        hs = [m.hidden(flat_ids, cu, mx) for m in self.models]
        ws = [m.lm_head.weight.to(hs[idx].dtype) for idx, m in enumerate(self.models)]
        log_ws = [math.log(max(w, 1e-12)) for w in self.weights]
        use_lin = self.beta_geo < 1.0 - 1e-6
        use_geo = self.beta_geo > 1e-6
        log_1mb = math.log(max(1.0 - self.beta_geo, 1e-12)) if (use_lin and use_geo) else 0.0
        log_b = math.log(max(self.beta_geo, 1e-12)) if (use_lin and use_geo) else 0.0
        out = torch.empty((N, V), dtype=torch.float32, device=self.device)
        for i in range(0, N, chunk):
            j = min(N, i + chunk)
            acc_lin = None
            acc_geo = None
            for idx in range(len(self.models)):
                w_k = self.weights[idx]
                if w_k <= 0.0:
                    continue
                lp = F.log_softmax(F.linear(hs[idx][i:j], ws[idx]).float(), dim=-1)
                if use_lin:
                    lp_w = lp + log_ws[idx]
                    acc_lin = lp_w if acc_lin is None else torch.logaddexp(acc_lin, lp_w)
                if use_geo:
                    lp_g = lp * w_k
                    acc_geo = lp_g if acc_geo is None else (acc_geo + lp_g)
            if not use_geo:
                out[i:j] = acc_lin
            elif not use_lin:
                out[i:j] = F.log_softmax(acc_geo, dim=-1)
            else:
                lp_geo = F.log_softmax(acc_geo, dim=-1)
                out[i:j] = torch.logaddexp(acc_lin + log_1mb, lp_geo + log_b)
        out = out.view(B, T, V)
        return out.squeeze(0) if was_1d else out


@torch.no_grad()
def _precast_eval_weights_bf16(m: Inkling2Mini):
    """Pre-casts weights that are unconditionally cast `.to(bf16)` during CUDA eval (bit-identical, zero cast overhead)."""
    m.lm_head.weight.data = m.lm_head.weight.data.to(torch.bfloat16)
    for blk in m.layers:
        for attr in (
            "q_proj", "k_proj", "v_proj", "k_sconv_proj", "v_sconv_proj",
            "o_gate_proj", "o_proj", "sink_proj", "rel_linear", "rel_proj",
            "gate_proj", "up_proj", "down_proj",
        ):
            mod = getattr(blk, attr, None)
            if mod is not None:
                mod.weight.data = mod.weight.data.to(torch.bfloat16)
        if blk.is_loop_layer:
            for gattr in ("q_msg_gate", "k_msg_gate", "v_msg_gate", "mlp_msg_gate"):
                gmod = getattr(blk, gattr, None)
                if gmod is not None:
                    gmod.down_proj.weight.data = gmod.down_proj.weight.data.to(torch.bfloat16)


def _load_single_member(cfg_path: str, w_path: str, device: torch.device) -> Inkling2Mini:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg = dict(CONFIG, **cfg)
    cfg["use_mtp2"] = False
    cfg["use_surface_emb"] = False
    m = Inkling2Mini(cfg)
    sd = torch.load(w_path, map_location="cpu", weights_only=True)
    # Strip any legacy training-only keys gracefully
    sd = {k: v for k, v in sd.items() if not k.startswith("mtp2_") and k != "surface_rows"}
    m.load_state_dict(sd, strict=True)
    m.to(device=device, dtype=torch.float32)
    if device.type == "cuda":
        _precast_eval_weights_bf16(m)
    m.eval()
    return m


def load(out_dir: str, device="cuda"):
    """Spec 8.2 loader: returns `_M` ready for `nanotb.score`."""
    dev = torch.device(device)
    tok = CopyTikTok.load(os.path.join(out_dir, "copy_tiktok.json"))

    ens_path = os.path.join(out_dir, "models.json")
    if os.path.isfile(ens_path):
        with open(ens_path, "r", encoding="utf-8") as f:
            spec = json.load(f)
        models, weights = [], []
        ctx = int(spec.get("context", 32768))
        for item in spec["members"]:
            m = _load_single_member(
                os.path.join(out_dir, item["config"]),
                os.path.join(out_dir, item["weights"]),
                dev,
            )
            models.append(m)
            weights.append(float(item.get("weight", 1.0)))
        beta_geo = float(spec.get("beta_geo", 0.0))
        return _M(models, weights, tok, dev, ctx, beta_geo=beta_geo)

    cfg_path = os.path.join(out_dir, "config.json")
    w_path = os.path.join(out_dir, "weights.pt")
    m = _load_single_member(cfg_path, w_path, dev)
    return _M([m], [1.0], tok, dev, int(m.c.get("seq_len", 32768)))
