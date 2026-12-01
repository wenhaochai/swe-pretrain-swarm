"""sr-68/exp04 Group C Flagship: Cross-Family Pure-Trunk K=2 Ensemble
  - Member A: Inkling-2-D1280-VESmear (12L / 24 logical visits, Pass-Cached Lexical Value Embeddings,
              <eos>-isolated Bigram Smear, Group D fused Triton AttnRes + SSA-fixed NUM_WARPS=8 Fused Attn +
              ordered MessageAttnRes + linear DocMeta + direct BF16 score_head)
  - Member B: Deep-24L Gated-Qwen3-KVsconv-D1280 (unlooped 24L, 3:1 SWA-2048:Full-32K native Hopper FA3,
              RoPE-500K, QK-RMSNorm, <eos>-isolated 4-tap K/V short convs, identity-init per-head sigmoid
              attention output gate, Layer-0 ResFormer value residual, CompleteP depth scaling, Bigram Smear)
  - Inference: Pure static causal LM (ZERO copy/pointer/TTT), strictly stateless & causal across windows,
               exact chunked probability-space mixing `logaddexp(log_w + log_softmax(z_A/T_A), log_1mw + log_softmax(z_B/T_B))`.

Spec 8.2 interface: load(out_dir, device) -> M with tokenize / detokenize / bos_id / context / logits.
"""
import base64
import inspect
import json
import math
import os
import re
import time
import numpy as np
import lexical as LEX

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

try:
    import inkling_attnres as _IAR
    _HAS_IAR = True
except ImportError:
    _IAR = None
    _HAS_IAR = False

try:
    import inkling_attn_fused as _IAF
    _HAS_IAF = True
except ImportError:
    _IAF = None
    _HAS_IAF = False

_USE_FUSED_INKLING_ATTN = _HAS_IAF and _HAS_TRITON
_FA3_CAPS = {}


LINE_INDENT_ISO_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,7}\t|'
    r'(?:\\\\[nrt])+|(?:\\[nrt])+|'
    r' ?(?:\\\\["\'\\])+| ?(?:\\["\'\\])+|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r' ?_?\p{L}[_\p{L}\p{N}]{0,31}|\p{N}{1,3}|'
    r'[\r\n]+| {2,}|\t+| ?[^\s\\\p{L}\p{N}"\'\{\}\[\]]+|["\'\{\}\[\]\\]+|\s+'
)
ISO_HOMO_COPY_BPE_PAT = LINE_INDENT_ISO_BPE_PAT
HOMO_COPY_BPE_PAT = LINE_INDENT_ISO_BPE_PAT
COPY_BPE_PAT = LINE_INDENT_ISO_BPE_PAT

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
    "<root>/marin_store_big/nanotb_public/dev/tokenizer/tokenizer.json",
    "<root>/marin_store_big/nanotb/tokenizer/tokenizer.json",
    "<root>/marin_store_big/synth_analysis/<private>/tokenizer/tokenizer.json",
)


test_time_adaptation = False
BOS_ID, EOS_ID = 2, 3

CONFIG = dict(
    arch="inkling2",
    vocab=32768,
    bos_id=2,
    eos_id=3,
    hidden=1280,
    layers=12,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    n_layers_per_attn_res_block=3,
    heads=15,
    kv_heads=5,
    head_dim=64,
    qk_l2_clip_threshold=16.0,     # 2 * sqrt(head_dim)
    d_rel=16,
    rel_extent=1024,
    rel_l2_clip_threshold=8.0,     # 2 * sqrt(d_rel)
    sliding_window_size=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    loop_gate_rank=32,
    inter=3072,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    use_ve=True,
    use_smear=True,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=True,
    checkpoint_all=False,
)

QWEN_KV_CONFIG = dict(
    arch="qwen3_kvsconv",
    vocab=32768,
    bos_id=2,
    eos_id=3,
    hidden=1280,
    inter=3584,
    layers=24,
    heads=20,
    kv_heads=10,
    head_dim=64,
    rope_theta=500000.0,
    sliding_window_size=2048,
    global_every=4,                # layers 3, 7, 11, 15, 19, 23 are Full-32K global (6 global, 18 SWA-2048)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    use_kv_sconv=True,
    use_attn_gate=True,
    use_v_res=True,
    use_smear=True,
    eps=1e-5,
    seq_len=32768,
    checkpoint_layers=False,
)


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
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] (CPU or GPU) -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and after EOS)."""
    B, T = ids_2d.shape
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """sr-54/inkling-docmeta: linear O(N) doc bounds via single repeat_interleave with zero host sync."""
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    both = torch.stack((cu_seqlens[:-1], cu_seqlens[1:]), dim=-1)
    bounds = torch.repeat_interleave(both, lengths, dim=0, output_size=n_tokens)
    doc_start, doc_end = (v.contiguous() for v in bounds.unbind(1))
    doc_pos = torch.arange(n_tokens, dtype=torch.int32, device=doc_start.device) - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (doc_pos[1:] >= 1).float().unsqueeze(-1) if n_tokens > 1 else doc_start.new_zeros((0, 1), dtype=torch.float32)
    same2 = (doc_pos[2:] >= 2).float().unsqueeze(-1) if n_tokens > 2 else doc_start.new_zeros((0, 1), dtype=torch.float32)
    same3 = (doc_pos[3:] >= 3).float().unsqueeze(-1) if n_tokens > 3 else doc_start.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


def apply_input_smear(
    x0_raw: torch.Tensor,
    same1: torch.Tensor,
    w_proj: torch.Tensor,
    b_proj: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Strictly causal & <eos>-isolated 1-token bigram input smear (/opt/start/arch/README.md #6)."""
    if x0_raw.shape[0] <= 1:
        return x0_raw
    g = torch.sigmoid(F.linear(x0_raw[:, :32].float(), w_proj.float(), b_proj.float())) * scale.float()
    shifted = F.pad(x0_raw[:-1].float() * same1, (0, 0, 1, 0))
    return (x0_raw.float() + g * shifted).to(x0_raw.dtype)


# --------------------------------------------------------------------------------------------- causal short convs
def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap causal depthwise conv + scaled residual `(conv(x) + x) / sqrt(5)`, isolated at document boundaries.
    x: [N, C], w3: [4, 1, C] where w3[lag] weights token `t - lag` (lag 0 is current token)."""
    xf = x.float()
    wf = w3.squeeze(1).float()   # [4, C]
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y1 = F.pad(xf[:-1] * same1, (0, 0, 1, 0))
        y = y + y1 * wf[1]
    if xf.shape[0] > 2:
        y2 = F.pad(xf[:-2] * same2, (0, 0, 2, 0))
        y = y + y2 * wf[2]
    if xf.shape[0] > 3:
        y3 = F.pad(xf[:-3] * same3, (0, 0, 3, 0))
        y = y + y3 * wf[3]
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
    """4-tap dynamic causal short conv `(dyn_conv(x, dyn_in) + x) / sqrt(9)` for full-attention K/V, isolated per doc.
    x: [N, KV*hd], dyn_in: [N, D], static_w3: [4, 1, KV*hd], w_proj: [KV*4, D]."""
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    dyn_w = F.linear(dyn_in.to(torch.bfloat16), w_proj.to(torch.bfloat16)).float().view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)   # [1, KV, hd, 4]
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)           # [4, N, C]
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


# ----------------------------------------------------------------------- Triton attention (rel-pos bias + sinks + GQA)
if _HAS_TRITON:
    @triton.jit
    def _inkling_attn_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, REL_ptr, SINKS_ptr,
        DOC_START_ptr,
        OUT_ptr, LSE_ptr,
        stride_qn, stride_qh,
        stride_kn, stride_kh,
        stride_rn, stride_rh,
        stride_sn,
        N,
        sm_scale,
        H: tl.constexpr,
        GQA_GROUPS: tl.constexpr,
        HD: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GQA_GROUPS

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N

        ds_m = tl.load(DOC_START_ptr + offs_m, mask=mask_m, other=N)
        if IS_SLIDING:
            row_min = tl.where(mask_m, tl.maximum(ds_m, offs_m - (WINDOW - 1)), N)
            kv_start_tok = tl.min(row_min, axis=0)
        else:
            kv_start_tok = tl.min(ds_m, axis=0)
        kv_end_tok = tl.minimum(N, (pid_m + 1) * BLOCK_M)
        n_block_start = (kv_start_tok // BLOCK_N) * BLOCK_N

        q_ptrs = Q_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        s_ptrs = SINKS_ptr + offs_m.to(tl.int64) * stride_sn + pid_h
        m_i = tl.load(s_ptrs, mask=mask_m, other=0.0).to(tl.float32)
        l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HD], dtype=tl.float32)

        q_min_idx = pid_m * BLOCK_M
        for start_n in range(n_block_start, kv_end_tok, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < kv_end_tok

            k_ptrs = K_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            v_ptrs = V_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)

            if start_n + BLOCK_N > q_min_idx - REL_EXTENT + 1:
                in_rel = valid & (dist < REL_EXTENT)
                d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                r_ptrs = REL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + d_clamp
                rel_b = tl.load(r_ptrs, mask=in_rel, other=0.0).to(tl.float32)
                qk = qk + rel_b

            qk = tl.where(valid, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        lse = m_i + tl.log(l_i)
        out = acc / l_i[:, None]

        out_ptrs = OUT_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        lse_ptrs = LSE_ptr + offs_m.to(tl.int64) * stride_sn + pid_h
        tl.store(out_ptrs, out.to(q.dtype), mask=mask_m[:, None])
        tl.store(lse_ptrs, lse, mask=mask_m)

    @triton.jit
    def _inkling_attn_bwd_dq_drel_kernel(
        Q_ptr, K_ptr, V_ptr, REL_ptr, DO_ptr, LSE_ptr, DELTA_ptr,
        DOC_START_ptr,
        DQ_ptr, DREL_ptr,
        stride_qn, stride_qh,
        stride_kn, stride_kh,
        stride_rn, stride_rh,
        stride_sn,
        N,
        sm_scale,
        GQA_GROUPS: tl.constexpr,
        HD: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GQA_GROUPS

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N

        ds_m = tl.load(DOC_START_ptr + offs_m, mask=mask_m, other=N)
        if IS_SLIDING:
            row_min = tl.where(mask_m, tl.maximum(ds_m, offs_m - (WINDOW - 1)), N)
            kv_start_tok = tl.min(row_min, axis=0)
        else:
            kv_start_tok = tl.min(ds_m, axis=0)
        kv_end_tok = tl.minimum(N, (pid_m + 1) * BLOCK_M)
        n_block_start = (kv_start_tok // BLOCK_N) * BLOCK_N

        q_ptrs = Q_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        do_ptrs = DO_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)

        lse_m = tl.load(LSE_ptr + offs_m.to(tl.int64) * stride_sn + pid_h, mask=mask_m, other=0.0)
        delta_m = tl.load(DELTA_ptr + offs_m.to(tl.int64) * stride_sn + pid_h, mask=mask_m, other=0.0)
        dq_acc = tl.zeros([BLOCK_M, HD], dtype=tl.float32)

        q_min_idx = pid_m * BLOCK_M
        for start_n in range(n_block_start, kv_end_tok, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < kv_end_tok

            k_ptrs = K_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            v_ptrs = V_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)

            has_rel = start_n + BLOCK_N > q_min_idx - REL_EXTENT + 1
            if has_rel:
                in_rel = valid & (dist < REL_EXTENT)
                d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                r_ptrs = REL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + d_clamp
                rel_b = tl.load(r_ptrs, mask=in_rel, other=0.0).to(tl.float32)
                qk = qk + rel_b

            p = tl.where(valid, tl.exp(qk - lse_m[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta_m[:, None])

            if has_rel:
                in_rel = valid & (dist < REL_EXTENT)
                d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                dr_ptrs = DREL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + d_clamp
                tl.store(dr_ptrs, ds, mask=in_rel)

            dq_acc += tl.dot(ds.to(k.dtype), k)

        dq_ptrs = DQ_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        tl.store(dq_ptrs, (dq_acc * sm_scale).to(q.dtype), mask=mask_m[:, None])

    @triton.jit
    def _inkling_attn_bwd_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, REL_ptr, DO_ptr, LSE_ptr, DELTA_ptr,
        DOC_END_ptr,
        DK_ptr, DV_ptr,
        stride_qn, stride_qh,
        stride_kn, stride_kh,
        stride_rn, stride_rh,
        stride_sn,
        N,
        sm_scale,
        GQA_GROUPS: tl.constexpr,
        HD: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HD)
        mask_n = offs_n < N

        de_n = tl.load(DOC_END_ptr + offs_n, mask=mask_n, other=0)
        if IS_SLIDING:
            row_max = tl.where(mask_n, tl.minimum(de_n, offs_n + WINDOW), 0)
            q_end_tok = tl.max(row_max, axis=0)
        else:
            q_end_tok = tl.max(de_n, axis=0)
        q_end_tok = tl.minimum(N, q_end_tok)
        m_block_start = pid_n * BLOCK_N

        k_ptrs = K_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        v_ptrs = V_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

        dk_acc = tl.zeros([BLOCK_N, HD], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, HD], dtype=tl.float32)

        k_max_idx = (pid_n + 1) * BLOCK_N - 1
        for start_m in range(m_block_start, q_end_tok, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < q_end_tok
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] < de_n[None, :]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            has_rel = start_m < k_max_idx + REL_EXTENT

            for g in range(0, GQA_GROUPS):
                h = pid_kv * GQA_GROUPS + g
                q_ptrs = Q_ptr + offs_m[:, None].to(tl.int64) * stride_qn + h * stride_qh + offs_d[None, :]
                do_ptrs = DO_ptr + offs_m[:, None].to(tl.int64) * stride_qn + h * stride_qh + offs_d[None, :]
                q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
                do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)
                lse_m = tl.load(LSE_ptr + offs_m.to(tl.int64) * stride_sn + h, mask=mask_m, other=0.0)
                delta_m = tl.load(DELTA_ptr + offs_m.to(tl.int64) * stride_sn + h, mask=mask_m, other=0.0)

                qk = tl.dot(q, tl.trans(k)) * sm_scale
                if has_rel:
                    in_rel = valid & (dist < REL_EXTENT)
                    d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                    r_ptrs = REL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + h * stride_rh + d_clamp
                    rel_b = tl.load(r_ptrs, mask=in_rel, other=0.0).to(tl.float32)
                    qk = qk + rel_b

                p = tl.where(valid, tl.exp(qk - lse_m[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta_m[:, None])

                dv_acc += tl.dot(tl.trans(p.to(do.dtype)), do)
                dk_acc += tl.dot(tl.trans(ds.to(q.dtype)), q)

        dk_ptrs = DK_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        dv_ptrs = DV_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        tl.store(dk_ptrs, (dk_acc * sm_scale).to(k.dtype), mask=mask_n[:, None])
        tl.store(dv_ptrs, dv_acc.to(v.dtype), mask=mask_n[:, None])


class _InklingTritonAttn(torch.autograd.Function):
    """Fused Triton attention with GQA, per-document bounds, sliding/full masking, relative position bias (recomputed
    from `rel_states @ rel_proj.T` in backward to save ~19 GB VRAM across 24 visits), and per-token attention sinks."""

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int, rel_ext: int):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        sinks_f = sinks.float().contiguous()
        rel_logits = F.linear(rel_states.to(q.dtype), rel_proj_w.to(q.dtype)).contiguous()   # [N, H, rel_ext]

        N, H, HD = q.shape
        KV = k.shape[1]
        gqa_groups = H // KV
        sm_scale = HD ** -0.5

        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        BLOCK_M, BLOCK_N = 64, 64
        grid = (triton.cdiv(N, BLOCK_M), H)
        _inkling_attn_fwd_kernel[grid](
            q, k, v, rel_logits, sinks_f,
            doc_start,
            out, lse,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            rel_logits.stride(0), rel_logits.stride(1),
            sinks_f.stride(0),
            N,
            sm_scale,
            H=H, GQA_GROUPS=gqa_groups, HD=HD,
            REL_EXTENT=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=8, num_stages=2,
        )
        del rel_logits
        ctx.save_for_backward(q, k, v, rel_states, rel_proj_w, sinks_f, out, lse, doc_start, doc_end)
        ctx.is_sliding = is_sliding
        ctx.window = window
        ctx.rel_ext = rel_ext
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, rel_states, rel_proj_w, sinks_f, out, lse, doc_start, doc_end = ctx.saved_tensors
        N, H, HD = q.shape
        KV = k.shape[1]
        gqa_groups = H // KV
        sm_scale = HD ** -0.5
        do = dout.to(q.dtype).contiguous()

        delta = (do.float() * out.float()).sum(dim=-1).contiguous()
        dsinks = (-torch.exp(sinks_f - lse) * delta).to(sinks_f.dtype)

        rel_logits = F.linear(rel_states.to(q.dtype), rel_proj_w.to(q.dtype)).contiguous()
        d_rel_logits = torch.zeros((N, H, ctx.rel_ext), dtype=torch.float32, device=q.device)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)

        BLOCK_M, BLOCK_N = 64, 64
        _inkling_attn_bwd_dq_drel_kernel[(triton.cdiv(N, BLOCK_M), H)](
            q, k, v, rel_logits, do, lse, delta,
            doc_start,
            dq, d_rel_logits,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            rel_logits.stride(0), rel_logits.stride(1),
            lse.stride(0),
            N,
            sm_scale,
            GQA_GROUPS=gqa_groups, HD=HD,
            REL_EXTENT=ctx.rel_ext, WINDOW=ctx.window, IS_SLIDING=ctx.is_sliding,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=8, num_stages=2,
        )
        BLOCK_M_DKV, BLOCK_N_DKV = 32, 64
        _inkling_attn_bwd_dkv_kernel[(triton.cdiv(N, BLOCK_N_DKV), KV)](
            q, k, v, rel_logits, do, lse, delta,
            doc_end,
            dk, dv,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            rel_logits.stride(0), rel_logits.stride(1),
            lse.stride(0),
            N,
            sm_scale,
            GQA_GROUPS=gqa_groups, HD=HD,
            REL_EXTENT=ctx.rel_ext, WINDOW=ctx.window, IS_SLIDING=ctx.is_sliding,
            BLOCK_M=BLOCK_M_DKV, BLOCK_N=BLOCK_N_DKV,
            num_warps=8, num_stages=2,
        )
        del rel_logits
        d_rel_states = (d_rel_logits @ rel_proj_w.float()).to(rel_states.dtype)
        d_rel_proj_w = (d_rel_logits.reshape(-1, ctx.rel_ext).t() @ rel_states.float().reshape(-1, rel_states.shape[-1])).to(rel_proj_w.dtype)
        del d_rel_logits
        return dq, dk, dv, d_rel_states, d_rel_proj_w, dsinks, None, None, None, None, None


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
    """Exact differentiable FP32 PyTorch reference matching `modeling_inkling2_loop.eager_attention_forward`."""
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_logits_all = F.linear(rel_states.float(), rel_proj_w.float())   # [N, H, rel_ext]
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


# ---------------------------------------------------------------------------- Block AttnRes & Cross-Pass Message Gate
def _block_attn_res_impl(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    """`Inkling2LoopBlockAttentionResidual` without materializing `[N, K, D]` FP32 stacks on every sublayer.
    `normed_blocks` holds already unweighted-RMSNormed completed block states (in bf16/f32)."""
    p_norm = unweighted_rms_norm_f32(partial, eps)
    D = p_norm.shape[-1]
    scale = D ** -0.5
    states = [*normed_blocks, p_norm]
    if query.ndim == 1:
        qf = query.float() * scale
        scores = torch.stack([(s.float() * qf).sum(dim=-1) for s in states], dim=-1)   # [N, K]
        probs = F.softmax(scores, dim=-1)
        out = probs[:, 0:1] * states[0].float()
        for k in range(1, len(states)):
            out = out + probs[:, k:k + 1] * states[k].float()
        return out
    q2 = query.squeeze(1).float() * scale   # [Q, D]
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)            # [N, Q, K]
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.unbind(1)


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    """sr-55/inkling-message-mix: ordered FP32 in-place accumulation on newly allocated output."""
    n, d = prev_hidden.shape
    layers, q_num, _ = queries.shape
    p = F.rms_norm(prev_hidden.float(), (d,), eps=eps)
    states = [*prev_normed_blocks, p]
    proj = queries.float().reshape(layers * q_num, d) * (d ** -0.5)
    scores = torch.stack([F.linear(s.float(), proj) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, :1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out.add_(probs[:, :, k:k + 1] * states[k].float().unsqueeze(1))
    return out.to(torch.bfloat16).permute(1, 0, 2).reshape(layers, q_num, n, d)


def _block_attn_res_dispatch(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    if _HAS_IAR and _HAS_TRITON and partial.is_cuda:
        return _IAR.block_attn_res(normed_blocks, partial, query, eps)
    return _block_attn_res_impl(normed_blocks, partial, query, eps)


def autotune_inkling_attn(device: torch.device, N: int = 32768, H: int = 15, KV: int = 5, hd: int = 64,
                          d_rel: int = 16, rel_ext: int = 1024, window: int = 1024) -> dict:
    """Step-0 live CUDA fwd+bwd micro-benchmark choosing the fastest verified Inkling Triton kernel."""
    global _USE_FUSED_INKLING_ATTN
    if not (_HAS_TRITON and device.type == "cuda"):
        _USE_FUSED_INKLING_ATTN = False
        return {"selected": "ref_cpu"}
    if not _HAS_IAF:
        _USE_FUSED_INKLING_ATTN = False
        return {"selected": "stock_triton"}

    def _bench(fn, is_sliding: bool):
        q = torch.randn(N, H, hd, device=device, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(N, KV, hd, device=device, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(N, KV, hd, device=device, dtype=torch.bfloat16, requires_grad=True)
        r = torch.randn(N, H, d_rel, device=device, dtype=torch.bfloat16, requires_grad=True)
        P = torch.randn(rel_ext, d_rel, device=device, dtype=torch.float32, requires_grad=True)
        s = torch.randn(N, H, device=device, dtype=torch.float32, requires_grad=True)
        ds = torch.zeros(N, device=device, dtype=torch.int32)
        de = torch.full((N,), N, device=device, dtype=torch.int32)
        dout = torch.randn_like(q)
        # Warmup
        o = fn(q, k, v, r, P, s, ds, de, is_sliding, window, rel_ext)
        o.backward(dout)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        iters = 3
        for _ in range(iters):
            for x in (q, k, v, r, P, s):
                x.grad = None
            o = fn(q, k, v, r, P, s, ds, de, is_sliding, window, rel_ext)
            o.backward(dout)
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0 / iters

    try:
        # 5:1 sliding:full weighted layer cost
        t_fused = 5.0 * _bench(_IAF.inkling_attn_fused, True) + _bench(_IAF.inkling_attn_fused, False)
        t_stock = 5.0 * _bench(_InklingTritonAttn.apply, True) + _bench(_InklingTritonAttn.apply, False)
        _USE_FUSED_INKLING_ATTN = (t_fused <= t_stock * 1.02)
        return {
            "selected": "fused_nw8" if _USE_FUSED_INKLING_ATTN else "stock_triton",
            "fused_6l_ms": round(t_fused, 2),
            "stock_6l_ms": round(t_stock, 2),
        }
    except Exception as exc:
        _USE_FUSED_INKLING_ATTN = False
        return {"selected": "stock_triton", "fallback_reason": str(exc)[:120]}


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(torch.bfloat16)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(torch.bfloat16)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(torch.bfloat16)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_BLOCK_AR = _block_attn_res_dispatch
_MSG_GATE = _msg_gate_fn


class MessageGate(nn.Module):
    """`Inkling2LoopMessageGate`: `(1 - tanh(W_forget(g))) * h + tanh(W_msg(g)) * m` with rank-`gate_rank` bottleneck."""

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
    ve_val: torch.Tensor | None = None,
    w_ve_g: torch.Tensor | None = None,
    b_ve_g: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    if ve_val is not None and w_ve_g is not None:
        g = torch.sigmoid(F.linear(v_in[:, :32].float(), w_ve_g.float(), b_ve_g.float()))
        v_raw = (
            (1.0 - g[:, :, None]) * v_raw.view(N, KV, hd).float()
            + g[:, :, None] * ve_val.view(N, KV, hd).float()
        ).reshape(N, KV * hd).to(v_in.dtype)
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(torch.bfloat16)).float()
    rel_raw = F.linear(q_in, wrel.to(torch.bfloat16)).view(N, H, d_rel)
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
    ve_val: torch.Tensor | None = None,
    w_ve_g: torch.Tensor | None = None,
    b_ve_g: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    if ve_val is not None and w_ve_g is not None:
        g = torch.sigmoid(F.linear(v_in[:, :32].float(), w_ve_g.float(), b_ve_g.float()))
        v_raw = (
            (1.0 - g[:, :, None]) * v_raw.view(N, KV, hd).float()
            + g[:, :, None] * ve_val.view(N, KV, hd).float()
        ).reshape(N, KV * hd).to(v_in.dtype)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(torch.bfloat16)).float()
    rel_raw = F.linear(q_in, wrel.to(torch.bfloat16)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(q_in.dtype)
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
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(torch.bfloat16)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(q_in.dtype)
    proj = F.linear(gated, wo.to(torch.bfloat16))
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
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.bfloat16)
    gate = F.linear(h, wg.to(torch.bfloat16)).float()
    up = F.linear(h, wu.to(torch.bfloat16)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(torch.bfloat16)
    out = F.linear(act, wd.to(torch.bfloat16))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; Triton attention runs directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


def uncompile_blocks():
    """Restore eager block helpers (prevents Inductor recompile storms on variable-length eval)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _QWEN_PRE, _QWEN_POST
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    _QWEN_PRE = _qwen_block_pre
    _QWEN_POST = _qwen_block_post


class eager_blocks:
    """Context manager: run variable-length eval eager while preserving compiled training graphs (sr-58/sr-59)."""

    def __enter__(self):
        global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _QWEN_PRE, _QWEN_POST
        self._saved = (_SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _QWEN_PRE, _QWEN_POST)
        uncompile_blocks()
        return self

    def __exit__(self, exc_type, exc, tb):
        global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _QWEN_PRE, _QWEN_POST
        _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _QWEN_PRE, _QWEN_POST = self._saved
        return False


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
        self._mlp_drop = 0.0
        self._drop_path = 0.0
        self.eps = c["eps"]
        self.use_ve = bool(c.get("use_ve", False))

        # Block Attention Residual queries (1-D or 3-D so Adam updates them from 0.0)
        if layer_idx > 0:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))

        # Pre-attention & pre-MLP RMSNorm weights
        if self.is_sliding:
            self.input_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.q_input_layernorm = nn.Parameter(torch.ones(D))
            self.k_input_layernorm = nn.Parameter(torch.ones(D))
            self.v_input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))

        # Attention projections & short causal convolutions (conv filter taps are 3-D -> Adam)
        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.q_scale = nn.Parameter(torch.ones(H * hd))
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        if self.use_ve:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            n_visits = int(c["loop_num_passes"]) if self.is_loop_layer else 1
            self.ve_gates = nn.ModuleList([nn.Linear(32, KV, bias=True) for _ in range(n_visits)])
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

        # Post-sublayer short causal convolutions (3-D -> Adam)
        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))

        # Dense Softcapped SwiGLU FFN (replacing SparseMoeBlock per protocol)
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        # Cross-pass message gates on looped core layers
        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        ve_val: torch.Tensor | None = None,
        pass_idx: int = 0,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.use_ve and ve_val is not None:
            vg = self.ve_gates[min(pass_idx, len(self.ve_gates) - 1)]
            w_ve_g, b_ve_g = vg.weight, vg.bias
        else:
            ve_val, w_ve_g, b_ve_g = None, None, None

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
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
                ve_val, w_ve_g, b_ve_g,
            )
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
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
                ve_val, w_ve_g, b_ve_g,
            )

        if _HAS_TRITON and q.is_cuda:
            if _USE_FUSED_INKLING_ATTN and _HAS_IAF:
                attn_out = _IAF.inkling_attn_fused(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                )
            else:
                attn_out = _InklingTritonAttn.apply(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                )
        else:
            attn_out = inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )

        a_f32 = _ATTN_POST(attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                           self.post_attn_sconv, same1, same2, same3)
        if self.training and self._drop_path > 0.0:
            kp = 1.0 - self._drop_path
            m_dp = torch.empty((a_f32.shape[0], 1), device=a_f32.device, dtype=a_f32.dtype).bernoulli_(kp) / kp
            a_f32 = a_f32 * m_dp
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        m_f32 = _MLP_POST(
            m_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
        )
        if self.training and self._mlp_drop > 0.0:
            m_f32 = F.dropout(m_f32, p=self._mlp_drop, training=True)
        if self.training and self._drop_path > 0.0:
            kp = 1.0 - self._drop_path
            m_dp = torch.empty((m_f32.shape[0], 1), device=m_f32.device, dtype=m_f32.dtype).bernoulli_(kp) / kp
            m_f32 = m_f32 * m_dp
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
        self.use_ve = bool(self.c.get("use_ve", False))
        self.use_smear = bool(self.c.get("use_smear", False))
        if self.use_smear:
            self.smear_proj = nn.Linear(32, 1, bias=True)
            self.smear_scale = nn.Parameter(torch.full((D,), 0.25))
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.register_buffer("surface_rows", None, persistent=False)
        self._emb_drop = 0.0

    def set_surface_rows(self, rows: torch.Tensor | None):
        if rows is None:
            self.surface_rows = None
        else:
            self.surface_rows = rows.to(device=self.embed.weight.device, dtype=torch.long)

    @torch.no_grad()
    def fold_surface_rows(self):
        if self.surface_rows is not None:
            V = self.embed.weight.shape[0]
            idx = torch.arange(V, device=self.embed.weight.device, dtype=torch.long)
            folded = LEX.surface_embed(idx, self.embed.weight.data, self.surface_rows)
            self.embed.weight.data.copy_(folded)
            self.surface_rows = None
            return True
        return False

    def set_dropout(self, p_emb: float = 0.0, p_mlp: float = 0.0, p_drop_path: float = 0.0):
        self._emb_drop = float(max(0.0, p_emb))
        pm = float(max(0.0, p_mlp))
        dp = float(max(0.0, p_drop_path))
        n_l = max(1, len(self.layers))
        for i, blk in enumerate(self.layers):
            blk._mlp_drop = pm
            blk._drop_path = dp * ((i + 1) / float(n_l))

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
        if self.use_smear:
            self.smear_proj.weight.zero_()
            self.smear_proj.bias.fill_(-3.0)
            self.smear_scale.fill_(0.25)

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
                    if m.bias is not None:
                        m.bias.zero_()
            if blk.use_ve:
                for vg in blk.ve_gates:
                    vg.weight.zero_()
                    vg.bias.fill_(-2.2)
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
        non_emb = total - emb - head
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
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int | None = None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        if self.surface_rows is not None:
            raw_emb = LEX.surface_embed(ids, self.embed.weight, self.surface_rows)
        else:
            raw_emb = self.embed(ids)
        x0_raw = rms_norm(raw_emb, self.embed_norm, eps).to(torch.bfloat16)
        if self.use_smear:
            hidden_states = apply_input_smear(x0_raw, same1, self.smear_proj.weight, self.smear_proj.bias, self.smear_scale)
        else:
            hidden_states = x0_raw
        if self.training and self._emb_drop > 0.0:
            hidden_states = F.dropout(hidden_states, p=self._emb_drop, training=True)
        normed_blocks: list[torch.Tensor] = []

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        use_ckpt_all = torch.is_grad_enabled() and self.c.get("checkpoint_all", False)
        # Prelude layers (executed once)
        for blk in self.layers[:loop_start]:
            ve_l = F.linear(x0_raw, blk.ve_proj.weight.to(x0_raw.dtype)) if blk.use_ve else None
            if use_ckpt_all:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, ve_l, 0, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_l, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and self.c.get("checkpoint_loop", True)

        # Pass-Cached Lexical Value Embeddings for the 6 looped core layers (computed ONCE for all 3 passes!)
        core_ve = [
            F.linear(x0_raw, blk.ve_proj.weight.to(x0_raw.dtype)) if blk.use_ve else None
            for blk in self.layers[loop_start:loop_end]
        ]

        # First pass over looped core layers
        for li, blk in enumerate(self.layers[loop_start:loop_end]):
            if use_ckpt:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, core_ve[li], 0, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, core_ve[li], 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        # Subsequent passes restart from prelude output and receive cross-pass messages from previous pass
        for p_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                if use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, core_ve[li], p_idx, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, core_ve[li], p_idx)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        # Post-loop layers (executed once)
        for blk in self.layers[loop_end:]:
            ve_l = F.linear(x0_raw, blk.ve_proj.weight.to(x0_raw.dtype)) if blk.use_ve else None
            if use_ckpt_all:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, ve_l, 0, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_l, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(torch.bfloat16)


# ------------------------------------------------------------------ Member B: Deep-24L Gated-Qwen3-KVsconv-D1280
def _probe_fa3(H: int, KV: int, hd: int):
    key = (int(H), int(KV), int(hd))
    if key in _FA3_CAPS:
        return _FA3_CAPS[key]
    try:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from kernels import get_kernel
        try:
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        except Exception:
            if "HF_HOME" not in os.environ:
                for cand in (
                    "<root>/cache/huggingface",
                    "/root/.cache/huggingface",
                    "/tmp/huggingface",
                ):
                    if os.path.isdir(cand):
                        os.environ["HF_HOME"] = cand
                        break
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        sig = inspect.signature(mod.flash_attn_varlen_func)
        has_win = "window_size" in sig.parameters
        dev = torch.device("cuda", torch.cuda.current_device())
        with torch.enable_grad():
            qp = torch.randn(128, H, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            kp = torch.randn(128, KV, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            vp = torch.randn(128, KV, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            cu = torch.tensor([0, 64, 128], device=dev, dtype=torch.int32)
            glob_ok, win_ok = False, False
            try:
                o = mod.flash_attn_varlen_func(qp, kp, vp, cu, cu, 64, 64, causal=True)
                o = o[0] if isinstance(o, tuple) else o
                torch.autograd.grad(o, (qp, kp, vp), grad_outputs=torch.ones_like(o))
                glob_ok = True
            except Exception:
                glob_ok = False
            if glob_ok and has_win:
                try:
                    o2 = mod.flash_attn_varlen_func(qp, kp, vp, cu, cu, 64, 64, causal=True, window_size=(32, 0))
                    o2 = o2[0] if isinstance(o2, tuple) else o2
                    torch.autograd.grad(o2, (qp, kp, vp), grad_outputs=torch.ones_like(o2))
                    win_ok = True
                except Exception:
                    win_ok = False
        _FA3_CAPS[key] = (mod if glob_ok else None, glob_ok, win_ok)
    except Exception:
        _FA3_CAPS[key] = (None, False, False)
    return _FA3_CAPS[key]


def rope_tables(T: int, head_dim: int, theta: float, device: torch.device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    xf = x.float()
    rot = torch.cat([-xf[..., d:], xf[..., :d]], dim=-1)
    return (xf * cos[:, None] + rot * sin[:, None]).to(x.dtype)


def _cpu_varlen_causal_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    window_size: int = -1,
) -> torch.Tensor:
    """Exact FP32-accumulated varlen causal/sliding attention fallback for CPU smoke & judge checks."""
    N, H, hd = q.shape
    KV = k.shape[1]
    enable_gqa = (H != KV)
    outs = []
    for i in range(cu_seqlens.numel() - 1):
        a, b = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
        L = b - a
        if L <= 0:
            continue
        qi = q[a:b].transpose(0, 1).unsqueeze(0).float()
        ki = k[a:b].transpose(0, 1).unsqueeze(0).float()
        vi = v[a:b].transpose(0, 1).unsqueeze(0).float()
        if window_size <= 0 or window_size >= L:
            yi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, enable_gqa=enable_gqa)
        else:
            idx = torch.arange(L, device=q.device)
            dist = idx[:, None] - idx[None, :]
            mask = (dist >= 0) & (dist < int(window_size))
            yi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, enable_gqa=enable_gqa)
        outs.append(yi.squeeze(0).transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, H, hd))


def _qwen_block_pre(
    x: torch.Tensor,
    ln: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    k_sconv_w: torch.Tensor | None,
    v_sconv_w: torch.Tensor | None,
    v0: torch.Tensor | None,
    w_vres: torch.Tensor | None,
    b_vres: torch.Tensor | None,
    qn: torch.Tensor,
    kn: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    eps: float,
):
    N = x.shape[0]
    dt = x.dtype
    h = rms_norm(x, ln, eps).to(dt)
    q = F.linear(h, wq.to(dt)).view(N, H, hd)
    k_raw = F.linear(h, wk.to(dt))
    v_raw = F.linear(h, wv.to(dt))
    v0_out = v_raw
    if v0 is not None and w_vres is not None:
        lam = torch.sigmoid(F.linear(h[:, :32].float(), w_vres.float(), b_vres.float()))
        v_mix = (
            (1.0 - lam[:, :, None]) * v_raw.view(N, KV, hd).float()
            + lam[:, :, None] * v0.view(N, KV, hd).float()
        ).reshape(N, KV * hd).to(dt)
    else:
        v_mix = v_raw
    if k_sconv_w is not None:
        k_raw = static_sconv(k_raw, k_sconv_w, same1, same2, same3).to(dt)
    if v_sconv_w is not None:
        v_mix = static_sconv(v_mix, v_sconv_w, same1, same2, same3).to(dt)
    k = k_raw.view(N, KV, hd)
    v = v_mix.view(N, KV, hd)
    q = apply_rope(rms_norm(q, qn, eps), cos, sin)
    k = apply_rope(rms_norm(k, kn, eps), cos, sin)
    return h, q, k, v, v0_out


def _qwen_block_post(
    x: torch.Tensor,
    h_in: torch.Tensor,
    attn_o: torch.Tensor,
    w_agate: torch.Tensor | None,
    b_agate: torch.Tensor | None,
    wo: torch.Tensor,
    ln_pa: torch.Tensor,
    res_a: torch.Tensor,
    ln_mlp: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    ln_pm: torch.Tensor,
    res_m: torch.Tensor,
    eps: float,
):
    N = x.shape[0]
    dt = x.dtype
    if w_agate is not None:
        g = torch.sigmoid(F.linear(h_in.float(), w_agate.float(), b_agate.float()))
        attn_o = (attn_o.float() * g[:, :, None]).to(dt)
    a = F.linear(attn_o.reshape(N, -1), wo.to(dt))
    a = rms_norm(a, ln_pa, eps).float() * res_a.float()
    x1 = (x.float() + a).to(dt)
    m_in = rms_norm(x1, ln_mlp, eps).to(dt)
    m = F.linear(F.silu(F.linear(m_in, wg.to(dt))) * F.linear(m_in, wu.to(dt)), wd.to(dt))
    m = rms_norm(m, ln_pm, eps).float() * res_m.float()
    return x1, m


_QWEN_PRE = _qwen_block_pre
_QWEN_POST = _qwen_block_post


def compile_qwen_blocks(**kw):
    global _QWEN_PRE, _QWEN_POST
    _QWEN_PRE = torch.compile(_qwen_block_pre, **kw)
    _QWEN_POST = torch.compile(_qwen_block_post, **kw)


class QwenKVBlock(nn.Module):
    """Deep-24L Gated-Qwen3-KVsconv block:
      - Pre-norm + QK-RMSNorm + doc-reset RoPE-500K
      - <eos>-isolated 4-tap static K/V short convs (Sieberling 2026 / Primer)
      - Layer-0 Value Residual (ResFormer, Zhou 2024) on layers 1..L-1
      - 3:1 SWA-2048 : Full-32K native Hopper FA3
      - Identity-init per-head sigmoid attention output gate (Qiu 2025 / sr-49)
      - Post-sublayer RMSNorm + CompleteP residual scale + SwiGLU FFN
    """

    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, I, H, KV, hd = c["hidden"], c["inter"], c["heads"], c["kv_heads"], c["head_dim"]
        ge = int(c.get("global_every", 4))
        self.layer_idx = layer_idx
        self.is_global = ((layer_idx + 1) % ge == 0) or (layer_idx == c["layers"] - 1)
        self.window = -1 if self.is_global else int(c.get("sliding_window_size", 2048))
        self.H, self.KV, self.hd = H, KV, hd
        self.eps = float(c["eps"])
        self.use_kv_sconv = bool(c.get("use_kv_sconv", True))
        self.use_attn_gate = bool(c.get("use_attn_gate", True))
        self.use_v_res = bool(c.get("use_v_res", True)) and (layer_idx > 0)
        self._mlp_drop = 0.0
        self._drop_path = 0.0

        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))
        if self.use_kv_sconv:
            sconv = int(c.get("sconv_kernel_size", 4))
            self.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
        else:
            self.register_parameter("k_sconv", None)
            self.register_parameter("v_sconv", None)
        if self.use_v_res:
            self.v_res_gate = nn.Linear(32, KV, bias=True)
        else:
            self.v_res_gate = None
        if self.use_attn_gate:
            self.attn_gate = nn.Linear(D, H, bias=True)
        else:
            self.attn_gate = None

        self.post_attn_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))
        self.post_mlp_layernorm = nn.Parameter(torch.ones(D))
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        # CompleteP depth-aware residual scales (Dey 2025)
        init_res = 1.0 / math.sqrt(max(1.0, float(c["layers"]) / 8.0))
        self.attn_res_scale = nn.Parameter(torch.full((1,), init_res))
        self.mlp_res_scale = nn.Parameter(torch.full((1,), init_res))

    def forward(self, x: torch.Tensor, v0: torch.Tensor | None, cos: torch.Tensor, sin: torch.Tensor,
                cu_seqlens: torch.Tensor, max_seqlen: int, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
        w_vr = self.v_res_gate.weight if self.v_res_gate is not None else None
        b_vr = self.v_res_gate.bias if self.v_res_gate is not None else None
        h_in, q, k, v, v0_out = _QWEN_PRE(
            x, self.input_layernorm, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight,
            self.k_sconv, self.v_sconv, v0, w_vr, b_vr,
            self.q_norm, self.k_norm, cos, sin, same1, same2, same3,
            self.H, self.KV, self.hd, self.eps,
        )
        if x.is_cuda:
            mod, glob_ok, win_ok = _probe_fa3(self.H, self.KV, self.hd)
            if mod is None or not glob_ok:
                raise RuntimeError("FlashAttention-3 kernel (kernels-community/flash-attn3) unavailable on CUDA")
            if self.window > 0 and win_ok:
                o = mod.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                    causal=True, window_size=(self.window - 1, 0),
                )
            else:
                o = mod.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True,
                )
            if isinstance(o, tuple):
                o = o[0]
        else:
            o = _cpu_varlen_causal_attn(q, k, v, cu_seqlens, window_size=self.window)

        w_ag = self.attn_gate.weight if self.attn_gate is not None else None
        b_ag = self.attn_gate.bias if self.attn_gate is not None else None
        x1, m_f32 = _QWEN_POST(
            x, h_in, o, w_ag, b_ag, self.o_proj.weight, self.post_attn_layernorm, self.attn_res_scale,
            self.post_attention_layernorm, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_layernorm, self.mlp_res_scale, self.eps,
        )
        if self.training and self._mlp_drop > 0.0:
            m_f32 = F.dropout(m_f32, p=self._mlp_drop, training=True)
        if self.training and self._drop_path > 0.0:
            kp = 1.0 - self._drop_path
            m_dp = torch.empty((m_f32.shape[0], 1), device=m_f32.device, dtype=m_f32.dtype).bernoulli_(kp) / kp
            m_f32 = m_f32 * m_dp
        return (x1.float() + m_f32).to(x.dtype), v0_out


class DeepQwen3KVsconv(nn.Module):
    """Member B: Unlooped Deep-24L Gated-Qwen3-KVsconv-D1280 (~449M non-embed / ~533M total)."""

    def __init__(self, c=QWEN_KV_CONFIG):
        super().__init__()
        self.c = dict(c)
        self.c["arch"] = "qwen3_kvsconv"
        D = self.c["hidden"]
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.use_smear = bool(self.c.get("use_smear", True))
        if self.use_smear:
            self.smear_proj = nn.Linear(32, 1, bias=True)
            self.smear_scale = nn.Parameter(torch.full((D,), 0.25))
        self.layers = nn.ModuleList([QwenKVBlock(self.c, i) for i in range(self.c["layers"])])
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("_rope_cos", None, persistent=False)
        self.register_buffer("_rope_sin", None, persistent=False)
        self._emb_drop = 0.0

    def _get_rope(self, need_len: int, device: torch.device):
        if self._rope_cos is None or self._rope_cos.device != device or self._rope_cos.shape[0] < need_len:
            cap = max(int(self.c["seq_len"]), int(need_len))
            cos, sin = rope_tables(cap, int(self.c["head_dim"]), float(self.c["rope_theta"]), device)
            self._rope_cos = cos
            self._rope_sin = sin
        return self._rope_cos, self._rope_sin

    def set_surface_rows(self, rows: torch.Tensor | None):
        if rows is None:
            self.surface_rows = None
        else:
            self.surface_rows = rows.to(device=self.embed.weight.device, dtype=torch.long)

    @torch.no_grad()
    def fold_surface_rows(self):
        if self.surface_rows is not None:
            V = self.embed.weight.shape[0]
            idx = torch.arange(V, device=self.embed.weight.device, dtype=torch.long)
            folded = LEX.surface_embed(idx, self.embed.weight.data, self.surface_rows)
            self.embed.weight.data.copy_(folded)
            self.surface_rows = None
            return True
        return False

    def set_dropout(self, p_emb: float = 0.0, p_mlp: float = 0.0, p_drop_path: float = 0.0):
        self._emb_drop = float(max(0.0, p_emb))
        pm = float(max(0.0, p_mlp))
        dp = float(max(0.0, p_drop_path))
        n_l = max(1, len(self.layers))
        for i, blk in enumerate(self.layers):
            blk._mlp_drop = pm
            blk._drop_path = dp * ((i + 1) / float(n_l))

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
        self.norm.fill_(1.0)
        if self.use_smear:
            self.smear_proj.weight.zero_()
            self.smear_proj.bias.fill_(-3.0)
            self.smear_scale.fill_(0.25)

        init_res = 1.0 / math.sqrt(max(1.0, float(self.c["layers"]) / 8.0))
        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
                    if m.bias is not None:
                        m.bias.zero_()
            blk.input_layernorm.fill_(1.0)
            blk.q_norm.fill_(1.0)
            blk.k_norm.fill_(1.0)
            blk.post_attn_layernorm.fill_(1.0)
            blk.post_attention_layernorm.fill_(1.0)
            blk.post_mlp_layernorm.fill_(1.0)
            blk.attn_res_scale.fill_(init_res)
            blk.mlp_res_scale.fill_(init_res)
            if blk.k_sconv is not None:
                blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
                blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
            if blk.v_res_gate is not None:
                blk.v_res_gate.weight.zero_()
                blk.v_res_gate.bias.fill_(-2.2)
            if blk.attn_gate is not None:
                blk.attn_gate.weight.zero_()
                blk.attn_gate.bias.fill_(2.2)

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0):
        N = ids.numel()
        if max_seqlen <= 0 and cu_seqlens.numel() >= 2:
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max())
        doc_start, _, _, same1, same2, same3 = build_doc_meta(cu_seqlens, N, 8192, 0.0)
        doc_pos = (torch.arange(N, dtype=torch.int32, device=ids.device) - doc_start).long()
        rcos, rsin = self._get_rope(max(int(max_seqlen) + 1, int(self.c["seq_len"])), ids.device)
        cos = rcos[doc_pos]
        sin = rsin[doc_pos]

        if self.surface_rows is not None:
            raw_emb = LEX.surface_embed(ids, self.embed.weight, self.surface_rows)
        else:
            raw_emb = self.embed(ids)
        x = raw_emb.to(torch.bfloat16)
        if self.use_smear:
            x = apply_input_smear(x, same1, self.smear_proj.weight, self.smear_proj.bias, self.smear_scale)
        if self.training and self._emb_drop > 0.0:
            x = F.dropout(x, p=self._emb_drop, training=True)

        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_layers", False) or self.c.get("checkpoint_all", False))
        v0 = None
        for i, blk in enumerate(self.layers):
            if use_ckpt:
                x, v0_i = grad_ckpt(
                    blk, x, v0, cos, sin, cu_seqlens, max_seqlen, same1, same2, same3, use_reentrant=False
                )
            else:
                x, v0_i = blk(x, v0, cos, sin, cu_seqlens, max_seqlen, same1, same2, same3)
            if i == 0:
                v0 = v0_i
        return rms_norm_f32(x, self.norm, float(self.c["eps"])).to(torch.bfloat16)


def build_model(cfg: dict) -> nn.Module:
    arch = str(cfg.get("arch", "inkling2"))
    if arch == "qwen3_kvsconv":
        return DeepQwen3KVsconv(cfg)
    return Inkling2Mini(cfg)


@torch.no_grad()
def score_head(h: torch.Tensor, weight: torch.Tensor, chunk: int = 4096, inv_temp: float = 1.0,
               out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """sr-53 direct BF16 chunked inference head with optional temperature scaling."""
    W = weight.to(h.dtype)
    dt = out_dtype if out_dtype is not None else h.dtype
    N = h.shape[0]
    V = W.shape[0]
    if N <= chunk:
        z = h @ W.t()
        if inv_temp != 1.0:
            z = (z.float() * inv_temp).to(dt)
        else:
            z = z.to(dt)
        return z
    out = torch.empty((N, V), dtype=dt, device=h.device)
    for i in range(0, N, chunk):
        z = h[i:i + chunk] @ W.t()
        if inv_temp != 1.0:
            out[i:i + chunk] = (z.float() * inv_temp).to(dt)
        else:
            out[i:i + chunk] = z.to(dt)
    return out



# --------------------------------------------------------------------------------------------- Tokenizer & Judge API
class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len

    def encode(self, text: str) -> list:
        return self._enc.encode(text, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")

    def decode(self, ids) -> str:
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        b = s.encode("utf-8")
        return self.mergeable_ranks.get(b)

    def token_offsets(self, text: str) -> list:
        ids = self.encode(text)
        n = len(ids)
        if n == 0:
            return []
        clen = self.char_len
        pb = self.pb
        out = [None] * n
        pos = 0
        buf = b""
        read = 0
        for i, tid in enumerate(ids):
            if not buf:
                cl = clen[tid]
                if cl >= 0:
                    end = pos + cl
                    out[i] = (pos, end)
                    pos = end
                    read = i + 1
                    continue
            buf += pb[tid]
            try:
                s = buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            end = pos + len(s)
            for j in range(read, i + 1):
                out[j] = (pos, end)
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            for j in range(read, n):
                out[j] = (pos, pos)
        return out

    def save(self, path: str):
        n_merge = (max(self.mergeable_ranks.values()) + 1) if self.mergeable_ranks else 0
        ordered = [None] * n_merge
        for b_seq, idx in self.mergeable_ranks.items():
            ordered[idx] = base64.b64encode(b_seq).decode("ascii")
        payload = {
            "type": "copy_tiktok",
            "pat_str": self.pat_str,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_tokens,
            "tokens_b64": ordered,
        }
        tmp = path + f".tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )



_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def rfc8259_escape_bytes(b: bytes) -> bytes:
    """Exact RFC-8259 (`json.dumps`) byte-level string escaping homomorphism (`\\`, `\"`, `\n`, `\r`, `\t`)."""
    out = bytearray()
    for ch in b:
        if ch == 92:      # "\\" -> "\\\\"
            out.extend(b"\\\\")
        elif ch == 34:    # '"' -> '\\"'
            out.extend(b'\\"')
        elif ch == 10:    # "\n" -> "\\n"
            out.extend(b"\\n")
        elif ch == 13:    # "\r" -> "\\r"
            out.extend(b"\\r")
        elif ch == 9:     # "\t" -> "\\t"
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def build_transducer_conjugate_tables(tok, vocab_size: int):
    """Constructs FST-inspired conjugate & canonicalization tables over `CopyTikTok` (`Mohri 2002` / `Knight & Graehl 1998`
    [unverified — offline recall]):
      - `phi_train[V]` (`int64`): SMEM HomoConj-CE auxiliary target (`-1` if none):
          * primary bidirectional RFC-8259 escape pairs (`raw <-> single-escaped`),
          * secondary double-escaped -> single-escaped (`\\\\n -> \\n`, `\\" -> \"`),
          * asymmetric many-to-one `cat -n` gutter transducer (`\n    43\t -> \\n`).
      - `bij_lut[V]` (`int64`): strictly 1-to-1 bijective `raw <-> single-escaped` lookup (excluding many-to-one
        `cat -n` gutters so `w_{\\n}` never receives multi-row drift) for causal Dynamic Evaluation.
      - `canon_lut[V]` (`int64`): canonical surface collapse (`escaped -> raw` AND `cat -n` gutter `-> \n`)
        for `ToolArgsTokenTagger` prequential `args_copy` & IDF-gated hindsight `copy_src`.
      - `stats` (`dict`): diagnostic counts (`n_bij_pairs`, `n_sec_escape`, `n_gutter_trans`).
    """
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CopyTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values())
    mr = tok.mergeable_ranks

    # Pass 1: find all single-token RFC-8259 escape edges `u -> esc(u)`
    fwd_edges = {}
    escaped_targets = set()
    for b_seq, tid in mr.items():
        if tid < 0 or tid >= vocab_size or tid in specials_set or not b_seq:
            continue
        b_esc = rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < vocab_size and dst != tid and dst not in specials_set:
                fwd_edges[int(tid)] = int(dst)
                escaped_targets.add(int(dst))

    # Separate primary (`raw -> single-escaped`) from secondary (`single-escaped -> double-escaped`)
    n_bij = 0
    for src, dst in sorted(fwd_edges.items()):
        if src not in escaped_targets:
            if bij_lut[src] < 0 and bij_lut[dst] < 0:
                bij_lut[src] = dst
                bij_lut[dst] = src
                phi_train[src] = dst
                phi_train[dst] = src
                canon_lut[dst] = src
                n_bij += 1

    n_sec = 0
    for src, dst in sorted(fwd_edges.items()):
        if src in escaped_targets:
            if phi_train[dst] < 0 and dst != src:
                phi_train[dst] = src
                n_sec += 1
            canon_lut[dst] = int(canon_lut[src])

    # Pass 2: asymmetric many-to-one `cat -n` gutter transducer (`\n    43\t -> \\n`, canonical `-> \n`)
    nl_id = mr.get(b"\n", -1)
    esc_nl_id = mr.get(b"\\n", -1)
    n_gut = 0
    for b_seq, tid in mr.items():
        tid_i = int(tid)
        if tid_i < 0 or tid_i >= vocab_size or tid_i in specials_set or not b_seq:
            continue
        if _RE_GUTTER_BYTES.match(b_seq) is not None:
            if 0 <= nl_id < vocab_size and nl_id not in specials_set:
                canon_lut[tid_i] = int(nl_id)
            if phi_train[tid_i] < 0 and 0 <= esc_nl_id < vocab_size and esc_nl_id not in specials_set and tid_i != esc_nl_id:
                phi_train[tid_i] = int(esc_nl_id)
                n_gut += 1

    stats["n_bij_pairs"] = n_bij
    stats["n_sec_escape"] = n_sec
    stats["n_gutter_trans"] = n_gut
    return phi_train, bij_lut, canon_lut, stats


def build_rfc8259_conjugate_table(tok, vocab_size: int):
    phi_train, bij_lut, _, _ = build_transducer_conjugate_tables(tok, vocab_size)
    src_list = [i for i in range(vocab_size) if bij_lut[i] > i]
    dst_list = [int(bij_lut[i]) for i in src_list]
    return phi_train, src_list, dst_list



def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    """Zero-GIL pure-NumPy causal document boundary builder bit-identical to `doc_boundaries_and_pos`."""
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return (
            np.zeros(1, dtype=np.int32),
            0,
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=bool),
        )
    starts = np.zeros((B, T), dtype=bool)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    s_flat = starts.reshape(-1)
    pos_starts = np.flatnonzero(s_flat)
    cu = np.empty(len(pos_starts) + 1, dtype=np.int32)
    cu[:-1] = pos_starts
    cu[-1] = N
    max_len = int((cu[1:] - cu[:-1]).max())
    seg_id = np.cumsum(s_flat, dtype=np.int64) - 1
    pos_ids = np.arange(N, dtype=np.int64) - pos_starts[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep




class _M:
    """nanotb judge model interface: pure static K=1 or K=2 cross-family probability-space ensemble.
    Strictly causal and strictly stateless across all windows and sessions (`test_time_adaptation = False`).
    """

    def __init__(
        self,
        models: list[nn.Module],
        tok: CopyTikTok,
        device: torch.device,
        context: int,
        eos_id: int,
        weights: list[float] | None = None,
        temps: list[float] | None = None,
    ):
        self.models = list(models)
        self.model = self.models[0]
        self.tok = tok
        self.device = device
        self.bos_id = None
        self.context = int(context)
        self.eos_id = int(eos_id)
        self.test_time_adaptation = False
        K = len(self.models)
        if weights is None or len(weights) != K:
            w = [1.0 / K] * K
        else:
            s = sum(max(1e-6, float(x)) for x in weights)
            w = [max(1e-6, float(x)) / s for x in weights]
        self.weights = w
        self.log_weights = [math.log(x) for x in w]
        if temps is None or len(temps) != K:
            self.temps = [1.0] * K
        else:
            self.temps = [max(0.25, min(4.0, float(t))) for t in temps]

    def eval(self):
        for m in self.models:
            m.eval()
        return self

    def tokenize(self, text: str):
        return self.tok.encode(text)

    def detokenize(self, ids):
        return self.tok.decode([int(i) for i in ids])

    @torch.no_grad()
    def logits(self, ids):
        for m in self.models:
            m.eval()
        if isinstance(ids, torch.Tensor):
            t = ids.to(device=self.device, dtype=torch.long)
        else:
            t = torch.tensor(ids, device=self.device, dtype=torch.long)
        squeeze_b = (t.ndim == 1)
        if squeeze_b:
            t = t.unsqueeze(0)
        B, T = t.shape
        V = int(self.models[0].c["vocab"])
        # FP16 on CUDA gives 8x better mantissa precision than BF16 for log-probabilities at identical 2.15 GiB VRAM.
        out_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        if B == 0 or T == 0:
            res = torch.empty((B, T, V), dtype=out_dtype, device=self.device)
            return res[0] if squeeze_b else res

        cu, mx = doc_boundaries(t, eos_id=self.eos_id)
        flat = t.reshape(-1)
        N = B * T
        chunk = 4096

        if len(self.models) == 1:
            m0 = self.models[0]
            h0 = m0.hidden(flat, cu, mx)
            out = score_head(h0, m0.lm_head.weight, chunk=chunk, inv_temp=1.0 / self.temps[0], out_dtype=out_dtype)
            out = out.view(B, T, V)
            return out[0] if squeeze_b else out

        # K >= 2 exact probability-space mixing: log(sum_k w_k * softmax(z_k / T_k))
        hs = [m.hidden(flat, cu, mx) for m in self.models]
        Ws = [m.lm_head.weight.to(h.dtype) for m, h in zip(self.models, hs)]
        inv_Ts = [1.0 / t_k for t_k in self.temps]
        out = torch.empty((N, V), dtype=out_dtype, device=self.device)
        for i in range(0, N, chunk):
            j = min(N, i + chunk)
            acc = None
            for k in range(len(self.models)):
                zk = (hs[k][i:j] @ Ws[k].t()).float() * inv_Ts[k]
                lpk = self.log_weights[k] + F.log_softmax(zk, dim=-1)
                acc = lpk if acc is None else torch.logaddexp(acc, lpk)
            out[i:j] = acc.to(out_dtype)
        out = out.view(B, T, V)
        return out[0] if squeeze_b else out


@torch.no_grad()
def _precast_eval_weights_bf16(model: nn.Module):
    """Pre-cast linear weights unconditionally cast to BF16 during CUDA eval (sr-56/sr-59, bit-exact, 2x less VRAM)."""
    if getattr(model, "lm_head", None) is not None and getattr(model, "embed", None) is not None:
        if model.lm_head.weight is not model.embed.weight:
            model.lm_head.weight.data = model.lm_head.weight.data.to(torch.bfloat16)
    bf16_attrs = (
        "q_proj", "k_proj", "v_proj", "k_sconv_proj", "v_sconv_proj",
        "o_gate_proj", "o_proj", "sink_proj", "rel_linear",
        "gate_proj", "up_proj", "down_proj", "ve_proj",
    )
    for blk in getattr(model, "layers", []):
        for attr in bf16_attrs:
            mod = getattr(blk, attr, None)
            if mod is not None and hasattr(mod, "weight") and mod.weight is not None:
                mod.weight.data = mod.weight.data.to(torch.bfloat16)


def load(out_dir: str, device):
    dev = torch.device(device)
    tok_path = os.path.join(out_dir, "tokenizer.json")
    tok = CopyTikTok.load(tok_path)
    ckpt = torch.load(os.path.join(out_dir, "model.pt"), map_location="cpu", weights_only=False)
    if "member_files" in ckpt:
        models = []
        for mf in ckpt["member_files"]:
            mc = torch.load(os.path.join(out_dir, mf), map_location="cpu", weights_only=False)
            m = build_model(dict(mc["config"]))
            m.load_state_dict(mc["model"], strict=True)
            m.to(dev)
            m.eval()
            if dev.type == "cuda":
                _precast_eval_weights_bf16(m)
            models.append(m)
        ctx = int(ckpt.get("seq_len", models[0].c["seq_len"]))
        eos_id = int(ckpt.get("eos_id", models[0].c.get("eos_id", tok.eos_id)))
        return _M(
            models, tok, dev, context=ctx, eos_id=eos_id,
            weights=ckpt.get("weights"), temps=ckpt.get("temps"),
        )
    cfg = dict(ckpt["config"])
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(dev)
    model.eval()
    if dev.type == "cuda":
        _precast_eval_weights_bf16(model)
    return _M(
        [model], tok, dev,
        context=int(cfg["seq_len"]),
        eos_id=int(cfg.get("eos_id", tok.eos_id)),
        weights=[1.0],
        temps=[float(ckpt.get("temp", 1.0))],
    )
