"""A12 Part C (`sr-68`, issue `#e365436`): Exact-Math Inference Trunk Kernels & Packed GEMM Dispatch.

Active STRICTLY when `not torch.is_grad_enabled() and hidden_states.is_cuda` (or `A12_TRITON_INTERPRET=1`
in unit tests), leaving all training forward/backward kernels, `ms/step`, checkpoint keys, and resume
100% untouched (`step-1 |dLoss| == 0.0`).

Replaces ~1,400–1,860 eager per-window trunk launches and >160 GB/window of uncompiled FP32 intermediate
HBM traffic in `nanotb.score` (without calling `torch.compile` in `load()`) via:
  1. `infer_embed_smear`: single fused Triton kernel for `embed` + `fp32` `embed_norm` + `<eos>`-isolated `SmearGate`.
  2. `infer_block_forward`:
     - Sliding layers: packed `[wq; wk; wv; wo_gate; wrel; wsink]` single GEMM (`6 -> 1`) +
       `_infer_q_rel_sink_prep_kernel` + `_infer_kv_static_sconv_norm_clip_kernel`.
     - Full layers: packed `[wq; wo_gate; wrel; wsink]`, `[wk; k_wproj]`, `[wv; v_wproj]` GEMMs (`8 -> 3`) +
       `_infer_q_rel_sink_prep_kernel(APPLY_LOG_SCALE=True)` + `_infer_kv_dyn_sconv_norm_clip_kernel`.
     - Post-attention: `_infer_sigmoid_gate_mul_kernel` -> `wo` GEMM -> `_infer_static_sconv_scale_res_kernel`.
     - MLP: packed `[wg; wu]` single GEMM (`2 -> 1`) -> `_infer_swiglu_softcap_kernel` -> `wd` GEMM ->
       `_infer_static_sconv_scale_res_kernel(OUT_BF16=True)`.
  3. `prewarm_a12_infer_trunk`: pre-compiles all Triton specializations into shared `TRITON_CACHE_DIR`
     at the end of `train.py` so all 8 spawned `nanotb.score` workers hit warm `.cubin`s (`0 ms` JIT).
"""
from __future__ import annotations

import math
import os
import torch
import torch.nn.functional as F

import lexical as LEX

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice as _tl_libdevice
    import inkling_attnres_v2 as _IAR2
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _tl_libdevice = None
    _IAR2 = None
    _HAS_TRITON = False

_INV_SQRT5 = 1.0 / math.sqrt(5.0)
_INV_3 = 1.0 / 3.0
_ENABLED: bool = (
    os.environ.get("OTINK_DISABLE_A12", "0") != "1"
    and os.environ.get("A12_DISABLE_INFER_TRUNK") != "1"
)
_W2_ENABLED: bool = os.environ.get("A12_DISABLE_PARTC_W2") != "1"
_W3_ENABLED: bool = os.environ.get("A12_DISABLE_PARTC_W3") != "1"
_PREWARM_SKIP_ATTN: bool = False


def set_infer_trunk_enabled(enabled: bool) -> None:
    global _ENABLED
    _ENABLED = bool(enabled)


def is_infer_trunk_enabled() -> bool:
    return bool(_ENABLED)


def set_partc_w2_enabled(enabled: bool) -> None:
    global _W2_ENABLED
    _W2_ENABLED = bool(enabled)


def is_partc_w2_enabled() -> bool:
    return bool(_W2_ENABLED)


def set_partc_w3_enabled(enabled: bool) -> None:
    global _W3_ENABLED
    _W3_ENABLED = bool(enabled)


def is_partc_w3_enabled() -> bool:
    return bool(_W3_ENABLED and _W2_ENABLED)


def infer_trunk_enabled(x: torch.Tensor) -> bool:
    if not _ENABLED or torch.is_grad_enabled() or not _HAS_TRITON:
        return False
    if x.is_cuda and x.dtype == torch.bfloat16:
        return True
    return os.environ.get("TRITON_INTERPRET") == "1" and os.environ.get("A12_TRITON_INTERPRET") == "1"


def infer_embed_enabled(ids: torch.Tensor, training: bool, emb_drop_p: float) -> bool:
    if not _ENABLED or torch.is_grad_enabled() or not _HAS_TRITON:
        return False
    if training and emb_drop_p > 0.0:
        return False
    if ids.is_cuda:
        return True
    return os.environ.get("TRITON_INTERPRET") == "1" and os.environ.get("A12_TRITON_INTERPRET") == "1"


def _t_sig(t: torch.Tensor | None):
    if t is None:
        return None
    ver = -1 if t.is_inference() else int(t._version)
    return (int(t.data_ptr()), ver, t.dtype, t.device)


def _as_bf16_contig(w: torch.Tensor) -> torch.Tensor:
    if w.dtype == torch.bfloat16 and w.is_contiguous():
        return w
    return w.to(torch.bfloat16).contiguous()


def _get_layer_infer_pack(blk) -> dict:
    """Build or fetch `inference_mode(False)`-safe packed `bf16` projection weights for `blk`."""
    if blk.is_sliding:
        sig = (
            _t_sig(blk.q_proj.weight),
            _t_sig(blk.k_proj.weight),
            _t_sig(blk.v_proj.weight),
            _t_sig(blk.o_gate_proj.weight),
            _t_sig(blk.rel_linear.weight),
            _t_sig(blk.sink_proj.weight),
            _t_sig(blk.o_proj.weight),
            _t_sig(blk.gate_proj.weight),
            _t_sig(blk.up_proj.weight),
            _t_sig(blk.down_proj.weight),
        )
    else:
        sig = (
            _t_sig(blk.q_proj.weight),
            _t_sig(blk.k_proj.weight),
            _t_sig(blk.k_sconv_proj.weight),
            _t_sig(blk.v_proj.weight),
            _t_sig(blk.v_sconv_proj.weight),
            _t_sig(blk.o_gate_proj.weight),
            _t_sig(blk.rel_linear.weight),
            _t_sig(blk.sink_proj.weight),
            _t_sig(blk.o_proj.weight),
            _t_sig(blk.gate_proj.weight),
            _t_sig(blk.up_proj.weight),
            _t_sig(blk.down_proj.weight),
            _t_sig(blk.attn_res_query),
            _t_sig(blk.q_input_layernorm),
            _t_sig(blk.k_input_layernorm),
            _t_sig(blk.v_input_layernorm),
        )
    cached = getattr(blk, "_a12_infer_pack", None)
    if cached is not None and cached["sig"] == sig:
        return cached

    # Allocate normal (non-InferenceTensor, requires_grad=False) tensors so cached weights
    # work identically across `torch.inference_mode()`, `torch.no_grad()`, and default mode (`GRAD_PY`).
    with torch.inference_mode(False), torch.no_grad():
        wq = blk.q_proj.weight.detach().clone() if blk.q_proj.weight.is_inference() else blk.q_proj.weight.detach()
        wk = blk.k_proj.weight.detach().clone() if blk.k_proj.weight.is_inference() else blk.k_proj.weight.detach()
        wv = blk.v_proj.weight.detach().clone() if blk.v_proj.weight.is_inference() else blk.v_proj.weight.detach()
        wgate = blk.o_gate_proj.weight.detach().clone() if blk.o_gate_proj.weight.is_inference() else blk.o_gate_proj.weight.detach()
        wrel = blk.rel_linear.weight.detach().clone() if blk.rel_linear.weight.is_inference() else blk.rel_linear.weight.detach()
        wsink = blk.sink_proj.weight.detach().clone() if blk.sink_proj.weight.is_inference() else blk.sink_proj.weight.detach()
        wo_raw = blk.o_proj.weight.detach().clone() if blk.o_proj.weight.is_inference() else blk.o_proj.weight.detach()
        wg = blk.gate_proj.weight.detach().clone() if blk.gate_proj.weight.is_inference() else blk.gate_proj.weight.detach()
        wu = blk.up_proj.weight.detach().clone() if blk.up_proj.weight.is_inference() else blk.up_proj.weight.detach()
        wd_raw = blk.down_proj.weight.detach().clone() if blk.down_proj.weight.is_inference() else blk.down_proj.weight.detach()

        q_dim = blk.H * blk.hd
        kv_dim = blk.KV * blk.hd
        rel_dim = blk.H * blk.d_rel
        sink_dim = blk.H
        inter_dim = int(wg.shape[0])

        w_mlp_gu = torch.cat([wg.to(torch.bfloat16), wu.to(torch.bfloat16)], dim=0).contiguous()
        wo = _as_bf16_contig(wo_raw)
        wd = _as_bf16_contig(wd_raw)

        if blk.is_sliding:
            w_sl_all = torch.cat(
                [
                    wq.to(torch.bfloat16),
                    wk.to(torch.bfloat16),
                    wv.to(torch.bfloat16),
                    wgate.to(torch.bfloat16),
                    wrel.to(torch.bfloat16),
                    wsink.to(torch.bfloat16),
                ],
                dim=0,
            ).contiguous()
            off_q = 0
            off_k = q_dim
            off_v = q_dim + kv_dim
            off_gate = q_dim + 2 * kv_dim
            off_rel = 2 * q_dim + 2 * kv_dim
            off_sink = 2 * q_dim + 2 * kv_dim + rel_dim
            pack = {
                "sig": sig,
                "w_sl_all": w_sl_all,
                "off_q": off_q,
                "off_k": off_k,
                "off_v": off_v,
                "off_gate": off_gate,
                "off_rel": off_rel,
                "off_sink": off_sink,
                "sink_dim": sink_dim,
                "wo": wo,
                "w_mlp_gu": w_mlp_gu,
                "wd": wd,
                "inter_dim": inter_dim,
            }
        else:
            kwp = blk.k_sconv_proj.weight.detach().clone() if blk.k_sconv_proj.weight.is_inference() else blk.k_sconv_proj.weight.detach()
            vwp = blk.v_sconv_proj.weight.detach().clone() if blk.v_sconv_proj.weight.is_inference() else blk.v_sconv_proj.weight.detach()
            w_fl_q = torch.cat(
                [
                    wq.to(torch.bfloat16),
                    wgate.to(torch.bfloat16),
                    wrel.to(torch.bfloat16),
                    wsink.to(torch.bfloat16),
                ],
                dim=0,
            ).contiguous()
            w_fl_k = torch.cat([wk.to(torch.bfloat16), kwp.to(torch.bfloat16)], dim=0).contiguous()
            w_fl_v = torch.cat([wv.to(torch.bfloat16), vwp.to(torch.bfloat16)], dim=0).contiguous()
            q_ln = blk.q_input_layernorm.detach().clone() if blk.q_input_layernorm.is_inference() else blk.q_input_layernorm.detach()
            k_ln = blk.k_input_layernorm.detach().clone() if blk.k_input_layernorm.is_inference() else blk.k_input_layernorm.detach()
            v_ln = blk.v_input_layernorm.detach().clone() if blk.v_input_layernorm.is_inference() else blk.v_input_layernorm.detach()
            w3_ln = torch.stack([q_ln, k_ln, v_ln], dim=0).contiguous()
            if blk.attn_res_query is not None:
                arq = blk.attn_res_query.detach().clone() if blk.attn_res_query.is_inference() else blk.attn_res_query.detach()
                q2_ar = arq.squeeze(1).contiguous()
            else:
                q2_ar = None
            pack = {
                "sig": sig,
                "w_fl_q": w_fl_q,
                "w_fl_k": w_fl_k,
                "w_fl_v": w_fl_v,
                "w3_ln": w3_ln,
                "q2_ar": q2_ar,
                "off_q": 0,
                "off_gate": q_dim,
                "off_rel": 2 * q_dim,
                "off_sink": 2 * q_dim + rel_dim,
                "sink_dim": sink_dim,
                "wo": wo,
                "w_mlp_gu": w_mlp_gu,
                "wd": wd,
                "inter_dim": inter_dim,
            }

    object.__setattr__(blk, "_a12_infer_pack", pack)
    return pack


if _HAS_TRITON:
    @triton.jit(do_not_specialize=["N"])
    def _infer_embed_norm_smear_kernel(
        IDS_ptr, E_ptr, X_ptr, W_ptr, SP_ptr, SB_ptr, DS_ptr, OUT_ptr,
        stride_e, stride_x, stride_out,
        N, D: tl.constexpr, eps,
        HAS_X_EMB: tl.constexpr,
        USE_SMEAR: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D

        w_norm = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if USE_SMEAR:
            sp_f = tl.load(SP_ptr + offs_d, mask=mask_d, other=0.0).to(tl.bfloat16).to(tl.float32)
            sb_f = tl.load(SB_ptr).to(tl.float32)

        row0 = pid * ROWS_PER_CTA
        if USE_SMEAR:
            prev_h = tl.zeros([BLOCK_D], dtype=tl.float32)
            if (row0 > 0) and (row0 < N):
                ds0 = tl.load(DS_ptr + row0)
                if (row0 - 1) >= ds0:
                    p_row = row0 - 1
                    if HAS_X_EMB:
                        px = tl.load(X_ptr + p_row.to(tl.int64) * stride_x + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    else:
                        pid_tok = tl.load(IDS_ptr + p_row).to(tl.int64)
                        px = tl.load(E_ptr + pid_tok * stride_e + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    prstd = tl.rsqrt(tl.sum(px * px, axis=0) * inv_d + eps)
                    prev_h = ((px * prstd) * w_norm).to(tl.bfloat16).to(tl.float32)

        for r in range(ROWS_PER_CTA):
            row = row0 + r
            if row < N:
                if HAS_X_EMB:
                    x = tl.load(X_ptr + row.to(tl.int64) * stride_x + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                else:
                    tok = tl.load(IDS_ptr + row).to(tl.int64)
                    x = tl.load(E_ptr + tok * stride_e + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
                h_bf16 = ((x * rstd) * w_norm).to(tl.bfloat16)
                if USE_SMEAR:
                    hf = h_bf16.to(tl.float32)
                    ds = tl.load(DS_ptr + row)
                    same = (row > 0) & ((row - 1) >= ds)
                    p_f = tl.where(same, prev_h, 0.0)
                    dot = tl.sum(hf * sp_f, axis=0) + sb_f
                    g_sm = 0.20 * tl.sigmoid(dot)
                    out_bf16 = ((1.0 - g_sm) * hf + g_sm * p_f).to(tl.bfloat16)
                    prev_h = hf
                else:
                    out_bf16 = h_bf16
                tl.store(OUT_ptr + row.to(tl.int64) * stride_out + offs_d, out_bf16, mask=mask_d)

    @triton.jit(do_not_specialize=["N"])
    def _infer_embed_norm_smear_l0_kernel(
        IDS_ptr, E_ptr, X_ptr, W_ptr, SP_ptr, SB_ptr, L0W_ptr, DS_ptr,
        H_OUT_ptr, Q0_OUT_ptr,
        stride_e, stride_x, stride_h, stride_q0,
        N, D: tl.constexpr, eps, l0_eps,
        HAS_X_EMB: tl.constexpr,
        USE_SMEAR: tl.constexpr,
        EMIT_L0: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D

        w_norm = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if EMIT_L0:
            l0_w = tl.load(L0W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if USE_SMEAR:
            sp_f = tl.load(SP_ptr + offs_d, mask=mask_d, other=0.0).to(tl.bfloat16).to(tl.float32)
            sb_f = tl.load(SB_ptr).to(tl.float32)

        row0 = pid * ROWS_PER_CTA
        if USE_SMEAR:
            prev_h = tl.zeros([BLOCK_D], dtype=tl.float32)
            if (row0 > 0) and (row0 < N):
                ds0 = tl.load(DS_ptr + row0)
                if (row0 - 1) >= ds0:
                    p_row = row0 - 1
                    if HAS_X_EMB:
                        px = tl.load(X_ptr + p_row.to(tl.int64) * stride_x + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    else:
                        pid_tok = tl.load(IDS_ptr + p_row).to(tl.int64)
                        px = tl.load(E_ptr + pid_tok * stride_e + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    prstd = tl.rsqrt(tl.sum(px * px, axis=0) * inv_d + eps)
                    prev_h = ((px * prstd) * w_norm).to(tl.bfloat16).to(tl.float32)

        for r in range(ROWS_PER_CTA):
            row = row0 + r
            if row < N:
                r64 = row.to(tl.int64)
                if HAS_X_EMB:
                    x = tl.load(X_ptr + r64 * stride_x + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                else:
                    tok = tl.load(IDS_ptr + row).to(tl.int64)
                    x = tl.load(E_ptr + tok * stride_e + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
                h_bf16 = ((x * rstd) * w_norm).to(tl.bfloat16)
                if USE_SMEAR:
                    hf = h_bf16.to(tl.float32)
                    ds = tl.load(DS_ptr + row)
                    same = (row > 0) & ((row - 1) >= ds)
                    p_f = tl.where(same, prev_h, 0.0)
                    dot = tl.sum(hf * sp_f, axis=0) + sb_f
                    g_sm = 0.20 * tl.sigmoid(dot)
                    out_bf16 = ((1.0 - g_sm) * hf + g_sm * p_f).to(tl.bfloat16)
                    prev_h = hf
                else:
                    out_bf16 = h_bf16
                tl.store(H_OUT_ptr + r64 * stride_h + offs_d, out_bf16, mask=mask_d)
                if EMIT_L0:
                    of = out_bf16.to(tl.float32)
                    l0_rstd = tl.rsqrt(tl.sum(of * of, axis=0) * inv_d + l0_eps)
                    q0_bf16 = ((of * l0_rstd) * l0_w).to(tl.bfloat16)
                    tl.store(Q0_OUT_ptr + r64 * stride_q0 + offs_d, q0_bf16, mask=mask_d)

    @triton.jit(do_not_specialize=["N"])
    def _infer_q_rel_sink_prep_kernel(
        FUSED_ptr, Q_SCALE_ptr, REL_SCALE_ptr, LS_ptr,
        Q_OUT_ptr, REL_OUT_ptr, SINK_OUT_ptr,
        stride_fn,
        off_q, off_rel, off_sink,
        N, H: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr,
        qk_clip, rel_clip,
        APPLY_LOG_SCALE: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_HD: tl.constexpr,
        BLOCK_DR: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_h = tl.program_id(1)
        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_r = rows < N
        rows_i64 = rows.to(tl.int64)

        offs_hd = tl.arange(0, BLOCK_HD)
        mask_hd = offs_hd < HD
        m_q = mask_r[:, None] & mask_hd[None, :]

        qs = tl.load(Q_SCALE_ptr + pid_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
        q_raw = tl.load(
            FUSED_ptr + rows_i64[:, None] * stride_fn + (off_q + pid_h * HD) + offs_hd[None, :],
            mask=m_q, other=0.0,
        ).to(tl.float32)
        qf = q_raw * qs[None, :]
        q_norm = tl.sqrt(tl.sum(qf * qf, axis=1))[:, None]
        q_clip_bf16 = (qf * tl.minimum(qk_clip / (q_norm + 1e-6), 1.0)).to(tl.bfloat16)

        offs_dr = tl.arange(0, BLOCK_DR)
        mask_dr = offs_dr < DR
        m_rel = mask_r[:, None] & mask_dr[None, :]

        rs = tl.load(REL_SCALE_ptr + pid_h * DR + offs_dr, mask=mask_dr, other=0.0).to(tl.float32)
        r_raw = tl.load(
            FUSED_ptr + rows_i64[:, None] * stride_fn + (off_rel + pid_h * DR) + offs_dr[None, :],
            mask=m_rel, other=0.0,
        ).to(tl.float32)
        rf = r_raw * rs[None, :]
        r_norm = tl.sqrt(tl.sum(rf * rf, axis=1))[:, None]
        r_clip_bf16 = (rf * tl.minimum(rel_clip / (r_norm + 1e-6), 1.0)).to(tl.bfloat16)

        if APPLY_LOG_SCALE:
            ls = tl.load(LS_ptr + rows, mask=mask_r, other=1.0).to(tl.float32)[:, None]
            q_out = (q_clip_bf16.to(tl.float32) * ls).to(tl.bfloat16)
            r_out = (r_clip_bf16.to(tl.float32) * ls).to(tl.bfloat16)
        else:
            q_out = q_clip_bf16
            r_out = r_clip_bf16

        tl.store(
            Q_OUT_ptr + rows_i64[:, None] * (H * HD) + pid_h * HD + offs_hd[None, :],
            q_out, mask=m_q,
        )
        tl.store(
            REL_OUT_ptr + rows_i64[:, None] * (H * DR) + pid_h * DR + offs_dr[None, :],
            r_out, mask=m_rel,
        )

        sink_f = tl.load(
            FUSED_ptr + rows_i64 * stride_fn + (off_sink + pid_h),
            mask=mask_r, other=0.0,
        ).to(tl.float32)
        tl.store(SINK_OUT_ptr + rows_i64 * H + pid_h, sink_f, mask=mask_r)

    @triton.jit(do_not_specialize=["N"])
    def _infer_kv_static_sconv_norm_clip_kernel(
        FUSED_ptr, KW_ptr, VW_ptr, DS_ptr,
        K_OUT_ptr, V_OUT_ptr,
        stride_fn, off_k, off_v,
        N, KV: tl.constexpr, HD: tl.constexpr,
        qk_clip, eps, inv_sqrt5,
        BLOCK_R: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_kv = tl.program_id(1)
        is_v = pid_kv >= KV
        kv_h = tl.where(is_v, pid_kv - KV, pid_kv)

        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_r = rows < N
        offs_hd = tl.arange(0, BLOCK_HD)
        mask_hd = offs_hd < HD
        mc = mask_r[:, None] & mask_hd[None, :]

        C_kv = KV * HD
        w_ptr = tl.where(is_v, VW_ptr, KW_ptr)
        col_base = tl.where(is_v, off_v, off_k) + kv_h * HD + offs_hd

        w0 = tl.load(w_ptr + 0 * C_kv + kv_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + 1 * C_kv + kv_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + 2 * C_kv + kv_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + 3 * C_kv + kv_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)

        ds = tl.load(DS_ptr + rows, mask=mask_r, other=N)
        xf0 = tl.load(FUSED_ptr + rows[:, None].to(tl.int64) * stride_fn + col_base[None, :], mask=mc, other=0.0).to(tl.float32)
        y = xf0 * w0[None, :]

        v1 = mask_r & (rows >= 1)
        p1 = tl.maximum(rows - 1, 0)
        s1 = tl.where(v1 & ((rows - 1) >= ds), 1.0, 0.0)
        x1 = tl.load(FUSED_ptr + p1[:, None].to(tl.int64) * stride_fn + col_base[None, :], mask=v1[:, None] & mask_hd[None, :], other=0.0).to(tl.float32)
        y = y + (x1 * s1[:, None]) * w1[None, :]

        v2 = mask_r & (rows >= 2)
        p2 = tl.maximum(rows - 2, 0)
        s2 = tl.where(v2 & ((rows - 2) >= ds), 1.0, 0.0)
        x2 = tl.load(FUSED_ptr + p2[:, None].to(tl.int64) * stride_fn + col_base[None, :], mask=v2[:, None] & mask_hd[None, :], other=0.0).to(tl.float32)
        y = y + (x2 * s2[:, None]) * w2[None, :]

        v3 = mask_r & (rows >= 3)
        p3 = tl.maximum(rows - 3, 0)
        s3 = tl.where(v3 & ((rows - 3) >= ds), 1.0, 0.0)
        x3 = tl.load(FUSED_ptr + p3[:, None].to(tl.int64) * stride_fn + col_base[None, :], mask=v3[:, None] & mask_hd[None, :], other=0.0).to(tl.float32)
        y = y + (x3 * s3[:, None]) * w3[None, :]

        # Preserve exact intermediate bf16 rounding of `static_sconv` before `l2_clip` / `unweighted_rms_norm_f32`
        conv_f = ((y + xf0) * inv_sqrt5).to(tl.bfloat16).to(tl.float32)
        sq_sum = tl.sum(conv_f * conv_f, axis=1)[:, None]
        if is_v:
            rstd = tl.rsqrt(sq_sum * (1.0 / HD) + eps)
            out_bf16 = (conv_f * rstd).to(tl.bfloat16)
            tl.store(V_OUT_ptr + rows[:, None].to(tl.int64) * C_kv + kv_h * HD + offs_hd[None, :], out_bf16, mask=mc)
        else:
            norm = tl.sqrt(sq_sum)
            out_bf16 = (conv_f * tl.minimum(qk_clip / (norm + 1e-6), 1.0)).to(tl.bfloat16)
            tl.store(K_OUT_ptr + rows[:, None].to(tl.int64) * C_kv + kv_h * HD + offs_hd[None, :], out_bf16, mask=mc)

    @triton.jit(do_not_specialize=["N"])
    def _infer_kv_dyn_sconv_norm_clip_kernel(
        K_IN_ptr, V_IN_ptr, KSW_ptr, VSW_ptr, DS_ptr,
        K_OUT_ptr, V_OUT_ptr,
        stride_kn, stride_vn,
        N, KV: tl.constexpr, HD: tl.constexpr,
        qk_clip, eps, inv_3,
        BLOCK_R: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_kv = tl.program_id(1)
        is_v = pid_kv >= KV
        kv_h = tl.where(is_v, pid_kv - KV, pid_kv)

        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_r = rows < N
        offs_hd = tl.arange(0, BLOCK_HD)
        mask_hd = offs_hd < HD
        mc = mask_r[:, None] & mask_hd[None, :]

        C_kv = KV * HD
        in_ptr = tl.where(is_v, V_IN_ptr, K_IN_ptr)
        sw_ptr = tl.where(is_v, VSW_ptr, KSW_ptr)
        stride_in = tl.where(is_v, stride_vn, stride_kn)

        sw0 = tl.load(sw_ptr + 0 * C_kv + kv_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
        sw1 = tl.load(sw_ptr + 1 * C_kv + kv_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
        sw2 = tl.load(sw_ptr + 2 * C_kv + kv_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
        sw3 = tl.load(sw_ptr + 3 * C_kv + kv_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)

        dw_base = in_ptr + rows.to(tl.int64) * stride_in + (C_kv + kv_h * 4)
        dw0 = tl.load(dw_base + 0, mask=mask_r, other=0.0).to(tl.float32)
        dw1 = tl.load(dw_base + 1, mask=mask_r, other=0.0).to(tl.float32)
        dw2 = tl.load(dw_base + 2, mask=mask_r, other=0.0).to(tl.float32)
        dw3 = tl.load(dw_base + 3, mask=mask_r, other=0.0).to(tl.float32)

        w0 = sw0[None, :] + dw0[:, None]
        w1 = sw1[None, :] + dw1[:, None]
        w2 = sw2[None, :] + dw2[:, None]
        w3 = sw3[None, :] + dw3[:, None]

        ds = tl.load(DS_ptr + rows, mask=mask_r, other=N)
        col_offs = kv_h * HD + offs_hd
        xf0 = tl.load(in_ptr + rows[:, None].to(tl.int64) * stride_in + col_offs[None, :], mask=mc, other=0.0).to(tl.float32)
        y = xf0 * w0

        v1 = mask_r & (rows >= 1)
        p1 = tl.maximum(rows - 1, 0)
        s1 = tl.where(v1 & ((rows - 1) >= ds), 1.0, 0.0)
        x1 = tl.load(in_ptr + p1[:, None].to(tl.int64) * stride_in + col_offs[None, :], mask=v1[:, None] & mask_hd[None, :], other=0.0).to(tl.float32)
        y = y + (x1 * s1[:, None]) * w1

        v2 = mask_r & (rows >= 2)
        p2 = tl.maximum(rows - 2, 0)
        s2 = tl.where(v2 & ((rows - 2) >= ds), 1.0, 0.0)
        x2 = tl.load(in_ptr + p2[:, None].to(tl.int64) * stride_in + col_offs[None, :], mask=v2[:, None] & mask_hd[None, :], other=0.0).to(tl.float32)
        y = y + (x2 * s2[:, None]) * w2

        v3 = mask_r & (rows >= 3)
        p3 = tl.maximum(rows - 3, 0)
        s3 = tl.where(v3 & ((rows - 3) >= ds), 1.0, 0.0)
        x3 = tl.load(in_ptr + p3[:, None].to(tl.int64) * stride_in + col_offs[None, :], mask=v3[:, None] & mask_hd[None, :], other=0.0).to(tl.float32)
        y = y + (x3 * s3[:, None]) * w3

        # Preserve exact intermediate bf16 rounding of `dynamic_sconv` before `l2_clip` / `unweighted_rms_norm_f32`
        conv_f = ((y + xf0) * inv_3).to(tl.bfloat16).to(tl.float32)
        sq_sum = tl.sum(conv_f * conv_f, axis=1)[:, None]
        if is_v:
            rstd = tl.rsqrt(sq_sum * (1.0 / HD) + eps)
            out_bf16 = (conv_f * rstd).to(tl.bfloat16)
            tl.store(V_OUT_ptr + rows[:, None].to(tl.int64) * C_kv + col_offs[None, :], out_bf16, mask=mc)
        else:
            norm = tl.sqrt(sq_sum)
            out_bf16 = (conv_f * tl.minimum(qk_clip / (norm + 1e-6), 1.0)).to(tl.bfloat16)
            tl.store(K_OUT_ptr + rows[:, None].to(tl.int64) * C_kv + col_offs[None, :], out_bf16, mask=mc)

    @triton.jit(do_not_specialize=["N"])
    def _infer_sliding_qkv_prep_kernel(
        FUSED_ptr, Q_SCALE_ptr, REL_SCALE_ptr, KW_ptr, VW_ptr, DS_ptr,
        Q_OUT_ptr, K_OUT_ptr, V_OUT_ptr, REL_OUT_ptr, SINK_OUT_ptr,
        stride_fn,
        off_q, off_k, off_v, off_rel, off_sink,
        N, H: tl.constexpr, KV: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr,
        qk_clip, rel_clip, eps, inv_sqrt5,
        BLOCK_R: tl.constexpr,
        BLOCK_HD: tl.constexpr,
        BLOCK_DR: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_sub = tl.program_id(1)
        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_r = rows < N
        rows_i64 = rows.to(tl.int64)
        offs_hd = tl.arange(0, BLOCK_HD)
        mask_hd = offs_hd < HD
        mc = mask_r[:, None] & mask_hd[None, :]

        if pid_sub < H:
            pid_h = pid_sub
            qs = tl.load(Q_SCALE_ptr + pid_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
            q_raw = tl.load(
                FUSED_ptr + rows_i64[:, None] * stride_fn + (off_q + pid_h * HD) + offs_hd[None, :],
                mask=mc, other=0.0,
            ).to(tl.float32)
            qf = q_raw * qs[None, :]
            q_norm = tl.sqrt(tl.sum(qf * qf, axis=1))[:, None]
            q_out = (qf * tl.minimum(qk_clip / (q_norm + 1e-6), 1.0)).to(tl.bfloat16)
            tl.store(Q_OUT_ptr + rows_i64[:, None] * (H * HD) + pid_h * HD + offs_hd[None, :], q_out, mask=mc)

            offs_dr = tl.arange(0, BLOCK_DR)
            mask_dr = offs_dr < DR
            m_rel = mask_r[:, None] & mask_dr[None, :]
            rs = tl.load(REL_SCALE_ptr + pid_h * DR + offs_dr, mask=mask_dr, other=0.0).to(tl.float32)
            r_raw = tl.load(
                FUSED_ptr + rows_i64[:, None] * stride_fn + (off_rel + pid_h * DR) + offs_dr[None, :],
                mask=m_rel, other=0.0,
            ).to(tl.float32)
            rf = r_raw * rs[None, :]
            r_norm = tl.sqrt(tl.sum(rf * rf, axis=1))[:, None]
            r_out = (rf * tl.minimum(rel_clip / (r_norm + 1e-6), 1.0)).to(tl.bfloat16)
            tl.store(REL_OUT_ptr + rows_i64[:, None] * (H * DR) + pid_h * DR + offs_dr[None, :], r_out, mask=m_rel)

            sink_f = tl.load(FUSED_ptr + rows_i64 * stride_fn + (off_sink + pid_h), mask=mask_r, other=0.0).to(tl.float32)
            tl.store(SINK_OUT_ptr + rows_i64 * H + pid_h, sink_f, mask=mask_r)
        else:
            pid_kv = pid_sub - H
            is_v = pid_kv >= KV
            kv_h = tl.where(is_v, pid_kv - KV, pid_kv)
            C_kv = KV * HD
            w_ptr = tl.where(is_v, VW_ptr, KW_ptr)
            col_base = tl.where(is_v, off_v, off_k) + kv_h * HD + offs_hd

            w0 = tl.load(w_ptr + 0 * C_kv + kv_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
            w1 = tl.load(w_ptr + 1 * C_kv + kv_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + 2 * C_kv + kv_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
            w3 = tl.load(w_ptr + 3 * C_kv + kv_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)

            ds = tl.load(DS_ptr + rows, mask=mask_r, other=N)
            xf0 = tl.load(FUSED_ptr + rows_i64[:, None] * stride_fn + col_base[None, :], mask=mc, other=0.0).to(tl.float32)
            y = xf0 * w0[None, :]

            v1 = mask_r & (rows >= 1)
            p1 = tl.maximum(rows - 1, 0)
            s1 = tl.where(v1 & ((rows - 1) >= ds), 1.0, 0.0)
            x1 = tl.load(FUSED_ptr + p1[:, None].to(tl.int64) * stride_fn + col_base[None, :], mask=v1[:, None] & mask_hd[None, :], other=0.0).to(tl.float32)
            y = y + (x1 * s1[:, None]) * w1[None, :]

            v2 = mask_r & (rows >= 2)
            p2 = tl.maximum(rows - 2, 0)
            s2 = tl.where(v2 & ((rows - 2) >= ds), 1.0, 0.0)
            x2 = tl.load(FUSED_ptr + p2[:, None].to(tl.int64) * stride_fn + col_base[None, :], mask=v2[:, None] & mask_hd[None, :], other=0.0).to(tl.float32)
            y = y + (x2 * s2[:, None]) * w2[None, :]

            v3 = mask_r & (rows >= 3)
            p3 = tl.maximum(rows - 3, 0)
            s3 = tl.where(v3 & ((rows - 3) >= ds), 1.0, 0.0)
            x3 = tl.load(FUSED_ptr + p3[:, None].to(tl.int64) * stride_fn + col_base[None, :], mask=v3[:, None] & mask_hd[None, :], other=0.0).to(tl.float32)
            y = y + (x3 * s3[:, None]) * w3[None, :]

            conv_f = ((y + xf0) * inv_sqrt5).to(tl.bfloat16).to(tl.float32)
            sq_sum = tl.sum(conv_f * conv_f, axis=1)[:, None]
            if is_v:
                rstd = tl.rsqrt(sq_sum * (1.0 / HD) + eps)
                out_bf16 = (conv_f * rstd).to(tl.bfloat16)
                tl.store(V_OUT_ptr + rows_i64[:, None] * C_kv + kv_h * HD + offs_hd[None, :], out_bf16, mask=mc)
            else:
                norm = tl.sqrt(sq_sum)
                out_bf16 = (conv_f * tl.minimum(qk_clip / (norm + 1e-6), 1.0)).to(tl.bfloat16)
                tl.store(K_OUT_ptr + rows_i64[:, None] * C_kv + kv_h * HD + offs_hd[None, :], out_bf16, mask=mc)

    @triton.jit(do_not_specialize=["N"])
    def _infer_full_qkv_prep_kernel(
        QFUSED_ptr, K_IN_ptr, V_IN_ptr,
        Q_SCALE_ptr, REL_SCALE_ptr, LS_ptr, KSW_ptr, VSW_ptr, DS_ptr,
        Q_OUT_ptr, K_OUT_ptr, V_OUT_ptr, REL_OUT_ptr, SINK_OUT_ptr,
        stride_qfn, stride_kn, stride_vn,
        off_q, off_rel, off_sink,
        N, H: tl.constexpr, KV: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr,
        qk_clip, rel_clip, eps, inv_3,
        APPLY_LOG_SCALE: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_HD: tl.constexpr,
        BLOCK_DR: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_sub = tl.program_id(1)
        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_r = rows < N
        rows_i64 = rows.to(tl.int64)
        offs_hd = tl.arange(0, BLOCK_HD)
        mask_hd = offs_hd < HD
        mc = mask_r[:, None] & mask_hd[None, :]

        if pid_sub < H:
            pid_h = pid_sub
            qs = tl.load(Q_SCALE_ptr + pid_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
            q_raw = tl.load(
                QFUSED_ptr + rows_i64[:, None] * stride_qfn + (off_q + pid_h * HD) + offs_hd[None, :],
                mask=mc, other=0.0,
            ).to(tl.float32)
            qf = q_raw * qs[None, :]
            q_norm = tl.sqrt(tl.sum(qf * qf, axis=1))[:, None]
            q_clip_bf16 = (qf * tl.minimum(qk_clip / (q_norm + 1e-6), 1.0)).to(tl.bfloat16)

            offs_dr = tl.arange(0, BLOCK_DR)
            mask_dr = offs_dr < DR
            m_rel = mask_r[:, None] & mask_dr[None, :]
            rs = tl.load(REL_SCALE_ptr + pid_h * DR + offs_dr, mask=mask_dr, other=0.0).to(tl.float32)
            r_raw = tl.load(
                QFUSED_ptr + rows_i64[:, None] * stride_qfn + (off_rel + pid_h * DR) + offs_dr[None, :],
                mask=m_rel, other=0.0,
            ).to(tl.float32)
            rf = r_raw * rs[None, :]
            r_norm = tl.sqrt(tl.sum(rf * rf, axis=1))[:, None]
            r_clip_bf16 = (rf * tl.minimum(rel_clip / (r_norm + 1e-6), 1.0)).to(tl.bfloat16)

            if APPLY_LOG_SCALE:
                ls = tl.load(LS_ptr + rows, mask=mask_r, other=1.0).to(tl.float32)[:, None]
                q_out = (q_clip_bf16.to(tl.float32) * ls).to(tl.bfloat16)
                r_out = (r_clip_bf16.to(tl.float32) * ls).to(tl.bfloat16)
            else:
                q_out = q_clip_bf16
                r_out = r_clip_bf16

            tl.store(Q_OUT_ptr + rows_i64[:, None] * (H * HD) + pid_h * HD + offs_hd[None, :], q_out, mask=mc)
            tl.store(REL_OUT_ptr + rows_i64[:, None] * (H * DR) + pid_h * DR + offs_dr[None, :], r_out, mask=m_rel)

            sink_f = tl.load(QFUSED_ptr + rows_i64 * stride_qfn + (off_sink + pid_h), mask=mask_r, other=0.0).to(tl.float32)
            tl.store(SINK_OUT_ptr + rows_i64 * H + pid_h, sink_f, mask=mask_r)
        else:
            pid_kv = pid_sub - H
            is_v = pid_kv >= KV
            kv_h = tl.where(is_v, pid_kv - KV, pid_kv)
            C_kv = KV * HD
            in_ptr = tl.where(is_v, V_IN_ptr, K_IN_ptr)
            sw_ptr = tl.where(is_v, VSW_ptr, KSW_ptr)
            stride_in = tl.where(is_v, stride_vn, stride_kn)

            sw0 = tl.load(sw_ptr + 0 * C_kv + kv_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
            sw1 = tl.load(sw_ptr + 1 * C_kv + kv_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
            sw2 = tl.load(sw_ptr + 2 * C_kv + kv_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)
            sw3 = tl.load(sw_ptr + 3 * C_kv + kv_h * HD + offs_hd, mask=mask_hd, other=0.0).to(tl.float32)

            dw_base = in_ptr + rows_i64 * stride_in + (C_kv + kv_h * 4)
            dw0 = tl.load(dw_base + 0, mask=mask_r, other=0.0).to(tl.float32)
            dw1 = tl.load(dw_base + 1, mask=mask_r, other=0.0).to(tl.float32)
            dw2 = tl.load(dw_base + 2, mask=mask_r, other=0.0).to(tl.float32)
            dw3 = tl.load(dw_base + 3, mask=mask_r, other=0.0).to(tl.float32)

            w0 = sw0[None, :] + dw0[:, None]
            w1 = sw1[None, :] + dw1[:, None]
            w2 = sw2[None, :] + dw2[:, None]
            w3 = sw3[None, :] + dw3[:, None]

            ds = tl.load(DS_ptr + rows, mask=mask_r, other=N)
            col_offs = kv_h * HD + offs_hd
            xf0 = tl.load(in_ptr + rows_i64[:, None] * stride_in + col_offs[None, :], mask=mc, other=0.0).to(tl.float32)
            y = xf0 * w0

            v1 = mask_r & (rows >= 1)
            p1 = tl.maximum(rows - 1, 0)
            s1 = tl.where(v1 & ((rows - 1) >= ds), 1.0, 0.0)
            x1 = tl.load(in_ptr + p1[:, None].to(tl.int64) * stride_in + col_offs[None, :], mask=v1[:, None] & mask_hd[None, :], other=0.0).to(tl.float32)
            y = y + (x1 * s1[:, None]) * w1

            v2 = mask_r & (rows >= 2)
            p2 = tl.maximum(rows - 2, 0)
            s2 = tl.where(v2 & ((rows - 2) >= ds), 1.0, 0.0)
            x2 = tl.load(in_ptr + p2[:, None].to(tl.int64) * stride_in + col_offs[None, :], mask=v2[:, None] & mask_hd[None, :], other=0.0).to(tl.float32)
            y = y + (x2 * s2[:, None]) * w2

            v3 = mask_r & (rows >= 3)
            p3 = tl.maximum(rows - 3, 0)
            s3 = tl.where(v3 & ((rows - 3) >= ds), 1.0, 0.0)
            x3 = tl.load(in_ptr + p3[:, None].to(tl.int64) * stride_in + col_offs[None, :], mask=v3[:, None] & mask_hd[None, :], other=0.0).to(tl.float32)
            y = y + (x3 * s3[:, None]) * w3

            conv_f = ((y + xf0) * inv_3).to(tl.bfloat16).to(tl.float32)
            sq_sum = tl.sum(conv_f * conv_f, axis=1)[:, None]
            if is_v:
                rstd = tl.rsqrt(sq_sum * (1.0 / HD) + eps)
                out_bf16 = (conv_f * rstd).to(tl.bfloat16)
                tl.store(V_OUT_ptr + rows_i64[:, None] * C_kv + col_offs[None, :], out_bf16, mask=mc)
            else:
                norm = tl.sqrt(sq_sum)
                out_bf16 = (conv_f * tl.minimum(qk_clip / (norm + 1e-6), 1.0)).to(tl.bfloat16)
                tl.store(K_OUT_ptr + rows_i64[:, None] * C_kv + col_offs[None, :], out_bf16, mask=mc)

    @triton.jit(do_not_specialize=["N"])
    def _infer_sigmoid_gate_mul_kernel(
        ATTN_ptr, FUSED_ptr, OUT_ptr,
        stride_an, stride_fn, off_gate,
        N, C,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = (rows[:, None] < N) & (cols[None, :] < C)
        rows_i64 = rows.to(tl.int64)

        a = tl.load(ATTN_ptr + rows_i64[:, None] * stride_an + cols[None, :], mask=mc, other=0.0).to(tl.float32)
        g = tl.load(FUSED_ptr + rows_i64[:, None] * stride_fn + (off_gate + cols[None, :]), mask=mc, other=0.0).to(tl.float32)
        out = (a * tl.sigmoid(g)).to(tl.bfloat16)
        tl.store(OUT_ptr + rows_i64[:, None] * C + cols[None, :], out, mask=mc)

    @triton.jit(do_not_specialize=["N"])
    def _infer_swiglu_softcap_kernel(
        GU_ptr, OUT_ptr,
        stride_gun,
        N, I,
        gate_cap, inv_gate_cap, up_cap, inv_up_cap,
        USE_LIBDEVICE_TANH: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = (rows[:, None] < N) & (cols[None, :] < I)
        rows_i64 = rows.to(tl.int64)

        g = tl.load(GU_ptr + rows_i64[:, None] * stride_gun + cols[None, :], mask=mc, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + rows_i64[:, None] * stride_gun + (I + cols[None, :]), mask=mc, other=0.0).to(tl.float32)
        gx = g * inv_gate_cap
        ux = u * inv_up_cap
        if USE_LIBDEVICE_TANH:
            sg = _tl_libdevice.tanh(gx) * gate_cap
            su = _tl_libdevice.tanh(ux) * up_cap
        else:
            sg = (2.0 * tl.sigmoid(2.0 * gx) - 1.0) * gate_cap
            su = (2.0 * tl.sigmoid(2.0 * ux) - 1.0) * up_cap
        act = (sg * tl.sigmoid(g) * su).to(tl.bfloat16)
        tl.store(OUT_ptr + rows_i64[:, None] * I + cols[None, :], act, mask=mc)

    @triton.jit(do_not_specialize=["N"])
    def _infer_static_sconv_scale_res_kernel(
        X_ptr, W_ptr, DS_ptr, SCALE_ptr, RES_ptr, OUT_ptr,
        stride_xn, stride_rn, stride_on,
        N, C, inv_sqrt5,
        HAS_SCALE: tl.constexpr,
        HAS_RES: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = rows < N
        mask_c = cols < C
        mc2 = mask_n[:, None] & mask_c[None, :]

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        ds = tl.load(DS_ptr + rows, mask=mask_n, other=N)
        xf0 = tl.load(X_ptr + rows[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=mc2, other=0.0).to(tl.float32)
        y = xf0 * w0[None, :]

        v1 = mask_n & (rows >= 1)
        p1 = tl.maximum(rows - 1, 0)
        s1 = tl.where(v1 & ((rows - 1) >= ds), 1.0, 0.0)
        x1 = tl.load(X_ptr + p1[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=v1[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        y = y + (x1 * s1[:, None]) * w1[None, :]

        v2 = mask_n & (rows >= 2)
        p2 = tl.maximum(rows - 2, 0)
        s2 = tl.where(v2 & ((rows - 2) >= ds), 1.0, 0.0)
        x2 = tl.load(X_ptr + p2[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=v2[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        y = y + (x2 * s2[:, None]) * w2[None, :]

        v3 = mask_n & (rows >= 3)
        p3 = tl.maximum(rows - 3, 0)
        s3 = tl.where(v3 & ((rows - 3) >= ds), 1.0, 0.0)
        x3 = tl.load(X_ptr + p3[:, None].to(tl.int64) * stride_xn + cols[None, :], mask=v3[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        y = y + (x3 * s3[:, None]) * w3[None, :]

        # Preserve exact intermediate bf16 rounding of `static_sconv(...).float()`
        out_f = ((y + xf0) * inv_sqrt5).to(tl.bfloat16).to(tl.float32)
        if HAS_SCALE:
            sc = tl.load(SCALE_ptr + cols, mask=mask_c, other=1.0).to(tl.float32)
            out_f = out_f * sc[None, :]
        if HAS_RES:
            res_f = tl.load(RES_ptr + rows[:, None].to(tl.int64) * stride_rn + cols[None, :], mask=mc2, other=0.0).to(tl.float32)
            out_f = res_f + out_f

        if OUT_BF16:
            tl.store(OUT_ptr + rows[:, None].to(tl.int64) * stride_on + cols[None, :], out_f.to(tl.bfloat16), mask=mc2)
        else:
            tl.store(OUT_ptr + rows[:, None].to(tl.int64) * stride_on + cols[None, :], out_f, mask=mc2)

    @triton.jit(do_not_specialize=["N", "nb"])
    def _infer_ar1_rms_norm_kernel(
        P_ptr, Q_ptr, W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr,
        B6_ptr, B7_ptr, B8_ptr, B9_ptr, B10_ptr, B11_ptr,
        OUT_ptr,
        stride_pn, stride_bn, stride_on,
        N, nb, scale, eps,
        D: tl.constexpr,
        HAS_QUERY: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D

        if HAS_WEIGHT:
            w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if HAS_QUERY:
            q = tl.load(Q_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale

        row0 = pid * ROWS_PER_CTA
        for r in range(ROWS_PER_CTA):
            row = row0 + r
            if row < N:
                p_raw = tl.load(P_ptr + row.to(tl.int64) * stride_pn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
                vp = p_raw * rstd_p
                o_off = row.to(tl.int64) * stride_on + offs_d
                if not HAS_QUERY:
                    y = vp * w if HAS_WEIGHT else vp
                    tl.store(OUT_ptr + o_off, y.to(tl.bfloat16), mask=mask_d)
                else:
                    lp = tl.sum(vp * q, axis=0)
                    m = lp
                    b_off = row.to(tl.int64) * stride_bn + offs_d
                    l0 = lp; l1 = lp; l2 = lp; l3 = lp; l4 = lp; l5 = lp
                    l6 = lp; l7 = lp; l8 = lp; l9 = lp; l10 = lp; l11 = lp
                    if nb > 0:
                        bk = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l0 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l0)
                    if nb > 1:
                        bk = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l1 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l1)
                    if nb > 2:
                        bk = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l2 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l2)
                    if nb > 3:
                        bk = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l3 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l3)
                    if nb > 4:
                        bk = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l4 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l4)
                    if nb > 5:
                        bk = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l5 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l5)
                    if nb > 6:
                        bk = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l6 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l6)
                    if nb > 7:
                        bk = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l7 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l7)
                    if nb > 8:
                        bk = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l8 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l8)
                    if nb > 9:
                        bk = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l9 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l9)
                    if nb > 10:
                        bk = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l10 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l10)
                    if nb > 11:
                        bk = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l11 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l11)

                    ep = tl.exp(lp - m)
                    den = ep
                    e0 = tl.exp(l0 - m); e1 = tl.exp(l1 - m); e2 = tl.exp(l2 - m); e3 = tl.exp(l3 - m)
                    e4 = tl.exp(l4 - m); e5 = tl.exp(l5 - m); e6 = tl.exp(l6 - m); e7 = tl.exp(l7 - m)
                    e8 = tl.exp(l8 - m); e9 = tl.exp(l9 - m); e10 = tl.exp(l10 - m); e11 = tl.exp(l11 - m)
                    if nb > 0: den += e0
                    if nb > 1: den += e1
                    if nb > 2: den += e2
                    if nb > 3: den += e3
                    if nb > 4: den += e4
                    if nb > 5: den += e5
                    if nb > 6: den += e6
                    if nb > 7: den += e7
                    if nb > 8: den += e8
                    if nb > 9: den += e9
                    if nb > 10: den += e10
                    if nb > 11: den += e11

                    inv_den = 1.0 / den
                    out = (ep * inv_den) * vp
                    if nb > 0:
                        bk = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e0 * inv_den) * bk
                    if nb > 1:
                        bk = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e1 * inv_den) * bk
                    if nb > 2:
                        bk = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e2 * inv_den) * bk
                    if nb > 3:
                        bk = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e3 * inv_den) * bk
                    if nb > 4:
                        bk = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e4 * inv_den) * bk
                    if nb > 5:
                        bk = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e5 * inv_den) * bk
                    if nb > 6:
                        bk = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e6 * inv_den) * bk
                    if nb > 7:
                        bk = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e7 * inv_den) * bk
                    if nb > 8:
                        bk = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e8 * inv_den) * bk
                    if nb > 9:
                        bk = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e9 * inv_den) * bk
                    if nb > 10:
                        bk = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e10 * inv_den) * bk
                    if nb > 11:
                        bk = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e11 * inv_den) * bk

                    rstd_m = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
                    y = (out * rstd_m) * w if HAS_WEIGHT else (out * rstd_m)
                    tl.store(OUT_ptr + o_off, y.to(tl.bfloat16), mask=mask_d)

    @triton.jit(do_not_specialize=["N", "nb"])
    def _infer_ar3_single_cta_rms_norm_kernel(
        P_ptr, Q_ptr, W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr,
        B6_ptr, B7_ptr, B8_ptr, B9_ptr, B10_ptr, B11_ptr,
        Q_OUT_ptr, K_OUT_ptr, V_OUT_ptr,
        stride_pn, stride_bn, stride_on,
        N, nb, scale, eps,
        D: tl.constexpr,
        HAS_QUERY: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D

        wq = tl.load(W_ptr + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wk = tl.load(W_ptr + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wv = tl.load(W_ptr + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if HAS_QUERY:
            q0 = tl.load(Q_ptr + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
            q1 = tl.load(Q_ptr + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
            q2 = tl.load(Q_ptr + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale

        row0 = pid * ROWS_PER_CTA
        for r in range(ROWS_PER_CTA):
            row = row0 + r
            if row < N:
                p_raw = tl.load(P_ptr + row.to(tl.int64) * stride_pn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
                vp = p_raw * rstd_p
                o_off = row.to(tl.int64) * stride_on + offs_d
                if not HAS_QUERY:
                    tl.store(Q_OUT_ptr + o_off, (vp * wq).to(tl.bfloat16), mask=mask_d)
                    tl.store(K_OUT_ptr + o_off, (vp * wk).to(tl.bfloat16), mask=mask_d)
                    tl.store(V_OUT_ptr + o_off, (vp * wv).to(tl.bfloat16), mask=mask_d)
                else:
                    lp0 = tl.sum(vp * q0, axis=0); lp1 = tl.sum(vp * q1, axis=0); lp2 = tl.sum(vp * q2, axis=0)
                    m0 = lp0; m1 = lp1; m2 = lp2
                    b_off = row.to(tl.int64) * stride_bn + offs_d
                    l0_0 = lp0; l0_1 = lp1; l0_2 = lp2
                    l1_0 = lp0; l1_1 = lp1; l1_2 = lp2
                    l2_0 = lp0; l2_1 = lp1; l2_2 = lp2
                    l3_0 = lp0; l3_1 = lp1; l3_2 = lp2
                    l4_0 = lp0; l4_1 = lp1; l4_2 = lp2
                    l5_0 = lp0; l5_1 = lp1; l5_2 = lp2
                    l6_0 = lp0; l6_1 = lp1; l6_2 = lp2
                    l7_0 = lp0; l7_1 = lp1; l7_2 = lp2
                    l8_0 = lp0; l8_1 = lp1; l8_2 = lp2
                    l9_0 = lp0; l9_1 = lp1; l9_2 = lp2
                    l10_0 = lp0; l10_1 = lp1; l10_2 = lp2
                    l11_0 = lp0; l11_1 = lp1; l11_2 = lp2

                    if nb > 0:
                        bk = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l0_0 = tl.sum(bk * q0, axis=0); l0_1 = tl.sum(bk * q1, axis=0); l0_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l0_0); m1 = tl.maximum(m1, l0_1); m2 = tl.maximum(m2, l0_2)
                    if nb > 1:
                        bk = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l1_0 = tl.sum(bk * q0, axis=0); l1_1 = tl.sum(bk * q1, axis=0); l1_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l1_0); m1 = tl.maximum(m1, l1_1); m2 = tl.maximum(m2, l1_2)
                    if nb > 2:
                        bk = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l2_0 = tl.sum(bk * q0, axis=0); l2_1 = tl.sum(bk * q1, axis=0); l2_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l2_0); m1 = tl.maximum(m1, l2_1); m2 = tl.maximum(m2, l2_2)
                    if nb > 3:
                        bk = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l3_0 = tl.sum(bk * q0, axis=0); l3_1 = tl.sum(bk * q1, axis=0); l3_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l3_0); m1 = tl.maximum(m1, l3_1); m2 = tl.maximum(m2, l3_2)
                    if nb > 4:
                        bk = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l4_0 = tl.sum(bk * q0, axis=0); l4_1 = tl.sum(bk * q1, axis=0); l4_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l4_0); m1 = tl.maximum(m1, l4_1); m2 = tl.maximum(m2, l4_2)
                    if nb > 5:
                        bk = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l5_0 = tl.sum(bk * q0, axis=0); l5_1 = tl.sum(bk * q1, axis=0); l5_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l5_0); m1 = tl.maximum(m1, l5_1); m2 = tl.maximum(m2, l5_2)
                    if nb > 6:
                        bk = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l6_0 = tl.sum(bk * q0, axis=0); l6_1 = tl.sum(bk * q1, axis=0); l6_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l6_0); m1 = tl.maximum(m1, l6_1); m2 = tl.maximum(m2, l6_2)
                    if nb > 7:
                        bk = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l7_0 = tl.sum(bk * q0, axis=0); l7_1 = tl.sum(bk * q1, axis=0); l7_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l7_0); m1 = tl.maximum(m1, l7_1); m2 = tl.maximum(m2, l7_2)
                    if nb > 8:
                        bk = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l8_0 = tl.sum(bk * q0, axis=0); l8_1 = tl.sum(bk * q1, axis=0); l8_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l8_0); m1 = tl.maximum(m1, l8_1); m2 = tl.maximum(m2, l8_2)
                    if nb > 9:
                        bk = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l9_0 = tl.sum(bk * q0, axis=0); l9_1 = tl.sum(bk * q1, axis=0); l9_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l9_0); m1 = tl.maximum(m1, l9_1); m2 = tl.maximum(m2, l9_2)
                    if nb > 10:
                        bk = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l10_0 = tl.sum(bk * q0, axis=0); l10_1 = tl.sum(bk * q1, axis=0); l10_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l10_0); m1 = tl.maximum(m1, l10_1); m2 = tl.maximum(m2, l10_2)
                    if nb > 11:
                        bk = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l11_0 = tl.sum(bk * q0, axis=0); l11_1 = tl.sum(bk * q1, axis=0); l11_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l11_0); m1 = tl.maximum(m1, l11_1); m2 = tl.maximum(m2, l11_2)

                    ep0 = tl.exp(lp0 - m0); ep1 = tl.exp(lp1 - m1); ep2 = tl.exp(lp2 - m2)
                    den0 = ep0; den1 = ep1; den2 = ep2
                    e0_0 = tl.exp(l0_0 - m0); e0_1 = tl.exp(l0_1 - m1); e0_2 = tl.exp(l0_2 - m2)
                    e1_0 = tl.exp(l1_0 - m0); e1_1 = tl.exp(l1_1 - m1); e1_2 = tl.exp(l1_2 - m2)
                    e2_0 = tl.exp(l2_0 - m0); e2_1 = tl.exp(l2_1 - m1); e2_2 = tl.exp(l2_2 - m2)
                    e3_0 = tl.exp(l3_0 - m0); e3_1 = tl.exp(l3_1 - m1); e3_2 = tl.exp(l3_2 - m2)
                    e4_0 = tl.exp(l4_0 - m0); e4_1 = tl.exp(l4_1 - m1); e4_2 = tl.exp(l4_2 - m2)
                    e5_0 = tl.exp(l5_0 - m0); e5_1 = tl.exp(l5_1 - m1); e5_2 = tl.exp(l5_2 - m2)
                    e6_0 = tl.exp(l6_0 - m0); e6_1 = tl.exp(l6_1 - m1); e6_2 = tl.exp(l6_2 - m2)
                    e7_0 = tl.exp(l7_0 - m0); e7_1 = tl.exp(l7_1 - m1); e7_2 = tl.exp(l7_2 - m2)
                    e8_0 = tl.exp(l8_0 - m0); e8_1 = tl.exp(l8_1 - m1); e8_2 = tl.exp(l8_2 - m2)
                    e9_0 = tl.exp(l9_0 - m0); e9_1 = tl.exp(l9_1 - m1); e9_2 = tl.exp(l9_2 - m2)
                    e10_0 = tl.exp(l10_0 - m0); e10_1 = tl.exp(l10_1 - m1); e10_2 = tl.exp(l10_2 - m2)
                    e11_0 = tl.exp(l11_0 - m0); e11_1 = tl.exp(l11_1 - m1); e11_2 = tl.exp(l11_2 - m2)
                    if nb > 0: den0 += e0_0; den1 += e0_1; den2 += e0_2
                    if nb > 1: den0 += e1_0; den1 += e1_1; den2 += e1_2
                    if nb > 2: den0 += e2_0; den1 += e2_1; den2 += e2_2
                    if nb > 3: den0 += e3_0; den1 += e3_1; den2 += e3_2
                    if nb > 4: den0 += e4_0; den1 += e4_1; den2 += e4_2
                    if nb > 5: den0 += e5_0; den1 += e5_1; den2 += e5_2
                    if nb > 6: den0 += e6_0; den1 += e6_1; den2 += e6_2
                    if nb > 7: den0 += e7_0; den1 += e7_1; den2 += e7_2
                    if nb > 8: den0 += e8_0; den1 += e8_1; den2 += e8_2
                    if nb > 9: den0 += e9_0; den1 += e9_1; den2 += e9_2
                    if nb > 10: den0 += e10_0; den1 += e10_1; den2 += e10_2
                    if nb > 11: den0 += e11_0; den1 += e11_1; den2 += e11_2

                    id0 = 1.0 / den0; id1 = 1.0 / den1; id2 = 1.0 / den2
                    out0 = (ep0 * id0) * vp; out1 = (ep1 * id1) * vp; out2 = (ep2 * id2) * vp
                    if nb > 0:
                        bk = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e0_0 * id0) * bk; out1 += (e0_1 * id1) * bk; out2 += (e0_2 * id2) * bk
                    if nb > 1:
                        bk = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e1_0 * id0) * bk; out1 += (e1_1 * id1) * bk; out2 += (e1_2 * id2) * bk
                    if nb > 2:
                        bk = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e2_0 * id0) * bk; out1 += (e2_1 * id1) * bk; out2 += (e2_2 * id2) * bk
                    if nb > 3:
                        bk = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e3_0 * id0) * bk; out1 += (e3_1 * id1) * bk; out2 += (e3_2 * id2) * bk
                    if nb > 4:
                        bk = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e4_0 * id0) * bk; out1 += (e4_1 * id1) * bk; out2 += (e4_2 * id2) * bk
                    if nb > 5:
                        bk = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e5_0 * id0) * bk; out1 += (e5_1 * id1) * bk; out2 += (e5_2 * id2) * bk
                    if nb > 6:
                        bk = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e6_0 * id0) * bk; out1 += (e6_1 * id1) * bk; out2 += (e6_2 * id2) * bk
                    if nb > 7:
                        bk = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e7_0 * id0) * bk; out1 += (e7_1 * id1) * bk; out2 += (e7_2 * id2) * bk
                    if nb > 8:
                        bk = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e8_0 * id0) * bk; out1 += (e8_1 * id1) * bk; out2 += (e8_2 * id2) * bk
                    if nb > 9:
                        bk = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e9_0 * id0) * bk; out1 += (e9_1 * id1) * bk; out2 += (e9_2 * id2) * bk
                    if nb > 10:
                        bk = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e10_0 * id0) * bk; out1 += (e10_1 * id1) * bk; out2 += (e10_2 * id2) * bk
                    if nb > 11:
                        bk = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e11_0 * id0) * bk; out1 += (e11_1 * id1) * bk; out2 += (e11_2 * id2) * bk

                    r0 = tl.rsqrt(tl.sum(out0 * out0, axis=0) * inv_d + eps)
                    r1 = tl.rsqrt(tl.sum(out1 * out1, axis=0) * inv_d + eps)
                    r2 = tl.rsqrt(tl.sum(out2 * out2, axis=0) * inv_d + eps)
                    tl.store(Q_OUT_ptr + o_off, ((out0 * r0) * wq).to(tl.bfloat16), mask=mask_d)
                    tl.store(K_OUT_ptr + o_off, ((out1 * r1) * wk).to(tl.bfloat16), mask=mask_d)
                    tl.store(V_OUT_ptr + o_off, ((out2 * r2) * wv).to(tl.bfloat16), mask=mask_d)

    @triton.jit(do_not_specialize=["N", "nb"])
    def _infer_post_attn_sconv_ar1_kernel(
        X_ptr, SW_ptr, DS_ptr, SCALE_ptr,
        BR_IN_ptr, RES_OUT_ptr, NBR_OUT_ptr,
        Q_ptr, MW_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr,
        B6_ptr, B7_ptr, B8_ptr, B9_ptr, B10_ptr, B11_ptr,
        MH_OUT_ptr,
        stride_xn, stride_brn, stride_rn, stride_bn, stride_mn,
        N, nb, inv_sqrt5, q_scale, eps,
        D: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        IS_BOUNDARY: tl.constexpr,
        HAS_QUERY: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d = 1.0 / D

        w0 = tl.load(SW_ptr + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        w1 = tl.load(SW_ptr + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        w2 = tl.load(SW_ptr + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        w3 = tl.load(SW_ptr + 3 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if HAS_SCALE:
            sc = tl.load(SCALE_ptr + offs_d, mask=mask_d, other=1.0).to(tl.float32)
        mw = tl.load(MW_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if HAS_QUERY:
            q = tl.load(Q_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32) * q_scale

        row0 = pid * ROWS_PER_CTA
        rm3 = row0 - 3
        rm2 = row0 - 2
        rm1 = row0 - 1
        xm3 = tl.load(X_ptr + tl.maximum(rm3, 0).to(tl.int64) * stride_xn + offs_d, mask=mask_d & (rm3 >= 0) & (rm3 < N), other=0.0).to(tl.float32)
        xm2 = tl.load(X_ptr + tl.maximum(rm2, 0).to(tl.int64) * stride_xn + offs_d, mask=mask_d & (rm2 >= 0) & (rm2 < N), other=0.0).to(tl.float32)
        xm1 = tl.load(X_ptr + tl.maximum(rm1, 0).to(tl.int64) * stride_xn + offs_d, mask=mask_d & (rm1 >= 0) & (rm1 < N), other=0.0).to(tl.float32)

        for r in range(ROWS_PER_CTA):
            row = row0 + r
            if row < N:
                r64 = row.to(tl.int64)
                ds = tl.load(DS_ptr + row)
                xf0 = tl.load(X_ptr + r64 * stride_xn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                s1 = tl.where((row >= 1) & ((row - 1) >= ds), 1.0, 0.0)
                s2 = tl.where((row >= 2) & ((row - 2) >= ds), 1.0, 0.0)
                s3 = tl.where((row >= 3) & ((row - 3) >= ds), 1.0, 0.0)
                y = xf0 * w0 + (xm1 * s1) * w1 + (xm2 * s2) * w2 + (xm3 * s3) * w3
                xm3 = xm2
                xm2 = xm1
                xm1 = xf0

                out_f = ((y + xf0) * inv_sqrt5).to(tl.bfloat16).to(tl.float32)
                if HAS_SCALE:
                    out_f = out_f * sc

                br_f = tl.load(BR_IN_ptr + r64 * stride_brn + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                b_off = r64 * stride_bn + offs_d
                if IS_BOUNDARY:
                    rstd_br = tl.rsqrt(tl.sum(br_f * br_f, axis=0) * inv_d + eps)
                    nbr_bf16 = (br_f * rstd_br).to(tl.bfloat16)
                    tl.store(NBR_OUT_ptr + r64 * D + offs_d, nbr_bf16, mask=mask_d)
                    nbr_f = nbr_bf16.to(tl.float32)
                    res_f = out_f
                else:
                    nbr_f = 0.0
                    res_f = br_f + out_f

                tl.store(RES_OUT_ptr + r64 * stride_rn + offs_d, res_f, mask=mask_d)

                rstd_p = tl.rsqrt(tl.sum(res_f * res_f, axis=0) * inv_d + eps)
                vp = res_f * rstd_p
                mh_off = r64 * stride_mn + offs_d

                if not HAS_QUERY:
                    tl.store(MH_OUT_ptr + mh_off, (vp * mw).to(tl.bfloat16), mask=mask_d)
                else:
                    lp = tl.sum(vp * q, axis=0)
                    m = lp
                    l0 = lp; l1 = lp; l2 = lp; l3 = lp; l4 = lp; l5 = lp
                    l6 = lp; l7 = lp; l8 = lp; l9 = lp; l10 = lp; l11 = lp
                    l_br = lp
                    if nb > 0:
                        bk = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l0 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l0)
                    if nb > 1:
                        bk = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l1 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l1)
                    if nb > 2:
                        bk = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l2 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l2)
                    if nb > 3:
                        bk = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l3 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l3)
                    if nb > 4:
                        bk = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l4 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l4)
                    if nb > 5:
                        bk = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l5 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l5)
                    if nb > 6:
                        bk = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l6 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l6)
                    if nb > 7:
                        bk = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l7 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l7)
                    if nb > 8:
                        bk = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l8 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l8)
                    if nb > 9:
                        bk = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l9 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l9)
                    if nb > 10:
                        bk = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l10 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l10)
                    if nb > 11:
                        bk = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l11 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l11)
                    if IS_BOUNDARY:
                        l_br = tl.sum(nbr_f * q, axis=0)
                        m = tl.maximum(m, l_br)

                    ep = tl.exp(lp - m)
                    den = ep
                    e0 = tl.exp(l0 - m); e1 = tl.exp(l1 - m); e2 = tl.exp(l2 - m); e3 = tl.exp(l3 - m)
                    e4 = tl.exp(l4 - m); e5 = tl.exp(l5 - m); e6 = tl.exp(l6 - m); e7 = tl.exp(l7 - m)
                    e8 = tl.exp(l8 - m); e9 = tl.exp(l9 - m); e10 = tl.exp(l10 - m); e11 = tl.exp(l11 - m)
                    e_br = tl.exp(l_br - m)
                    if nb > 0: den += e0
                    if nb > 1: den += e1
                    if nb > 2: den += e2
                    if nb > 3: den += e3
                    if nb > 4: den += e4
                    if nb > 5: den += e5
                    if nb > 6: den += e6
                    if nb > 7: den += e7
                    if nb > 8: den += e8
                    if nb > 9: den += e9
                    if nb > 10: den += e10
                    if nb > 11: den += e11
                    if IS_BOUNDARY:
                        den += e_br

                    inv_den = 1.0 / den
                    out = (ep * inv_den) * vp
                    if nb > 0:
                        bk = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e0 * inv_den) * bk
                    if nb > 1:
                        bk = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e1 * inv_den) * bk
                    if nb > 2:
                        bk = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e2 * inv_den) * bk
                    if nb > 3:
                        bk = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e3 * inv_den) * bk
                    if nb > 4:
                        bk = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e4 * inv_den) * bk
                    if nb > 5:
                        bk = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e5 * inv_den) * bk
                    if nb > 6:
                        bk = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e6 * inv_den) * bk
                    if nb > 7:
                        bk = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e7 * inv_den) * bk
                    if nb > 8:
                        bk = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e8 * inv_den) * bk
                    if nb > 9:
                        bk = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e9 * inv_den) * bk
                    if nb > 10:
                        bk = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e10 * inv_den) * bk
                    if nb > 11:
                        bk = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out += (e11 * inv_den) * bk
                    if IS_BOUNDARY:
                        out += (e_br * inv_den) * nbr_f

                    rstd_m = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
                    tl.store(MH_OUT_ptr + mh_off, ((out * rstd_m) * mw).to(tl.bfloat16), mask=mask_d)

    @triton.jit(do_not_specialize=["N", "nb"])
    def _infer_post_mlp_sconv_ar1_kernel(
        X_ptr, W_ptr, DS_ptr, SCALE_ptr, RES_ptr,
        Q_ptr, MW_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr,
        B6_ptr, B7_ptr, B8_ptr, B9_ptr, B10_ptr, B11_ptr,
        H_OUT_ptr, AR_OUT_ptr,
        stride_xn, stride_rn, stride_bn, stride_hn, stride_on,
        N, nb, inv_sqrt5, inv_d, scale, eps,
        D: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        HAS_QUERY: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        STORE_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row0 = pid * ROWS_PER_CTA
        cols = tl.arange(0, BLOCK_D)
        mask_d = cols < D

        w0 = tl.load(W_ptr + 0 * D + cols, mask=mask_d, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * D + cols, mask=mask_d, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * D + cols, mask=mask_d, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * D + cols, mask=mask_d, other=0.0).to(tl.float32)
        if HAS_SCALE:
            sc = tl.load(SCALE_ptr + cols, mask=mask_d, other=1.0).to(tl.float32)
        if HAS_QUERY:
            q = tl.load(Q_ptr + cols, mask=mask_d, other=0.0).to(tl.float32) * scale
        if HAS_WEIGHT:
            mw = tl.load(MW_ptr + cols, mask=mask_d, other=0.0).to(tl.float32)

        xm3 = tl.load(
            X_ptr + tl.maximum(row0 - 3, 0).to(tl.int64) * stride_xn + cols,
            mask=mask_d & ((row0 - 3) >= 0) & ((row0 - 3) < N),
            other=0.0,
        ).to(tl.float32)
        xm2 = tl.load(
            X_ptr + tl.maximum(row0 - 2, 0).to(tl.int64) * stride_xn + cols,
            mask=mask_d & ((row0 - 2) >= 0) & ((row0 - 2) < N),
            other=0.0,
        ).to(tl.float32)
        xm1 = tl.load(
            X_ptr + tl.maximum(row0 - 1, 0).to(tl.int64) * stride_xn + cols,
            mask=mask_d & ((row0 - 1) >= 0) & ((row0 - 1) < N),
            other=0.0,
        ).to(tl.float32)

        for r in range(ROWS_PER_CTA):
            row = row0 + r
            if row < N:
                row_i64 = row.to(tl.int64)
                ds = tl.load(DS_ptr + row)
                x0 = tl.load(X_ptr + row_i64 * stride_xn + cols, mask=mask_d, other=0.0).to(tl.float32)
                y = x0 * w0
                if (row >= 1) & ((row - 1) >= ds):
                    y += xm1 * w1
                if (row >= 2) & ((row - 2) >= ds):
                    y += xm2 * w2
                if (row >= 3) & ((row - 3) >= ds):
                    y += xm3 * w3
                xm3 = xm2
                xm2 = xm1
                xm1 = x0

                out_f = ((y + x0) * inv_sqrt5).to(tl.bfloat16).to(tl.float32)
                if HAS_SCALE:
                    out_f = out_f * sc
                res_f = tl.load(RES_ptr + row_i64 * stride_rn + cols, mask=mask_d, other=0.0).to(tl.float32)
                nh_bf16 = (res_f + out_f).to(tl.bfloat16)
                if STORE_H:
                    tl.store(H_OUT_ptr + row_i64 * stride_hn + cols, nh_bf16, mask=mask_d)

                p_raw = nh_bf16.to(tl.float32)
                rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
                vp = p_raw * rstd_p
                ar_off = row_i64 * stride_on + cols
                if not HAS_QUERY:
                    normed = vp * mw if HAS_WEIGHT else vp
                    tl.store(AR_OUT_ptr + ar_off, normed.to(tl.bfloat16), mask=mask_d)
                else:
                    b_off = row_i64 * stride_bn + cols
                    lp = tl.sum(vp * q, axis=0)
                    m = lp
                    l0 = lp; l1 = lp; l2 = lp; l3 = lp; l4 = lp; l5 = lp
                    l6 = lp; l7 = lp; l8 = lp; l9 = lp; l10 = lp; l11 = lp
                    if nb > 0:
                        bk = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l0 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l0)
                    if nb > 1:
                        bk = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l1 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l1)
                    if nb > 2:
                        bk = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l2 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l2)
                    if nb > 3:
                        bk = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l3 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l3)
                    if nb > 4:
                        bk = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l4 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l4)
                    if nb > 5:
                        bk = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l5 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l5)
                    if nb > 6:
                        bk = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l6 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l6)
                    if nb > 7:
                        bk = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l7 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l7)
                    if nb > 8:
                        bk = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l8 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l8)
                    if nb > 9:
                        bk = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l9 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l9)
                    if nb > 10:
                        bk = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l10 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l10)
                    if nb > 11:
                        bk = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l11 = tl.sum(bk * q, axis=0); m = tl.maximum(m, l11)

                    ep = tl.exp(lp - m)
                    den = ep
                    e0 = tl.exp(l0 - m); e1 = tl.exp(l1 - m); e2 = tl.exp(l2 - m); e3 = tl.exp(l3 - m)
                    e4 = tl.exp(l4 - m); e5 = tl.exp(l5 - m); e6 = tl.exp(l6 - m); e7 = tl.exp(l7 - m)
                    e8 = tl.exp(l8 - m); e9 = tl.exp(l9 - m); e10 = tl.exp(l10 - m); e11 = tl.exp(l11 - m)
                    if nb > 0: den += e0
                    if nb > 1: den += e1
                    if nb > 2: den += e2
                    if nb > 3: den += e3
                    if nb > 4: den += e4
                    if nb > 5: den += e5
                    if nb > 6: den += e6
                    if nb > 7: den += e7
                    if nb > 8: den += e8
                    if nb > 9: den += e9
                    if nb > 10: den += e10
                    if nb > 11: den += e11
                    inv_den = 1.0 / den
                    out = (ep * inv_den) * vp
                    if nb > 0: out += (e0 * inv_den) * tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    if nb > 1: out += (e1 * inv_den) * tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    if nb > 2: out += (e2 * inv_den) * tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    if nb > 3: out += (e3 * inv_den) * tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    if nb > 4: out += (e4 * inv_den) * tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    if nb > 5: out += (e5 * inv_den) * tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    if nb > 6: out += (e6 * inv_den) * tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    if nb > 7: out += (e7 * inv_den) * tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    if nb > 8: out += (e8 * inv_den) * tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    if nb > 9: out += (e9 * inv_den) * tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    if nb > 10: out += (e10 * inv_den) * tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                    if nb > 11: out += (e11 * inv_den) * tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)

                    rstd = tl.rsqrt(tl.sum(out * out, axis=0) * inv_d + eps)
                    normed = (out * rstd) * mw if HAS_WEIGHT else (out * rstd)
                    tl.store(AR_OUT_ptr + ar_off, normed.to(tl.bfloat16), mask=mask_d)

    @triton.jit(do_not_specialize=["N", "nb"])
    def _infer_post_mlp_sconv_ar3_kernel(
        X_ptr, W_ptr, DS_ptr, SCALE_ptr, RES_ptr,
        Q_ptr, LN_W_ptr,
        B0_ptr, B1_ptr, B2_ptr, B3_ptr, B4_ptr, B5_ptr,
        B6_ptr, B7_ptr, B8_ptr, B9_ptr, B10_ptr, B11_ptr,
        H_OUT_ptr, Q_OUT_ptr, K_OUT_ptr, V_OUT_ptr,
        stride_xn, stride_rn, stride_bn, stride_hn, stride_on,
        N, nb, inv_sqrt5, inv_d, scale, eps,
        D: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        HAS_QUERY: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row0 = pid * ROWS_PER_CTA
        cols = tl.arange(0, BLOCK_D)
        mask_d = cols < D

        xm3 = tl.load(
            X_ptr + tl.maximum(row0 - 3, 0).to(tl.int64) * stride_xn + cols,
            mask=mask_d & ((row0 - 3) >= 0) & ((row0 - 3) < N),
            other=0.0,
        ).to(tl.float32)
        xm2 = tl.load(
            X_ptr + tl.maximum(row0 - 2, 0).to(tl.int64) * stride_xn + cols,
            mask=mask_d & ((row0 - 2) >= 0) & ((row0 - 2) < N),
            other=0.0,
        ).to(tl.float32)
        xm1 = tl.load(
            X_ptr + tl.maximum(row0 - 1, 0).to(tl.int64) * stride_xn + cols,
            mask=mask_d & ((row0 - 1) >= 0) & ((row0 - 1) < N),
            other=0.0,
        ).to(tl.float32)

        for r in range(ROWS_PER_CTA):
            row = row0 + r
            if row < N:
                r64 = row.to(tl.int64)
                ds = tl.load(DS_ptr + row)
                w0 = tl.load(W_ptr + 0 * D + cols, mask=mask_d, other=0.0).to(tl.float32)
                w1 = tl.load(W_ptr + 1 * D + cols, mask=mask_d, other=0.0).to(tl.float32)
                w2 = tl.load(W_ptr + 2 * D + cols, mask=mask_d, other=0.0).to(tl.float32)
                w3 = tl.load(W_ptr + 3 * D + cols, mask=mask_d, other=0.0).to(tl.float32)
                x0 = tl.load(X_ptr + r64 * stride_xn + cols, mask=mask_d, other=0.0).to(tl.float32)
                y = x0 * w0
                if (row >= 1) & ((row - 1) >= ds):
                    y += xm1 * w1
                if (row >= 2) & ((row - 2) >= ds):
                    y += xm2 * w2
                if (row >= 3) & ((row - 3) >= ds):
                    y += xm3 * w3
                xm3 = xm2
                xm2 = xm1
                xm1 = x0

                out_f = ((y + x0) * inv_sqrt5).to(tl.bfloat16).to(tl.float32)
                if HAS_SCALE:
                    sc = tl.load(SCALE_ptr + cols, mask=mask_d, other=1.0).to(tl.float32)
                    out_f = out_f * sc
                res_f = tl.load(RES_ptr + r64 * stride_rn + cols, mask=mask_d, other=0.0).to(tl.float32)
                nh_bf16 = (res_f + out_f).to(tl.bfloat16)
                tl.store(H_OUT_ptr + r64 * stride_hn + cols, nh_bf16, mask=mask_d)

                p_raw = nh_bf16.to(tl.float32)
                rstd_p = tl.rsqrt(tl.sum(p_raw * p_raw, axis=0) * inv_d + eps)
                vp = p_raw * rstd_p
                o_off = r64 * stride_on + cols
                if not HAS_QUERY:
                    wq = tl.load(LN_W_ptr + 0 * D + cols, mask=mask_d, other=0.0).to(tl.float32)
                    wk = tl.load(LN_W_ptr + 1 * D + cols, mask=mask_d, other=0.0).to(tl.float32)
                    wv = tl.load(LN_W_ptr + 2 * D + cols, mask=mask_d, other=0.0).to(tl.float32)
                    tl.store(Q_OUT_ptr + o_off, (vp * wq).to(tl.bfloat16), mask=mask_d)
                    tl.store(K_OUT_ptr + o_off, (vp * wk).to(tl.bfloat16), mask=mask_d)
                    tl.store(V_OUT_ptr + o_off, (vp * wv).to(tl.bfloat16), mask=mask_d)
                else:
                    q0 = tl.load(Q_ptr + 0 * D + cols, mask=mask_d, other=0.0).to(tl.float32) * scale
                    q1 = tl.load(Q_ptr + 1 * D + cols, mask=mask_d, other=0.0).to(tl.float32) * scale
                    q2 = tl.load(Q_ptr + 2 * D + cols, mask=mask_d, other=0.0).to(tl.float32) * scale
                    lp0 = tl.sum(vp * q0, axis=0); lp1 = tl.sum(vp * q1, axis=0); lp2 = tl.sum(vp * q2, axis=0)
                    m0 = lp0; m1 = lp1; m2 = lp2
                    b_off = r64 * stride_bn + cols
                    l0_0 = lp0; l0_1 = lp1; l0_2 = lp2
                    l1_0 = lp0; l1_1 = lp1; l1_2 = lp2
                    l2_0 = lp0; l2_1 = lp1; l2_2 = lp2
                    l3_0 = lp0; l3_1 = lp1; l3_2 = lp2
                    l4_0 = lp0; l4_1 = lp1; l4_2 = lp2
                    l5_0 = lp0; l5_1 = lp1; l5_2 = lp2
                    l6_0 = lp0; l6_1 = lp1; l6_2 = lp2
                    l7_0 = lp0; l7_1 = lp1; l7_2 = lp2
                    l8_0 = lp0; l8_1 = lp1; l8_2 = lp2
                    l9_0 = lp0; l9_1 = lp1; l9_2 = lp2
                    l10_0 = lp0; l10_1 = lp1; l10_2 = lp2
                    l11_0 = lp0; l11_1 = lp1; l11_2 = lp2

                    if nb > 0:
                        bk = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l0_0 = tl.sum(bk * q0, axis=0); l0_1 = tl.sum(bk * q1, axis=0); l0_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l0_0); m1 = tl.maximum(m1, l0_1); m2 = tl.maximum(m2, l0_2)
                    if nb > 1:
                        bk = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l1_0 = tl.sum(bk * q0, axis=0); l1_1 = tl.sum(bk * q1, axis=0); l1_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l1_0); m1 = tl.maximum(m1, l1_1); m2 = tl.maximum(m2, l1_2)
                    if nb > 2:
                        bk = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l2_0 = tl.sum(bk * q0, axis=0); l2_1 = tl.sum(bk * q1, axis=0); l2_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l2_0); m1 = tl.maximum(m1, l2_1); m2 = tl.maximum(m2, l2_2)
                    if nb > 3:
                        bk = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l3_0 = tl.sum(bk * q0, axis=0); l3_1 = tl.sum(bk * q1, axis=0); l3_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l3_0); m1 = tl.maximum(m1, l3_1); m2 = tl.maximum(m2, l3_2)
                    if nb > 4:
                        bk = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l4_0 = tl.sum(bk * q0, axis=0); l4_1 = tl.sum(bk * q1, axis=0); l4_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l4_0); m1 = tl.maximum(m1, l4_1); m2 = tl.maximum(m2, l4_2)
                    if nb > 5:
                        bk = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l5_0 = tl.sum(bk * q0, axis=0); l5_1 = tl.sum(bk * q1, axis=0); l5_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l5_0); m1 = tl.maximum(m1, l5_1); m2 = tl.maximum(m2, l5_2)
                    if nb > 6:
                        bk = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l6_0 = tl.sum(bk * q0, axis=0); l6_1 = tl.sum(bk * q1, axis=0); l6_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l6_0); m1 = tl.maximum(m1, l6_1); m2 = tl.maximum(m2, l6_2)
                    if nb > 7:
                        bk = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l7_0 = tl.sum(bk * q0, axis=0); l7_1 = tl.sum(bk * q1, axis=0); l7_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l7_0); m1 = tl.maximum(m1, l7_1); m2 = tl.maximum(m2, l7_2)
                    if nb > 8:
                        bk = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l8_0 = tl.sum(bk * q0, axis=0); l8_1 = tl.sum(bk * q1, axis=0); l8_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l8_0); m1 = tl.maximum(m1, l8_1); m2 = tl.maximum(m2, l8_2)
                    if nb > 9:
                        bk = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l9_0 = tl.sum(bk * q0, axis=0); l9_1 = tl.sum(bk * q1, axis=0); l9_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l9_0); m1 = tl.maximum(m1, l9_1); m2 = tl.maximum(m2, l9_2)
                    if nb > 10:
                        bk = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l10_0 = tl.sum(bk * q0, axis=0); l10_1 = tl.sum(bk * q1, axis=0); l10_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l10_0); m1 = tl.maximum(m1, l10_1); m2 = tl.maximum(m2, l10_2)
                    if nb > 11:
                        bk = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        l11_0 = tl.sum(bk * q0, axis=0); l11_1 = tl.sum(bk * q1, axis=0); l11_2 = tl.sum(bk * q2, axis=0)
                        m0 = tl.maximum(m0, l11_0); m1 = tl.maximum(m1, l11_1); m2 = tl.maximum(m2, l11_2)

                    ep0 = tl.exp(lp0 - m0); ep1 = tl.exp(lp1 - m1); ep2 = tl.exp(lp2 - m2)
                    den0 = ep0; den1 = ep1; den2 = ep2
                    e0_0 = tl.exp(l0_0 - m0); e0_1 = tl.exp(l0_1 - m1); e0_2 = tl.exp(l0_2 - m2)
                    e1_0 = tl.exp(l1_0 - m0); e1_1 = tl.exp(l1_1 - m1); e1_2 = tl.exp(l1_2 - m2)
                    e2_0 = tl.exp(l2_0 - m0); e2_1 = tl.exp(l2_1 - m1); e2_2 = tl.exp(l2_2 - m2)
                    e3_0 = tl.exp(l3_0 - m0); e3_1 = tl.exp(l3_1 - m1); e3_2 = tl.exp(l3_2 - m2)
                    e4_0 = tl.exp(l4_0 - m0); e4_1 = tl.exp(l4_1 - m1); e4_2 = tl.exp(l4_2 - m2)
                    e5_0 = tl.exp(l5_0 - m0); e5_1 = tl.exp(l5_1 - m1); e5_2 = tl.exp(l5_2 - m2)
                    e6_0 = tl.exp(l6_0 - m0); e6_1 = tl.exp(l6_1 - m1); e6_2 = tl.exp(l6_2 - m2)
                    e7_0 = tl.exp(l7_0 - m0); e7_1 = tl.exp(l7_1 - m1); e7_2 = tl.exp(l7_2 - m2)
                    e8_0 = tl.exp(l8_0 - m0); e8_1 = tl.exp(l8_1 - m1); e8_2 = tl.exp(l8_2 - m2)
                    e9_0 = tl.exp(l9_0 - m0); e9_1 = tl.exp(l9_1 - m1); e9_2 = tl.exp(l9_2 - m2)
                    e10_0 = tl.exp(l10_0 - m0); e10_1 = tl.exp(l10_1 - m1); e10_2 = tl.exp(l10_2 - m2)
                    e11_0 = tl.exp(l11_0 - m0); e11_1 = tl.exp(l11_1 - m1); e11_2 = tl.exp(l11_2 - m2)
                    if nb > 0: den0 += e0_0; den1 += e0_1; den2 += e0_2
                    if nb > 1: den0 += e1_0; den1 += e1_1; den2 += e1_2
                    if nb > 2: den0 += e2_0; den1 += e2_1; den2 += e2_2
                    if nb > 3: den0 += e3_0; den1 += e3_1; den2 += e3_2
                    if nb > 4: den0 += e4_0; den1 += e4_1; den2 += e4_2
                    if nb > 5: den0 += e5_0; den1 += e5_1; den2 += e5_2
                    if nb > 6: den0 += e6_0; den1 += e6_1; den2 += e6_2
                    if nb > 7: den0 += e7_0; den1 += e7_1; den2 += e7_2
                    if nb > 8: den0 += e8_0; den1 += e8_1; den2 += e8_2
                    if nb > 9: den0 += e9_0; den1 += e9_1; den2 += e9_2
                    if nb > 10: den0 += e10_0; den1 += e10_1; den2 += e10_2
                    if nb > 11: den0 += e11_0; den1 += e11_1; den2 += e11_2

                    id0 = 1.0 / den0; id1 = 1.0 / den1; id2 = 1.0 / den2
                    out0 = (ep0 * id0) * vp; out1 = (ep1 * id1) * vp; out2 = (ep2 * id2) * vp
                    if nb > 0:
                        bk = tl.load(B0_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e0_0 * id0) * bk; out1 += (e0_1 * id1) * bk; out2 += (e0_2 * id2) * bk
                    if nb > 1:
                        bk = tl.load(B1_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e1_0 * id0) * bk; out1 += (e1_1 * id1) * bk; out2 += (e1_2 * id2) * bk
                    if nb > 2:
                        bk = tl.load(B2_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e2_0 * id0) * bk; out1 += (e2_1 * id1) * bk; out2 += (e2_2 * id2) * bk
                    if nb > 3:
                        bk = tl.load(B3_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e3_0 * id0) * bk; out1 += (e3_1 * id1) * bk; out2 += (e3_2 * id2) * bk
                    if nb > 4:
                        bk = tl.load(B4_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e4_0 * id0) * bk; out1 += (e4_1 * id1) * bk; out2 += (e4_2 * id2) * bk
                    if nb > 5:
                        bk = tl.load(B5_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e5_0 * id0) * bk; out1 += (e5_1 * id1) * bk; out2 += (e5_2 * id2) * bk
                    if nb > 6:
                        bk = tl.load(B6_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e6_0 * id0) * bk; out1 += (e6_1 * id1) * bk; out2 += (e6_2 * id2) * bk
                    if nb > 7:
                        bk = tl.load(B7_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e7_0 * id0) * bk; out1 += (e7_1 * id1) * bk; out2 += (e7_2 * id2) * bk
                    if nb > 8:
                        bk = tl.load(B8_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e8_0 * id0) * bk; out1 += (e8_1 * id1) * bk; out2 += (e8_2 * id2) * bk
                    if nb > 9:
                        bk = tl.load(B9_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e9_0 * id0) * bk; out1 += (e9_1 * id1) * bk; out2 += (e9_2 * id2) * bk
                    if nb > 10:
                        bk = tl.load(B10_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e10_0 * id0) * bk; out1 += (e10_1 * id1) * bk; out2 += (e10_2 * id2) * bk
                    if nb > 11:
                        bk = tl.load(B11_ptr + b_off, mask=mask_d, other=0.0).to(tl.float32)
                        out0 += (e11_0 * id0) * bk; out1 += (e11_1 * id1) * bk; out2 += (e11_2 * id2) * bk

                    r0 = tl.rsqrt(tl.sum(out0 * out0, axis=0) * inv_d + eps)
                    r1 = tl.rsqrt(tl.sum(out1 * out1, axis=0) * inv_d + eps)
                    r2 = tl.rsqrt(tl.sum(out2 * out2, axis=0) * inv_d + eps)
                    wq = tl.load(LN_W_ptr + 0 * D + cols, mask=mask_d, other=0.0).to(tl.float32)
                    wk = tl.load(LN_W_ptr + 1 * D + cols, mask=mask_d, other=0.0).to(tl.float32)
                    wv = tl.load(LN_W_ptr + 2 * D + cols, mask=mask_d, other=0.0).to(tl.float32)
                    tl.store(Q_OUT_ptr + o_off, ((out0 * r0) * wq).to(tl.bfloat16), mask=mask_d)
                    tl.store(K_OUT_ptr + o_off, ((out1 * r1) * wk).to(tl.bfloat16), mask=mask_d)
                    tl.store(V_OUT_ptr + o_off, ((out2 * r2) * wv).to(tl.bfloat16), mask=mask_d)


def infer_embed_smear(
    model,
    ids: torch.Tensor,
    doc_start: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused inference `embed` + `embed_norm` + `<eos>`-isolated `SmearGate` (`[N] -> [N, D]` bf16)."""
    N = int(ids.numel())
    D = int(model.c["hidden"])
    dev = ids.device
    out = torch.empty((N, D), dtype=torch.bfloat16, device=dev)
    if N == 0:
        return out

    has_x = model.surface_rows is not None and model.surface_rows.numel() > 0
    if has_x:
        x_emb = LEX.embed(ids, model.embed.weight, model.surface_rows).contiguous()
        e_ptr = x_emb
        stride_e = int(x_emb.stride(0))
        stride_x = int(x_emb.stride(0))
    else:
        e_w = model.embed.weight
        x_emb = e_w
        e_ptr = e_w
        stride_e = int(e_w.stride(0))
        stride_x = int(e_w.stride(0))

    ids_c = ids.contiguous()
    ds_c = doc_start.contiguous()
    w_norm = model.embed_norm.contiguous()
    use_smear = model.smear_proj is not None
    sp_ptr = model.smear_proj.contiguous() if use_smear else w_norm
    sb_ptr = model.smear_bias.contiguous() if use_smear else w_norm

    block_d = max(128, triton.next_power_of_2(D))
    rows_per_cta = 4 if block_d > 1024 else 8
    warps = 8 if block_d >= 512 else 4
    grid = (triton.cdiv(N, rows_per_cta),)

    _infer_embed_norm_smear_kernel[grid](
        ids_c, e_ptr, x_emb, w_norm, sp_ptr, sb_ptr, ds_c, out,
        stride_e, stride_x, out.stride(0),
        N, D=D, eps=float(eps),
        HAS_X_EMB=has_x,
        USE_SMEAR=use_smear,
        BLOCK_D=block_d,
        ROWS_PER_CTA=rows_per_cta,
        num_warps=warps,
        num_stages=2,
    )
    return out


def _launch_q_rel_sink_prep(
    fused: torch.Tensor,
    off_q: int,
    off_rel: int,
    off_sink: int,
    q_scale: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor | None,
    H: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
):
    N = int(fused.shape[0])
    dev = fused.device
    q = torch.empty((N, H, hd), dtype=torch.bfloat16, device=dev)
    rel_states = torch.empty((N, H, d_rel), dtype=torch.bfloat16, device=dev)
    sinks = torch.empty((N, H), dtype=torch.float32, device=dev)
    if N == 0:
        return q, rel_states, sinks

    block_hd = max(16, triton.next_power_of_2(hd))
    block_dr = max(16, triton.next_power_of_2(d_rel))
    block_r = 16 if _W2_ENABLED else (8 if block_hd >= 128 else 16)
    apply_ls = log_scale is not None
    ls_ptr = log_scale.contiguous() if apply_ls else sinks

    _infer_q_rel_sink_prep_kernel[(triton.cdiv(N, block_r), H)](
        fused, q_scale.contiguous(), rel_scale.contiguous(), ls_ptr,
        q, rel_states, sinks,
        fused.stride(0),
        off_q, off_rel, off_sink,
        N, H=H, HD=hd, DR=d_rel,
        qk_clip=float(qk_clip), rel_clip=float(rel_clip),
        APPLY_LOG_SCALE=apply_ls,
        BLOCK_R=block_r,
        BLOCK_HD=block_hd,
        BLOCK_DR=block_dr,
        num_warps=4,
        num_stages=2,
    )
    return q, rel_states, sinks


def _launch_kv_static_prep(
    fused: torch.Tensor,
    off_k: int,
    off_v: int,
    k_sconv_w: torch.Tensor,
    v_sconv_w: torch.Tensor,
    doc_start: torch.Tensor,
    KV: int,
    hd: int,
    qk_clip: float,
    eps: float,
):
    N = int(fused.shape[0])
    dev = fused.device
    k = torch.empty((N, KV, hd), dtype=torch.bfloat16, device=dev)
    v = torch.empty((N, KV, hd), dtype=torch.bfloat16, device=dev)
    if N == 0:
        return k, v

    block_hd = max(16, triton.next_power_of_2(hd))
    block_r = 16 if _W2_ENABLED else (8 if block_hd >= 128 else 16)
    _infer_kv_static_sconv_norm_clip_kernel[(triton.cdiv(N, block_r), 2 * KV)](
        fused, k_sconv_w.contiguous(), v_sconv_w.contiguous(), doc_start.contiguous(),
        k, v,
        fused.stride(0), off_k, off_v,
        N, KV=KV, HD=hd,
        qk_clip=float(qk_clip), eps=float(eps), inv_sqrt5=_INV_SQRT5,
        BLOCK_R=block_r, BLOCK_HD=block_hd,
        num_warps=4, num_stages=2,
    )
    return k, v


def _launch_kv_dyn_prep(
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    k_static_w: torch.Tensor,
    v_static_w: torch.Tensor,
    doc_start: torch.Tensor,
    KV: int,
    hd: int,
    qk_clip: float,
    eps: float,
):
    N = int(k_out.shape[0])
    dev = k_out.device
    k = torch.empty((N, KV, hd), dtype=torch.bfloat16, device=dev)
    v = torch.empty((N, KV, hd), dtype=torch.bfloat16, device=dev)
    if N == 0:
        return k, v

    block_hd = max(16, triton.next_power_of_2(hd))
    block_r = 8 if block_hd >= 128 else 16
    _infer_kv_dyn_sconv_norm_clip_kernel[(triton.cdiv(N, block_r), 2 * KV)](
        k_out, v_out, k_static_w.contiguous(), v_static_w.contiguous(), doc_start.contiguous(),
        k, v,
        k_out.stride(0), v_out.stride(0),
        N, KV=KV, HD=hd,
        qk_clip=float(qk_clip), eps=float(eps), inv_3=_INV_3,
        BLOCK_R=block_r, BLOCK_HD=block_hd,
        num_warps=4, num_stages=2,
    )
    return k, v


def _launch_sigmoid_gate_mul(
    attn_out: torch.Tensor,
    fused: torch.Tensor,
    off_gate: int,
) -> torch.Tensor:
    N = int(attn_out.shape[0])
    C = int(attn_out.numel() // max(1, N)) if N > 0 else int(attn_out.shape[-2] * attn_out.shape[-1])
    out = torch.empty((N, C), dtype=torch.bfloat16, device=attn_out.device)
    if N == 0:
        return out
    a2d = attn_out.reshape(N, C)
    if a2d.stride(-1) != 1:
        a2d = a2d.contiguous()
    block_n, block_c, warps = (16, 256, 8) if _W2_ENABLED else (8, 128, 4)
    _infer_sigmoid_gate_mul_kernel[(triton.cdiv(N, block_n), triton.cdiv(C, block_c))](
        a2d, fused, out,
        a2d.stride(0), fused.stride(0), off_gate,
        N, C,
        BLOCK_N=block_n, BLOCK_C=block_c,
        num_warps=warps, num_stages=2,
    )
    return out


def _launch_swiglu_softcap(
    gu: torch.Tensor,
    inter_dim: int,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    N = int(gu.shape[0])
    act = torch.empty((N, inter_dim), dtype=torch.bfloat16, device=gu.device)
    if N == 0:
        return act
    block_n, block_c, warps = (16, 256, 8) if _W2_ENABLED else (8, 128, 4)
    gc = float(gate_cap)
    uc = float(up_cap)
    use_ld = os.environ.get("TRITON_INTERPRET") != "1"
    _infer_swiglu_softcap_kernel[(triton.cdiv(N, block_n), triton.cdiv(inter_dim, block_c))](
        gu, act,
        gu.stride(0),
        N, inter_dim,
        gc, 1.0 / gc, uc, 1.0 / uc,
        USE_LIBDEVICE_TANH=use_ld,
        BLOCK_N=block_n, BLOCK_C=block_c,
        num_warps=warps, num_stages=2,
    )
    return act


def _launch_static_sconv_scale_res(
    x: torch.Tensor,
    w3: torch.Tensor,
    doc_start: torch.Tensor,
    scale: torch.Tensor | None,
    residual: torch.Tensor | None,
    out_bf16: bool,
) -> torch.Tensor:
    N, C = int(x.shape[0]), int(x.shape[1])
    out_dt = torch.bfloat16 if out_bf16 else torch.float32
    out = torch.empty((N, C), dtype=out_dt, device=x.device)
    if N == 0:
        return out
    x_c = x if x.stride(-1) == 1 else x.contiguous()
    has_scale = scale is not None
    has_res = residual is not None
    sc_ptr = scale.contiguous() if has_scale else w3
    res_ptr = (residual if residual.stride(-1) == 1 else residual.contiguous()) if has_res else x_c
    stride_rn = int(res_ptr.stride(0)) if has_res else 0
    block_n, block_c, warps = (16, 128, 8) if (_W2_ENABLED and out_bf16) else (16, 64, 4)
    _infer_static_sconv_scale_res_kernel[(triton.cdiv(N, block_n), triton.cdiv(C, block_c))](
        x_c, w3.contiguous(), doc_start.contiguous(), sc_ptr, res_ptr, out,
        x_c.stride(0), stride_rn, out.stride(0),
        N, C, _INV_SQRT5,
        HAS_SCALE=has_scale,
        HAS_RES=has_res,
        OUT_BF16=out_bf16,
        BLOCK_N=block_n, BLOCK_C=block_c,
        num_warps=warps, num_stages=2,
    )
    return out


def _launch_ar1_rms_norm(
    blocks: list[torch.Tensor],
    partial: torch.Tensor,
    query: torch.Tensor | None,
    weight: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    N, D = int(partial.shape[0]), int(partial.shape[1])
    out = torch.empty((N, D), dtype=torch.bfloat16, device=partial.device)
    if N == 0:
        return out
    nb = len(blocks)
    if nb > 12:
        return _IAR2.block_attn_res_rms_norm(blocks, partial, query, weight, eps, torch.bfloat16)
    p_c = partial if partial.stride(-1) == 1 else partial.contiguous()
    bs = [b if b.stride(-1) == 1 else b.contiguous() for b in blocks]
    b_ptrs = [bs[i] if i < nb else out for i in range(12)]
    stride_bn = int(bs[0].stride(0)) if nb > 0 else D
    has_q = query is not None
    has_w = weight is not None
    w_ptr = weight.contiguous() if has_w else (query.contiguous() if has_q else out)
    q_ptr = query.contiguous() if has_q else w_ptr
    block_d = max(128, triton.next_power_of_2(D))
    rows_per_cta = 4 if block_d > 1024 else 8
    warps = 8 if block_d >= 512 else 4
    _infer_ar1_rms_norm_kernel[(triton.cdiv(N, rows_per_cta),)](
        p_c, q_ptr, w_ptr,
        *b_ptrs, out,
        p_c.stride(0), stride_bn, out.stride(0),
        N, nb, D ** -0.5, float(eps),
        D=D,
        HAS_QUERY=has_q,
        HAS_WEIGHT=has_w,
        BLOCK_D=block_d,
        ROWS_PER_CTA=rows_per_cta,
        num_warps=warps,
        num_stages=2,
    )
    return out


def infer_final_norm(
    normed_blocks: list[torch.Tensor],
    hidden_states: torch.Tensor,
    final_query: torch.Tensor | None,
    final_norm_w: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    if _W2_ENABLED:
        return _launch_ar1_rms_norm(normed_blocks, hidden_states, final_query, final_norm_w, eps)
    if _IAR2 is not None and _IAR2._use_triton(hidden_states, len(normed_blocks)):
        return _IAR2.block_attn_res_rms_norm(
            normed_blocks, hidden_states, final_query, final_norm_w, eps, hidden_states.dtype
        )
    return _launch_ar1_rms_norm(normed_blocks, hidden_states, final_query, final_norm_w, eps)


def _launch_ar3_single_cta_rms_norm(
    blocks: list[torch.Tensor],
    partial: torch.Tensor,
    q2_ar: torch.Tensor | None,
    w3_ln: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, D = int(partial.shape[0]), int(partial.shape[1])
    dev = partial.device
    q_out = torch.empty((N, D), dtype=torch.bfloat16, device=dev)
    k_out = torch.empty((N, D), dtype=torch.bfloat16, device=dev)
    v_out = torch.empty((N, D), dtype=torch.bfloat16, device=dev)
    if N == 0:
        return q_out, k_out, v_out
    nb = len(blocks)
    p_c = partial if partial.stride(-1) == 1 else partial.contiguous()
    bs = [b if b.stride(-1) == 1 else b.contiguous() for b in blocks]
    b_ptrs = [bs[i] if i < nb else q_out for i in range(12)]
    stride_bn = int(bs[0].stride(0)) if nb > 0 else D
    has_q = q2_ar is not None
    q_ptr = q2_ar if has_q else w3_ln
    block_d = max(128, triton.next_power_of_2(D))
    rows_per_cta = 4 if block_d > 1024 else 8
    warps = 8 if block_d >= 512 else 4
    _infer_ar3_single_cta_rms_norm_kernel[(triton.cdiv(N, rows_per_cta),)](
        p_c, q_ptr, w3_ln,
        *b_ptrs,
        q_out, k_out, v_out,
        p_c.stride(0), stride_bn, q_out.stride(0),
        N, nb, D ** -0.5, float(eps),
        D=D,
        HAS_QUERY=has_q,
        BLOCK_D=block_d,
        ROWS_PER_CTA=rows_per_cta,
        num_warps=warps,
        num_stages=2,
    )
    return q_out, k_out, v_out


def _launch_post_attn_sconv_ar1(
    proj: torch.Tensor,
    post_attn_sconv: torch.Tensor,
    doc_start: torch.Tensor,
    post_attn_scale: torch.Tensor | None,
    block_residual: torch.Tensor,
    is_boundary: bool,
    normed_blocks: list[torch.Tensor],
    mlp_res_query: torch.Tensor | None,
    post_attn_ln: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    N, D = int(proj.shape[0]), int(proj.shape[1])
    dev = proj.device
    res_out = torch.empty((N, D), dtype=torch.float32, device=dev)
    mh_out = torch.empty((N, D), dtype=torch.bfloat16, device=dev)
    nbr_out = torch.empty((N, D), dtype=torch.bfloat16, device=dev) if is_boundary else None
    if N == 0:
        return res_out, nbr_out, mh_out
    nb = len(normed_blocks)
    x_c = proj if proj.stride(-1) == 1 else proj.contiguous()
    br_c = block_residual if block_residual.stride(-1) == 1 else block_residual.contiguous()
    bs = [b if b.stride(-1) == 1 else b.contiguous() for b in normed_blocks]
    b_ptrs = [bs[i] if i < nb else mh_out for i in range(12)]
    stride_bn = int(bs[0].stride(0)) if nb > 0 else D
    has_scale = post_attn_scale is not None
    sc_ptr = post_attn_scale.contiguous() if has_scale else post_attn_sconv
    has_q = mlp_res_query is not None
    mw_ptr = post_attn_ln.contiguous()
    q_ptr = mlp_res_query.contiguous() if has_q else mw_ptr
    nbr_ptr = nbr_out if is_boundary else mh_out
    block_d = max(128, triton.next_power_of_2(D))
    rows_per_cta = 4 if block_d > 1024 else 8
    warps = 8 if block_d >= 512 else 4
    _infer_post_attn_sconv_ar1_kernel[(triton.cdiv(N, rows_per_cta),)](
        x_c, post_attn_sconv.contiguous(), doc_start.contiguous(), sc_ptr,
        br_c, res_out, nbr_ptr,
        q_ptr, mw_ptr,
        *b_ptrs, mh_out,
        x_c.stride(0), br_c.stride(0), res_out.stride(0), stride_bn, mh_out.stride(0),
        N, nb, _INV_SQRT5, D ** -0.5, float(eps),
        D=D,
        HAS_SCALE=has_scale,
        IS_BOUNDARY=is_boundary,
        HAS_QUERY=has_q,
        BLOCK_D=block_d,
        ROWS_PER_CTA=rows_per_cta,
        num_warps=warps,
        num_stages=2,
    )
    return res_out, nbr_out, mh_out


def infer_embed_smear_l0(
    model,
    ids: torch.Tensor,
    doc_start: torch.Tensor,
    eps: float,
    l0_w: torch.Tensor | None,
    l0_eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused inference `embed` + `embed_norm` + `<eos>`-isolated `SmearGate` + optional Layer-0 `input_layernorm`."""
    N = int(ids.numel())
    D = int(model.c["hidden"])
    dev = ids.device
    emit_l0 = l0_w is not None
    h_out = torch.empty((N, D), dtype=torch.bfloat16, device=dev)
    q0_out = torch.empty((N, D), dtype=torch.bfloat16, device=dev) if emit_l0 else None
    if N == 0:
        return h_out, q0_out

    has_x = model.surface_rows is not None and model.surface_rows.numel() > 0
    if has_x:
        x_emb = LEX.embed(ids, model.embed.weight, model.surface_rows).contiguous()
        e_ptr = x_emb
        stride_e = int(x_emb.stride(0))
        stride_x = int(x_emb.stride(0))
    else:
        e_w = model.embed.weight
        x_emb = e_w
        e_ptr = e_w
        stride_e = int(e_w.stride(0))
        stride_x = int(e_w.stride(0))

    ids_c = ids.contiguous()
    ds_c = doc_start.contiguous()
    w_norm = model.embed_norm.contiguous()
    use_smear = model.smear_proj is not None
    sp_ptr = model.smear_proj.contiguous() if use_smear else w_norm
    sb_ptr = model.smear_bias.contiguous() if use_smear else w_norm
    l0w_ptr = l0_w.contiguous() if emit_l0 else w_norm
    q0_ptr = q0_out if emit_l0 else h_out

    block_d = max(128, triton.next_power_of_2(D))
    rows_per_cta = 4 if block_d > 1024 else 8
    warps = 8 if block_d >= 512 else 4
    grid = (triton.cdiv(N, rows_per_cta),)

    _infer_embed_norm_smear_l0_kernel[grid](
        ids_c, e_ptr, x_emb, w_norm, sp_ptr, sb_ptr, l0w_ptr, ds_c,
        h_out, q0_ptr,
        stride_e, stride_x, h_out.stride(0), q0_ptr.stride(0),
        N, D=D, eps=float(eps), l0_eps=float(l0_eps),
        HAS_X_EMB=has_x,
        USE_SMEAR=use_smear,
        EMIT_L0=emit_l0,
        BLOCK_D=block_d,
        ROWS_PER_CTA=rows_per_cta,
        num_warps=warps,
        num_stages=2,
    )
    return h_out, q0_out


def _launch_sliding_qkv_prep(
    fused: torch.Tensor,
    off_q: int,
    off_k: int,
    off_v: int,
    off_rel: int,
    off_sink: int,
    q_scale: torch.Tensor,
    rel_scale: torch.Tensor,
    k_sconv_w: torch.Tensor,
    v_sconv_w: torch.Tensor,
    doc_start: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = int(fused.shape[0])
    dev = fused.device
    q = torch.empty((N, H, hd), dtype=torch.bfloat16, device=dev)
    k = torch.empty((N, KV, hd), dtype=torch.bfloat16, device=dev)
    v = torch.empty((N, KV, hd), dtype=torch.bfloat16, device=dev)
    rel_states = torch.empty((N, H, d_rel), dtype=torch.bfloat16, device=dev)
    sinks = torch.empty((N, H), dtype=torch.float32, device=dev)
    if N == 0:
        return q, k, v, rel_states, sinks
    block_hd = max(16, triton.next_power_of_2(hd))
    block_dr = max(16, triton.next_power_of_2(d_rel))
    block_r = 16
    _infer_sliding_qkv_prep_kernel[(triton.cdiv(N, block_r), H + 2 * KV)](
        fused, q_scale.contiguous(), rel_scale.contiguous(),
        k_sconv_w.contiguous(), v_sconv_w.contiguous(), doc_start.contiguous(),
        q, k, v, rel_states, sinks,
        fused.stride(0),
        off_q, off_k, off_v, off_rel, off_sink,
        N, H=H, KV=KV, HD=hd, DR=d_rel,
        qk_clip=float(qk_clip), rel_clip=float(rel_clip), eps=float(eps), inv_sqrt5=_INV_SQRT5,
        BLOCK_R=block_r, BLOCK_HD=block_hd, BLOCK_DR=block_dr,
        num_warps=4, num_stages=2,
    )
    return q, k, v, rel_states, sinks


def _launch_full_qkv_prep(
    q_fused: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    off_q: int,
    off_rel: int,
    off_sink: int,
    q_scale: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor | None,
    k_static_w: torch.Tensor,
    v_static_w: torch.Tensor,
    doc_start: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = int(q_fused.shape[0])
    dev = q_fused.device
    q = torch.empty((N, H, hd), dtype=torch.bfloat16, device=dev)
    k = torch.empty((N, KV, hd), dtype=torch.bfloat16, device=dev)
    v = torch.empty((N, KV, hd), dtype=torch.bfloat16, device=dev)
    rel_states = torch.empty((N, H, d_rel), dtype=torch.bfloat16, device=dev)
    sinks = torch.empty((N, H), dtype=torch.float32, device=dev)
    if N == 0:
        return q, k, v, rel_states, sinks
    block_hd = max(16, triton.next_power_of_2(hd))
    block_dr = max(16, triton.next_power_of_2(d_rel))
    block_r = 8 if block_hd >= 128 else 16
    apply_ls = log_scale is not None
    ls_ptr = log_scale.contiguous() if apply_ls else sinks
    _infer_full_qkv_prep_kernel[(triton.cdiv(N, block_r), H + 2 * KV)](
        q_fused, k_in, v_in,
        q_scale.contiguous(), rel_scale.contiguous(), ls_ptr,
        k_static_w.contiguous(), v_static_w.contiguous(), doc_start.contiguous(),
        q, k, v, rel_states, sinks,
        q_fused.stride(0), k_in.stride(0), v_in.stride(0),
        off_q, off_rel, off_sink,
        N, H=H, KV=KV, HD=hd, DR=d_rel,
        qk_clip=float(qk_clip), rel_clip=float(rel_clip), eps=float(eps), inv_3=_INV_3,
        APPLY_LOG_SCALE=apply_ls,
        BLOCK_R=block_r, BLOCK_HD=block_hd, BLOCK_DR=block_dr,
        num_warps=4, num_stages=2,
    )
    return q, k, v, rel_states, sinks


def _launch_post_mlp_sconv_ar1(
    mlp_proj: torch.Tensor,
    post_mlp_sconv: torch.Tensor,
    doc_start: torch.Tensor,
    post_mlp_scale: torch.Tensor | None,
    residual: torch.Tensor,
    normed_blocks: list[torch.Tensor],
    query: torch.Tensor | None,
    weight: torch.Tensor | None,
    eps: float,
    store_h: bool,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    N, D = int(mlp_proj.shape[0]), int(mlp_proj.shape[1])
    dev = mlp_proj.device
    ar_out = torch.empty((N, D), dtype=torch.bfloat16, device=dev)
    h_out = torch.empty((N, D), dtype=torch.bfloat16, device=dev) if store_h else None
    if N == 0:
        return h_out, ar_out
    nb = len(normed_blocks)
    x_c = mlp_proj if mlp_proj.stride(-1) == 1 else mlp_proj.contiguous()
    res_c = residual if residual.stride(-1) == 1 else residual.contiguous()
    bs = [b if b.stride(-1) == 1 else b.contiguous() for b in normed_blocks]
    b_ptrs = [bs[i] if i < nb else ar_out for i in range(12)]
    stride_bn = int(bs[0].stride(0)) if nb > 0 else D
    has_scale = post_mlp_scale is not None
    sc_ptr = post_mlp_scale.contiguous() if has_scale else post_mlp_sconv
    has_q = query is not None
    has_w = weight is not None
    mw_ptr = weight.contiguous() if has_w else (query.contiguous() if has_q else post_mlp_sconv)
    q_ptr = query.contiguous() if has_q else mw_ptr
    h_ptr = h_out if store_h else ar_out
    block_d = max(128, triton.next_power_of_2(D))
    rows_per_cta = 4 if block_d > 1024 else 8
    warps = 8 if block_d >= 512 else 4
    _infer_post_mlp_sconv_ar1_kernel[(triton.cdiv(N, rows_per_cta),)](
        x_c, post_mlp_sconv.contiguous(), doc_start.contiguous(), sc_ptr, res_c,
        q_ptr, mw_ptr,
        *b_ptrs,
        h_ptr, ar_out,
        x_c.stride(0), res_c.stride(0), stride_bn, h_ptr.stride(0), ar_out.stride(0),
        N, nb, _INV_SQRT5, 1.0 / D, D ** -0.5, float(eps),
        D=D,
        HAS_SCALE=has_scale,
        HAS_QUERY=has_q,
        HAS_WEIGHT=has_w,
        STORE_H=store_h,
        BLOCK_D=block_d,
        ROWS_PER_CTA=rows_per_cta,
        num_warps=warps,
        num_stages=2,
    )
    return h_out, ar_out


def _launch_post_mlp_sconv_ar3(
    mlp_proj: torch.Tensor,
    post_mlp_sconv: torch.Tensor,
    doc_start: torch.Tensor,
    post_mlp_scale: torch.Tensor | None,
    residual: torch.Tensor,
    normed_blocks: list[torch.Tensor],
    q2_ar: torch.Tensor | None,
    w3_ln: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, D = int(mlp_proj.shape[0]), int(mlp_proj.shape[1])
    dev = mlp_proj.device
    h_out = torch.empty((N, D), dtype=torch.bfloat16, device=dev)
    q_out = torch.empty((N, D), dtype=torch.bfloat16, device=dev)
    k_out = torch.empty((N, D), dtype=torch.bfloat16, device=dev)
    v_out = torch.empty((N, D), dtype=torch.bfloat16, device=dev)
    if N == 0:
        return h_out, q_out, k_out, v_out
    nb = len(normed_blocks)
    x_c = mlp_proj if mlp_proj.stride(-1) == 1 else mlp_proj.contiguous()
    res_c = residual if residual.stride(-1) == 1 else residual.contiguous()
    bs = [b if b.stride(-1) == 1 else b.contiguous() for b in normed_blocks]
    b_ptrs = [bs[i] if i < nb else q_out for i in range(12)]
    stride_bn = int(bs[0].stride(0)) if nb > 0 else D
    has_scale = post_mlp_scale is not None
    sc_ptr = post_mlp_scale.contiguous() if has_scale else post_mlp_sconv
    has_q = q2_ar is not None
    q_ptr = q2_ar if has_q else w3_ln
    block_d = max(128, triton.next_power_of_2(D))
    rows_per_cta = 4 if block_d > 1024 else 8
    warps = 8 if block_d >= 512 else 4
    _infer_post_mlp_sconv_ar3_kernel[(triton.cdiv(N, rows_per_cta),)](
        x_c, post_mlp_sconv.contiguous(), doc_start.contiguous(), sc_ptr, res_c,
        q_ptr, w3_ln,
        *b_ptrs,
        h_out, q_out, k_out, v_out,
        x_c.stride(0), res_c.stride(0), stride_bn, h_out.stride(0), q_out.stride(0),
        N, nb, _INV_SQRT5, 1.0 / D, D ** -0.5, float(eps),
        D=D,
        HAS_SCALE=has_scale,
        HAS_QUERY=has_q,
        BLOCK_D=block_d,
        ROWS_PER_CTA=rows_per_cta,
        num_warps=warps,
        num_stages=2,
    )
    return h_out, q_out, k_out, v_out


def infer_block_forward(
    blk,
    hidden_states: torch.Tensor,
    normed_blocks: list,
    messages,
    meta,
    attn_call_fn,
):
    """Exact-math inference `Block.forward` for `messages is None` (`loop_num_passes == 1`)."""
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, far_or_fl = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    pack = _get_layer_infer_pack(blk)

    if blk.is_sliding:
        if _W2_ENABLED and len(normed_blocks) <= 12:
            q_in = _launch_ar1_rms_norm(
                normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps
            )
        else:
            q_in = _IAR2.block_attn_res_rms_norm(
                normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, dtype
            )
        fused = F.linear(q_in, pack["w_sl_all"])
        if _W3_ENABLED and _W2_ENABLED:
            q, k, v, rel_states, sinks = _launch_sliding_qkv_prep(
                fused,
                pack["off_q"],
                pack["off_k"],
                pack["off_v"],
                pack["off_rel"],
                pack["off_sink"],
                blk.q_scale,
                blk.rel_scale,
                blk.k_sconv,
                blk.v_sconv,
                doc_start,
                blk.H,
                blk.KV,
                blk.hd,
                blk.d_rel,
                blk.qk_clip,
                blk.rel_clip,
                blk.eps,
            )
        else:
            q, rel_states, sinks = _launch_q_rel_sink_prep(
                fused,
                pack["off_q"],
                pack["off_rel"],
                pack["off_sink"],
                blk.q_scale,
                blk.rel_scale,
                None,
                blk.H,
                blk.hd,
                blk.d_rel,
                blk.qk_clip,
                blk.rel_clip,
            )
            k, v = _launch_kv_static_prep(
                fused,
                pack["off_k"],
                pack["off_v"],
                blk.k_sconv,
                blk.v_sconv,
                doc_start,
                blk.KV,
                blk.hd,
                blk.qk_clip,
                blk.eps,
            )
        fused_for_gate = fused
    else:
        if _W2_ENABLED and len(normed_blocks) <= 12:
            q_in, k_in, v_in = _launch_ar3_single_cta_rms_norm(
                normed_blocks, hidden_states, pack["q2_ar"], pack["w3_ln"], blk.eps
            )
        elif pack["q2_ar"] is not None and _IAR2._use_triton(hidden_states, len(normed_blocks)):
            y_ar = _IAR2._BlockAttnResNQFn.apply(
                hidden_states, pack["q2_ar"], pack["w3_ln"], blk.eps, dtype, *normed_blocks
            )
            q_in, k_in, v_in = y_ar[0], y_ar[1], y_ar[2]
        else:
            q_in, k_in, v_in = _IAR2.block_attn_res_rms_norm_3way(
                normed_blocks,
                hidden_states,
                blk.attn_res_query,
                blk.q_input_layernorm,
                blk.k_input_layernorm,
                blk.v_input_layernorm,
                blk.eps,
                dtype,
            )
        q_fused = F.linear(q_in, pack["w_fl_q"])
        k_out = F.linear(k_in, pack["w_fl_k"])
        v_out = F.linear(v_in, pack["w_fl_v"])
        if _W3_ENABLED and _W2_ENABLED:
            q, k, v, rel_states, sinks = _launch_full_qkv_prep(
                q_fused,
                k_out,
                v_out,
                pack["off_q"],
                pack["off_rel"],
                pack["off_sink"],
                blk.q_scale,
                blk.rel_scale,
                log_scale,
                blk.k_sconv_static,
                blk.v_sconv_static,
                doc_start,
                blk.H,
                blk.KV,
                blk.hd,
                blk.d_rel,
                blk.qk_clip,
                blk.rel_clip,
                blk.eps,
            )
        else:
            q, rel_states, sinks = _launch_q_rel_sink_prep(
                q_fused,
                pack["off_q"],
                pack["off_rel"],
                pack["off_sink"],
                blk.q_scale,
                blk.rel_scale,
                log_scale,
                blk.H,
                blk.hd,
                blk.d_rel,
                blk.qk_clip,
                blk.rel_clip,
            )
            k, v = _launch_kv_dyn_prep(
                k_out,
                v_out,
                blk.k_sconv_static,
                blk.v_sconv_static,
                doc_start,
                blk.KV,
                blk.hd,
                blk.qk_clip,
                blk.eps,
            )
        fused_for_gate = q_fused

    attn_out = q if _PREWARM_SKIP_ATTN else attn_call_fn(blk, q, k, v, rel_states, sinks, meta)

    gated = _launch_sigmoid_gate_mul(attn_out, fused_for_gate, pack["off_gate"])
    proj = F.linear(gated, pack["wo"])

    if _W2_ENABLED and len(normed_blocks) <= 12:
        residual, normed_br, m_h = _launch_post_attn_sconv_ar1(
            proj,
            blk.post_attn_sconv,
            doc_start,
            blk.post_attn_scale,
            block_residual,
            bool(blk.is_block_boundary),
            normed_blocks,
            blk.mlp_res_query,
            blk.post_attention_layernorm,
            blk.eps,
        )
    else:
        if blk.is_block_boundary:
            normed_br = _IAR2.unweighted_rms_norm_bf16(block_residual, blk.eps, dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = _launch_static_sconv_scale_res(
                proj, blk.post_attn_sconv, doc_start, blk.post_attn_scale, None, out_bf16=False
            )
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = _launch_static_sconv_scale_res(
                proj, blk.post_attn_sconv, doc_start, blk.post_attn_scale, block_residual, out_bf16=False
            )

        m_h = _IAR2.block_attn_res_rms_norm(
            mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, torch.bfloat16
        )
    gu = F.linear(m_h, pack["w_mlp_gu"])
    act = _launch_swiglu_softcap(gu, pack["inter_dim"], blk.gate_cap, blk.up_cap)
    mlp_proj = F.linear(act, pack["wd"])
    new_h = _launch_static_sconv_scale_res(
        mlp_proj, blk.post_mlp_sconv, doc_start, blk.post_mlp_scale, residual, out_bf16=True
    )
    return new_h, normed_br


def infer_hidden_single_pass(
    model,
    ids: torch.Tensor,
    meta,
    eps: float,
    attn_call_fn,
) -> torch.Tensor:
    """Wave-3 cross-layer fused inference trunk (`embed+smear+L0_ln` + fused `QKV_prep` + `post_mlp_sconv+next_ar`)."""
    N = int(ids.numel())
    D = int(model.c["hidden"])
    if N == 0:
        return torch.empty((0, D), dtype=torch.bfloat16, device=ids.device)
    doc_start = meta[0]
    log_scale = meta[2]
    layers = model.layers
    num_layers = len(layers)
    blk0 = layers[0]

    emit_l0 = bool(blk0.is_sliding and blk0.attn_res_query is None)
    hidden_states, cur_q0 = infer_embed_smear_l0(
        model,
        ids,
        doc_start,
        eps,
        blk0.input_layernorm if emit_l0 else None,
        blk0.eps,
    )
    normed_blocks: list[torch.Tensor] = []
    cur_normed = cur_q0 if emit_l0 else None

    for li in range(num_layers):
        blk = layers[li]
        pack = _get_layer_infer_pack(blk)
        block_residual = hidden_states

        if blk.is_sliding:
            if cur_normed is not None:
                q_in = cur_normed
            elif len(normed_blocks) <= 12:
                q_in = _launch_ar1_rms_norm(
                    normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps
                )
            else:
                q_in = _IAR2.block_attn_res_rms_norm(
                    normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, torch.bfloat16
                )
            fused = F.linear(q_in, pack["w_sl_all"])
            q, k, v, rel_states, sinks = _launch_sliding_qkv_prep(
                fused,
                pack["off_q"],
                pack["off_k"],
                pack["off_v"],
                pack["off_rel"],
                pack["off_sink"],
                blk.q_scale,
                blk.rel_scale,
                blk.k_sconv,
                blk.v_sconv,
                doc_start,
                blk.H,
                blk.KV,
                blk.hd,
                blk.d_rel,
                blk.qk_clip,
                blk.rel_clip,
                blk.eps,
            )
            fused_for_gate = fused
        else:
            if cur_normed is not None:
                q_in, k_in, v_in = cur_normed
            elif len(normed_blocks) <= 12:
                q_in, k_in, v_in = _launch_ar3_single_cta_rms_norm(
                    normed_blocks, hidden_states, pack["q2_ar"], pack["w3_ln"], blk.eps
                )
            else:
                q_in, k_in, v_in = _IAR2.block_attn_res_rms_norm_3way(
                    normed_blocks,
                    hidden_states,
                    blk.attn_res_query,
                    blk.q_input_layernorm,
                    blk.k_input_layernorm,
                    blk.v_input_layernorm,
                    blk.eps,
                    torch.bfloat16,
                )
            q_fused = F.linear(q_in, pack["w_fl_q"])
            k_out = F.linear(k_in, pack["w_fl_k"])
            v_out = F.linear(v_in, pack["w_fl_v"])
            q, k, v, rel_states, sinks = _launch_full_qkv_prep(
                q_fused,
                k_out,
                v_out,
                pack["off_q"],
                pack["off_rel"],
                pack["off_sink"],
                blk.q_scale,
                blk.rel_scale,
                log_scale,
                blk.k_sconv_static,
                blk.v_sconv_static,
                doc_start,
                blk.H,
                blk.KV,
                blk.hd,
                blk.d_rel,
                blk.qk_clip,
                blk.rel_clip,
                blk.eps,
            )
            fused_for_gate = q_fused

        attn_out = q if _PREWARM_SKIP_ATTN else attn_call_fn(blk, q, k, v, rel_states, sinks, meta)
        gated = _launch_sigmoid_gate_mul(attn_out, fused_for_gate, pack["off_gate"])
        proj = F.linear(gated, pack["wo"])

        if len(normed_blocks) <= 12:
            residual, normed_br, m_h = _launch_post_attn_sconv_ar1(
                proj,
                blk.post_attn_sconv,
                doc_start,
                blk.post_attn_scale,
                block_residual,
                bool(blk.is_block_boundary),
                normed_blocks,
                blk.mlp_res_query,
                blk.post_attention_layernorm,
                blk.eps,
            )
        else:
            if blk.is_block_boundary:
                normed_br = _IAR2.unweighted_rms_norm_bf16(block_residual, blk.eps, torch.bfloat16)
                mlp_blocks = [*normed_blocks, normed_br]
                residual = _launch_static_sconv_scale_res(
                    proj, blk.post_attn_sconv, doc_start, blk.post_attn_scale, None, out_bf16=False
                )
            else:
                normed_br = None
                mlp_blocks = normed_blocks
                residual = _launch_static_sconv_scale_res(
                    proj, blk.post_attn_sconv, doc_start, blk.post_attn_scale, block_residual, out_bf16=False
                )
            m_h = _IAR2.block_attn_res_rms_norm(
                mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, torch.bfloat16
            )

        if normed_br is not None:
            normed_blocks = [*normed_blocks, normed_br]

        gu = F.linear(m_h, pack["w_mlp_gu"])
        act = _launch_swiglu_softcap(gu, pack["inter_dim"], blk.gate_cap, blk.up_cap)
        mlp_proj = F.linear(act, pack["wd"])

        if li + 1 < num_layers:
            next_blk = layers[li + 1]
            if len(normed_blocks) <= 12:
                if next_blk.is_sliding:
                    new_h, next_q = _launch_post_mlp_sconv_ar1(
                        mlp_proj,
                        blk.post_mlp_sconv,
                        doc_start,
                        blk.post_mlp_scale,
                        residual,
                        normed_blocks,
                        next_blk.attn_res_query,
                        next_blk.input_layernorm,
                        next_blk.eps,
                        store_h=True,
                    )
                    assert new_h is not None
                    hidden_states = new_h
                    cur_normed = next_q
                else:
                    next_pack = _get_layer_infer_pack(next_blk)
                    new_h, nq, nk, nv = _launch_post_mlp_sconv_ar3(
                        mlp_proj,
                        blk.post_mlp_sconv,
                        doc_start,
                        blk.post_mlp_scale,
                        residual,
                        normed_blocks,
                        next_pack["q2_ar"],
                        next_pack["w3_ln"],
                        next_blk.eps,
                    )
                    hidden_states = new_h
                    cur_normed = (nq, nk, nv)
            else:
                hidden_states = _launch_static_sconv_scale_res(
                    mlp_proj, blk.post_mlp_sconv, doc_start, blk.post_mlp_scale, residual, out_bf16=True
                )
                cur_normed = None
        else:
            if len(normed_blocks) <= 12:
                _, final_h = _launch_post_mlp_sconv_ar1(
                    mlp_proj,
                    blk.post_mlp_sconv,
                    doc_start,
                    blk.post_mlp_scale,
                    residual,
                    normed_blocks,
                    model.final_input_query,
                    model.norm,
                    eps,
                    store_h=False,
                )
                return final_h
            hidden_states = _launch_static_sconv_scale_res(
                mlp_proj, blk.post_mlp_sconv, doc_start, blk.post_mlp_scale, residual, out_bf16=True
            )
            return infer_final_norm(normed_blocks, hidden_states, model.final_input_query, model.norm, eps)

    return infer_final_norm(normed_blocks, hidden_states, model.final_input_query, model.norm, eps)


@torch.inference_mode()
def prewarm_a12_infer_trunk(
    model,
    device: torch.device | None = None,
    *,
    skip_attn: bool = False,
    t_warms: tuple[int, ...] | None = None,
):
    """Pre-compile `Part C` Triton kernels into `TRITON_CACHE_DIR` across Dev scoring shapes.

    All `Part C` kernels carry `do_not_specialize=['N']` (and `'nb'`), so a single `T_warm=32` pass
    compiles the exact `.cubin` used for every window length `N` (`% 16 == 0`, `% 16 != 0`, and `N == 1`).
    """
    global _ENABLED, _PREWARM_SKIP_ATTN
    if not _HAS_TRITON:
        return
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    if dev.type != "cuda":
        return
    prev_enabled = _ENABLED
    prev_skip = _PREWARM_SKIP_ATTN
    _ENABLED = True
    _PREWARM_SKIP_ATTN = bool(skip_attn)
    was_training = model.training
    saved_sr = getattr(model, "surface_rows", None)
    model.eval()
    try:
        # Folded checkpoints in `score.py` always have `surface_rows = None` (`HAS_X_EMB=False`).
        model.surface_rows = None
        eos_id = int(model.c.get("eos_id", 32758))
        default_warms = (32,) if (skip_attn or _W2_ENABLED) else (32, 1024, 1025)
        lengths = t_warms if t_warms is not None else default_warms
        for T_warm in lengths:
            ids = torch.ones((1, T_warm), dtype=torch.long, device=dev)
            if T_warm > 8:
                ids[0, 7] = eos_id
            cu = torch.tensor([0, 8, T_warm] if T_warm > 8 else [0, T_warm], dtype=torch.int32, device=dev)
            _ = model.hidden(ids.reshape(-1), cu, T_warm)
        torch.cuda.synchronize(dev)
    finally:
        _ENABLED = prev_enabled
        _PREWARM_SKIP_ATTN = prev_skip
        model.surface_rows = saved_sr
        for blk in getattr(model, "layers", ()):
            if hasattr(blk, "_a12_infer_pack"):
                delattr(blk, "_a12_infer_pack")
        if was_training:
            model.train()
