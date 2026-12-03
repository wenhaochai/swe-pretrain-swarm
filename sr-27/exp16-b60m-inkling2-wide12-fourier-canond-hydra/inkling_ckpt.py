"""Loop checkpointing without attention replay for Scaled Inkling 2 Mini (Group D `sr-71/d-inkling-ckpt` + VE + bounds).

Splits each looped `InklingBlock` visit into:
  1. `checkpoint(_pre)`: Block AttnRes, cross-pass message gates, norms, `_SLIDE_PRE` / `_FULL_PRE`, and optional VE;
  2. `_attn`: fused SM90 `inkling_attn_fused` (or `inkling_attn_ref` on CPU) — NOT checkpointed, keeping its saved tensors;
  3. `checkpoint(_post)`: `_ATTN_POST`, block-boundary norm, Block AttnRes, message gate, and `_MLP_POST`.

Cuts attention forwards from 42 to 24 per step with bitwise identical losses and parameter gradients.
"""
import os
import torch
from torch.utils.checkpoint import checkpoint as _torch_ckpt

STATS = {"split_visits": 0}
ENABLED = True


def _pre(M, blk, hidden_states, normed_blocks, messages, meta, ve=None, ve_gate=None, x0=None):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl = meta
    dtype = hidden_states.dtype
    has_blex = bool(getattr(blk, "has_blex", False)) and (x0 is not None)
    x0_b = x0 if has_blex else None
    wb_v = blk.blex_v_proj.weight if has_blex else None
    bg_v = blk.blex_v_gate if has_blex else None
    bb_v = blk.blex_v_bias if has_blex else None
    use_ar2 = M._use_ar2_kernels(hidden_states, bool(getattr(blk, "use_attnres_v2", True)))
    if blk.is_sliding:
        if use_ar2 and messages is None:
            q_in = k_in = v_in = M._ar2.block_attn_res_rms_norm(
                normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, dtype
            )
        else:
            h_in = hidden_states if blk.attn_res_query is None else M._BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            if messages is None:
                q_in = k_in = v_in = M.rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
            else:
                qm, km, vm, mm = messages
                q_in = M.rms_norm_f32(blk.q_msg_gate(h_in, qm), blk.input_layernorm, blk.eps).to(dtype)
                k_in = M.rms_norm_f32(blk.k_msg_gate(h_in, km), blk.input_layernorm, blk.eps).to(dtype)
                v_in = M.rms_norm_f32(blk.v_msg_gate(h_in, vm), blk.input_layernorm, blk.eps).to(dtype)
        q, k, v, rel_states, sinks = M._SLIDE_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv,
            blk.v_proj.weight, blk.v_sconv,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            x0_b, wb_v, bg_v, bb_v,
        )
    else:
        if use_ar2 and messages is None:
            q_in, k_in, v_in = M._ar2.block_attn_res_rms_norm_3way(
                normed_blocks, hidden_states, blk.attn_res_query,
                blk.q_input_layernorm, blk.k_input_layernorm, blk.v_input_layernorm,
                blk.eps, dtype,
            )
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = M._BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            if messages is not None:
                qm, km, vm, mm = messages
                qh = blk.q_msg_gate(qh, qm)
                kh = blk.k_msg_gate(kh, km)
                vh = blk.v_msg_gate(vh, vm)
            q_in = M.rms_norm_f32(qh, blk.q_input_layernorm, blk.eps).to(dtype)
            k_in = M.rms_norm_f32(kh, blk.k_input_layernorm, blk.eps).to(dtype)
            v_in = M.rms_norm_f32(vh, blk.v_input_layernorm, blk.eps).to(dtype)
        q, k, v, rel_states, sinks = M._FULL_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
            blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            log_scale, same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            x0_b, wb_v, bg_v, bb_v,
        )
    if bool(getattr(blk, "has_dense_ve", False)) and x0 is not None and getattr(blk, "dense_ve_proj", None) is not None:
        v = M._APPLY_DENSE_VE(
            v, q_in, x0, blk.dense_ve_proj.weight, blk.dense_ve_gate, blk.dense_ve_bias, blk.KV, blk.eps
        )
    if ve is not None and ve_gate is not None:
        v = M._APPLY_VE(v, v_in, ve, ve_gate)
    return q, k, v, rel_states, sinks, q_in


def _attn(M, blk, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl = meta
    use_fourier = (
        int(getattr(blk, "fourier_rel_near", 0)) > 0
        and getattr(M, "inkling_attn_fourier", None) is not None
        and (q.is_cuda or os.environ.get("NANOTB_TEST_FOURIER_CPU") == "1")
    )
    if use_fourier:
        return M.inkling_attn_fourier(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
            near_win=blk.fourier_rel_near, nfreq=blk.fourier_rel_freqs,
            cu_seqlens=cu_seqlens,
        )
    if M._use_triton_kernels(q):
        step_bounds = bounds_sl if blk.is_sliding else bounds_fl
        return M.inkling_attn_fused(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
            bounds=step_bounds,
        )
    w_rel = (
        M.projected_rel_proj(blk.rel_proj.weight, blk.fourier_rel_near, blk.fourier_rel_freqs)
        if (int(getattr(blk, "fourier_rel_near", 0)) > 0 and getattr(M, "projected_rel_proj", None) is not None)
        else blk.rel_proj.weight
    )
    return M.inkling_attn_ref(
        q, k, v, rel_states, w_rel, sinks,
        cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
    )


def _post(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0=None):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    a_f32 = M._ATTN_POST(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
    )
    use_ar2 = M._use_ar2_kernels(hidden_states, bool(getattr(blk, "use_attnres_v2", True)))
    if blk.is_block_boundary:
        normed_br = (
            M._ar2.unweighted_rms_norm_bf16(block_residual, blk.eps, dtype)
            if use_ar2
            else M.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        )
        if getattr(blk, "msar_w12", None) is not None and getattr(M, "_inkling_msar12", None) is not None:
            msar_raw = M._inkling_msar12.unit_msar_12tap(normed_br, blk.msar_w12, doc_start)
            msar_br = (
                M._ar2.unweighted_rms_norm_bf16(msar_raw, blk.eps, dtype)
                if use_ar2
                else M.unweighted_rms_norm_f32(msar_raw, blk.eps).to(dtype)
            )
            mlp_blocks = [*normed_blocks, normed_br, msar_br]
        else:
            msar_br = None
            mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32 if bool(getattr(blk, "ar_reset_boundary", True)) else (block_residual.float() + a_f32)
    else:
        normed_br = None
        msar_br = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32

    mlp_x0_gate = getattr(blk, "mlp_x0_gate", None)
    mlp_x0_mode = str(getattr(blk, "mlp_x0_mode", "post_ln"))
    mlp_gu_sconv = getattr(blk, "mlp_gu_sconv", None)
    x0_post = x0 if (mlp_x0_gate is not None and mlp_x0_mode == "post_ln") else None
    g_post = mlp_x0_gate if x0_post is not None else None
    if use_ar2 and messages is None and (mlp_x0_gate is None or mlp_x0_mode == "post_ln"):
        h_mlp = M._ar2.block_attn_res_rms_norm(
            mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, dtype
        )
        m_f32 = M._MLP_POST_NORMED(
            h_mlp, blk.gate_proj.weight, blk.up_proj.weight, mlp_gu_sconv, blk.down_proj.weight,
            blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
            x0_post, g_post, doc_start,
        )
    else:
        m_in = M._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
        if messages is not None:
            m_in = blk.mlp_msg_gate(m_in, messages[3])
        if mlp_x0_gate is not None and mlp_x0_mode != "post_ln" and x0 is not None:
            m_in = (m_in.float() + mlp_x0_gate.float() * x0.float()).to(m_in.dtype)
        m_f32 = M._MLP_POST(
            m_in, blk.post_attention_layernorm,
            blk.gate_proj.weight, blk.up_proj.weight, mlp_gu_sconv, blk.down_proj.weight,
            blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
            blk.post_mlp_scale, x0_post, g_post, doc_start,
        )
    return (residual + m_f32).to(dtype), normed_br, msar_br


def split_block(M, blk, hidden_states, normed_blocks, messages, meta, ve=None, ve_gate=None, x0=None):
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _pre, M, blk, hidden_states, normed_blocks, messages, meta, ve, ve_gate, x0,
        use_reentrant=False,
    )
    attn_out = _attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _post, M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0,
        use_reentrant=False,
    )


def patch(M):
    def grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if ENABLED and isinstance(fn, M.InklingBlock) and not kw:
            return split_block(M, fn, *args)
        return _torch_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)

    M.grad_ckpt = grad_ckpt
    return M
