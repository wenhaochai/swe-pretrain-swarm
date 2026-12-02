"""Block/loop checkpointing without attention replay for `Inkling2Mini` (`sr-57/exp09`).

Splits each checkpointed `InklingBlock` visit into:
  1. `checkpoint(_pre)`: Block AttnRes, optional cross-pass message gates, norms, `_SLIDE_PRE` / `_FULL_PRE`
     (including pre-`v_sconv` complementary `BoundaryLexMixV` + `static_sconv_triton` / `dyn_sconv_triton`),
     and legacy post-norm VE if configured;
  2. `_attn`: fused SM90 `split_band_attn` (or `inkling_attn_ref` on CPU) — NOT checkpointed, keeping its LSE/out;
  3. `checkpoint(_post)`: `_ATTN_POST`, `SublayerScale`, block-boundary norm, Block AttnRes, and `_MLP_POST`.
"""
import torch
from torch.utils.checkpoint import checkpoint as _torch_ckpt

STATS = {"split_visits": 0}
ENABLED = True


def _pre(M, blk, hidden_states, normed_blocks, messages, meta, x0=None, ve=None, ve_gate=None):
    doc_start, doc_end, log_scale, cu_seqlens = meta
    dtype = hidden_states.dtype
    w_ve = blk.w_ve.weight if blk.w_ve is not None else None
    if blk.is_sliding:
        h_in = hidden_states if blk.attn_res_query is None else M._BLOCK_AR(
            normed_blocks, hidden_states, blk.attn_res_query, blk.eps
        )
        if messages is None or blk.q_msg_gate is None:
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
            doc_start,
            x0, w_ve, blk.ve_gate_w, blk.ve_gate_b,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
        )
    else:
        if blk.attn_res_query is None:
            qh = kh = vh = hidden_states
        else:
            qh, kh, vh = M._BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
        if messages is not None and blk.q_msg_gate is not None:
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
            log_scale, doc_start,
            x0, w_ve, blk.ve_gate_w, blk.ve_gate_b,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
        )
    if ve is not None and ve_gate is not None:
        v = M._APPLY_VE(v, v_in, ve, ve_gate)
    return q, k, v, rel_states, sinks, q_in


def _attn(M, blk, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, log_scale, cu_seqlens = meta
    if M._use_triton_kernels(q):
        return M.split_band_attn(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
        )
    return M.inkling_attn_ref(
        q, k, v, rel_states, blk.rel_proj.weight, sinks,
        cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
    )


def _post(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta):
    doc_start, doc_end, log_scale, cu_seqlens = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    a_f32 = M._ATTN_POST(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, doc_start,
    )
    if blk.post_attn_scale is not None:
        a_f32 = a_f32 * blk.post_attn_scale.float()
    if blk.is_block_boundary:
        normed_br = M.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32
    else:
        normed_br = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32
    m_in = M._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
    if messages is not None and blk.mlp_msg_gate is not None:
        m_in = blk.mlp_msg_gate(m_in, messages[3])
    m_f32 = M._MLP_POST(
        m_in, blk.post_attention_layernorm,
        blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
        blk.post_mlp_sconv, doc_start, blk.gate_cap, blk.up_cap, blk.eps,
    )
    if blk.post_mlp_scale is not None:
        m_f32 = m_f32 * blk.post_mlp_scale.float()
    return (residual + m_f32).to(dtype), normed_br


def split_block(M, blk, hidden_states, normed_blocks, messages, meta, x0=None, ve=None, ve_gate=None):
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _pre, M, blk, hidden_states, normed_blocks, messages, meta, x0, ve, ve_gate,
        use_reentrant=False,
    )
    attn_out = _attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _post, M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta,
        use_reentrant=False,
    )


def patch(M):
    def grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if ENABLED and isinstance(fn, M.InklingBlock) and not kw:
            return split_block(M, fn, *args)
        return _torch_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)

    M.grad_ckpt = grad_ckpt
    return M
