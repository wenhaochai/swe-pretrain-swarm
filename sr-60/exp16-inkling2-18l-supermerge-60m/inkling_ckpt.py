"""Loop checkpointing without attention replay for Scaled Inkling 2 Mini (Group D `sr-71/d-inkling-ckpt` + VE + bounds).

Splits each looped `InklingBlock` visit into:
  1. `checkpoint(_pre)`: Block AttnRes, cross-pass message gates, norms, `_SLIDE_PRE` / `_FULL_PRE`, and optional VE;
  2. `_attn`: fused SM90 `inkling_attn_fused` (or `inkling_attn_ref` on CPU) — NOT checkpointed, keeping its saved tensors;
  3. `checkpoint(_post)`: `_ATTN_POST`, block-boundary norm, Block AttnRes, message gate, and `_MLP_POST`.

Cuts attention forwards from 42 to 24 per step with bitwise identical losses and parameter gradients.
"""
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
    if blk.is_sliding:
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
            blk.q_canon,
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
            blk.q_canon,
        )
    if ve is not None and ve_gate is not None:
        v = M._APPLY_VE(v, v_in, ve, ve_gate)
    return q, k, v, rel_states, sinks, q_in


def _attn(M, blk, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl = meta
    if M._use_triton_kernels(q):
        out = M.inkling_split_band_attn(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
        )
    else:
        out = M.inkling_attn_ref(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
        )
    return M._apply_xsa_full(out, v, blk)


def _post(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0=None):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    a_f32 = M._ATTN_POST(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
    )
    if blk.is_block_boundary:
        normed_br = M.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        if getattr(blk, "use_boundary_msar", False) and getattr(blk, "msar_w12", None) is not None:
            u_msar = M._inkling_msar12.msar12_conv(normed_br, blk.msar_w12, doc_start)
            normed_br_msar = M.unweighted_rms_norm_f32(u_msar, blk.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br, normed_br_msar]
        else:
            normed_br_msar = None
            mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32
    else:
        normed_br = None
        normed_br_msar = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32
    m_in = M._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
    if messages is not None:
        m_in = blk.mlp_msg_gate(m_in, messages[3])
    if x0 is not None:
        if getattr(blk, "mlp_x0_gate", None) is not None:
            m_in = m_in + blk.mlp_x0_gate.float() * x0.float()
        elif float(getattr(blk, "mlp_x0_scale", 0.0)) != 0.0:
            m_in = m_in + float(blk.mlp_x0_scale) * x0.float()
    m_f32 = M._MLP_POST(
        m_in, blk.post_attention_layernorm,
        blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
        blk.post_mlp_scale,
        blk.mlp_gate_canon, blk.mlp_up_canon, doc_start,
    )
    return (residual + m_f32).to(dtype), normed_br, normed_br_msar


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
