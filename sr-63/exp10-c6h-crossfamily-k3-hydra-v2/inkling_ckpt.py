"""Loop checkpointing that never replays attention, for Inkling 2 Mini (Group D, sr-71, #398079d).

Splits each looped InklingBlock visit into:
    checkpoint(_pre) -> attention (un-checkpointed; keeps its own saved tensors) -> checkpoint(_post)
cutting attention forwards per step from 42 to 24 with bitwise 0.0 loss/gradient diff.
Adapted for 9-tuple `meta` including `sr-72` precomputed tile bounds `(bounds_sl, bounds_fl)`.
"""
import torch
from torch.utils.checkpoint import checkpoint as _torch_ckpt

STATS = {"split_visits": 0}


def _pre(M, blk, hidden_states, normed_blocks, messages, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl, x0_in = meta
    dtype = hidden_states.dtype
    ve_w = blk.ve_proj.weight if blk.use_x0_ve else None
    ve_g = blk.ve_gate if blk.use_x0_ve else None
    if blk.is_sliding:
        if messages is None:
            q_in = k_in = v_in = M._INK_BLOCK_AR_LN(
                normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, dtype
            )
        else:
            h_in = hidden_states if blk.attn_res_query is None else M._INK_BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            qm, km, vm, mm = messages
            q_in = M.ink_rms_norm_f32(blk.q_msg_gate(h_in, qm), blk.input_layernorm, blk.eps).to(dtype)
            k_in = M.ink_rms_norm_f32(blk.k_msg_gate(h_in, km), blk.input_layernorm, blk.eps).to(dtype)
            v_in = M.ink_rms_norm_f32(blk.v_msg_gate(h_in, vm), blk.input_layernorm, blk.eps).to(dtype)
        q, k, v, rel_states, sinks = M._INK_SLIDE_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv,
            blk.v_proj.weight, blk.v_sconv,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            x0_in, ve_w, ve_g, blk.q_sconv,
        )
    else:
        if messages is None:
            q_in, k_in, v_in = M._INK_BLOCK_AR_LN3(
                normed_blocks, hidden_states, blk.attn_res_query,
                blk.q_input_layernorm, blk.k_input_layernorm, blk.v_input_layernorm,
                blk.eps, dtype,
            )
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = M._INK_BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            qm, km, vm, mm = messages
            qh = blk.q_msg_gate(qh, qm)
            kh = blk.k_msg_gate(kh, km)
            vh = blk.v_msg_gate(vh, vm)
            q_in = M.ink_rms_norm_f32(qh, blk.q_input_layernorm, blk.eps).to(dtype)
            k_in = M.ink_rms_norm_f32(kh, blk.k_input_layernorm, blk.eps).to(dtype)
            v_in = M.ink_rms_norm_f32(vh, blk.v_input_layernorm, blk.eps).to(dtype)
        q, k, v, rel_states, sinks = M._INK_FULL_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
            blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            log_scale, same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            x0_in, ve_w, ve_g, blk.q_sconv,
        )
    return q, k, v, rel_states, sinks, q_in


def _attn(M, blk, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl, _x0_in = meta
    f_near = int(getattr(blk, "fourier_rel_near", 0))
    f_freq = int(getattr(blk, "fourier_rel_freqs", 0))
    use_fourier = (f_near > 0 and f_freq > 0 and f_near < blk.rel_ext)
    if M._use_ink_triton_kernels(q):
        if use_fourier and getattr(M, "inkling_attn_fourier", None) is not None:
            return M.inkling_attn_fourier(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
                near_win=f_near, nfreq=f_freq,
            )
        return M.inkling_attn_fused(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
        )
    w_rel_eff = (
        M._projected_rel_proj(blk.rel_proj.weight, f_near, f_freq)
        if (use_fourier and getattr(M, "_projected_rel_proj", None) is not None)
        else blk.rel_proj.weight
    )
    return M.inkling_attn_ref(
        q, k, v, rel_states, w_rel_eff, sinks,
        cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
    )


def _post(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl, x0_in = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    a_f32 = M._INK_ATTN_POST(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
    )
    if blk.is_block_boundary:
        normed_br = M._INK_UNW_RMS(block_residual, blk.eps, dtype)
        if blk.use_boundary_msar and blk.msar_w12 is not None:
            u_msar = M._inkling_msar12.msar12_conv(normed_br, blk.msar_w12, doc_start)
            normed_br_msar = M._INK_UNW_RMS(u_msar, blk.eps, dtype)
            mlp_blocks = [*normed_blocks, normed_br, normed_br_msar]
        else:
            normed_br_msar = None
            mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32 if getattr(blk, "ar_reset_boundary", True) else (block_residual.float() + a_f32)
    else:
        normed_br = None
        normed_br_msar = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32
    if messages is None:
        if blk.x0_mlp_gate is None:
            m_bf16 = M._INK_BLOCK_AR_LN(
                mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, torch.bfloat16
            )
            m_f32 = M._INK_MLP_POST_NORMED(
                m_bf16,
                blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap,
                blk.post_mlp_scale, blk.canon_d_gate, blk.canon_d_up,
            )
        else:
            m_in = M._INK_BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
            m_f32 = M._INK_MLP_POST(
                m_in, blk.post_attention_layernorm,
                blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
                blk.post_mlp_scale, blk.canon_d_gate, blk.canon_d_up,
                x0_in, blk.x0_mlp_gate,
            )
    else:
        m_in = M._INK_BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
        m_in = blk.mlp_msg_gate(m_in, messages[3])
        m_f32 = M._INK_MLP_POST(
            m_in, blk.post_attention_layernorm,
            blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
            blk.post_mlp_scale, blk.canon_d_gate, blk.canon_d_up,
            x0_in, blk.x0_mlp_gate,
        )
    return (residual + m_f32).to(dtype), normed_br, normed_br_msar


def split_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """checkpoint(_pre) -> attention (kept) -> checkpoint(_post); bit-identical to checkpoint(blk, ...)."""
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _pre, M, blk, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )
    attn_out = _attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _post, M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )
