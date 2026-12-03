"""Loop checkpointing that never replays attention, for Inkling 2 Mini (group D, sr-71, #398079d).

Splits each checkpointed block visit into:
  checkpoint(pre-attention) -> attention (not checkpointed; keeps its own saved tensors) -> checkpoint(post-attention + MLP)
reducing attention forwards per step with bitwise-identical forward loss and parameter gradients.
Mirrors `inkling_arch.Block.forward` 1:1 (including `inkling_attnres_v2`, `_GateUp`, `Boundary-MSAR12`,
`SublayerScale`, `Canon-QD`/`Q-Canon`, `x0_mlp_gate`, and `inkling_msg_gate`).
"""
import torch
from torch.utils.checkpoint import checkpoint as _torch_ckpt

STATS = {"split_visits": 0}


def _pre(M, blk, hidden_states, normed_blocks, messages, meta):
    """Owner Block.forward up to the attention inputs."""
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    dtype = hidden_states.dtype
    if blk.is_sliding:
        if messages is None:
            q_in = k_in = v_in = M._BLOCK_AR_LN(
                normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, dtype
            )
        else:
            h_in = hidden_states if blk.attn_res_query is None else M._BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            qm, km, vm, _mm = messages
            q_in, k_in, v_in = M._SLIDE_MSG_GATE_LN(
                h_in, qm, km, vm, blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate,
                blk.input_layernorm, blk.eps, dtype,
            )
        q, k, v, rel_states, sinks = M._SLIDE_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv,
            blk.v_proj.weight, blk.v_sconv,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            getattr(blk, "q_sconv", None),
        )
    else:
        if messages is None:
            q_in, k_in, v_in = M._BLOCK_AR_LN3(
                normed_blocks, hidden_states, blk.attn_res_query,
                blk.q_input_layernorm, blk.k_input_layernorm, blk.v_input_layernorm, blk.eps, dtype,
            )
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = M._BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            qm, km, vm, _mm = messages
            q_in = M._MSG_GATE_LN(qh, qm, blk.q_msg_gate, blk.q_input_layernorm, blk.eps, dtype)
            k_in = M._MSG_GATE_LN(kh, km, blk.k_msg_gate, blk.k_input_layernorm, blk.eps, dtype)
            v_in = M._MSG_GATE_LN(vh, vm, blk.v_msg_gate, blk.v_input_layernorm, blk.eps, dtype)
        q, k, v, rel_states, sinks = M._FULL_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
            blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            log_scale, same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            getattr(blk, "q_sconv", None),
        )
    return q, k, v, rel_states, sinks, q_in


def _attn(M, blk, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    if M._should_use_triton_attn(q):
        return M._InklingTritonAttn.apply(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
        )
    return M.inkling_attn_ref(
        q, k, v, rel_states, blk.rel_proj.weight, sinks,
        cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
    )


def _post(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0_norm=None):
    """Owner Block.forward after the attention."""
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    a_f32 = M._ATTN_POST(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, same1, same2, same3, getattr(blk, "post_attn_scale", None),
    )
    if blk.is_block_boundary:
        normed_br = M._UNWEIGHTED_RMS_ACT(block_residual, blk.eps, dtype)
        if getattr(blk, "use_boundary_msar", False) and getattr(blk, "msar_w12", None) is not None:
            u_msar = M.unit_msar_12tap(normed_br, blk.msar_w12, doc_start)
            normed_br_msar = M._UNWEIGHTED_RMS_ACT(u_msar, blk.eps, dtype)
            mlp_blocks = [*normed_blocks, normed_br, normed_br_msar]
            nbr_out = (normed_br, normed_br_msar)
        else:
            mlp_blocks = [*normed_blocks, normed_br]
            nbr_out = normed_br
        residual = a_f32
    else:
        nbr_out = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32
    if messages is None:
        m_h = M._BLOCK_AR_LN(
            mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, dtype
        )
        m_f32 = M._MLP_POST_NORMED(
            m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap,
            getattr(blk, "post_mlp_scale", None),
            getattr(blk, "mlp_gate_sconv", None),
            getattr(blk, "mlp_up_sconv", None),
            x0_norm,
            getattr(blk, "x0_mlp_gate", None),
            doc_start,
        )
    else:
        m_in = M._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
        m_in = blk.mlp_msg_gate(m_in, messages[3])
        m_f32 = M._MLP_POST(
            m_in, blk.post_attention_layernorm,
            blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
            getattr(blk, "post_mlp_scale", None),
            getattr(blk, "mlp_gate_sconv", None),
            getattr(blk, "mlp_up_sconv", None),
            x0_norm,
            getattr(blk, "x0_mlp_gate", None),
            doc_start,
        )
    return (residual + m_f32).to(dtype), nbr_out


def split_block(M, blk, hidden_states, normed_blocks, messages, meta, x0_norm=None, attn=_attn):
    """checkpoint(pre) -> attention (kept) -> checkpoint(post); same outputs as checkpoint(blk, ...)."""
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _pre, M, blk, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )
    attn_out = attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _post, M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0_norm, use_reentrant=False
    )


def patch(M, attn=_attn):
    """Route the trunk's `grad_ckpt(blk, ...)` calls (looked up as a module global in Inkling2Mini.hidden) here."""
    if not hasattr(M, "_orig_grad_ckpt"):
        M._orig_grad_ckpt = M.grad_ckpt

    def grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if isinstance(fn, M.Block) and not kw:
            return split_block(M, fn, *args, attn=attn)
        return _torch_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)

    M.grad_ckpt = grad_ckpt
    return M


def unpatch(M):
    """Restore standard full-block non-reentrant checkpointing on `M`."""
    if hasattr(M, "_orig_grad_ckpt"):
        M.grad_ckpt = M._orig_grad_ckpt
    else:
        M.grad_ckpt = _torch_ckpt
    return M
