"""Loop checkpointing that never replays attention, for Inkling 2 Mini (group D, sr-71, #398079d).

Splits each checkpointed looped block visit into:
  checkpoint(pre-attention) -> attention (not checkpointed; keeps its own saved tensors) -> checkpoint(post-attention + MLP)
Forward runs identical ops in identical order; cuts attention forwards per step from 42 down to 24.
Supports pass_idx (for pass-indexed loop norms/AttnRes) and x0_mlp_vec (for per-visit pre-SwiGLU x0 anchor).
"""
import torch
from torch.utils.checkpoint import checkpoint as _torch_ckpt

STATS = {"split_visits": 0}


def _pre(M, blk, hidden_states, normed_blocks, messages, meta, pass_idx: int = 0):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fu = meta
    dtype = hidden_states.dtype
    ar_q, _, in_ln, q_ln, k_ln, v_ln, _, q_sc, rel_sc = blk.select_pass_params(pass_idx)
    if blk.is_sliding:
        h_in = hidden_states if ar_q is None else M._BLOCK_AR(
            normed_blocks, hidden_states, ar_q, blk.eps
        )
        if messages is None:
            q_in = k_in = v_in = M.rms_norm_f32(h_in, in_ln, blk.eps).to(dtype)
        else:
            qm, km, vm, _ = messages
            q_in = M.rms_norm_f32(blk.q_msg_gate(h_in, qm), in_ln, blk.eps).to(dtype)
            k_in = M.rms_norm_f32(blk.k_msg_gate(h_in, km), in_ln, blk.eps).to(dtype)
            v_in = M.rms_norm_f32(blk.v_msg_gate(h_in, vm), in_ln, blk.eps).to(dtype)
        q, k, v, rel_states, sinks = M._SLIDE_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, q_sc,
            blk.k_proj.weight, blk.k_sconv,
            blk.v_proj.weight, blk.v_sconv,
            blk.sink_proj.weight, blk.rel_linear.weight, rel_sc,
            same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
        )
    else:
        if ar_q is None:
            qh = kh = vh = hidden_states
        else:
            qh, kh, vh = M._BLOCK_AR(normed_blocks, hidden_states, ar_q, blk.eps)
        if messages is not None:
            qm, km, vm, _ = messages
            qh = blk.q_msg_gate(qh, qm)
            kh = blk.k_msg_gate(kh, km)
            vh = blk.v_msg_gate(vh, vm)
        q_in = M.rms_norm_f32(qh, q_ln, blk.eps).to(dtype)
        k_in = M.rms_norm_f32(kh, k_ln, blk.eps).to(dtype)
        v_in = M.rms_norm_f32(vh, v_ln, blk.eps).to(dtype)
        q, k, v, rel_states, sinks = M._FULL_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, q_sc,
            blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
            blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
            blk.sink_proj.weight, blk.rel_linear.weight, rel_sc,
            log_scale, same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
        )
    return q, k, v, rel_states, sinks, q_in


def _attn(M, blk, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, _, _, _, _, cu_seqlens, bounds_sl, bounds_fu = meta
    if M._HAS_TRITON and q.is_cuda:
        bounds = bounds_sl if blk.is_sliding else bounds_fu
        return M.dispatch_cuda_attn(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
            bounds=bounds, use_split_band=blk.use_split_band,
        )
    return M.inkling_attn_ref(
        q, k, v, rel_states, blk.rel_proj.weight, sinks,
        cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
    )


def _post(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, pass_idx: int = 0, x0_bf16=None, x0_gate=None):
    _, _, _, same1, same2, same3, _, _, _ = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    _, mlp_q, _, _, _, _, post_ln, _, _ = blk.select_pass_params(pass_idx)
    a_f32 = M._ATTN_POST(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, same1, same2, same3,
    )
    if blk.is_block_boundary:
        normed_br = M.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32
    else:
        normed_br = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32
    m_in = M._BLOCK_AR(mlp_blocks, residual, mlp_q, blk.eps)
    if messages is not None:
        m_in = blk.mlp_msg_gate(m_in, messages[3])
    m_f32 = M._MLP_POST(
        m_in, post_ln,
        blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
        x0_bf16, x0_gate,
    )
    return (residual + m_f32).to(dtype), normed_br


def split_block(M, blk, hidden_states, normed_blocks, messages, meta, pass_idx: int = 0, x0_bf16=None, x0_gate=None):
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _pre, M, blk, hidden_states, normed_blocks, messages, meta, pass_idx,
        use_reentrant=False,
    )
    attn_out = _attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _post, M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, pass_idx, x0_bf16, x0_gate,
        use_reentrant=False,
    )


def patch(M):
    def grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if isinstance(fn, M.Block) and not kw:
            return split_block(M, fn, *args)
        return _torch_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)

    M.grad_ckpt = grad_ckpt
    return M
