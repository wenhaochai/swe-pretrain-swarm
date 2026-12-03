"""Loop/block checkpointing that never replays attention, for Inkling 2 Mini (group D/A, sr-71/sr-08).

Splits each checkpointed block visit into:
  checkpoint(pre-attention) -> attention (not checkpointed; keeps its own saved tensors) -> checkpoint(post-attention + MLP)
or `pre_only_block`:
  checkpoint(pre-attention) -> attention (kept) -> post-attention + MLP (kept)
Supports both `attn_mode="rel_bias"` and Hopper SM90 `attn_mode="fa3_rope"` plus `Canon-A` / `Canon-C`.
"""
import torch
from torch.utils.checkpoint import checkpoint as _torch_ckpt

STATS = {"split_visits": 0}


def _pre(M, blk, hidden_states, normed_blocks, messages, meta):
    """Owner Block.forward up to the attention inputs (model.py Block.forward, first half)."""
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, x0, rope_meta = meta
    dtype = hidden_states.dtype
    wve = blk.ve_proj.weight if blk.has_blexmixv else None
    x0_ve = x0 if blk.has_blexmixv else None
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
        if blk.attn_mode == "fa3_rope":
            _mx, cos_sl, sin_sl, _cos_fl, _sin_fl = rope_meta
            q, k, v, q_in = M._SLIDE_PRE_ROPE(
                q_in, k_in, v_in,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv,
                blk.v_proj.weight, blk.v_sconv,
                cos_sl, sin_sl,
                same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.qk_clip, blk.eps,
                x0_ve, wve, blk.ve_gate, blk.ve_bias, blk.pack_gemms,
                blk.canon_a,
            )
            rel_states, sinks = None, None
        else:
            q, k, v, rel_states, sinks, q_in = M._SLIDE_PRE(
                q_in, k_in, v_in,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv,
                blk.v_proj.weight, blk.v_sconv,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
                x0_ve, wve, blk.ve_gate, blk.ve_bias, blk.pack_gemms,
                blk.canon_a,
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
        if blk.attn_mode == "fa3_rope":
            _mx, _cos_sl, _sin_sl, cos_fl, sin_fl = rope_meta
            q, k, v, q_in = M._FULL_PRE_ROPE(
                q_in, k_in, v_in,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
                blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
                cos_fl, sin_fl,
                log_scale, same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.qk_clip, blk.eps,
                x0_ve, wve, blk.ve_gate, blk.ve_bias,
                blk.canon_a,
            )
            rel_states, sinks = None, None
        else:
            q, k, v, rel_states, sinks, q_in = M._FULL_PRE(
                q_in, k_in, v_in,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
                blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                log_scale, same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
                x0_ve, wve, blk.ve_gate, blk.ve_bias, blk.pack_gemms,
                blk.canon_a,
            )
    return q, k, v, rel_states, sinks, q_in


def _attn(M, blk, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, _log_scale, _same1, _same2, _same3, cu_seqlens, _x0, rope_meta = meta
    if blk.attn_mode == "fa3_rope":
        max_seqlen_eff = rope_meta[0]
        win_eff = int(blk.window) if blk.is_sliding else 0
        return M._fa3_varlen_attn(q, k, v, cu_seqlens, max_seqlen_eff, win_eff)
    if M._HAS_TRITON and q.is_cuda:
        return M._InklingTritonAttn.apply(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
        )
    return M.inkling_attn_ref(
        q, k, v, rel_states, blk.rel_proj.weight, sinks,
        cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
    )


def _post(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta):
    """Owner Block.forward after the attention (model.py Block.forward, second half)."""
    _doc_start, _doc_end, _log_scale, same1, same2, same3, _cu_seqlens, x0, _rope_meta = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    a_f32 = M._ATTN_POST(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
    )
    if blk.is_block_boundary:
        normed_br = M.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32 if blk.reset_boundary else (block_residual.float() + a_f32)
    else:
        normed_br = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32
    m_in = M._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
    if messages is not None:
        m_in = blk.mlp_msg_gate(m_in, messages[3])
    if blk.x0_mlp_gate is not None and x0 is not None:
        m_in = m_in + blk.x0_mlp_gate.float() * x0.float()
    m_f32 = M._MLP_POST(
        m_in, blk.post_attention_layernorm,
        blk.gate_proj.weight, blk.up_proj.weight, blk.canon_d, blk.down_proj.weight,
        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
        blk.post_mlp_scale, blk.pack_gemms, blk.canon_c,
    )
    return (residual + m_f32).to(dtype), normed_br


def pre_only_block(M, blk, hidden_states, normed_blocks, messages, meta, attn=_attn):
    """checkpoint(pre) -> attention (kept) -> post (kept); cuts 84.3% of replay GEMMs (`sr-55` #63ba67e)."""
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _pre, M, blk, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )
    attn_out = attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _post(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta)


def split_block(M, blk, hidden_states, normed_blocks, messages, meta, attn=_attn):
    """checkpoint(pre) -> attention (kept) -> checkpoint(post); same outputs as checkpoint(blk, ...)."""
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _pre, M, blk, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )
    attn_out = attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _post, M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )


def patch_pre_only(M, attn=_attn):
    """Route `M.grad_ckpt(blk, ...)` to `pre_only_block` (retains MLP, checkpoints attention pre-projections only)."""
    if not hasattr(M, "_orig_grad_ckpt"):
        M._orig_grad_ckpt = M.grad_ckpt

    def grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if isinstance(fn, M.Block) and not kw:
            return pre_only_block(M, fn, *args, attn=attn)
        return _torch_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)

    M.grad_ckpt = grad_ckpt
    return M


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
