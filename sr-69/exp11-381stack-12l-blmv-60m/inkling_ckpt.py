"""Loop checkpointing that never replays attention, for Inkling 2 Mini (group D, sr-71, #398079d).

The owner's `checkpoint_loop` wraps each looped block visit in one non-reentrant checkpoint, so backward replays the whole
block including the Triton attention forward (18 of the 42 attention forwards per step). Here each visit is split into
checkpoint(pre-attention) -> attention (not checkpointed; it keeps its own saved tensors) -> checkpoint(post-attention +
MLP). The forward runs the owner's ops in the owner's order; only what is kept versus replayed changes. Extra memory per
visit is the attention's saved tensors plus q_in (about 2.3 KB/token at D=512).

    import model as M, inkling_ckpt
    inkling_ckpt.patch(M)      # replaces M.grad_ckpt for Block calls; everything else is checkpointed as before
"""
import torch
from torch.utils.checkpoint import checkpoint as _torch_ckpt

STATS = {"split_visits": 0}


def _pre(M, blk, hidden_states, normed_blocks, messages, meta):
    """Owner Block.forward up to the attention inputs (model.py Block.forward, first half)."""
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta[:9]
    dtype = hidden_states.dtype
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
        if getattr(blk, "has_lexmix", False):
            return (*M._SLIDE_PRE_LEX(
                q_in, k_in, v_in, meta[9],
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv,
                blk.v_proj.weight, blk.v_sconv,
                blk.ve_proj.weight, blk.ve_gate_1d, blk.ve_bias_1d,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.lex_gd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            ), q_in)
        q, k, v, rel_states, sinks = M._SLIDE_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv,
            blk.v_proj.weight, blk.v_sconv,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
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
        if getattr(blk, "has_lexmix", False):
            return (*M._FULL_PRE_LEX(
                q_in, k_in, v_in, meta[9],
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
                blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
                blk.ve_proj.weight, blk.ve_gate_1d, blk.ve_bias_1d,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                log_scale, same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.lex_gd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            ), q_in)
        q, k, v, rel_states, sinks = M._FULL_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
            blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            log_scale, same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
        )
    return q, k, v, rel_states, sinks, q_in


def _attn(M, blk, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, far_or_fl = meta[:9]
    if M._HAS_TRITON and q.is_cuda:
        if blk.is_sliding:
            return M._InklingTritonAttn.apply(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, True, blk.window, blk.rel_ext, bounds_sl,
            )
        sb_mod = getattr(M, "_INKLING_SB", None)
        if sb_mod is not None and isinstance(far_or_fl, sb_mod.FarBandMeta):
            return sb_mod.split_band_full_attn(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                None, None, 30.0,
                doc_start, doc_end, bounds_sl, far_or_fl, blk.window, blk.rel_ext,
            )
        return M._InklingTritonAttn.apply(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, False, blk.window, blk.rel_ext, far_or_fl,
        )
    return M.inkling_attn_ref(
        q, k, v, rel_states, blk.rel_proj.weight, sinks,
        cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
    )


def _post(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta):
    """Owner Block.forward after the attention (model.py Block.forward, second half)."""
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta[:9]
    dtype = hidden_states.dtype
    block_residual = hidden_states
    a_f32 = M._ATTN_POST(attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                         blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale)
    if blk.is_block_boundary:
        normed_br = M.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32
    else:
        normed_br = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32
    m_in = M._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
    if messages is not None:
        m_in = blk.mlp_msg_gate(m_in, messages[3])
    m_f32 = M._MLP_POST(
        m_in, blk.post_attention_layernorm,
        blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
        blk.post_mlp_scale,
    )
    return (residual + m_f32).to(dtype), normed_br


def split_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """checkpoint(pre) -> attention (kept) -> checkpoint(post); same outputs as checkpoint(blk, ...)."""
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(_pre, M, blk, hidden_states, normed_blocks, messages, meta,
                                                   use_reentrant=False)
    attn_out = _attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(_post, M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta,
                       use_reentrant=False)


def patch(M):
    """Route the trunk's `grad_ckpt(blk, ...)` calls (looked up as a module global in Inkling2Mini.hidden) here."""
    def grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if isinstance(fn, M.Block) and not kw:
            return split_block(M, fn, *args)
        return _torch_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)
    M.grad_ckpt = grad_ckpt
    return M
