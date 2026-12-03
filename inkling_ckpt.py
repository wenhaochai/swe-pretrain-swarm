"""Loop checkpointing that never replays attention, for Inkling 2 Mini (group D, sr-71, #398079d).

Splits each looped Block visit into `checkpoint(pre) -> attention (kept) -> checkpoint(post)`, reducing Triton
attention forwards from 42 -> 24 per step with bitwise-identical loss and gradients (`nanotb/311`).
"""
from torch.utils.checkpoint import checkpoint as _torch_ckpt

STATS = {"split_visits": 0}


def _pre(M, blk, hidden_states, normed_blocks, messages, meta, x0=None):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    dtype = hidden_states.dtype
    ar2 = getattr(M, "_AR2", None)
    use_v_x0 = (x0 is not None) and (blk.v_x0_gate is not None or blk.v_x0_scale != 0.0)
    if blk.is_sliding:
        if messages is None and (not use_v_x0) and ar2 is not None:
            q_in = k_in = v_in = ar2.block_attn_res_rms_norm(
                normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, dtype
            )
        else:
            h_in = hidden_states if blk.attn_res_query is None else M._BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            if messages is None:
                q_in = k_in = M.rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
                if x0 is not None and blk.v_x0_gate is not None:
                    v_in = M.rms_norm_f32(h_in.float() + blk.v_x0_gate.float() * x0.float(), blk.input_layernorm, blk.eps).to(dtype)
                elif x0 is not None and blk.v_x0_scale != 0.0:
                    v_in = M.rms_norm_f32(h_in.float() + blk.v_x0_scale * x0.float(), blk.input_layernorm, blk.eps).to(dtype)
                else:
                    v_in = q_in
            else:
                qm, km, vm, mm = messages
                q_in = M.rms_norm_f32(blk.q_msg_gate(h_in, qm), blk.input_layernorm, blk.eps).to(dtype)
                k_in = M.rms_norm_f32(blk.k_msg_gate(h_in, km), blk.input_layernorm, blk.eps).to(dtype)
                vh_m = blk.v_msg_gate(h_in, vm)
                if x0 is not None and blk.v_x0_gate is not None:
                    vh_m = vh_m.float() + blk.v_x0_gate.float() * x0.float()
                elif x0 is not None and blk.v_x0_scale != 0.0:
                    vh_m = vh_m.float() + blk.v_x0_scale * x0.float()
                v_in = M.rms_norm_f32(vh_m, blk.input_layernorm, blk.eps).to(dtype)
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
        if messages is None and (not use_v_x0) and ar2 is not None:
            q_in, k_in, v_in = ar2.block_attn_res_rms_norm_3way(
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
            if x0 is not None and blk.v_x0_gate is not None:
                v_in = M.rms_norm_f32(vh.float() + blk.v_x0_gate.float() * x0.float(), blk.v_input_layernorm, blk.eps).to(dtype)
            elif x0 is not None and blk.v_x0_scale != 0.0:
                v_in = M.rms_norm_f32(vh.float() + blk.v_x0_scale * x0.float(), blk.v_input_layernorm, blk.eps).to(dtype)
            else:
                v_in = M.rms_norm_f32(vh, blk.v_input_layernorm, blk.eps).to(dtype)
        q, k, v, rel_states, sinks = M._FULL_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
            blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            log_scale, same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
        )
    if getattr(blk, "has_ve", False) and x0 is not None:
        v = blk._apply_lexmix_v(v, q_in, x0)
    return q, k, v, rel_states, sinks, q_in


def _attn(M, blk, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    if hasattr(blk, "_run_attn"):
        return blk._run_attn(q, k, v, rel_states, sinks, doc_start, doc_end, cu_seqlens)
    if M._HAS_TRITON and q.is_cuda:
        return M._InklingTritonAttn.apply(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
        )
    return M.inkling_attn_ref(
        q, k, v, rel_states, blk.rel_proj.weight, sinks,
        cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
    )


def _post(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0=None):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    ar2 = getattr(M, "_AR2", None)
    use_mlp_x0 = (x0 is not None) and (blk.mlp_x0_gate is not None or blk.mlp_x0_scale != 0.0)
    a_f32 = M._ATTN_POST(attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                         blk.post_attn_sconv, same1, same2, same3)
    if blk.post_attn_scale is not None:
        a_f32 = a_f32 * blk.post_attn_scale.float()
    elif blk.attn_res_scale != 1.0:
        a_f32 = a_f32 * blk.attn_res_scale
    if blk.is_block_boundary:
        if ar2 is not None:
            normed_br = ar2.unweighted_rms_norm_bf16(block_residual, blk.eps, dtype)
        else:
            normed_br = M.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32 if blk.ar_reset_boundary else (block_residual.float() + a_f32)
    else:
        normed_br = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32
    if messages is None and (not use_mlp_x0) and ar2 is not None:
        m_h = ar2.block_attn_res_rms_norm(
            mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, dtype
        )
        m_f32 = M._MLP_POST_NORMED(
            m_h,
            blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap,
        )
    else:
        m_in = M._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
        if messages is not None:
            m_in = blk.mlp_msg_gate(m_in, messages[3])
        if x0 is not None:
            if blk.mlp_x0_gate is not None:
                m_in = m_in + blk.mlp_x0_gate.float() * x0.float()
            elif blk.mlp_x0_scale != 0.0:
                m_in = m_in + blk.mlp_x0_scale * x0.float()
        m_f32 = M._MLP_POST(
            m_in, blk.post_attention_layernorm,
            blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
        )
    if blk.post_mlp_scale is not None:
        m_f32 = m_f32 * blk.post_mlp_scale.float()
    elif blk.mlp_res_scale != 1.0:
        m_f32 = m_f32 * blk.mlp_res_scale
    return (residual + m_f32).to(dtype), normed_br


def split_block(M, blk, hidden_states, normed_blocks, messages, meta, x0=None):
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(_pre, M, blk, hidden_states, normed_blocks, messages, meta, x0,
                                                   use_reentrant=False)
    attn_out = _attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(_post, M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0,
                       use_reentrant=False)


def patch(M):
    """Route `grad_ckpt(blk, ...)` calls in `Inkling2Mini.hidden` through `split_block`."""
    def grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if isinstance(fn, M.Block) and not kw:
            return split_block(M, fn, *args)
        return _torch_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)
    M.grad_ckpt = grad_ckpt
    return M
