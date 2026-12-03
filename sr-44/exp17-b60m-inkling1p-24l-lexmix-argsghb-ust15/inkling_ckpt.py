"""Loop checkpointing that never replays attention, for Inkling 2 Mini (group D, sr-71, #398079d).

The owner's `checkpoint_loop` wraps each looped block visit in one non-reentrant checkpoint, so backward replays the whole
block including the Triton attention forward (18 of the 42 attention forwards per step). Here each visit is split into
checkpoint(pre-attention) -> attention (not checkpointed; it keeps its own saved tensors) -> checkpoint(post-attention +
MLP). The forward runs the owner's ops in the owner's order; only what is kept versus replayed changes. Extra memory per
visit is the attention's saved tensors plus q_in (about 2.3 KB/token at D=512).

    import model as M, inkling_ckpt
    inkling_ckpt.patch(M)      # replaces M.grad_ckpt for Block calls; everything else is checkpointed as before
    inkling_ckpt.patch(M, attn=my_attn)   # a model whose Block.forward calls another attention kernel:
                                          # my_attn(M, blk, q, k, v, rel_states, sinks, meta) -> out
_pre/_post copy the owner's Block.forward. A model that edits Block.forward must mirror the edit there; check it with
test_ckpt_equiv.py.
"""
import torch
from torch.utils.checkpoint import checkpoint as _torch_ckpt

STATS = {"split_visits": 0}


def _pre(M, blk, hidden_states, normed_blocks, messages, meta):
    """Owner Block.forward up to the attention inputs (model.py Block.forward, first half)."""
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta[:7]
    x0 = meta[7] if len(meta) > 7 else None
    dtype = hidden_states.dtype
    w_ve = blk.ve_proj.weight if blk.ve_proj is not None else None
    ve_g = blk.ve_gate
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
            x0, w_ve, ve_g, blk.q_sconv,
            messages is None,
            getattr(blk, "_w_qkvrs_packed", None),
            getattr(blk, "_kv_sconv_packed", None),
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
            x0, w_ve, ve_g, blk.q_sconv,
            getattr(blk, "_w_qsr_packed", None),
            getattr(blk, "ve_gate_1d", None),
            getattr(blk, "ve_bias_1d", None),
        )
    return q, k, v, rel_states, sinks, q_in


def _attn(M, blk, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta[:7]
    if M._HAS_TRITON and q.is_cuda:
        out = M._InklingTritonAttn.apply(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
        )
    else:
        out = M.inkling_attn_ref(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
        )
    if getattr(blk, "use_xsa", False):
        g = blk.H // blk.KV
        y_g = out.float().view(-1, blk.KV, g, blk.hd)
        vn = torch.nn.functional.normalize(v.float(), dim=-1, eps=1e-6).unsqueeze(2)
        out = (y_g - (y_g * vn).sum(dim=-1, keepdim=True) * vn).view_as(out).to(out.dtype)
    return out


def _post(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta):
    """Owner Block.forward after the attention (model.py Block.forward, second half)."""
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta[:7]
    dtype = hidden_states.dtype
    block_residual = hidden_states
    a_f32 = M._ATTN_POST(attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                         blk.post_attn_sconv, same1, same2, same3)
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
    if messages is not None:
        m_in = blk.mlp_msg_gate(m_in, messages[3])
    m_f32 = M._MLP_POST(
        m_in, blk.post_attention_layernorm,
        blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
        blk.mlp_gate_sconv, blk.mlp_up_sconv,
    )
    if blk.post_mlp_scale is not None:
        m_f32 = m_f32 * blk.post_mlp_scale.float()
    return (residual + m_f32).to(dtype), normed_br


def split_block(M, blk, hidden_states, normed_blocks, messages, meta, attn=_attn):
    """checkpoint(pre) -> attention (kept) -> checkpoint(post); same outputs as checkpoint(blk, ...)."""
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(_pre, M, blk, hidden_states, normed_blocks, messages, meta,
                                                   use_reentrant=False)
    attn_out = attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(_post, M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta,
                       use_reentrant=False)


def patch(M, attn=_attn):
    """Route the trunk's `grad_ckpt(blk, ...)` calls (looked up as a module global in Inkling2Mini.hidden) here."""
    def grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if isinstance(fn, M.Block) and not kw:
            return split_block(M, fn, *args, attn=attn)
        return _torch_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)
    M.grad_ckpt = grad_ckpt
    return M
