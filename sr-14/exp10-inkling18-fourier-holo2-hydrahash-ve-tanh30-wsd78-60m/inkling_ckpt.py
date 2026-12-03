"""Loop checkpointing that never replays attention, for Inkling 2 Mini (group D, sr-71, #398079d).

Updated for `IsoNormFourierFA3` (`blk.run_attn`) and untied multi-layer gated Token Value Embeddings (`blk.tok_ve_gate`).
"""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_ckpt

STATS = {"split_visits": 0}


def _pre(M, blk, hidden_states, normed_blocks, messages, meta, ve_slice=None, ve_gate=None, x0=None):
    """Owner Block.forward up to the attention inputs (model.py Block.forward, first half)."""
    doc_start, doc_end, log_scale, same1, same2, same3 = meta[:6]
    dtype = hidden_states.dtype
    wve = blk.ve_proj.weight if getattr(blk, "ve_proj", None) is not None else None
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
            blk.pack_proj, None, None,
            x0, wve, blk.ve_gate_1d, blk.ve_bias_1d, blk.lexmix_gd,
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
            blk.pack_proj, None,
            x0, wve, blk.ve_gate_1d, blk.ve_bias_1d, blk.lexmix_gd,
        )
    if ve_slice is not None:
        if getattr(blk, "tok_ve_gate", None) is not None:
            g_ve = (
                2.0 * torch.sigmoid(
                    F.linear(q_in, blk.tok_ve_gate.weight.to(dtype)).float() + blk.tok_ve_gate_bias.float()
                )
            ).unsqueeze(-1)
            v = (v.float() + g_ve * ve_slice.float().view(-1, blk.KV, blk.hd)).to(dtype)
        elif ve_gate is not None:
            g_ve = torch.tanh(F.linear(q_in, ve_gate.weight.to(dtype)).float()).unsqueeze(-1)
            v = (v.float() + g_ve * ve_slice.float().view(-1, blk.KV, blk.hd)).to(dtype)
    return q, k, v, rel_states, sinks, q_in


def _attn(M, blk, q, k, v, rel_states, sinks, meta):
    return blk.run_attn(q, k, v, rel_states, sinks, meta)


def _post(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta):
    """Owner Block.forward after the attention (model.py Block.forward, second half)."""
    doc_start, doc_end, log_scale, same1, same2, same3 = meta[:6]
    dtype = hidden_states.dtype
    block_residual = hidden_states
    a_f32 = M._ATTN_POST(attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                         blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale)
    if blk.is_block_boundary:
        normed_br = M.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        if blk.msar_w12 is not None:
            u_msar = M.inkling_msar12.unit_msar_12tap(normed_br, blk.msar_w12, doc_start)
            normed_br_msar = M.unweighted_rms_norm_f32(u_msar, blk.eps).to(dtype)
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
    m_in = M._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
    if messages is not None:
        m_in = blk.mlp_msg_gate(m_in, messages[3])
    m_f32 = M._MLP_POST(
        m_in, blk.post_attention_layernorm,
        blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
        blk.post_mlp_scale, blk.gate_sconv, blk.up_sconv, blk.pack_proj, None, None, doc_start,
    )
    return (residual + m_f32).to(dtype), normed_br, normed_br_msar


def split_block(M, blk, hidden_states, normed_blocks, messages, meta, ve_slice=None, ve_gate=None, x0=None):
    """checkpoint(pre) -> attention (kept) -> checkpoint(post); same outputs as checkpoint(blk, ...)."""
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _pre, M, blk, hidden_states, normed_blocks, messages, meta, ve_slice, ve_gate, x0,
        use_reentrant=False,
    )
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
