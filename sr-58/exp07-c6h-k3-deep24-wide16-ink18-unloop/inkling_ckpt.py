"""Loop checkpointing that never replays attention, adapted to `exp08_inkling2_c/model.py` (sr-71/d-inkling-ckpt #398079d).

Standard `checkpoint_loop` wraps each of the 18 looped `Block` visits in one non-reentrant checkpoint,
replaying Triton attention during backward (42 attention forwards/step = 24 visits + 18 replays).
Here each looped visit is split into:
  1. `checkpoint(_pre)`: Block AttnRes, cross-pass message projections/gates, norms, and `_SLIDE_PRE` / `_FULL_PRE`;
  2. `_attn` (uncheckpointed): `inkling_attn_fused` / `_InklingTritonAttn` / `inkling_attn_ref` keeps its compact saved tensors;
  3. `checkpoint(_post)`: `_ATTN_POST`, block boundary, Block AttnRes, `mlp_msg_gate`, and `_MLP_POST`.

Forward math and op order are identical to `Block.forward`, while attention forwards drop from 42 -> 24 per step
(1.066x measured 8xH100 step speedup stacked on top of `d-inkling-attnres` and `d-inkling-sconv`).
"""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_ckpt

STATS = {"split_visits": 0}


def _pre(M, blk, hidden_states, normed_blocks, prev_states_stack, msg_q, meta, x0=None):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    dtype = hidden_states.dtype
    messages = None if (prev_states_stack is None or msg_q is None) else M.message_attn_res_layer(prev_states_stack, msg_q)
    if blk.is_sliding:
        h_in = hidden_states if blk.attn_res_query is None else M._BLOCK_AR(
            normed_blocks, hidden_states, blk.attn_res_query, blk.eps
        )
        if messages is None:
            q_in = k_in = v_in = M.rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
            mm = None
        else:
            qm, km, vm, mm = messages
            q_in = M.rms_norm_f32(blk.q_msg_gate(h_in, qm), blk.input_layernorm, blk.eps).to(dtype)
            k_in = M.rms_norm_f32(blk.k_msg_gate(h_in, km), blk.input_layernorm, blk.eps).to(dtype)
            v_in = M.rms_norm_f32(blk.v_msg_gate(h_in, vm), blk.input_layernorm, blk.eps).to(dtype)
        if getattr(blk, "has_lexmix", False):
            q, k, v, rel_states, sinks = M._SLIDE_PRE_LEX(
                q_in, k_in, v_in, x0,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv,
                blk.v_proj.weight, blk.ve_proj.weight, blk.ve_gate_1d, blk.ve_bias_1d, blk.v_sconv,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.d_rel, blk.lexmix_gd, blk.qk_clip, blk.rel_clip, blk.eps,
            )
        else:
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
        if messages is None:
            mm = None
        else:
            qm, km, vm, mm = messages
            qh = blk.q_msg_gate(qh, qm)
            kh = blk.k_msg_gate(kh, km)
            vh = blk.v_msg_gate(vh, vm)
        q_in = M.rms_norm_f32(qh, blk.q_input_layernorm, blk.eps).to(dtype)
        k_in = M.rms_norm_f32(kh, blk.k_input_layernorm, blk.eps).to(dtype)
        v_in = M.rms_norm_f32(vh, blk.v_input_layernorm, blk.eps).to(dtype)
        if getattr(blk, "has_lexmix", False):
            q, k, v, rel_states, sinks = M._FULL_PRE_LEX(
                q_in, k_in, v_in, x0,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
                blk.v_proj.weight, blk.ve_proj.weight, blk.ve_gate_1d, blk.ve_bias_1d,
                blk.v_sconv_static, blk.v_sconv_proj.weight,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                log_scale, same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.d_rel, blk.lexmix_gd, blk.qk_clip, blk.rel_clip, blk.eps,
            )
        else:
            q, k, v, rel_states, sinks = M._FULL_PRE(
                q_in, k_in, v_in,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
                blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                log_scale, same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            )
    return q, k, v, rel_states, sinks, q_in, mm


def _attn(M, blk, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    attn_out = None
    if M._HAS_FUSED_ATTN and q.is_cuda and blk.hd >= 16 and blk.d_rel >= 16:
        try:
            attn_out = M._IAF.inkling_attn_fused(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
            )
        except RuntimeError as e:
            print(f"[inkling_attn_fused] RuntimeError ({e}); falling back to _InklingTritonAttn", flush=True)
            M._HAS_FUSED_ATTN = False
    if attn_out is None:
        if M._HAS_TRITON and q.is_cuda:
            attn_out = M._InklingTritonAttn.apply(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
            )
        else:
            attn_out = M.inkling_attn_ref(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
            )
    return attn_out


def _post(M, blk, attn_out, q_in, hidden_states, normed_blocks, mm, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    has_messages = mm is not None

    a_f32 = M._ATTN_POST(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
    )
    if has_messages and blk.loop_drop_path > 0.0 and blk.training:
        a_f32 = M._token_drop_path(a_f32, blk.loop_drop_path, True)

    if blk.is_block_boundary:
        normed_br = M.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32
    else:
        normed_br = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32

    m_in = M._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
    if has_messages:
        m_in = blk.mlp_msg_gate(m_in, mm)
    m_f32 = M._MLP_POST(
        m_in, blk.post_attention_layernorm,
        blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps, dtype, blk.post_mlp_scale,
    )
    if blk.training:
        if blk.mlp_drop > 0.0:
            m_f32 = F.dropout(m_f32, p=blk.mlp_drop, training=True)
        if has_messages and blk.loop_drop_path > 0.0:
            m_f32 = M._token_drop_path(m_f32, blk.loop_drop_path, True)
    return (residual + m_f32).to(dtype), normed_br


def split_block(M, blk, hidden_states, normed_blocks, prev_states_stack, msg_q, meta, x0=None):
    """checkpoint(_pre) -> _attn (uncheckpointed) -> checkpoint(_post)."""
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in, mm = _torch_ckpt(
        _pre, M, blk, hidden_states, normed_blocks, prev_states_stack, msg_q, meta, x0,
        use_reentrant=False,
    )
    attn_out = _attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _post, M, blk, attn_out, q_in, hidden_states, normed_blocks, mm, meta,
        use_reentrant=False,
    )


def patch(M):
    """Route `M.grad_ckpt(blk, ...)` calls to `split_block` while leaving all other calls untouched."""
    def grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if isinstance(fn, M.Block) and not kw:
            return split_block(M, fn, *args)
        return _torch_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)
    M.grad_ckpt = grad_ckpt
    return M
