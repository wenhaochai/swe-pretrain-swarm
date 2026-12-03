"""Loop/block checkpointing that never replays attention, for Inkling 2 Mini (group D/A, sr-71/sr-08).

Delegates directly to `Block.forward_pre`, `Block.forward_attn`, and `Block.forward_post` in `model.py`
so every architectural module (`fa3_rope`, `use_full_xsa`, `use_boundary_msar`, `use_fused_canon_d`,
`pack_attn_gate`, `Canon-A/C`) executes identically under `checkpoint_loop` (`split` or `pre_only`).
"""
from torch.utils.checkpoint import checkpoint as _torch_ckpt

STATS = {"split_visits": 0}


def _pre(M, blk, hidden_states, normed_blocks, messages, meta):
    return blk.forward_pre(hidden_states, normed_blocks, messages, meta)


def _attn(M, blk, q, k, v, rel_states, sinks, meta):
    return blk.forward_attn(q, k, v, rel_states, sinks, meta)


def _post(M, blk, attn_out, q_in, o_gate_raw, hidden_states, normed_blocks, messages, meta):
    return blk.forward_post(attn_out, q_in, o_gate_raw, hidden_states, normed_blocks, messages, meta)


def pre_only_block(M, blk, hidden_states, normed_blocks, messages, meta, attn=_attn):
    """checkpoint(pre) -> attention (kept) -> post (kept); cuts 84.3% of replay GEMMs (`sr-55` #63ba67e)."""
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in, o_gate_raw = _torch_ckpt(
        _pre, M, blk, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )
    attn_out = attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _post(M, blk, attn_out, q_in, o_gate_raw, hidden_states, normed_blocks, messages, meta)


def split_block(M, blk, hidden_states, normed_blocks, messages, meta, attn=_attn):
    """checkpoint(pre) -> attention (kept) -> checkpoint(post); same outputs as checkpoint(blk, ...)."""
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in, o_gate_raw = _torch_ckpt(
        _pre, M, blk, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )
    attn_out = attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _post, M, blk, attn_out, q_in, o_gate_raw, hidden_states, normed_blocks, messages, meta, use_reentrant=False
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
    return M
