"""Loop/layer checkpointing that never replays attention, for Inkling 2 Mini (group D, sr-71, #398079d).

Splits each checkpointed block visit into:
  checkpoint(blk._forward_pre) -> blk._forward_attn (not checkpointed; keeps its own saved tensors) -> checkpoint(blk._forward_post)
with bitwise-identical forward loss and parameter gradients across both `rel_bias` and `fa3_carrier` modes.
Includes `unpatch(M)` so `run_peak_gpu_preflight` can fall back cleanly to full-block checkpointing if needed.
"""
from torch.utils.checkpoint import checkpoint as _torch_ckpt

STATS = {"split_visits": 0}


def split_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """checkpoint(pre) -> attention (kept) -> checkpoint(post); same outputs as checkpoint(blk, ...)."""
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        blk._forward_pre, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )
    attn_out = blk._forward_attn(q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        blk._forward_post, attn_out, q_in, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )


def patch(M):
    """Route the trunk's `grad_ckpt(blk, ...)` calls (looked up as a module global in Inkling2Mini.hidden) here."""
    if not hasattr(M, "_orig_grad_ckpt"):
        M._orig_grad_ckpt = M.grad_ckpt

    def grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if isinstance(fn, M.Block) and not kw:
            return split_block(M, fn, *args)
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
