"""Block/loop checkpointing without attention replay for `Inkling2Mini` (`sr-57/exp10`).

Splits each checkpointed `InklingBlock` visit into:
  1. `checkpoint(blk._forward_pre)`: fused `inkling_attnres_v2` Block AttnRes + RMSNorm,
     `_SLIDE_PRE` / `_FULL_PRE` (`Q-Canon`, pre-`v_sconv` `BoundaryLexMixV`, `static_sconv_triton` / `dyn_sconv_triton`);
  2. `blk._forward_attn`: fused SM90 `split_band_attn` (or `inkling_attn_ref` on CPU) — NOT checkpointed;
  3. `checkpoint(blk._forward_post)`: `_ATTN_POST`, optional `SublayerScale`, fused `unweighted_rms_norm_bf16`,
     fused `block_attn_res_rms_norm`, and `_MLP_POST_NORMED` (`Canon-D` / forward-only packed `[wg; wu]`).
"""
from torch.utils.checkpoint import checkpoint as _torch_ckpt

STATS = {"split_visits": 0}
ENABLED = True


def _pre(blk, hidden_states, normed_blocks, messages, meta, x0=None, ve=None, ve_gate=None):
    return blk._forward_pre(hidden_states, normed_blocks, messages, meta, x0, ve, ve_gate)


def _post(blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0=None):
    return blk._forward_post(attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0=x0)


def split_block(blk, hidden_states, normed_blocks, messages, meta, x0=None, ve=None, ve_gate=None):
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _pre, blk, hidden_states, normed_blocks, messages, meta, x0, ve, ve_gate,
        use_reentrant=False,
    )
    attn_out = blk._forward_attn(q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _post, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0,
        use_reentrant=False,
    )


def patch(M):
    def grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if ENABLED and isinstance(fn, M.InklingBlock) and not kw:
            return split_block(fn, *args)
        return _torch_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)

    M.grad_ckpt = grad_ckpt
    return M
