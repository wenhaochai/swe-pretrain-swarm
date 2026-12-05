"""Deterministic Zero-Replay Selective Activation Checkpointing for Inkling 2 Mini (Area A10, #aad67c1).

Provides fixed, deterministic per-rank activation checkpointing modes for `checkpoint_loop=True` (`1.2B`)
while leaving `130M`, `300M`, and `520M` (`checkpoint_loop=False`) completely untouched and preserving
`0`-byte diff to `model.py`, exact FP32 internal precision (`0.0` ULP diff vs `sac_full`),
`torch.inference_mode()` safety, and unchanged checkpoint state_dict keys:

  - `"sac_plus"` (default):
      Zero-GEMM / zero-`static_sconv` replay (`sac_full`) + step-scoped BF16 weight cache & direct in-place
      FP32 `w.grad` accumulation (`-62.8 GiB/step` HBM traffic) + fused backward `d_out.float() + dp` bridge
      (`-63.0 GiB/step` HBM traffic) + scoped `saved_tensors_hooks` zero-GEMM/zero-`sconv` `residual`
      reconstruction (`-4.50 GiB` saved peak HBM across 18 layers -> `~65.6 GiB` peak reserved on `1.2B`).
  - `"sac_plus_keepres"`:
      Same as `"sac_plus"` while keeping FP32 `residual` materialized in `_BlockAttnRes1Fn` (`-125.8 GiB/step`
      HBM traffic, `~70.1 GiB` peak reserved `<= 72.0 GiB`).
  - `"sac_full"`:
      Wave-3 live step-`29,986` baseline (`0` GEMMs and `0` `static_sconv` replayed, `68.84 GiB` peak).
  - `"legacy_split"`:
      Original `v1_130m` `checkpoint(_pre) -> _attn -> checkpoint(_post)` baseline (`~34 GiB` peak).
"""
from __future__ import annotations

import sys
import torch
from torch.utils.checkpoint import checkpoint as _torch_ckpt

MODE: str = "sac_plus"
FORCE_FP32_MLP: bool = False
LEGACY_KERNEL_SETS: set[str] = {"v2_base"}
ACTIVE_KERNEL_SET: str | None = None

STATS = {"split_visits": 0, "custom_visits": 0}
LAYER_FNS: dict = {}


def register_layer_fn(name: str, fn) -> None:
    """Register a deterministic per-block backend `fn(M, blk, hidden_states, normed_blocks, messages, meta)`."""
    LAYER_FNS[str(name)] = fn


def set_mode(mode: str) -> str:
    """Select fixed deterministic checkpoint mode (`'sac_plus'`, `'sac_plus_keepres'`, `'sac_full'`, `'legacy_split'`)."""
    global MODE
    m = str(mode)
    if m != "legacy_split" and m not in LAYER_FNS:
        import sr43_sac_ckpt as _sac
        _sac.install(sys.modules[__name__])
    if m != "legacy_split" and m not in LAYER_FNS:
        raise ValueError(f"Unknown inkling_ckpt mode {m!r}; available: {['legacy_split', *sorted(LAYER_FNS)]}")
    if m != MODE:
        _sac_mod = sys.modules.get("sr43_sac_ckpt")
        if _sac_mod is not None and hasattr(_sac_mod, "clear_weight_cache"):
            _sac_mod.clear_weight_cache()
    MODE = m
    return MODE


def set_kernel_set(kernel_set: str | None, *, legacy_sets: set[str] | tuple[str, ...] | None = None) -> str | None:
    """Keep `LEGACY_KERNEL_SETS` (`'v2_base'`) on untouched `legacy_split_block`."""
    global ACTIVE_KERNEL_SET, LEGACY_KERNEL_SETS
    nxt = None if kernel_set is None else str(kernel_set)
    if nxt != ACTIVE_KERNEL_SET:
        _sac_mod = sys.modules.get("sr43_sac_ckpt")
        if _sac_mod is not None and hasattr(_sac_mod, "clear_weight_cache"):
            _sac_mod.clear_weight_cache()
    ACTIVE_KERNEL_SET = nxt
    if legacy_sets is not None:
        LEGACY_KERNEL_SETS = set(legacy_sets)
    return ACTIVE_KERNEL_SET


def reset_stats() -> None:
    for k in STATS:
        STATS[k] = 0


def _active_kernel_set(M) -> str | None:
    if ACTIVE_KERNEL_SET is not None:
        return ACTIVE_KERNEL_SET
    ks = getattr(M, "ACTIVE_KERNEL_SET", None)
    if ks is not None:
        return str(ks)
    iaf = getattr(M, "inkling_attn_fused", None)
    return str(getattr(iaf, "KERNEL_SET", "")) or None


# ------------------------------------------------------------------------------
# Legacy unfused `_pre_legacy` / `_post_legacy` (exact `v1_130m` baseline)
# ------------------------------------------------------------------------------
def _pre_legacy(M, blk, hidden_states, normed_blocks, messages, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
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
    return M._attn_call(blk, q, k, v, rel_states, sinks, meta)


def _post_legacy(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    a_f32 = M._ATTN_POST(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
    )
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


def legacy_split_block(M, blk, hidden_states, normed_blocks, messages, meta):
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _pre_legacy, M, blk, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )
    attn_out = _attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _post_legacy, M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )


# ------------------------------------------------------------------------------
# Fused `_IAR2` `_pre` helper (shared by `sac_full`, `sac_plus`, `sac_plus_keepres`)
# ------------------------------------------------------------------------------
def _pre(M, blk, hidden_states, normed_blocks, messages, meta, weight_view_fn=None):
    """Exact `Block.forward` pre-attention half using `M._IAR2` fused `AttnRes + RMSNorm`."""
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)
    wv = (lambda w: w) if weight_view_fn is None else (lambda w: weight_view_fn(w, dtype))
    if blk.is_sliding:
        if messages is None and fused:
            q_in = k_in = v_in = M._IAR2.block_attn_res_rms_norm(
                normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, dtype
            )
        elif messages is None:
            h_in = hidden_states if blk.attn_res_query is None else M._BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            q_in = k_in = v_in = M.rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
        else:
            h_in = hidden_states if blk.attn_res_query is None else M._BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            qm, km, vm, mm = messages
            q_in = M.rms_norm_f32(blk.q_msg_gate(h_in, qm), blk.input_layernorm, blk.eps).to(dtype)
            k_in = M.rms_norm_f32(blk.k_msg_gate(h_in, km), blk.input_layernorm, blk.eps).to(dtype)
            v_in = M.rms_norm_f32(blk.v_msg_gate(h_in, vm), blk.input_layernorm, blk.eps).to(dtype)
        q, k, v, rel_states, sinks = M._SLIDE_PRE(
            q_in, k_in, v_in,
            wv(blk.q_proj.weight), blk.q_scale,
            wv(blk.k_proj.weight), blk.k_sconv,
            wv(blk.v_proj.weight), blk.v_sconv,
            wv(blk.sink_proj.weight), wv(blk.rel_linear.weight), blk.rel_scale,
            same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
        )
    else:
        if messages is None and fused:
            q_in, k_in, v_in = M._IAR2.block_attn_res_rms_norm_3way(
                normed_blocks, hidden_states, blk.attn_res_query,
                blk.q_input_layernorm, blk.k_input_layernorm, blk.v_input_layernorm, blk.eps, dtype,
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
            wv(blk.q_proj.weight), blk.q_scale,
            wv(blk.k_proj.weight), blk.k_sconv_static, wv(blk.k_sconv_proj.weight),
            wv(blk.v_proj.weight), blk.v_sconv_static, wv(blk.v_sconv_proj.weight),
            wv(blk.sink_proj.weight), wv(blk.rel_linear.weight), blk.rel_scale,
            log_scale, same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
        )
    return q, k, v, rel_states, sinks, q_in


def split_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Dispatch `grad_ckpt(blk, ...)` to fixed `MODE` (or `legacy_split_block` for `v2_base`)."""
    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    ks = _active_kernel_set(M)
    if ks in LEGACY_KERNEL_SETS or MODE == "legacy_split":
        return legacy_split_block(M, blk, hidden_states, normed_blocks, messages, meta)
    fn = LAYER_FNS.get(MODE)
    if fn is None:
        import sr43_sac_ckpt as _sac
        _sac.install(sys.modules[__name__])
        fn = LAYER_FNS[MODE]
    STATS["custom_visits"] += 1
    return fn(M, blk, hidden_states, normed_blocks, messages, meta)


def patch(M):
    """Route `M.grad_ckpt(blk, ...)` (`checkpoint_loop=True` at `1.2B`) to deterministic `split_block`."""
    import sr43_sac_ckpt as _sac
    _sac.install(sys.modules[__name__])
    if torch.cuda.is_available():
        _sac.compile_sac_helpers()

    def grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if isinstance(fn, M.Block) and not kw:
            return split_block(M, fn, *args)
        return _torch_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)

    M.grad_ckpt = grad_ckpt
    return M
