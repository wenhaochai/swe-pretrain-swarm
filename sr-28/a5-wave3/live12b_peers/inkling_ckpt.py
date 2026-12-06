"""Fused & layer-selective activation checkpointing for Inkling 2 Mini (Area A10, sr-42, #aad67c1).

Upgrades `inkling_ckpt` (`gd_joint_opt`) along two exact-math axes while keeping 130M/300M/520M
(`checkpoint_loop=False`) untouched and preserving 100% identical forward math, checkpoint keys,
and `torch.inference_mode()` behavior:

1. `_IAR2` + `_MLP_POST_NORMED` (+ `G2` epilogue) forward/replay fusion + `preserve_rng_state=False`:
   Routes checkpointed `_pre` and `_post` through `M._IAR2.block_attn_res_rms_norm{,_3way}`,
   `M._IAR2.unweighted_rms_norm_bf16`, and `M._MLP_POST_NORMED` (matching `Block.forward` exactly
   instead of legacy eager `M.rms_norm_f32` + `M._MLP_POST`), and skips redundant CUDA RNG state
   get/set pairs (`preserve_rng_state=False`) since `Block` contains zero stochastic ops.
2. VRAM-aware layer-selective `Block.forward` bypass (`MODE="auto"` or `"k<int>"`):
   At `1.2B` (`18L, D=2048, I=5696, H=16/4, hd=128; B=32, micro=1 -> N=32,768`), full 18-layer
   `split_block` peaks at `33.95 GiB` out of `79.2 GiB` HBM while paying `~627 ms/step` of `_pre`
   and `_post` backward replay. `MODE="auto"` checkpoints only the earliest `K` sliding layers
   needed to keep peak allocated HBM within `VRAM_UTIL_CAP * total_vram` (`K=10..11` on 80GB H100 ->
   `~63–67 GiB` peak, keeping all full-attention layers `L3, L9, L15` and top layers `L12..L17`
   completely uncheckpointed via compiled `Block.forward`).
"""
from __future__ import annotations

import os
import torch
from torch.utils.checkpoint import checkpoint as _torch_ckpt

MODE: str = os.environ.get("INKLING_CKPT_MODE", "legacy_split")
VRAM_UTIL_CAP: float = float(os.environ.get("INKLING_CKPT_VRAM_CAP", "0.875"))
FORCE_FP32_MLP: bool = False
LEGACY_KERNEL_SETS: set[str] = {"v2_base", "gd_joint_opt", "gd_g1h128"}
ACTIVE_KERNEL_SET: str | None = None

STATS = {"split_visits": 0, "direct_visits": 0, "custom_visits": 0}
LAYER_FNS: dict = {}
POLICY_FN = None
_PLAN_CACHE: dict = {}
_VRAM_CACHE: dict = {}
_CACHE_RESET_CBS: list = []


def register_layer_fn(name: str, fn) -> None:
    """Register a pluggable per-block checkpoint backend `fn(M, blk, hidden_states, normed_blocks, messages, meta)`."""
    LAYER_FNS[str(name)] = fn
    _PLAN_CACHE.clear()
    for cb in _CACHE_RESET_CBS:
        cb()


def set_policy_fn(fn) -> None:
    """Register a custom per-layer mode planner `fn(M, blk, hidden_states, messages) -> tuple[str, ...]`."""
    global POLICY_FN
    POLICY_FN = fn
    _PLAN_CACHE.clear()
    for cb in _CACHE_RESET_CBS:
        cb()


def set_mode(mode: str, vram_util_cap: float | None = None) -> None:
    """Switch checkpoint mode (`'auto'`, `'fused_split'`, `'legacy_split'`, `'off'`, `'k<int>'`, or registered name)."""
    global MODE, VRAM_UTIL_CAP
    MODE = str(mode)
    if vram_util_cap is not None:
        VRAM_UTIL_CAP = float(vram_util_cap)
    _PLAN_CACHE.clear()
    for cb in _CACHE_RESET_CBS:
        cb()


def set_kernel_set(kernel_set: str | None, *, legacy_sets: set[str] | tuple[str, ...] | None = None) -> str | None:
    """Mirror `inkling_attn_fused.set_kernel_set`: any kernel set in `LEGACY_KERNEL_SETS` runs
    untouched stock `legacy_split_block`, while newer kernel sets run `MODE` (`'auto'` -> `sac_full`)."""
    global ACTIVE_KERNEL_SET, LEGACY_KERNEL_SETS
    ACTIVE_KERNEL_SET = None if kernel_set is None else str(kernel_set)
    if legacy_sets is not None:
        LEGACY_KERNEL_SETS = set(legacy_sets)
    _PLAN_CACHE.clear()
    for cb in _CACHE_RESET_CBS:
        cb()
    return ACTIVE_KERNEL_SET


def reset_stats() -> None:
    for k in STATS:
        STATS[k] = 0


# ------------------------------------------------------------------------------
# Legacy unfused `_pre_legacy` / `_post_legacy` (exact v1_130m baseline for A/B)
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
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _pre_legacy, M, blk, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )
    attn_out = _attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _post_legacy, M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )


# ------------------------------------------------------------------------------
# Fused `_pre` / `_attn` / `_post` (matches `model.py` `Block.forward` fast path)
# ------------------------------------------------------------------------------
def _pre(M, blk, hidden_states, normed_blocks, messages, meta):
    """Block.forward up to attention inputs, routing through fused `M._IAR2` when active."""
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)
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
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv,
            blk.v_proj.weight, blk.v_sconv,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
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


def _post(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta):
    """Block.forward after attention, routing through `M._IAR2` + `M._MLP_POST_NORMED` (and `G2` when present)."""
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    mlp_dt = dtype if (FORCE_FP32_MLP or not hidden_states.is_cuda) else torch.bfloat16
    block_residual = hidden_states
    fused = M._fused_ar(hidden_states)

    if getattr(M, "G2_EPILOGUE", False) and messages is None and fused:
        g2k = (
            getattr(M, "G2_KERNEL", False)
            and getattr(M, "static_sconv_res", None) is not None
            and dtype in (torch.bfloat16, torch.float32)
            and blk.post_attn_scale is not None
            and blk.post_mlp_scale is not None
        )
        if blk.is_block_boundary:
            if (
                g2k
                and getattr(M, "G2_BOUNDARY", False)
                and int(getattr(M, "G2_BWD2", 0)) >= 2
                and getattr(M, "static_sconv_scale", None) is not None
                and hasattr(M, "_ATTN_POST_SCALE_K")
            ):
                try:
                    residual = M._ATTN_POST_SCALE_K(
                        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                        blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
                    )
                except Exception as e:
                    if hasattr(M, "_g2b_disable"):
                        M._g2b_disable(e)
                    else:
                        M.G2_BOUNDARY = False
                    residual = M._ATTN_POST(
                        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                        blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
                    )
            else:
                residual = M._ATTN_POST(
                    attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                    blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
                )
            normed_br = M._IAR2.unweighted_rms_norm_bf16(block_residual, blk.eps, dtype)
            mlp_blocks = [*normed_blocks, normed_br]
        elif g2k:
            g2_extra = (M.G2_BWD2,) if hasattr(M, "G2_BWD2") else ()
            try:
                residual = M._ATTN_POST_RES_K(
                    attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                    blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, block_residual, *g2_extra,
                )
            except Exception as e:
                M._g2k_disable(e)
                residual = M._ATTN_POST_RES(
                    attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                    blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, block_residual,
                )
                g2k = False
            normed_br = None
            mlp_blocks = normed_blocks
        else:
            residual = M._ATTN_POST_RES(
                attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, block_residual,
            )
            normed_br = None
            mlp_blocks = normed_blocks
        m_h = M._IAR2.block_attn_res_rms_norm(
            mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, mlp_dt
        )
        if g2k:
            g2_extra = (M.G2_BWD2,) if hasattr(M, "G2_BWD2") else ()
            out = M._MLP_POST_RES_K(
                m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
                residual, dtype, *g2_extra,
            )
            return out, normed_br
        out = M._MLP_POST_RES(
            m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
            residual, dtype,
        )
        return out, normed_br

    a_f32 = M._ATTN_POST(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
    )
    if blk.is_block_boundary:
        if fused:
            normed_br = M._IAR2.unweighted_rms_norm_bf16(block_residual, blk.eps, dtype)
        else:
            normed_br = M.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32
    else:
        normed_br = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32

    if messages is None and fused:
        m_h = M._IAR2.block_attn_res_rms_norm(
            mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, mlp_dt
        )
        m_f32 = M._MLP_POST_NORMED(
            m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
        )
        return (residual + m_f32).to(dtype), normed_br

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
    """checkpoint(pre) -> attention (kept) -> checkpoint(post); bit-identical forward to Block.forward."""
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    STATS["split_visits"] += 1
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _pre, M, blk, hidden_states, normed_blocks, messages, meta,
        use_reentrant=False, preserve_rng_state=False,
    )
    attn_out = _attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _post, M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta,
        use_reentrant=False, preserve_rng_state=False,
    )


# ------------------------------------------------------------------------------
# Layer-Selective Checkpointing Policy (`1.2B` HBM-aware planner)
# ------------------------------------------------------------------------------
def select_ckpt_layers(
    L: int,
    is_sliding: tuple[bool, ...],
    k_ckpt: int,
    is_boundary: tuple[bool, ...] | None = None,
) -> frozenset[int]:
    """Select `k_ckpt` layers in `0..L-1` to checkpoint:
    1. Order early sliding layers (`0 .. L-2` with `is_sliding=True`) block-by-block in ascending
       `BlockAttnRes` depth (`NB = i // 3 + 1`), placing non-boundary layers before the block's
       boundary layer within each 3-layer group so:
       - Top layers (`L12..L17` at `k_ckpt=10`) stay uncheckpointed, freeing their activations at the
         very start of backward before any checkpointed layer replays `_post` AND avoiding replay on
         the deepest `NB=5..6` `BlockAttnRes` blocks,
       - All full-attention layers (`L3, L9, L15`) stay uncheckpointed (`k_ckpt <= 14`), eliminating
         100% of eager `dyn_sconv` and 3-way `BlockAttnRes` replay.
    2. If `k_ckpt` exceeds early sliding count, fill from early full layers (`0 .. L-2`), then `L-1` last.
    """
    k = max(0, min(int(L), int(k_ckpt)))
    if k == 0:
        return frozenset()
    if k >= L:
        return frozenset(range(L))
    if is_boundary is None or len(is_boundary) != L:
        is_boundary = tuple((((i + 1) % 3 == 0) and (i < L - 1)) for i in range(L))
    early_sl = sorted(
        [i for i in range(L - 1) if is_sliding[i]],
        key=lambda i: (i // 3, 1 if is_boundary[i] else 0, i),
    )
    early_full = [i for i in range(L - 1) if not is_sliding[i]]
    order = early_sl + early_full + [L - 1]
    return frozenset(order[:k])


def estimate_peak_bytes(
    L: int,
    is_sliding: tuple[bool, ...],
    D: int,
    I: int,
    H: int,
    KV: int,
    hd: int,
    N: int,
    ckpt_set: frozenset[int],
) -> int:
    """Analytical peak `max_memory_allocated` estimate calibrated to AOTAutograd min-cut saved tensors
    (`_MLP_POST_NORMED` saves `14*I + 6*D` bytes/tok, `_ATTN_POST` `8*D`, `_pre+res` `10*D + 8*KV*hd`)
    and `prof_w7894` (`33.95 GiB` at `18/18` `split_block`).
    """
    p_approx = L * (D * (2 * H * hd + 2 * KV * hd + 3 * I)) + 2 * 32768 * D
    static_and_ws = int(17.3 * p_approx) + int(5.1 * (2 ** 30))
    split_bounds = L * N * (6 * D + 2 * H * hd + 4 * KV * hd + 32 * H + 16)
    ce_transient = max(2 << 30, int(1.2 * N * 4 * D))

    delta_sl = int(1.04 * N * (24 * D + 8 * KV * hd + 14 * I))
    delta_full = delta_sl + int(1.04 * N * (4 * D + 12 * KV * hd))
    replay_spike = int(1.04 * N * (8 * D + 14 * I))

    live_unckpt = sum((delta_sl if is_sliding[i] else delta_full) for i in range(L) if i not in ckpt_set)
    peak = static_and_ws + split_bounds + ce_transient + live_unckpt
    cur = static_and_ws + split_bounds + live_unckpt
    for i in range(L - 1, -1, -1):
        if i in ckpt_set:
            peak = max(peak, cur + replay_spike)
        else:
            peak = max(peak, cur + int(0.35 * replay_spike))
            cur -= delta_sl if is_sliding[i] else delta_full
    return peak


def _device_total_vram(dev: torch.device) -> int:
    idx = 0 if dev.index is None else int(dev.index)
    v = _VRAM_CACHE.get(idx)
    if v is None:
        v = int(torch.cuda.get_device_properties(idx).total_memory)
        _VRAM_CACHE[idx] = v
    return v


def _resolve_plan(M, blk, hidden_states: torch.Tensor, messages) -> tuple[str, ...]:
    I, D = blk.gate_proj.weight.shape
    L = getattr(blk, "_a10_num_layers", None)
    if L is None:
        L = 18 if (D == 2048 and I == 5696) else max(12, int(blk.layer_idx) + 1)
    is_sl = getattr(blk, "_a10_sliding_mask", None)
    if is_sl is None or len(is_sl) != L:
        is_sl = tuple(((i % 6) != 3) for i in range(L))
    is_bd = getattr(blk, "_a10_boundary_mask", None)
    if is_bd is None or len(is_bd) != L:
        is_bd = tuple((((i + 1) % 3 == 0) and (i < L - 1)) for i in range(L))
    n_passes = int(getattr(blk, "_a10_num_passes", 1))

    if POLICY_FN is not None:
        return tuple(POLICY_FN(M, blk, hidden_states, messages, L, is_sl))

    mode = MODE
    ks_cur = ACTIVE_KERNEL_SET if ACTIVE_KERNEL_SET is not None else str(getattr(M, "ACTIVE_KERNEL_SET", ""))
    is_legacy_ks = ks_cur in LEGACY_KERNEL_SETS
    N = int(hidden_states.shape[0])
    total_vram = _device_total_vram(hidden_states.device) if hidden_states.is_cuda else 0
    key = (mode, is_legacy_ks, VRAM_UTIL_CAP, L, is_sl, is_bd, D, I, int(blk.H), int(blk.KV), int(blk.hd), N, n_passes, messages is not None, total_vram)
    cached = _PLAN_CACHE.get(key)
    if cached is not None:
        return cached

    if mode == "legacy_split" or (mode in ("auto", "sac_auto") and is_legacy_ks):
        plan = ("legacy_split",) * L
    elif mode == "fused_split":
        plan = ("fused_split",) * L
    elif mode in ("off", "none", "k0"):
        plan = ("direct",) * L
    elif mode in LAYER_FNS:
        plan = (mode,) * L
    elif mode.startswith("k") and mode[1:].isdigit():
        k = int(mode[1:])
        cset = select_ckpt_layers(L, is_sl, k, is_bd)
        plan = tuple("fused_split" if i in cset else "direct" for i in range(L))
    elif not hidden_states.is_cuda:
        plan = ("fused_split",) * L
    else:
        # `mode == "auto"`: keep looped / message-gated passes checkpointed; for 1-pass CUDA training,
        # pick minimum `k` checkpointed layers keeping estimated peak <= `VRAM_UTIL_CAP * total_vram`.
        if n_passes > 1 or messages is not None:
            plan = ("fused_split",) * L
        else:
            budget_bytes = int(VRAM_UTIL_CAP * total_vram)
            chosen_cset = frozenset(range(L))
            for k in range(0, L + 1):
                cand = select_ckpt_layers(L, is_sl, k, is_bd)
                if estimate_peak_bytes(L, is_sl, D, I, int(blk.H), int(blk.KV), int(blk.hd), N, cand) <= budget_bytes:
                    chosen_cset = cand
                    break
            plan = tuple("fused_split" if i in chosen_cset else "direct" for i in range(L))

    _PLAN_CACHE[key] = plan
    return plan


def dispatch_block(M, blk, hidden_states, normed_blocks, messages, meta):
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    cb = getattr(blk, "_sr27_ag_cb", None)
    if cb is not None:
        cb()
    plan = _resolve_plan(M, blk, hidden_states, messages)
    idx = int(blk.layer_idx)
    lmode = plan[idx] if 0 <= idx < len(plan) else "fused_split"
    if lmode == "direct":
        STATS["direct_visits"] += 1
        return blk(hidden_states, normed_blocks, messages, meta)
    if lmode == "fused_split":
        return split_block(M, blk, hidden_states, normed_blocks, messages, meta)
    if lmode == "legacy_split":
        return legacy_split_block(M, blk, hidden_states, normed_blocks, messages, meta)
    fn = LAYER_FNS.get(lmode)
    if fn is not None:
        STATS["custom_visits"] += 1
        return fn(M, blk, hidden_states, normed_blocks, messages, meta)
    return split_block(M, blk, hidden_states, normed_blocks, messages, meta)


def patch(M):
    """Route `M.grad_ckpt(blk, ...)` through `dispatch_block` and stamp layer-count metadata on `Inkling2Mini`."""
    orig_init = getattr(M.Inkling2Mini, "_a10_orig_init", None) or M.Inkling2Mini.__init__

    def _patched_init(self, c=M.CONFIG):
        orig_init(self, c)
        L = len(self.layers)
        is_sl = tuple(bool(b.is_sliding) for b in self.layers)
        is_bd = tuple(bool(b.is_block_boundary) for b in self.layers)
        n_passes = int(self.c.get("loop_num_passes", 1))
        for b in self.layers:
            b._a10_num_layers = L
            b._a10_sliding_mask = is_sl
            b._a10_boundary_mask = is_bd
            b._a10_num_passes = n_passes

    M.Inkling2Mini._a10_orig_init = orig_init
    M.Inkling2Mini.__init__ = _patched_init

    def grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if isinstance(fn, M.Block) and not kw:
            return dispatch_block(M, fn, *args)
        if not torch.is_grad_enabled():
            return fn(*args, **kw)
        return _torch_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)

    M.grad_ckpt = grad_ckpt
    return M
