"""Zero-GEMM-Replay Selective Activation Checkpointing for Inkling 2 Mini (Area A10 Part B, sr-43, #aad67c1).

Implements sub-block and operator-selective activation checkpointing (`"sac_mm"`, `"sac_post"`, `"mlp_only"`,
`"sac_ctx"`) registered into `inkling_ckpt` (`register_layer_fn` / `set_policy_fn`) with zero changes to `model.py`,
100% untouched `130M`/`300M`/`520M` (`checkpoint_loop=False`), bit-exact forward & backward parity (`0.0` ULP diff
vs AOTAutograd), `torch.inference_mode()` safety, and unchanged checkpoint keys / segment-boundary resume.

Why uncheckpointed `Block.forward` (`k0..k6`) blows up `1.2B` HBM (`+4.47 GiB/layer` at `N=32,768`):
  1. In `M._MLP_POST_NORMED` (`_mlp_normed_and_sconv`), AOTAutograd's `min_cut_rematerialization_partition` treats
     `aten.tanh` and `aten.sigmoid` as non-recomputable and saves THREE FP32 `[N, 5696]` tensors (`2,136 MiB/layer`)
     plus BF16 `act` (`356 MiB/layer`) = `2,492 MiB/layer` (`43.8 GiB` across 18 layers!) on top of `m_h` (`128 MiB`).
  2. In `M._ATTN_POST` (`_attn_out_and_sconv`), AOTAutograd saves FP32 `sigmoid` (`256 MiB`), FP32 `attn_out.float()`
     (`256 MiB`), and BF16 `gated` (`128 MiB`) = `640 MiB/layer` instead of BF16 `gate_raw` (`128 MiB/layer`).

Exact-Math Operator-Level Fix (`_SacMmAttnPostFn` + `_SacMmLinearSwigluFn`):
  - `_SacMmAttnPostFn`: runs `gate_raw_dt = F.linear(q_in, wo_gate.to(dt))` -> fused `_ATTN_GATE_FWD` -> `F.linear(gated, wo.to(dt))`,
    saving ONLY `(attn_out, q_in, gate_raw_dt, wo_gate, wo)` (`+128 MiB/layer` net instead of `+640 MiB/layer`, saving
    `512 MiB/layer = 9.0 GiB` across 18 layers with `0` GEMM replay and exact AOTAutograd `mm` + `sigmoid_backward` ops).
  - `_SacMmLinearSwigluFn`: runs `gate_dt = F.linear(h, wg.to(dt))` and `up_dt = F.linear(h, wu.to(dt))` -> fused
    `_SWIGLU_FWD` -> `F.linear(act, wd.to(dt))`, saving ONLY `(h, gate_dt, up_dt, wg, wu, wd)` (`840 MiB/layer` instead
    of `2,620 MiB/layer`, saving `1,780 MiB/layer = 31.3 GiB` across 18 layers AND `~200 GiB/step` of FP32 HBM traffic
    with `0` GEMM replay and exact AOTAutograd `mm` + `sigmoid_backward + tanh_backward` operand order).

Per-layer modes registered into `inkling_ckpt`:
  - `"sac_full"`:  `_pre` + `_attn` + `_SacMmAttnPostFn` + `_SacSconvScale*Fn(save_sc=True)` + `_SacMmLinearSwigluFn`
                   + `_SacMlpTailFn(save_sc=True)` (`0` GEMMs AND `0` `static_sconv` replayed; `+0.25 GiB/layer`).
  - `"sac_mm"`:    `_pre` + `_attn` + `_SacMmAttnPostFn` + `_SacSconvScale*Fn(save_sc=False)` + `_SacMmLinearSwigluFn`
                   + `_SacMlpTailFn(save_sc=False)` (`0` GEMMs replayed, `0` `_torch_ckpt` frames, fused epilogues).
  - `"sac_mm_ckpt"`: Wave-2 `_ckpt_sconv_and_scale` + unfused residual epilogue ablation mode.
  - `"sac_post"`:  `_torch_ckpt(_pre)` + `_attn` + uncheckpointed `_SacMmAttnPostFn` + `_SacMmLinearSwigluFn` + fused tails
                   (saves `805 MiB/layer` on early sliding layers for only `6.85M` MACs/tok — `4.25x` fewer FLOPs/MiB
                   than checkpointing MLP, with `0` `wo_gate`/`wo`/`wg`/`wu`/`wd` GEMM replay!).
  - `"mlp_only"`:  `_pre` + `_attn` + `_SacMmAttnPostFn` + boundary/MLP `AttnRes` uncheckpointed; ONLY `_MLP_POST_NORMED`
                   inside `_torch_ckpt(..., preserve_rng_state=False)` (`~51 GiB` across all 18 layers).
  - `"sac_ctx"`:   `torch.utils.checkpoint.create_selective_checkpoint_contexts` saving `aten.mm` + `sconv` custom ops.
  - Schedules (`set_sac_mode` / `inkling_ckpt.set_mode`):
    `"sac_auto"` (VRAM-aware knapsack over `"sac_full"` -> `"sac_mm"` -> `"sac_post"` -> `"mlp_only"` -> `"fused_split"`),
    `"sac_full"`, `"full14_sac4"`, `"full12_sac6"`, `"sac_mm"`, `"sac_mm_ckpt"`, `"sac12_post6"`, `"mlp_only"`, `"sac_ctx"`.
"""
from __future__ import annotations

import os
import sys
import weakref
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint as _torch_ckpt,
    create_selective_checkpoint_contexts,
)

def _get_isc(M=None):
    if M is not None:
        isc = getattr(M, "inkling_static_sconv", None)
        if isc is not None:
            return isc
    return sys.modules.get("inkling_static_sconv")

SAC_STATS = {
    "sac_full_visits": 0,
    "sac_v2_exact_visits": 0,
    "sac_v2_visits": 0,
    "sac_v2_pre_visits": 0,
    "sac_mm_visits": 0,
    "sac_mm_ckpt_visits": 0,
    "sac_post_visits": 0,
    "mlp_only_visits": 0,
    "sac_ctx_visits": 0,
}

_BF16_WEIGHT_CACHE: dict[int, tuple] = {}


def clear_sac_weight_cache() -> None:
    """Clear step-versioned BF16 weight cache (invoked on mode/kernel-set switch and helper reset)."""
    _BF16_WEIGHT_CACHE.clear()


def _weight_as_dt(w: torch.Tensor, dt: torch.dtype, use_cache: bool) -> torch.Tensor:
    """Return `w` cast to `dt`, refreshing cached BF16 buffers in-place at most once per `w._version` bump."""
    if w.dtype == dt:
        return w
    if (
        not use_cache
        or not w.is_cuda
        or dt != torch.bfloat16
        or torch.cuda.is_current_stream_capturing()
    ):
        return w.to(dt)
    wid = id(w)
    ver = w._version
    ptr = w.data_ptr()
    ent = _BF16_WEIGHT_CACHE.get(wid)
    if ent is not None and ent[0]() is w and ent[1] == ver and ent[2] == ptr:
        return ent[3]
    if ent is not None and ent[0]() is w and ent[3].shape == w.shape and ent[3].device == w.device:
        buf = ent[3]
        with torch.no_grad():
            buf.copy_(w)
        _BF16_WEIGHT_CACHE[wid] = (ent[0], ver, ptr, buf)
        return buf
    buf = w.detach().to(torch.bfloat16)

    def _evict(_ref, k=wid):
        _BF16_WEIGHT_CACHE.pop(k, None)

    _BF16_WEIGHT_CACHE[wid] = (weakref.ref(w, _evict), ver, ptr, buf)
    return buf


def _mm_wgrad(lhs: torch.Tensor, rhs: torch.Tensor, w_dtype: torch.dtype, fast_fp32_out: bool) -> torch.Tensor:
    """Compute `lhs @ rhs` into `w_dtype`, using native CUDA `torch.mm(..., out_dtype=torch.float32)` when enabled."""
    if (
        fast_fp32_out
        and lhs.is_cuda
        and lhs.dtype == torch.bfloat16
        and rhs.dtype == torch.bfloat16
        and w_dtype == torch.float32
        and (lhs.shape[0] & 7) == 0
        and (lhs.shape[1] & 7) == 0
        and (rhs.shape[1] & 7) == 0
    ):
        return torch.mm(lhs, rhs, out_dtype=torch.float32)
    return torch.mm(lhs, rhs).to(w_dtype)

# ------------------------------------------------------------------------------
# Exact-math elementwise forward/backward helpers (compiled on CUDA via Inductor)
# ------------------------------------------------------------------------------
def _attn_gate_fwd_eager(attn_out_2d: torch.Tensor, gate_raw_dt: torch.Tensor) -> torch.Tensor:
    dt = gate_raw_dt.dtype
    gate = torch.sigmoid(gate_raw_dt.float())
    return (attn_out_2d.float() * gate).to(dt)


def _attn_gate_bwd_eager(
    attn_out_2d: torch.Tensor, gate_raw_dt: torch.Tensor, d_gated_dt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = gate_raw_dt.dtype
    a_f = attn_out_2d.float()
    sig = torch.sigmoid(gate_raw_dt.float())
    gated = (a_f * sig).to(dt)
    dg_f = d_gated_dt.float()
    d_attn_2d = (dg_f * sig).to(attn_out_2d.dtype)
    d_gate_raw = torch.ops.aten.sigmoid_backward(dg_f * a_f, sig).to(dt)
    return gated, d_attn_2d, d_gate_raw


def _swiglu_fwd_eager(
    gate_dt: torch.Tensor, up_dt: torch.Tensor, gate_cap: float, up_cap: float
) -> torch.Tensor:
    gate = gate_dt.float()
    up = up_dt.float()
    return (
        torch.tanh(gate / gate_cap)
        * gate_cap
        * torch.sigmoid(gate)
        * (torch.tanh(up / up_cap) * up_cap)
    ).to(gate_dt.dtype)


def _swiglu_bwd_and_act_eager(
    gate_dt: torch.Tensor,
    up_dt: torch.Tensor,
    d_act_dt: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = gate_dt.dtype
    gate = gate_dt.float()
    up = up_dt.float()
    d_act = d_act_dt.float()

    th_g = torch.tanh(gate / gate_cap)
    sc_g = th_g * gate_cap
    sig_g = torch.sigmoid(gate)
    gs = sc_g * sig_g

    th_u = torch.tanh(up / up_cap)
    sc_u = th_u * up_cap

    act = (gs * sc_u).to(dt)

    d_gs = d_act * sc_u
    d_sc_u = d_act * gs
    d_up = torch.ops.aten.tanh_backward(d_sc_u * up_cap, th_u) / up_cap

    d_sc_g = d_gs * sig_g
    d_sig_g = d_gs * sc_g
    # Operand order `sigmoid_backward + (tanh_backward / gate_cap)` matches AOTAutograd's backward FX graph identically.
    d_gate = torch.ops.aten.sigmoid_backward(d_sig_g, sig_g) + (
        torch.ops.aten.tanh_backward(d_sc_g * gate_cap, th_g) / gate_cap
    )
    return act, d_gate.to(dt), d_up.to(dt)


def _post_attn_scale_eager(sconv_out: torch.Tensor, pa_scale: torch.Tensor | None) -> torch.Tensor:
    out_f32 = sconv_out.float()
    return out_f32 * pa_scale.float() if pa_scale is not None else out_f32


def _post_attn_scale_add_eager(
    sconv_out: torch.Tensor, pa_scale: torch.Tensor | None, block_residual: torch.Tensor
) -> torch.Tensor:
    out_f32 = sconv_out.float()
    if pa_scale is not None:
        out_f32 = out_f32 * pa_scale.float()
    return block_residual.float() + out_f32


def _post_mlp_tail_eager(
    sconv_out: torch.Tensor,
    pm_scale: torch.Tensor | None,
    residual: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    res = sconv_out.float()
    if pm_scale is not None:
        res = res * pm_scale.float()
    return (residual + res).to(out_dtype)


def _sconv_scale_bwd_eager(
    d_out: torch.Tensor, sc_out: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    g_f = d_out.float()
    d_sc = (g_f * scale.float()).to(sc_out.dtype)
    d_scale = (g_f * sc_out.float()).sum(dim=0).to(scale.dtype)
    return d_sc, d_scale


def _post_attn_scale_add_bwd_eager(
    d_res: torch.Tensor,
    sc_out: torch.Tensor,
    scale: torch.Tensor,
    br_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g_f = d_res.float()
    d_sc = (g_f * scale.float()).to(sc_out.dtype)
    d_scale = (g_f * sc_out.float()).sum(dim=0).to(scale.dtype)
    d_br = g_f.to(br_dtype)
    return d_sc, d_scale, d_br


def _post_mlp_tail_bwd_eager(
    d_out: torch.Tensor,
    sc_out: torch.Tensor,
    scale: torch.Tensor,
    res_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g_f = d_out.float()
    d_sc = (g_f * scale.float()).to(sc_out.dtype)
    d_scale = (g_f * sc_out.float()).sum(dim=0).to(scale.dtype)
    d_res = g_f.to(res_dtype)
    return d_sc, d_scale, d_res


def _attn_tail_v2_bwd_boundary_eager(
    dp: torch.Tensor,
    d_out: torch.Tensor,
    sc_out: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    g_f = dp.float() + d_out.float()
    d_sc = (g_f * scale.float()).to(sc_out.dtype)
    d_scale = (g_f * sc_out.float()).sum(dim=0).to(scale.dtype)
    return d_sc, d_scale


def _attn_tail_v2_bwd_add_eager(
    dp: torch.Tensor,
    d_out: torch.Tensor,
    sc_out: torch.Tensor,
    scale: torch.Tensor,
    br_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g_f = dp.float() + d_out.float()
    d_sc = (g_f * scale.float()).to(sc_out.dtype)
    d_scale = (g_f * sc_out.float()).sum(dim=0).to(scale.dtype)
    d_br = g_f.to(br_dtype)
    return d_sc, d_scale, d_br


def _attn_tail_v2_g2_sum_eager(dp: torch.Tensor, d_out: torch.Tensor) -> torch.Tensor:
    return dp.float() + d_out.float()


def _attn_tail_v2_g2_sum_add_eager(
    dp: torch.Tensor, d_out: torch.Tensor, br_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    g_f = dp.float() + d_out.float()
    return g_f, g_f.to(br_dtype)


def _slide_pre_clips_eager(
    q_raw_3d: torch.Tensor,
    q_scale_2d: torch.Tensor,
    k_conv_3d: torch.Tensor,
    v_conv_3d: torch.Tensor,
    sinks_dt: torch.Tensor,
    rel_raw_3d: torch.Tensor,
    rel_scale_2d: torch.Tensor,
    qk_clip: float,
    rel_clip: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = q_raw_3d.dtype
    qf = q_raw_3d.float() * q_scale_2d.float()
    q = (qf * (qk_clip / (torch.linalg.vector_norm(qf, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)).to(dt)
    kf = k_conv_3d.float()
    k = (kf * (qk_clip / (torch.linalg.vector_norm(kf, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)).to(dt)
    v = F.rms_norm(v_conv_3d.float(), (v_conv_3d.shape[-1],), eps=eps).to(dt)
    sinks = sinks_dt.float()
    rf = rel_raw_3d.float() * rel_scale_2d.float()
    rel_states = (rf * (rel_clip / (torch.linalg.vector_norm(rf, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)).to(dt)
    return q, k, v, rel_states, sinks


_ATTN_GATE_FWD = _attn_gate_fwd_eager
_ATTN_GATE_BWD = _attn_gate_bwd_eager
_SWIGLU_FWD = _swiglu_fwd_eager
_SWIGLU_BWD_ACT = _swiglu_bwd_and_act_eager
_POST_ATTN_SCALE = _post_attn_scale_eager
_POST_ATTN_SCALE_ADD = _post_attn_scale_add_eager
_POST_MLP_TAIL = _post_mlp_tail_eager
_SCONV_SCALE_BWD = _sconv_scale_bwd_eager
_POST_ATTN_SCALE_ADD_BWD = _post_attn_scale_add_bwd_eager
_POST_MLP_TAIL_BWD = _post_mlp_tail_bwd_eager
_ATTN_TAIL_V2_BWD_BOUNDARY = _attn_tail_v2_bwd_boundary_eager
_ATTN_TAIL_V2_BWD_ADD = _attn_tail_v2_bwd_add_eager
_ATTN_TAIL_V2_G2_SUM = _attn_tail_v2_g2_sum_eager
_ATTN_TAIL_V2_G2_SUM_ADD = _attn_tail_v2_g2_sum_add_eager
_SLIDE_PRE_CLIPS = _slide_pre_clips_eager
_COMPILED = False


def compile_sac_helpers(**kw) -> None:
    """Compile elementwise SAC helpers with TorchInductor on CUDA (matching `model.py:compile_blocks`)."""
    global _ATTN_GATE_FWD, _ATTN_GATE_BWD, _SWIGLU_FWD, _SWIGLU_BWD_ACT
    global _POST_ATTN_SCALE, _POST_ATTN_SCALE_ADD, _POST_MLP_TAIL
    global _SCONV_SCALE_BWD, _POST_ATTN_SCALE_ADD_BWD, _POST_MLP_TAIL_BWD
    global _ATTN_TAIL_V2_BWD_BOUNDARY, _ATTN_TAIL_V2_BWD_ADD
    global _ATTN_TAIL_V2_G2_SUM, _ATTN_TAIL_V2_G2_SUM_ADD
    global _SLIDE_PRE_CLIPS, _COMPILED
    if _COMPILED or not torch.cuda.is_available():
        return
    ckw = dict(kw)
    _ATTN_GATE_FWD = torch.compile(_attn_gate_fwd_eager, **ckw)
    _ATTN_GATE_BWD = torch.compile(_attn_gate_bwd_eager, **ckw)
    _SWIGLU_FWD = torch.compile(_swiglu_fwd_eager, **ckw)
    _SWIGLU_BWD_ACT = torch.compile(_swiglu_bwd_and_act_eager, **ckw)
    _POST_ATTN_SCALE = torch.compile(_post_attn_scale_eager, **ckw)
    _POST_ATTN_SCALE_ADD = torch.compile(_post_attn_scale_add_eager, **ckw)
    _POST_MLP_TAIL = torch.compile(_post_mlp_tail_eager, **ckw)
    _SCONV_SCALE_BWD = torch.compile(_sconv_scale_bwd_eager, **ckw)
    _POST_ATTN_SCALE_ADD_BWD = torch.compile(_post_attn_scale_add_bwd_eager, **ckw)
    _POST_MLP_TAIL_BWD = torch.compile(_post_mlp_tail_bwd_eager, **ckw)
    _ATTN_TAIL_V2_BWD_BOUNDARY = torch.compile(_attn_tail_v2_bwd_boundary_eager, **ckw)
    _ATTN_TAIL_V2_BWD_ADD = torch.compile(_attn_tail_v2_bwd_add_eager, **ckw)
    _ATTN_TAIL_V2_G2_SUM = torch.compile(_attn_tail_v2_g2_sum_eager, **ckw)
    _ATTN_TAIL_V2_G2_SUM_ADD = torch.compile(_attn_tail_v2_g2_sum_add_eager, **ckw)
    _SLIDE_PRE_CLIPS = torch.compile(_slide_pre_clips_eager, **ckw)
    _COMPILED = True


def reset_sac_compiled_helpers() -> None:
    """Reset compiled Inductor SAC helpers between multi-shape ladder benchmark sweeps."""
    global _ATTN_GATE_FWD, _ATTN_GATE_BWD, _SWIGLU_FWD, _SWIGLU_BWD_ACT
    global _POST_ATTN_SCALE, _POST_ATTN_SCALE_ADD, _POST_MLP_TAIL
    global _SCONV_SCALE_BWD, _POST_ATTN_SCALE_ADD_BWD, _POST_MLP_TAIL_BWD
    global _ATTN_TAIL_V2_BWD_BOUNDARY, _ATTN_TAIL_V2_BWD_ADD
    global _ATTN_TAIL_V2_G2_SUM, _ATTN_TAIL_V2_G2_SUM_ADD
    global _SLIDE_PRE_CLIPS, _COMPILED
    _ATTN_GATE_FWD = _attn_gate_fwd_eager
    _ATTN_GATE_BWD = _attn_gate_bwd_eager
    _SWIGLU_FWD = _swiglu_fwd_eager
    _SWIGLU_BWD_ACT = _swiglu_bwd_and_act_eager
    _POST_ATTN_SCALE = _post_attn_scale_eager
    _POST_ATTN_SCALE_ADD = _post_attn_scale_add_eager
    _POST_MLP_TAIL = _post_mlp_tail_eager
    _SCONV_SCALE_BWD = _sconv_scale_bwd_eager
    _POST_ATTN_SCALE_ADD_BWD = _post_attn_scale_add_bwd_eager
    _POST_MLP_TAIL_BWD = _post_mlp_tail_bwd_eager
    _ATTN_TAIL_V2_BWD_BOUNDARY = _attn_tail_v2_bwd_boundary_eager
    _ATTN_TAIL_V2_BWD_ADD = _attn_tail_v2_bwd_add_eager
    _ATTN_TAIL_V2_G2_SUM = _attn_tail_v2_g2_sum_eager
    _ATTN_TAIL_V2_G2_SUM_ADD = _attn_tail_v2_g2_sum_add_eager
    _SLIDE_PRE_CLIPS = _slide_pre_clips_eager
    clear_sac_weight_cache()
    _COMPILED = False


def _use_compiled_helper(t: torch.Tensor) -> bool:
    """Use Inductor-compiled elementwise helpers on full-scale CUDA BF16 tensors (`N >= 2048`), avoiding
    TorchDynamo `recompile_limit` pollution from small FP32/BF16 unit-test tensors."""
    return _COMPILED and t.is_cuda and t.dtype == torch.bfloat16 and int(t.shape[0]) >= 2048


def reset_sac_stats() -> None:
    for k in SAC_STATS:
        SAC_STATS[k] = 0


# ------------------------------------------------------------------------------
# Zero-GEMM-Replay Custom Autograd Functions (`0.0` ULP diff vs AOTAutograd)
# ------------------------------------------------------------------------------
class _SacMmAttnPostFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, q_in: torch.Tensor, wo_gate: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
        N = q_in.shape[0]
        dt = q_in.dtype
        q_c = q_in.contiguous()
        attn_2d = attn_out.reshape(N, -1)
        gate_raw_dt = F.linear(q_c, wo_gate.to(dt))
        fwd_fn = _ATTN_GATE_FWD if _use_compiled_helper(gate_raw_dt) else _attn_gate_fwd_eager
        gated = fwd_fn(attn_2d, gate_raw_dt)
        proj = F.linear(gated, wo.to(dt))
        ctx.orig_attn_shape = attn_out.shape
        ctx.save_for_backward(attn_2d, q_c, gate_raw_dt, wo_gate, wo)
        return proj

    @staticmethod
    def backward(ctx, d_proj: torch.Tensor):
        attn_2d, q_c, gate_raw_dt, wo_gate, wo = ctx.saved_tensors
        dt = q_c.dtype
        d_proj_c = d_proj.contiguous()
        wo_dt = wo.to(dt)
        d_gated_dt = torch.mm(d_proj_c, wo_dt)
        bwd_fn = _ATTN_GATE_BWD if _use_compiled_helper(gate_raw_dt) else _attn_gate_bwd_eager
        gated, d_attn_2d, d_gate_raw = bwd_fn(attn_2d, gate_raw_dt, d_gated_dt)

        d_wo = torch.mm(d_proj_c.t(), gated).to(wo.dtype) if ctx.needs_input_grad[3] else None
        d_wo_gate = torch.mm(d_gate_raw.t(), q_c).to(wo_gate.dtype) if ctx.needs_input_grad[2] else None
        d_q_in = torch.mm(d_gate_raw, wo_gate.to(dt)) if ctx.needs_input_grad[1] else None
        d_attn = d_attn_2d.reshape(ctx.orig_attn_shape) if ctx.needs_input_grad[0] else None
        return d_attn, d_q_in, d_wo_gate, d_wo


class _SacMmLinearSwigluFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        wg: torch.Tensor,
        wu: torch.Tensor,
        wd: torch.Tensor,
        gate_cap: float,
        up_cap: float,
    ) -> torch.Tensor:
        dt = h.dtype
        h_c = h.contiguous()
        gate_dt = F.linear(h_c, wg.to(dt))
        up_dt = F.linear(h_c, wu.to(dt))
        fwd_fn = _SWIGLU_FWD if _use_compiled_helper(gate_dt) else _swiglu_fwd_eager
        act = fwd_fn(gate_dt, up_dt, gate_cap, up_cap)
        out = F.linear(act, wd.to(dt))
        ctx.gate_cap = float(gate_cap)
        ctx.up_cap = float(up_cap)
        ctx.save_for_backward(h_c, gate_dt, up_dt, wg, wu, wd)
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        h_c, gate_dt, up_dt, wg, wu, wd = ctx.saved_tensors
        dt = h_c.dtype
        d_out_c = d_out.contiguous()
        d_act_dt = torch.mm(d_out_c, wd.to(dt))
        bwd_fn = _SWIGLU_BWD_ACT if _use_compiled_helper(gate_dt) else _swiglu_bwd_and_act_eager
        act, d_gate, d_up = bwd_fn(gate_dt, up_dt, d_act_dt, ctx.gate_cap, ctx.up_cap)

        d_wd = torch.mm(d_out_c.t(), act).to(wd.dtype) if ctx.needs_input_grad[3] else None
        d_wu = torch.mm(d_up.t(), h_c).to(wu.dtype) if ctx.needs_input_grad[2] else None
        d_wg = torch.mm(d_gate.t(), h_c).to(wg.dtype) if ctx.needs_input_grad[1] else None
        if ctx.needs_input_grad[0]:
            # Operand order `mm(d_up, wu_dt) + mm(d_gate, wg_dt)` matches AOTAutograd's `add(mm_6, mm_8)` identically.
            d_h = torch.mm(d_up, wu.to(dt)) + torch.mm(d_gate, wg.to(dt))
        else:
            d_h = None
        return d_h, d_wg, d_wu, d_wd, None, None


def sac_mm_attn_post(attn_out: torch.Tensor, q_in: torch.Tensor, wo_gate: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
    if not torch.is_grad_enabled():
        N = q_in.shape[0]
        dt = q_in.dtype
        gate_raw_dt = F.linear(q_in, wo_gate.to(dt))
        fwd_fn = _ATTN_GATE_FWD if _use_compiled_helper(gate_raw_dt) else _attn_gate_fwd_eager
        gated = fwd_fn(attn_out.reshape(N, -1), gate_raw_dt)
        return F.linear(gated, wo.to(dt))
    return _SacMmAttnPostFn.apply(attn_out, q_in, wo_gate, wo)


def _fire_a9_pre_mlp_cb(wg: torch.Tensor) -> None:
    cb = getattr(wg, "_sr27_pre_mlp_cb", None)
    if cb is not None:
        cb()


def sac_mm_linear_swiglu(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    _fire_a9_pre_mlp_cb(wg)
    if not torch.is_grad_enabled():
        dt = h.dtype
        gate_dt = F.linear(h, wg.to(dt))
        up_dt = F.linear(h, wu.to(dt))
        fwd_fn = _SWIGLU_FWD if _use_compiled_helper(gate_dt) else _swiglu_fwd_eager
        act = fwd_fn(gate_dt, up_dt, float(gate_cap), float(up_cap))
        return F.linear(act, wd.to(dt))
    return _SacMmLinearSwigluFn.apply(h, wg, wu, wd, float(gate_cap), float(up_cap))


class _SacMmAttnPostV2Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        attn_out: torch.Tensor,
        q_in: torch.Tensor,
        wo_gate: torch.Tensor,
        wo: torch.Tensor,
        use_wcache: bool,
        fast_bwd: bool,
    ) -> torch.Tensor:
        N = q_in.shape[0]
        dt = q_in.dtype
        q_c = q_in.contiguous()
        attn_2d = attn_out.reshape(N, -1)
        gate_raw_dt = F.linear(q_c, _weight_as_dt(wo_gate, dt, use_wcache))
        fwd_fn = _ATTN_GATE_FWD if _use_compiled_helper(gate_raw_dt) else _attn_gate_fwd_eager
        gated = fwd_fn(attn_2d, gate_raw_dt)
        proj = F.linear(gated, _weight_as_dt(wo, dt, use_wcache))
        ctx.orig_attn_shape = attn_out.shape
        ctx.use_wcache = bool(use_wcache)
        ctx.fast_bwd = bool(fast_bwd)
        ctx.save_for_backward(attn_2d, q_c, gate_raw_dt, wo_gate, wo)
        return proj

    @staticmethod
    def backward(ctx, d_proj: torch.Tensor):
        attn_2d, q_c, gate_raw_dt, wo_gate, wo = ctx.saved_tensors
        dt = q_c.dtype
        uc = ctx.use_wcache
        fb = ctx.fast_bwd
        d_proj_c = d_proj.contiguous()
        wo_dt = _weight_as_dt(wo, dt, uc)
        d_gated_dt = torch.mm(d_proj_c, wo_dt)
        bwd_fn = _ATTN_GATE_BWD if _use_compiled_helper(gate_raw_dt) else _attn_gate_bwd_eager
        gated, d_attn_2d, d_gate_raw = bwd_fn(attn_2d, gate_raw_dt, d_gated_dt)

        d_wo = _mm_wgrad(d_proj_c.t(), gated, wo.dtype, fb) if ctx.needs_input_grad[3] else None
        d_wo_gate = _mm_wgrad(d_gate_raw.t(), q_c, wo_gate.dtype, fb) if ctx.needs_input_grad[2] else None
        d_q_in = torch.mm(d_gate_raw, _weight_as_dt(wo_gate, dt, uc)) if ctx.needs_input_grad[1] else None
        d_attn = d_attn_2d.reshape(ctx.orig_attn_shape) if ctx.needs_input_grad[0] else None
        return d_attn, d_q_in, d_wo_gate, d_wo, None, None


class _SacMmLinearSwigluV2Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        wg: torch.Tensor,
        wu: torch.Tensor,
        wd: torch.Tensor,
        gate_cap: float,
        up_cap: float,
        use_wcache: bool,
        fast_bwd: bool,
    ) -> torch.Tensor:
        dt = h.dtype
        h_c = h.contiguous()
        gate_dt = F.linear(h_c, _weight_as_dt(wg, dt, use_wcache))
        up_dt = F.linear(h_c, _weight_as_dt(wu, dt, use_wcache))
        fwd_fn = _SWIGLU_FWD if _use_compiled_helper(gate_dt) else _swiglu_fwd_eager
        act = fwd_fn(gate_dt, up_dt, gate_cap, up_cap)
        out = F.linear(act, _weight_as_dt(wd, dt, use_wcache))
        ctx.gate_cap = float(gate_cap)
        ctx.up_cap = float(up_cap)
        ctx.use_wcache = bool(use_wcache)
        ctx.fast_bwd = bool(fast_bwd)
        ctx.save_for_backward(h_c, gate_dt, up_dt, wg, wu, wd)
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        h_c, gate_dt, up_dt, wg, wu, wd = ctx.saved_tensors
        dt = h_c.dtype
        uc = ctx.use_wcache
        fb = ctx.fast_bwd
        d_out_c = d_out.contiguous()
        d_act_dt = torch.mm(d_out_c, _weight_as_dt(wd, dt, uc))
        bwd_fn = _SWIGLU_BWD_ACT if _use_compiled_helper(gate_dt) else _swiglu_bwd_and_act_eager
        act, d_gate, d_up = bwd_fn(gate_dt, up_dt, d_act_dt, ctx.gate_cap, ctx.up_cap)

        d_wd = _mm_wgrad(d_out_c.t(), act, wd.dtype, fb) if ctx.needs_input_grad[3] else None
        d_wu = _mm_wgrad(d_up.t(), h_c, wu.dtype, fb) if ctx.needs_input_grad[2] else None
        d_wg = _mm_wgrad(d_gate.t(), h_c, wg.dtype, fb) if ctx.needs_input_grad[1] else None
        if ctx.needs_input_grad[0]:
            wu_dt = _weight_as_dt(wu, dt, uc)
            wg_dt = _weight_as_dt(wg, dt, uc)
            if fb:
                d_h = torch.mm(d_up, wu_dt)
                d_h.addmm_(d_gate, wg_dt)
            else:
                d_h = torch.mm(d_up, wu_dt) + torch.mm(d_gate, wg_dt)
        else:
            d_h = None
        return d_h, d_wg, d_wu, d_wd, None, None, None, None


class _SacSlidePreMmFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_in: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        wsink: torch.Tensor,
        wrel: torch.Tensor,
        fast_bwd: bool,
    ):
        ctx.set_materialize_grads(False)
        dt = q_in.dtype
        q_c = q_in.contiguous()
        q_raw = F.linear(q_c, _weight_as_dt(wq, dt, True))
        k_raw = F.linear(q_c, _weight_as_dt(wk, dt, True))
        v_raw = F.linear(q_c, _weight_as_dt(wv, dt, True))
        sinks_dt = F.linear(q_c, _weight_as_dt(wsink, dt, True))
        rel_raw = F.linear(q_c, _weight_as_dt(wrel, dt, True))
        ctx.fast_bwd = bool(fast_bwd)
        ctx.save_for_backward(q_c, wq, wk, wv, wsink, wrel)
        return q_raw, k_raw, v_raw, sinks_dt, rel_raw

    @staticmethod
    def backward(ctx, dq_raw, dk_raw, dv_raw, dsinks, drel_raw):
        q_c, wq, wk, wv, wsink, wrel = ctx.saved_tensors
        dt = q_c.dtype
        fb = ctx.fast_bwd

        dq_c = dq_raw.contiguous() if dq_raw is not None else None
        dk_c = dk_raw.contiguous() if dk_raw is not None else None
        dv_c = dv_raw.contiguous() if dv_raw is not None else None
        ds_c = dsinks.contiguous() if dsinks is not None else None
        dr_c = drel_raw.contiguous() if drel_raw is not None else None

        dwq = _mm_wgrad(dq_c.t(), q_c, wq.dtype, fb) if (dq_c is not None and ctx.needs_input_grad[1]) else None
        dwk = _mm_wgrad(dk_c.t(), q_c, wk.dtype, fb) if (dk_c is not None and ctx.needs_input_grad[2]) else None
        dwv = _mm_wgrad(dv_c.t(), q_c, wv.dtype, fb) if (dv_c is not None and ctx.needs_input_grad[3]) else None
        dwsink = _mm_wgrad(ds_c.t(), q_c, wsink.dtype, fb) if (ds_c is not None and ctx.needs_input_grad[4]) else None
        dwrel = _mm_wgrad(dr_c.t(), q_c, wrel.dtype, fb) if (dr_c is not None and ctx.needs_input_grad[5]) else None

        dq_in = None
        if ctx.needs_input_grad[0]:
            for d_c, w_p in ((dq_c, wq), (dk_c, wk), (dv_c, wv), (ds_c, wsink), (dr_c, wrel)):
                if d_c is None:
                    continue
                w_dt = _weight_as_dt(w_p, dt, True)
                if dq_in is None:
                    dq_in = torch.mm(d_c, w_dt)
                else:
                    dq_in.addmm_(d_c, w_dt)

        return dq_in, dwq, dwk, dwv, dwsink, dwrel, None


class _PackedResSentinel:
    __slots__ = ()


_PACKED_RES_SENTINEL = _PackedResSentinel()


class _TransientResSourceFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dummy_edge: torch.Tensor, res_in_box: list, dp_out_box: list) -> torch.Tensor:
        ctx.dp_out_box = dp_out_box
        return res_in_box.pop()

    @staticmethod
    def backward(ctx, dp: torch.Tensor):
        ctx.dp_out_box.append(dp)
        return dp.new_empty(0), None, None


# ------------------------------------------------------------------------------
# Sub-block Post Helpers (`_sac_attn_post_residual` & `_sac_mlp_norm_and_post`)
# ------------------------------------------------------------------------------
def _get_g2_sconv_res(M):
    fn = getattr(M, "static_sconv_res", None)
    if fn is not None:
        return fn
    isc = _get_isc(M)
    return getattr(isc, "static_sconv_res", None) if isc is not None else None


def _get_g2_sconv_scale(M):
    fn = getattr(M, "static_sconv_scale", None)
    if fn is not None:
        return fn
    isc = _get_isc(M)
    return getattr(isc, "static_sconv_scale", None) if isc is not None else None


def _get_g2_res3_bwd(M):
    fn = getattr(M, "sconv_res3_bwd_op", None)
    if fn is not None:
        return fn
    isc = _get_isc(M)
    return getattr(isc, "sconv_res3_bwd_op", None) if isc is not None else None


def _resolve_g2k_ops(M, x: torch.Tensor, scale: torch.Tensor | None, out_dtype: torch.dtype):
    if scale is None or out_dtype not in (torch.bfloat16, torch.float32):
        return None
    if not (getattr(M, "G2_EPILOGUE", False) and getattr(M, "G2_KERNEL", False)):
        return None
    if (not x.is_cuda) and (not getattr(M, "G2_ALLOW_CPU", False)):
        return None
    sconv_res_fn = _get_g2_sconv_res(M)
    sconv_scale_fn = _get_g2_sconv_scale(M)
    sconv_res3_bwd_fn = _get_g2_res3_bwd(M)
    if sconv_res_fn is None or sconv_scale_fn is None or sconv_res3_bwd_fn is None:
        return None
    bwd2_mode = max(int(getattr(M, "G2_BWD2", 2)), 2)
    return sconv_res_fn, sconv_scale_fn, sconv_res3_bwd_fn, bwd2_mode


def _sconv_bwd_dispatch(
    M,
    gy: torch.Tensor,
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not need_dx and not need_dw:
        return None, None
    isc = _get_isc(M)
    if isc is not None and getattr(M, "static_sconv", None) is getattr(isc, "static_sconv", None):
        dx, dw = isc.static_sconv_bwd_op(gy, x, w3, same1, same2, same3)
        return (dx if need_dx else None), (dw if need_dw else None)
    with torch.enable_grad():
        x_d = x.detach().requires_grad_(need_dx)
        w_d = w3.detach().requires_grad_(need_dw)
        sc = M.static_sconv(x_d, w_d, same1, same2, same3)
        inputs = []
        if need_dx:
            inputs.append(x_d)
        if need_dw:
            inputs.append(w_d)
        grads = torch.autograd.grad(sc, inputs, gy)
    g_idx = 0
    dx = grads[g_idx] if need_dx else None
    if need_dx:
        g_idx += 1
    dw = grads[g_idx] if need_dw else None
    return dx, dw


class _SacSconvScaleFn(torch.autograd.Function):
    """Fused `static_sconv` + `post_attn_scale` boundary sub-block tail (`0` `_torch_ckpt` overhead)."""

    @staticmethod
    def forward(
        ctx,
        M,
        x: torch.Tensor,
        w: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        scale: torch.Tensor | None,
        save_sc: bool,
    ) -> torch.Tensor:
        sc_out = M.static_sconv(x, w, same1, same2, same3)
        use_c = (scale is not None) and _use_compiled_helper(sc_out)
        out = (_POST_ATTN_SCALE if use_c else _post_attn_scale_eager)(sc_out, scale)
        ctx.M = M
        ctx.has_scale = scale is not None
        ctx.save_sc = bool(save_sc)
        ctx.x_dtype = x.dtype
        tensors = [x, w, same1, same2, same3]
        if scale is not None:
            tensors.append(scale)
        if save_sc:
            tensors.append(sc_out)
        ctx.save_for_backward(*tensors)
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        saved = ctx.saved_tensors
        x, w, same1, same2, same3 = saved[:5]
        idx = 5
        scale = saved[idx] if ctx.has_scale else None
        if ctx.has_scale:
            idx += 1

        need_dx = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])
        need_dscale = bool(ctx.has_scale and ctx.needs_input_grad[6])

        if scale is not None and need_dscale:
            sc_out = saved[idx] if ctx.save_sc else ctx.M.static_sconv(x, w, same1, same2, same3)
            bwd_fn = _SCONV_SCALE_BWD if _use_compiled_helper(sc_out) else _sconv_scale_bwd_eager
            d_sc, d_scale = bwd_fn(d_out, sc_out, scale)
        else:
            d_sc = (d_out.float() * scale.float()).to(ctx.x_dtype) if scale is not None else d_out.to(ctx.x_dtype)
            d_scale = None

        dx, dw = _sconv_bwd_dispatch(ctx.M, d_sc, x, w, same1, same2, same3, need_dx, need_dw)
        return None, dx, dw, None, None, None, d_scale, None


class _SacSconvScaleAddFn(torch.autograd.Function):
    """Fused `static_sconv` + `post_attn_scale` + `block_residual.float() + out_f32` non-boundary sub-block tail
    (`0` bytes saved for `block_residual`, single-pass compiled forward & backward)."""

    @staticmethod
    def forward(
        ctx,
        M,
        x: torch.Tensor,
        w: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        scale: torch.Tensor | None,
        block_residual: torch.Tensor,
        save_sc: bool,
    ) -> torch.Tensor:
        sc_out = M.static_sconv(x, w, same1, same2, same3)
        use_c = (scale is not None) and _use_compiled_helper(sc_out)
        out = (_POST_ATTN_SCALE_ADD if use_c else _post_attn_scale_add_eager)(sc_out, scale, block_residual)
        ctx.M = M
        ctx.has_scale = scale is not None
        ctx.save_sc = bool(save_sc)
        ctx.x_dtype = x.dtype
        ctx.br_dtype = block_residual.dtype
        tensors = [x, w, same1, same2, same3]
        if scale is not None:
            tensors.append(scale)
        if save_sc:
            tensors.append(sc_out)
        ctx.save_for_backward(*tensors)
        return out

    @staticmethod
    def backward(ctx, d_res: torch.Tensor):
        saved = ctx.saved_tensors
        x, w, same1, same2, same3 = saved[:5]
        idx = 5
        scale = saved[idx] if ctx.has_scale else None
        if ctx.has_scale:
            idx += 1

        need_dx = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])
        need_dscale = bool(ctx.has_scale and ctx.needs_input_grad[6])
        need_dbr = bool(ctx.needs_input_grad[7])

        if scale is not None and need_dscale:
            sc_out = saved[idx] if ctx.save_sc else ctx.M.static_sconv(x, w, same1, same2, same3)
            bwd_fn = _POST_ATTN_SCALE_ADD_BWD if _use_compiled_helper(sc_out) else _post_attn_scale_add_bwd_eager
            d_sc, d_scale, d_br_raw = bwd_fn(d_res, sc_out, scale, ctx.br_dtype)
            d_br = d_br_raw if need_dbr else None
        else:
            g_f = d_res.float()
            d_sc = (g_f * scale.float()).to(ctx.x_dtype) if scale is not None else g_f.to(ctx.x_dtype)
            d_scale = None
            d_br = g_f.to(ctx.br_dtype) if need_dbr else None

        dx, dw = _sconv_bwd_dispatch(ctx.M, d_sc, x, w, same1, same2, same3, need_dx, need_dw)
        return None, dx, dw, None, None, None, d_scale, d_br, None


class _SacMlpTailFn(torch.autograd.Function):
    """Fused `static_sconv` + `(residual + sc_out.float() * pm_scale.float()).to(out_dtype)` MLP sub-block tail
    (`0` bytes saved for `residual`, single-pass compiled forward & backward)."""

    @staticmethod
    def forward(
        ctx,
        M,
        x: torch.Tensor,
        w: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        scale: torch.Tensor | None,
        residual: torch.Tensor,
        out_dtype: torch.dtype,
        save_sc: bool,
    ) -> torch.Tensor:
        sc_out = M.static_sconv(x, w, same1, same2, same3)
        use_c = (scale is not None) and _use_compiled_helper(sc_out)
        out = (_POST_MLP_TAIL if use_c else _post_mlp_tail_eager)(sc_out, scale, residual, out_dtype)
        ctx.M = M
        ctx.has_scale = scale is not None
        ctx.save_sc = bool(save_sc)
        ctx.x_dtype = x.dtype
        ctx.res_dtype = residual.dtype
        tensors = [x, w, same1, same2, same3]
        if scale is not None:
            tensors.append(scale)
        if save_sc:
            tensors.append(sc_out)
        ctx.save_for_backward(*tensors)
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        saved = ctx.saved_tensors
        x, w, same1, same2, same3 = saved[:5]
        idx = 5
        scale = saved[idx] if ctx.has_scale else None
        if ctx.has_scale:
            idx += 1

        need_dx = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])
        need_dscale = bool(ctx.has_scale and ctx.needs_input_grad[6])
        need_dres = bool(ctx.needs_input_grad[7])

        if scale is not None and need_dscale:
            sc_out = saved[idx] if ctx.save_sc else ctx.M.static_sconv(x, w, same1, same2, same3)
            bwd_fn = _POST_MLP_TAIL_BWD if _use_compiled_helper(sc_out) else _post_mlp_tail_bwd_eager
            d_sc, d_scale, d_res_raw = bwd_fn(d_out, sc_out, scale, ctx.res_dtype)
            d_res = d_res_raw if need_dres else None
        else:
            g_f = d_out.float()
            d_sc = (g_f * scale.float()).to(ctx.x_dtype) if scale is not None else g_f.to(ctx.x_dtype)
            d_scale = None
            d_res = g_f.to(ctx.res_dtype) if need_dres else None

        dx, dw = _sconv_bwd_dispatch(ctx.M, d_sc, x, w, same1, same2, same3, need_dx, need_dw)
        return None, dx, dw, None, None, None, d_scale, d_res, None, None


def sac_sconv_scale(
    M,
    x: torch.Tensor,
    w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    scale: torch.Tensor | None,
    save_sc: bool = False,
) -> torch.Tensor:
    if not torch.is_grad_enabled():
        sc_out = M.static_sconv(x, w, same1, same2, same3)
        use_c = (scale is not None) and _use_compiled_helper(sc_out)
        return (_POST_ATTN_SCALE if use_c else _post_attn_scale_eager)(sc_out, scale)
    return _SacSconvScaleFn.apply(M, x, w, same1, same2, same3, scale, save_sc)


def sac_sconv_scale_add(
    M,
    x: torch.Tensor,
    w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    scale: torch.Tensor | None,
    block_residual: torch.Tensor,
    save_sc: bool = False,
) -> torch.Tensor:
    if not torch.is_grad_enabled():
        sc_out = M.static_sconv(x, w, same1, same2, same3)
        use_c = (scale is not None) and _use_compiled_helper(sc_out)
        return (_POST_ATTN_SCALE_ADD if use_c else _post_attn_scale_add_eager)(sc_out, scale, block_residual)
    return _SacSconvScaleAddFn.apply(M, x, w, same1, same2, same3, scale, block_residual, save_sc)


def sac_mlp_tail(
    M,
    x: torch.Tensor,
    w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    scale: torch.Tensor | None,
    residual: torch.Tensor,
    out_dtype: torch.dtype,
    save_sc: bool = False,
) -> torch.Tensor:
    if not torch.is_grad_enabled():
        sc_out = M.static_sconv(x, w, same1, same2, same3)
        use_c = (scale is not None) and _use_compiled_helper(sc_out)
        return (_POST_MLP_TAIL if use_c else _post_mlp_tail_eager)(sc_out, scale, residual, out_dtype)
    return _SacMlpTailFn.apply(M, x, w, same1, same2, same3, scale, residual, out_dtype, save_sc)


def _sconv_and_scale(M, x: torch.Tensor, w: torch.Tensor, same1, same2, same3, scale: torch.Tensor | None) -> torch.Tensor:
    sc_out = M.static_sconv(x, w, same1, same2, same3)
    fn = _POST_ATTN_SCALE if (scale is not None and _use_compiled_helper(sc_out)) else _post_attn_scale_eager
    return fn(sc_out, scale)


def _ckpt_sconv_and_scale(M, x: torch.Tensor, w: torch.Tensor, same1, same2, same3, scale: torch.Tensor | None) -> torch.Tensor:
    if torch.is_grad_enabled():
        return _torch_ckpt(
            _sconv_and_scale, M, x, w, same1, same2, same3, scale,
            use_reentrant=False, preserve_rng_state=False,
        )
    return _sconv_and_scale(M, x, w, same1, same2, same3, scale)


def _sac_attn_post_and_residual(
    M,
    blk,
    attn_out,
    q_in,
    block_residual,
    normed_blocks,
    same1,
    same2,
    same3,
    dtype,
    fused: bool,
    save_sc: bool = False,
    use_ckpt_epilogue: bool = False,
):
    proj = sac_mm_attn_post(attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight)
    sconv_res_fn = _get_g2_sconv_res(M)
    sconv_scale_fn = _get_g2_sconv_scale(M)
    g2k = (
        getattr(M, "G2_EPILOGUE", False)
        and getattr(M, "G2_KERNEL", False)
        and sconv_res_fn is not None
        and block_residual.is_cuda
        and dtype in (torch.bfloat16, torch.float32)
        and blk.post_attn_scale is not None
    )
    if blk.is_block_boundary:
        if g2k and getattr(M, "G2_BOUNDARY", False) and int(getattr(M, "G2_BWD2", 0)) >= 2 and sconv_scale_fn is not None:
            try:
                residual = sconv_scale_fn(proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale)
            except Exception as e:
                if hasattr(M, "_g2b_disable"):
                    M._g2b_disable(e)
                else:
                    M.G2_BOUNDARY = False
                residual = (
                    _ckpt_sconv_and_scale(M, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale)
                    if use_ckpt_epilogue
                    else sac_sconv_scale(M, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, save_sc)
                )
        elif use_ckpt_epilogue:
            residual = _ckpt_sconv_and_scale(M, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale)
        else:
            residual = sac_sconv_scale(M, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, save_sc)
        if fused:
            normed_br = M._IAR2.unweighted_rms_norm_bf16(block_residual, blk.eps, dtype)
        else:
            normed_br = M.unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        mlp_blocks = [*normed_blocks, normed_br]
    elif g2k:
        bwd2 = int(getattr(M, "G2_BWD2", 0))
        residual = sconv_res_fn(
            proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, block_residual, False, bwd2
        )
        normed_br = None
        mlp_blocks = normed_blocks
    elif use_ckpt_epilogue:
        a_f32 = _ckpt_sconv_and_scale(M, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale)
        residual = block_residual.float() + a_f32
        normed_br = None
        mlp_blocks = normed_blocks
    else:
        residual = sac_sconv_scale_add(
            M, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, block_residual, save_sc
        )
        normed_br = None
        mlp_blocks = normed_blocks
    return residual, mlp_blocks, normed_br


def _sac_mlp_norm(M, blk, mlp_blocks, residual, messages, dtype: torch.dtype, fused: bool) -> torch.Tensor:
    import inkling_ckpt as IC
    force_fp32 = bool(getattr(IC, "FORCE_FP32_MLP", False))
    mlp_dt = dtype if (force_fp32 or not residual.is_cuda) else torch.bfloat16
    if messages is None and fused:
        return M._IAR2.block_attn_res_rms_norm(
            mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, mlp_dt
        )
    m_in = M._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
    if messages is not None:
        m_in = blk.mlp_msg_gate(m_in, messages[3])
    return M.rms_norm_f32(m_in, blk.post_attention_layernorm, blk.eps).to(mlp_dt)


def _sac_mlp_sac_mm_exec(
    M,
    blk,
    m_h,
    residual,
    same1,
    same2,
    same3,
    dtype: torch.dtype,
    save_sc: bool = False,
    use_ckpt_epilogue: bool = False,
) -> torch.Tensor:
    import inkling_ckpt as IC
    ks_cur = getattr(IC, "ACTIVE_KERNEL_SET", None)
    if ks_cur is None:
        ks_cur = str(getattr(M, "ACTIVE_KERNEL_SET", ""))
    is_legacy_ks = ks_cur in getattr(IC, "LEGACY_KERNEL_SETS", {"v2_base"})
    a6 = getattr(M, "_A6_MLP", None)
    fn_a6 = (
        (getattr(a6, "mlp_core_sac_mm", None) or getattr(a6, "mlp_core", None))
        if (a6 is not None and getattr(M, "USE_A6_MLP", True) and not is_legacy_ks)
        else None
    )
    if fn_a6 is not None:
        _fire_a9_pre_mlp_cb(blk.gate_proj.weight)
        mlp_out = fn_a6(
            m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight, blk.gate_cap, blk.up_cap
        )
    else:
        mlp_out = sac_mm_linear_swiglu(
            m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight, blk.gate_cap, blk.up_cap
        )
    sconv_res_fn = _get_g2_sconv_res(M)
    g2k = (
        getattr(M, "G2_EPILOGUE", False)
        and getattr(M, "G2_KERNEL", False)
        and sconv_res_fn is not None
        and residual.is_cuda
        and dtype in (torch.bfloat16, torch.float32)
        and blk.post_mlp_scale is not None
    )
    if g2k:
        bwd2 = int(getattr(M, "G2_BWD2", 0))
        return sconv_res_fn(
            mlp_out, blk.post_mlp_sconv, same1, same2, same3, blk.post_mlp_scale, residual, (dtype == torch.bfloat16), bwd2
        )
    if use_ckpt_epilogue:
        m_f32 = _ckpt_sconv_and_scale(M, mlp_out, blk.post_mlp_sconv, same1, same2, same3, blk.post_mlp_scale)
        return (residual + m_f32).to(dtype)
    return sac_mlp_tail(M, mlp_out, blk.post_mlp_sconv, same1, same2, same3, blk.post_mlp_scale, residual, dtype, save_sc)


# ------------------------------------------------------------------------------
# Pluggable Per-Layer Modes (`sac_full`, `sac_mm`, `sac_mm_ckpt`, `sac_post`, `mlp_only`, `sac_ctx`)
# ------------------------------------------------------------------------------
def sac_full_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Zero-GEMM AND zero-`static_sconv`-replay layer (`save_sc=True`, `+0.25 GiB/layer` vs `sac_mm`)."""
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    import inkling_ckpt as IC
    SAC_STATS["sac_full_visits"] += 1
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)

    q, k, v, rel_states, sinks, q_in = IC._pre(M, blk, hidden_states, normed_blocks, messages, meta)
    attn_out = IC._attn(M, blk, q, k, v, rel_states, sinks, meta)
    residual, mlp_blocks, normed_br = _sac_attn_post_and_residual(
        M, blk, attn_out, q_in, hidden_states, normed_blocks, same1, same2, same3, dtype, fused, save_sc=True
    )
    m_h = _sac_mlp_norm(M, blk, mlp_blocks, residual, messages, dtype, fused)
    out = _sac_mlp_sac_mm_exec(M, blk, m_h, residual, same1, same2, same3, dtype, save_sc=True)
    return out, normed_br


sac_mm_ns_block = sac_full_block


def _sac_mlp_norm_leaves(
    M,
    mlp_blocks: list[torch.Tensor],
    residual: torch.Tensor,
    mlp_res_query: torch.Tensor,
    post_attn_ln: torch.Tensor,
    eps: float,
    dtype: torch.dtype,
    fused: bool,
) -> torch.Tensor:
    import inkling_ckpt as IC
    force_fp32 = bool(getattr(IC, "FORCE_FP32_MLP", False))
    mlp_dt = dtype if (force_fp32 or not residual.is_cuda) else torch.bfloat16
    if fused:
        return M._IAR2.block_attn_res_rms_norm(
            mlp_blocks, residual, mlp_res_query, post_attn_ln, eps, mlp_dt
        )
    m_in = M._BLOCK_AR(mlp_blocks, residual, mlp_res_query, eps)
    return M.rms_norm_f32(m_in, post_attn_ln, eps).to(mlp_dt)


class _SacAttnTailMlpNormFn(torch.autograd.Function):
    """Fused post-attention `static_sconv` + transient FP32 `residual` (`0` bytes saved, `-4.50 GiB` across 18 layers)
    + `_sac_mlp_norm` (`0` `_ar1_fwd_kernel` replay via `saved_tensors_hooks`) + fused `dp + d_out.float()` backward
    (`0` FP32 `d_res` write and `0` multi-consumer `aten::add_` traffic)."""

    @staticmethod
    def forward(
        ctx,
        M,
        blk,
        proj: torch.Tensor,
        pa_sconv_w: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        pa_scale: torch.Tensor | None,
        block_residual: torch.Tensor | None,
        mlp_res_query: torch.Tensor,
        post_attn_ln: torch.Tensor,
        dtype: torch.dtype,
        fused: bool,
        res_box: list,
        d_out_box: list,
        *mlp_blocks: torch.Tensor,
    ):
        ctx.set_materialize_grads(False)
        is_boundary = block_residual is None
        g2_ops = _resolve_g2k_ops(M, proj, pa_scale, dtype)
        if g2_ops is not None:
            sconv_res_fn, sconv_scale_fn, sconv_res3_bwd_fn, bwd2_mode = g2_ops
            sc_attn = None
            if is_boundary:
                residual = sconv_scale_fn(proj, pa_sconv_w, same1, same2, same3, pa_scale).contiguous()
            else:
                residual = sconv_res_fn(
                    proj, pa_sconv_w, same1, same2, same3, pa_scale, block_residual, False, bwd2_mode
                ).contiguous()
            proj_d = proj.detach()
            sw_d = pa_sconv_w.detach()
            s1_d = same1.detach()
            s2_d = same2.detach()
            s3_d = same3.detach()
            sc_d = None
        else:
            sconv_res_fn = sconv_scale_fn = sconv_res3_bwd_fn = None
            bwd2_mode = 0
            sc_attn = M.static_sconv(proj, pa_sconv_w, same1, same2, same3)
            use_c = (pa_scale is not None) and _use_compiled_helper(sc_attn)
            if is_boundary:
                residual = (_POST_ATTN_SCALE if use_c else _post_attn_scale_eager)(sc_attn, pa_scale).contiguous()
            else:
                residual = (_POST_ATTN_SCALE_ADD if use_c else _post_attn_scale_add_eager)(
                    sc_attn, pa_scale, block_residual
                ).contiguous()
            proj_d = sw_d = s1_d = s2_d = s3_d = None
            sc_d = sc_attn.detach()

        res_ptr = residual.data_ptr()
        res_shape = residual.shape
        pa_d = pa_scale.detach() if pa_scale is not None else None
        br_d = block_residual.detach() if block_residual is not None else None
        res_box.append(residual)

        def _pack_res(t: torch.Tensor):
            if t.dtype == torch.float32 and t.data_ptr() == res_ptr and t.shape == res_shape:
                return _PACKED_RES_SENTINEL
            return t

        def _unpack_res(x):
            if x is _PACKED_RES_SENTINEL:
                if g2_ops is not None:
                    with torch.no_grad():
                        if is_boundary:
                            return sconv_scale_fn(proj_d, sw_d, s1_d, s2_d, s3_d, pa_d).contiguous()
                        return sconv_res_fn(
                            proj_d, sw_d, s1_d, s2_d, s3_d, pa_d, br_d, False, bwd2_mode
                        ).contiguous()
                uc = (pa_d is not None) and _use_compiled_helper(sc_d)
                if is_boundary:
                    return (_POST_ATTN_SCALE if uc else _post_attn_scale_eager)(sc_d, pa_d).contiguous()
                return (_POST_ATTN_SCALE_ADD if uc else _post_attn_scale_add_eager)(sc_d, pa_d, br_d).contiguous()
            return x

        dummy_res_leaf = proj.new_empty(0, dtype=torch.float32).requires_grad_(True)
        dp_box: list = []
        with torch.enable_grad():
            res_node = _TransientResSourceFn.apply(dummy_res_leaf, [residual], dp_box)
            del residual
            q_leaf = mlp_res_query.detach().requires_grad_(True)
            ln_leaf = post_attn_ln.detach().requires_grad_(True)
            b_leaves = [b.detach().requires_grad_(True) for b in mlp_blocks]
            with torch.autograd.graph.saved_tensors_hooks(_pack_res, _unpack_res):
                m_h_sub = _sac_mlp_norm_leaves(M, b_leaves, res_node, q_leaf, ln_leaf, blk.eps, dtype, fused)
            del res_node

        m_h = m_h_sub.detach()
        res_edge = proj.new_empty(0)

        ctx.M = M
        ctx.is_boundary = is_boundary
        ctx.has_scale = pa_scale is not None
        ctx.g2_bwd_fn = sconv_res3_bwd_fn
        ctx.proj_dtype = proj.dtype
        ctx.br_dtype = block_residual.dtype if block_residual is not None else dtype
        ctx.d_out_box = d_out_box
        ctx.nb = len(mlp_blocks)
        ctx._sub_state = (m_h_sub, dummy_res_leaf, dp_box, q_leaf, ln_leaf, b_leaves)

        if g2_ops is not None:
            ctx.save_for_backward(proj, pa_sconv_w, same1, same2, same3, pa_scale)
        else:
            tensors = [proj, pa_sconv_w, same1, same2, same3, sc_attn]
            if pa_scale is not None:
                tensors.append(pa_scale)
            ctx.save_for_backward(*tensors)
        return m_h, res_edge

    @staticmethod
    def backward(ctx, d_m_h: torch.Tensor | None, d_res_edge: torch.Tensor | None):
        sub_state = ctx._sub_state
        ctx._sub_state = None
        m_h_sub, dummy_res_leaf, dp_box, q_leaf, ln_leaf, b_leaves = sub_state
        nb = ctx.nb

        d_out = ctx.d_out_box.pop() if (d_res_edge is not None and ctx.d_out_box) else None

        if d_m_h is not None:
            with torch.enable_grad():
                grads = torch.autograd.grad(
                    m_h_sub,
                    (dummy_res_leaf, q_leaf, ln_leaf, *b_leaves),
                    d_m_h,
                    allow_unused=True,
                )
            dp = dp_box.pop() if dp_box else None
            d_mlp_q = grads[1] if ctx.needs_input_grad[9] else None
            d_post_ln = grads[2] if ctx.needs_input_grad[10] else None
            d_mlp_blocks = tuple(grads[3 + i] if ctx.needs_input_grad[15 + i] else None for i in range(nb))
        else:
            dp = None
            d_mlp_q = None
            d_post_ln = None
            d_mlp_blocks = (None,) * nb

        del m_h_sub, dummy_res_leaf, q_leaf, ln_leaf, b_leaves

        if dp is None and d_out is None:
            return (None,) * (15 + nb)

        need_dproj = bool(ctx.needs_input_grad[2])
        need_dsconv_w = bool(ctx.needs_input_grad[3])
        need_dscale = bool(ctx.has_scale and ctx.needs_input_grad[7])
        need_dbr = bool((not ctx.is_boundary) and ctx.needs_input_grad[8])

        if ctx.g2_bwd_fn is not None:
            proj, pa_sconv_w, same1, same2, same3, pa_scale = ctx.saved_tensors
            if dp is not None and d_out is not None:
                use_c = _use_compiled_helper(d_out)
                if need_dbr:
                    sum_fn = _ATTN_TAIL_V2_G2_SUM_ADD if use_c else _attn_tail_v2_g2_sum_add_eager
                    g_f, d_br = sum_fn(dp, d_out, ctx.br_dtype)
                else:
                    sum_fn = _ATTN_TAIL_V2_G2_SUM if use_c else _attn_tail_v2_g2_sum_eager
                    g_f = sum_fn(dp, d_out)
                    d_br = None
            elif dp is not None:
                g_f = dp.float()
                d_br = g_f.to(ctx.br_dtype) if need_dbr else None
            else:
                g_f = d_out.float()
                d_br = g_f.to(ctx.br_dtype) if need_dbr else None

            if need_dproj or need_dsconv_w or need_dscale:
                dx_raw, dw_raw, dsc_raw = ctx.g2_bwd_fn(
                    g_f, proj, pa_sconv_w, same1, same2, same3, pa_scale
                )
                d_proj = dx_raw if need_dproj else None
                d_pa_sconv_w = dw_raw if need_dsconv_w else None
                d_pa_scale = dsc_raw if need_dscale else None
            else:
                d_proj = d_pa_sconv_w = d_pa_scale = None
        else:
            saved = ctx.saved_tensors
            proj, pa_sconv_w, same1, same2, same3, sc_attn = saved[:6]
            pa_scale = saved[6] if ctx.has_scale else None

            if dp is not None and d_out is not None and pa_scale is not None and need_dscale:
                use_c = _use_compiled_helper(sc_attn)
                if ctx.is_boundary:
                    bwd_fn = _ATTN_TAIL_V2_BWD_BOUNDARY if use_c else _attn_tail_v2_bwd_boundary_eager
                    d_sc, d_pa_scale = bwd_fn(dp, d_out, sc_attn, pa_scale)
                    d_br = None
                else:
                    bwd_fn = _ATTN_TAIL_V2_BWD_ADD if use_c else _attn_tail_v2_bwd_add_eager
                    d_sc, d_pa_scale, d_br_raw = bwd_fn(dp, d_out, sc_attn, pa_scale, ctx.br_dtype)
                    d_br = d_br_raw if need_dbr else None
            else:
                if dp is not None and d_out is not None:
                    g_f = dp.float() + d_out.float()
                elif dp is not None:
                    g_f = dp.float()
                else:
                    g_f = d_out.float()
                d_sc = (g_f * pa_scale.float()).to(ctx.proj_dtype) if pa_scale is not None else g_f.to(ctx.proj_dtype)
                d_pa_scale = (
                    (g_f * sc_attn.float()).sum(dim=0).to(pa_scale.dtype)
                    if (pa_scale is not None and need_dscale)
                    else None
                )
                d_br = g_f.to(ctx.br_dtype) if need_dbr else None

            d_proj, d_pa_sconv_w = _sconv_bwd_dispatch(
                ctx.M, d_sc, proj, pa_sconv_w, same1, same2, same3, need_dproj, need_dsconv_w
            )
        return (
            None,
            None,
            d_proj,
            d_pa_sconv_w,
            None,
            None,
            None,
            d_pa_scale,
            d_br,
            d_mlp_q,
            d_post_ln,
            None,
            None,
            None,
            None,
            *d_mlp_blocks,
        )


class _SacMlpTailV2Fn(torch.autograd.Function):
    """MLP tail paired with `_SacAttnTailMlpNormFn`: pops transient `residual` immediately in forward (`0` bytes saved)
    and passes BF16 `d_out` directly in backward (`0` FP32 `d_res` allocation, `0` `aten::add_`)."""

    @staticmethod
    def forward(
        ctx,
        M,
        x: torch.Tensor,
        w: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        scale: torch.Tensor | None,
        res_edge: torch.Tensor,
        out_dtype: torch.dtype,
        res_box: list,
        d_out_box: list,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        residual = res_box.pop()
        g2_ops = _resolve_g2k_ops(M, x, scale, out_dtype)
        if g2_ops is not None:
            sconv_res_fn, _sconv_scale_fn, sconv_res3_bwd_fn, bwd2_mode = g2_ops
            sc_out = None
            out = sconv_res_fn(
                x, w, same1, same2, same3, scale, residual, out_dtype == torch.bfloat16, bwd2_mode
            )
            del residual
            ctx.M = M
            ctx.has_scale = True
            ctx.g2_bwd_fn = sconv_res3_bwd_fn
            ctx.x_dtype = x.dtype
            ctx.d_out_box = d_out_box
            ctx.save_for_backward(x, w, same1, same2, same3, scale)
            return out

        sc_out = M.static_sconv(x, w, same1, same2, same3)
        use_c = (scale is not None) and _use_compiled_helper(sc_out)
        out = (_POST_MLP_TAIL if use_c else _post_mlp_tail_eager)(sc_out, scale, residual, out_dtype)
        del residual
        ctx.M = M
        ctx.has_scale = scale is not None
        ctx.g2_bwd_fn = None
        ctx.x_dtype = x.dtype
        ctx.d_out_box = d_out_box
        tensors = [x, w, same1, same2, same3, sc_out]
        if scale is not None:
            tensors.append(scale)
        ctx.save_for_backward(*tensors)
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor | None):
        if d_out is None:
            return (None,) * 11

        need_dx = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])
        need_dscale = bool(ctx.has_scale and ctx.needs_input_grad[6])
        need_dres = bool(ctx.needs_input_grad[7])

        if ctx.g2_bwd_fn is not None:
            x, w, same1, same2, same3, scale = ctx.saved_tensors
            if need_dx or need_dw or need_dscale:
                dx_raw, dw_raw, dsc_raw = ctx.g2_bwd_fn(d_out, x, w, same1, same2, same3, scale)
                dx = dx_raw if need_dx else None
                dw = dw_raw if need_dw else None
                d_scale = dsc_raw if need_dscale else None
            else:
                dx = dw = d_scale = None
        else:
            saved = ctx.saved_tensors
            x, w, same1, same2, same3, sc_out = saved[:6]
            scale = saved[6] if ctx.has_scale else None

            if scale is not None and need_dscale:
                bwd_fn = _SCONV_SCALE_BWD if _use_compiled_helper(sc_out) else _sconv_scale_bwd_eager
                d_sc, d_scale = bwd_fn(d_out, sc_out, scale)
            else:
                g_f = d_out.float()
                d_sc = (g_f * scale.float()).to(ctx.x_dtype) if scale is not None else g_f.to(ctx.x_dtype)
                d_scale = None

            dx, dw = _sconv_bwd_dispatch(ctx.M, d_sc, x, w, same1, same2, same3, need_dx, need_dw)

        if need_dres:
            ctx.d_out_box.append(d_out)
            d_edge = d_out.new_empty(0)
        else:
            d_edge = None
        return None, dx, dw, None, None, None, d_scale, d_edge, None, None, None


def _sac_slide_pre_v2(M, blk, q_in: torch.Tensor, same1, same2, same3, fast_bwd: bool):
    N = q_in.shape[0]
    H, KV, hd, d_rel = blk.H, blk.KV, blk.hd, blk.d_rel
    q_raw, k_raw, v_raw, sinks_dt, rel_raw = _SacSlidePreMmFn.apply(
        q_in,
        blk.q_proj.weight,
        blk.k_proj.weight,
        blk.v_proj.weight,
        blk.sink_proj.weight,
        blk.rel_linear.weight,
        fast_bwd,
    )
    kv_on = bool(getattr(M, "_KV_SCONV_ON", False) or getattr(M, "USE_KV_SCONV", False))
    kv_fn = getattr(M, "static_sconv_kv", None) if kv_on else None
    if kv_fn is not None:
        k_2d, v_2d = kv_fn(k_raw, v_raw, blk.k_sconv, blk.v_sconv, same1, same2, same3)
        k_conv = k_2d.view(N, KV, hd)
        v_conv = v_2d.view(N, KV, hd)
    else:
        k_conv = M.static_sconv(k_raw, blk.k_sconv, same1, same2, same3).view(N, KV, hd)
        v_conv = M.static_sconv(v_raw, blk.v_sconv, same1, same2, same3).view(N, KV, hd)
    sr38 = getattr(M, "sr38_qk_clip_norm", None) or sys.modules.get("sr38_qk_clip_norm")
    if sr38 is not None and callable(getattr(sr38, "is_enabled", None)) and sr38.is_enabled():
        q, k, v, rel_states = sr38.fused_qkv_rel_clip_norm(
            q_raw.view(N, H, hd), blk.q_scale, rel_raw.view(N, H, d_rel), blk.rel_scale,
            k_conv, v_conv, blk.qk_clip, blk.rel_clip, blk.eps,
        )
        return q, k, v, rel_states, sinks_dt.float()
    clips_fn = _SLIDE_PRE_CLIPS if _use_compiled_helper(q_raw) else _slide_pre_clips_eager
    return clips_fn(
        q_raw.view(N, H, hd),
        blk.q_scale.view(H, hd),
        k_conv,
        v_conv,
        sinks_dt,
        rel_raw.view(N, H, d_rel),
        blk.rel_scale.view(H, d_rel),
        blk.qk_clip,
        blk.rel_clip,
        blk.eps,
    )


def _sac_v2_impl_block(
    M,
    blk,
    hidden_states,
    normed_blocks,
    messages,
    meta,
    *,
    fast_bwd: bool,
    fast_slide_pre: bool,
    stat_key: str,
):
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    import inkling_ckpt as IC
    SAC_STATS[stat_key] += 1
    if messages is not None:
        return sac_full_block(M, blk, hidden_states, normed_blocks, messages, meta)

    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)

    sconv_res_fn = _get_g2_sconv_res(M)
    g2_requested = (
        getattr(M, "G2_EPILOGUE", False)
        and getattr(M, "G2_KERNEL", False)
        and sconv_res_fn is not None
        and (hidden_states.is_cuda or getattr(M, "G2_ALLOW_CPU", False))
        and dtype in (torch.bfloat16, torch.float32)
        and blk.post_attn_scale is not None
    )
    if g2_requested and _resolve_g2k_ops(M, hidden_states, blk.post_attn_scale, dtype) is None:
        return sac_full_block(M, blk, hidden_states, normed_blocks, messages, meta)

    if fast_slide_pre and blk.is_sliding:
        if fused:
            q_in = M._IAR2.block_attn_res_rms_norm(
                normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, dtype
            )
        else:
            h_in = hidden_states if blk.attn_res_query is None else M._BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            q_in = M.rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
        q, k, v, rel_states, sinks = _sac_slide_pre_v2(M, blk, q_in, same1, same2, same3, fast_bwd=fast_bwd)
    else:
        q, k, v, rel_states, sinks, q_in = IC._pre(M, blk, hidden_states, normed_blocks, messages, meta)

    attn_out = IC._attn(M, blk, q, k, v, rel_states, sinks, meta)
    return _sac_v2_post_and_mlp(
        M, blk, attn_out, q_in, hidden_states, normed_blocks, same1, same2, same3, dtype, fused, fast_bwd=fast_bwd
    )


def _sac_v2_post_and_mlp(
    M,
    blk,
    attn_out,
    q_in,
    hidden_states,
    normed_blocks,
    same1,
    same2,
    same3,
    dtype: torch.dtype,
    fused: bool,
    *,
    fast_bwd: bool,
):
    import inkling_ckpt as IC
    proj = _SacMmAttnPostV2Fn.apply(attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight, True, fast_bwd)

    if blk.is_block_boundary:
        normed_br = (
            M._IAR2.unweighted_rms_norm_bf16(hidden_states, blk.eps, dtype)
            if fused
            else M.unweighted_rms_norm_f32(hidden_states, blk.eps).to(dtype)
        )
        mlp_blocks = [*normed_blocks, normed_br]
        br_arg = None
    else:
        normed_br = None
        mlp_blocks = normed_blocks
        br_arg = hidden_states

    res_box: list = []
    d_out_box: list = []
    m_h, res_edge = _SacAttnTailMlpNormFn.apply(
        M,
        blk,
        proj,
        blk.post_attn_sconv,
        same1,
        same2,
        same3,
        blk.post_attn_scale,
        br_arg,
        blk.mlp_res_query,
        blk.post_attention_layernorm,
        dtype,
        fused,
        res_box,
        d_out_box,
        *mlp_blocks,
    )

    ks_cur = getattr(IC, "ACTIVE_KERNEL_SET", None)
    if ks_cur is None:
        ks_cur = str(getattr(M, "ACTIVE_KERNEL_SET", ""))
    is_legacy_ks = ks_cur in getattr(IC, "LEGACY_KERNEL_SETS", {"v2_base"})
    a6 = getattr(M, "_A6_MLP", None)
    fn_a6 = (
        (getattr(a6, "mlp_core_sac_mm", None) or getattr(a6, "mlp_core", None))
        if (a6 is not None and getattr(M, "USE_A6_MLP", True) and not is_legacy_ks)
        else None
    )
    if fn_a6 is not None:
        _fire_a9_pre_mlp_cb(blk.gate_proj.weight)
        mlp_out = fn_a6(
            m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight, blk.gate_cap, blk.up_cap
        )
    else:
        _fire_a9_pre_mlp_cb(blk.gate_proj.weight)
        mlp_out = _SacMmLinearSwigluV2Fn.apply(
            m_h,
            blk.gate_proj.weight,
            blk.up_proj.weight,
            blk.down_proj.weight,
            float(blk.gate_cap),
            float(blk.up_cap),
            True,
            fast_bwd,
        )

    out = _SacMlpTailV2Fn.apply(
        M,
        mlp_out,
        blk.post_mlp_sconv,
        same1,
        same2,
        same3,
        blk.post_mlp_scale,
        res_edge,
        dtype,
        res_box,
        d_out_box,
    )
    return out, normed_br


def sac_v2_exact_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Wave-5 (`sac_v2_exact`): `0.0`-ULP bit-identical fwd & bwd vs `sac_full`, `-3.05 GiB` peak HBM (`-4.50 GiB`
    transient FP32 `residual` + `+1.45 GiB` step-versioned BF16 weight cache) + `-110 GB/step` HBM traffic."""
    return _sac_v2_impl_block(
        M, blk, hidden_states, normed_blocks, messages, meta,
        fast_bwd=False, fast_slide_pre=False, stat_key="sac_v2_exact_visits",
    )


def sac_v2_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Wave-5 (`sac_v2`): `sac_v2_exact` + CUDA `torch.mm(..., out_dtype=fp32)` wgrads + in-place `addmm_` `d_h`
    (`0.0`-ULP forward, `-3.30 GiB` peak HBM vs `sac_full`, `-161 GB/step` HBM traffic, `-1,062` launches/step)."""
    return _sac_v2_impl_block(
        M, blk, hidden_states, normed_blocks, messages, meta,
        fast_bwd=True, fast_slide_pre=False, stat_key="sac_v2_visits",
    )


def sac_v2_pre_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Wave-5 (`sac_v2_pre`): `sac_v2` + `_SacSlidePreMmFn` cached BF16 QKVsinkRel + `out_dtype=fp32` wgrads + 4x
    in-place `addmm_` `dq_in` accumulation across all 15 sliding layers (`0.0`-ULP forward, `-3.1 GiB` peak HBM)."""
    return _sac_v2_impl_block(
        M, blk, hidden_states, normed_blocks, messages, meta,
        fast_bwd=True, fast_slide_pre=True, stat_key="sac_v2_pre_visits",
    )


def sac_full_attn_pre(M, blk, hidden_states, normed_blocks, messages, meta, mode: str = "sac_mm"):
    """Phase-2 A11 (`sr63_cuda_graphs._full_block_pre`) helper for full-attention layers (`L3, L9, L15`):
    runs uncheckpointed `IC._pre` under `sac_full`/`sac_mm_ns`/`sac_mm`/`mlp_only`/`direct` (zero QKV GEMM replay)
    and `_torch_ckpt` under `sac_post`/`fused_split`/`legacy_split`."""
    import inkling_ckpt as IC
    if mode == "legacy_split":
        if torch.is_grad_enabled():
            return _torch_ckpt(
                IC._pre_legacy, M, blk, hidden_states, normed_blocks, messages, meta, use_reentrant=False
            )
        return IC._pre_legacy(M, blk, hidden_states, normed_blocks, messages, meta)
    if torch.is_grad_enabled() and mode in ("sac_post", "fused_split"):
        return _torch_ckpt(
            IC._pre, M, blk, hidden_states, normed_blocks, messages, meta,
            use_reentrant=False, preserve_rng_state=False,
        )
    return IC._pre(M, blk, hidden_states, normed_blocks, messages, meta)


def sac_full_attn_post(
    M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, mode: str = "sac_mm"
):
    """Phase-2 A11 (`sr63_cuda_graphs._full_block_post`) helper for full-attention layers (`L3, L9, L15`)
    after dynamic varlen FA3 `_attn` ran between CUDAGraph Super-Segments."""
    import inkling_ckpt as IC
    if mode == "legacy_split":
        if torch.is_grad_enabled():
            return _torch_ckpt(
                IC._post_legacy, M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, use_reentrant=False
            )
        return IC._post_legacy(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta)
    if not torch.is_grad_enabled() or mode == "fused_split":
        if torch.is_grad_enabled() and mode == "fused_split":
            return _torch_ckpt(
                IC._post, M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta,
                use_reentrant=False, preserve_rng_state=False,
            )
        return IC._post(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta)
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)
    if mode in ("sac_v2_exact", "sac_v2", "sac_v2_pre") and messages is None:
        return _sac_v2_post_and_mlp(
            M,
            blk,
            attn_out,
            q_in,
            hidden_states,
            normed_blocks,
            same1,
            same2,
            same3,
            dtype,
            fused,
            fast_bwd=(mode != "sac_v2_exact"),
        )
    save_sc = mode in ("sac_full", "sac_mm_ns")
    residual, mlp_blocks, normed_br = _sac_attn_post_and_residual(
        M, blk, attn_out, q_in, hidden_states, normed_blocks, same1, same2, same3, dtype, fused, save_sc=save_sc
    )
    m_h = _sac_mlp_norm(M, blk, mlp_blocks, residual, messages, dtype, fused)
    if mode == "mlp_only":
        _fire_a9_pre_mlp_cb(blk.gate_proj.weight)
        m_f32 = _torch_ckpt(
            M._MLP_POST_NORMED,
            m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
            use_reentrant=False, preserve_rng_state=False,
        )
        return (residual + m_f32).to(dtype), normed_br
    out = _sac_mlp_sac_mm_exec(M, blk, m_h, residual, same1, same2, same3, dtype, save_sc=save_sc)
    return out, normed_br


def full_block_post_sac(
    M, blk, q, k, v, rel_states, sinks, q_in, hidden_states, normed_blocks, messages, meta, save_sc: bool = False
):
    """Phase-2 A10/A11 helper (`@sr-59` compatible): executes full-attention `_attn` + SAC post/MLP."""
    import inkling_ckpt as IC
    attn_out = IC._attn(M, blk, q, k, v, rel_states, sinks, meta)
    return sac_full_attn_post(
        M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta,
        mode=("sac_full" if save_sc else "sac_mm"),
    )


def sr63_full_block_post_sac(
    M,
    blk,
    attn_out,
    q_in,
    hidden_states,
    normed_blocks: list,
    meta: tuple,
    save_sc: bool = False,
    mode: str | None = None,
):
    """Drop-in replacement for `sr63_cuda_graphs._full_block_post` returning `(out, updated_normed_blocks)`."""
    eff_mode = mode if mode is not None else ("sac_full" if save_sc else "sac_mm")
    out, normed_br = sac_full_attn_post(
        M, blk, attn_out, q_in, hidden_states, normed_blocks, None, meta, mode=eff_mode
    )
    if normed_br is not None:
        normed_blocks = [*normed_blocks, normed_br]
    return out, normed_blocks


def install_a11_sr63_bridge(cg_mod=None) -> bool:
    """Zero-peer-edit bridge into `sr63_cuda_graphs`: routes `L3, L9, L15` (`_full_block_pre` / `_full_block_post`)
    through `sac_full_attn_pre` and `sr63_full_block_post_sac` whenever `inkling_ckpt` selects an A10 SAC mode."""
    if cg_mod is None:
        cg_mod = sys.modules.get("sr63_cuda_graphs")
    if cg_mod is None:
        return False
    if getattr(cg_mod, "_a10_sr63_bridged", False):
        return True
    orig_pre = getattr(cg_mod, "_full_block_pre", None)
    orig_post = getattr(cg_mod, "_full_block_post", None)
    if not (callable(orig_pre) and callable(orig_post)):
        return False

    _SAC_MODES = (
        "sac_full",
        "sac_v2_exact",
        "sac_v2",
        "sac_v2_pre",
        "sac_mm_ns",
        "sac_mm",
        "sac_mm_ckpt",
        "sac_post",
        "mlp_only",
        "sac_ctx",
    )

    def _bridged_full_block_pre(M_mod, blk, hidden_states, normed_blocks, meta, use_ckpt):
        if use_ckpt and torch.is_grad_enabled():
            import inkling_ckpt as IC
            plan = IC._resolve_plan(M_mod, blk, hidden_states, None)
            idx = int(getattr(blk, "layer_idx", -1))
            lmode = plan[idx] if 0 <= idx < len(plan) else "fused_split"
            if lmode in _SAC_MODES:
                IC.STATS["custom_visits"] += 1
                return sac_full_attn_pre(M_mod, blk, hidden_states, normed_blocks, None, meta, mode=lmode)
        return orig_pre(M_mod, blk, hidden_states, normed_blocks, meta, use_ckpt)

    def _bridged_full_block_post(M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, meta, use_ckpt):
        if use_ckpt and torch.is_grad_enabled():
            import inkling_ckpt as IC
            plan = IC._resolve_plan(M_mod, blk, hidden_states, None)
            idx = int(getattr(blk, "layer_idx", -1))
            lmode = plan[idx] if 0 <= idx < len(plan) else "fused_split"
            if lmode in _SAC_MODES:
                return sr63_full_block_post_sac(
                    M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, meta,
                    save_sc=(lmode in ("sac_full", "sac_mm_ns")), mode=lmode,
                )
        return orig_post(M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, meta, use_ckpt)

    cg_mod._a10_orig_full_block_pre = orig_pre
    cg_mod._a10_orig_full_block_post = orig_post
    cg_mod._full_block_pre = _bridged_full_block_pre
    cg_mod._full_block_post = _bridged_full_block_post
    cg_mod._a10_sr63_bridged = True
    return True


def sac_mm_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Zero-GEMM-replay layer with fused epilogue tails (`save_sc=False`, `0` `_torch_ckpt` overhead)."""
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    import inkling_ckpt as IC
    SAC_STATS["sac_mm_visits"] += 1
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)

    q, k, v, rel_states, sinks, q_in = IC._pre(M, blk, hidden_states, normed_blocks, messages, meta)
    attn_out = IC._attn(M, blk, q, k, v, rel_states, sinks, meta)
    residual, mlp_blocks, normed_br = _sac_attn_post_and_residual(
        M, blk, attn_out, q_in, hidden_states, normed_blocks, same1, same2, same3, dtype, fused, save_sc=False
    )
    m_h = _sac_mlp_norm(M, blk, mlp_blocks, residual, messages, dtype, fused)
    out = _sac_mlp_sac_mm_exec(M, blk, m_h, residual, same1, same2, same3, dtype, save_sc=False)
    return out, normed_br


def sac_mm_ckpt_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Wave-2 ablation mode (`_ckpt_sconv_and_scale` + unfused residual epilogues)."""
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    import inkling_ckpt as IC
    SAC_STATS["sac_mm_ckpt_visits"] += 1
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)

    q, k, v, rel_states, sinks, q_in = IC._pre(M, blk, hidden_states, normed_blocks, messages, meta)
    attn_out = IC._attn(M, blk, q, k, v, rel_states, sinks, meta)
    residual, mlp_blocks, normed_br = _sac_attn_post_and_residual(
        M,
        blk,
        attn_out,
        q_in,
        hidden_states,
        normed_blocks,
        same1,
        same2,
        same3,
        dtype,
        fused,
        save_sc=False,
        use_ckpt_epilogue=True,
    )
    m_h = _sac_mlp_norm(M, blk, mlp_blocks, residual, messages, dtype, fused)
    out = _sac_mlp_sac_mm_exec(
        M, blk, m_h, residual, same1, same2, same3, dtype, save_sc=False, use_ckpt_epilogue=True
    )
    return out, normed_br


def sac_post_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Checkpoints `_pre` (`805 MiB` saved for `6.85M` MACs/tok on sliding layers); `0` GEMM replay in `_post`!"""
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    import inkling_ckpt as IC
    SAC_STATS["sac_post_visits"] += 1
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)

    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        IC._pre, M, blk, hidden_states, normed_blocks, messages, meta,
        use_reentrant=False, preserve_rng_state=False,
    )
    attn_out = IC._attn(M, blk, q, k, v, rel_states, sinks, meta)
    residual, mlp_blocks, normed_br = _sac_attn_post_and_residual(
        M, blk, attn_out, q_in, hidden_states, normed_blocks, same1, same2, same3, dtype, fused, save_sc=False
    )
    m_h = _sac_mlp_norm(M, blk, mlp_blocks, residual, messages, dtype, fused)
    out = _sac_mlp_sac_mm_exec(M, blk, m_h, residual, same1, same2, same3, dtype, save_sc=False)
    return out, normed_br


def mlp_only_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """Uncheckpoints `_pre` + `_attn` + `_SacMmAttnPostFn` + `AttnRes`; checkpoints ONLY `_MLP_POST_NORMED`."""
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    import inkling_ckpt as IC
    SAC_STATS["mlp_only_visits"] += 1
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)

    q, k, v, rel_states, sinks, q_in = IC._pre(M, blk, hidden_states, normed_blocks, messages, meta)
    attn_out = IC._attn(M, blk, q, k, v, rel_states, sinks, meta)
    residual, mlp_blocks, normed_br = _sac_attn_post_and_residual(
        M, blk, attn_out, q_in, hidden_states, normed_blocks, same1, same2, same3, dtype, fused, save_sc=False
    )
    m_h = _sac_mlp_norm(M, blk, mlp_blocks, residual, messages, dtype, fused)
    _fire_a9_pre_mlp_cb(blk.gate_proj.weight)
    m_f32 = _torch_ckpt(
        M._MLP_POST_NORMED,
        m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
        use_reentrant=False, preserve_rng_state=False,
    )
    return (residual + m_f32).to(dtype), normed_br


_SAC_CTX_MM_OPS = {
    torch.ops.aten.mm.default,
    torch.ops.aten.addmm.default,
    torch.ops.aten.bmm.default,
}


def _sac_ctx_policy(ctx, op, *args, **kwargs):
    if op in _SAC_CTX_MM_OPS:
        return CheckpointPolicy.MUST_SAVE
    ns = getattr(getattr(op, "overloadpacket", None), "_qualified_op_name", "")
    if "sconv" in ns or "attnres" in ns:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _eager_mlp_normed_for_sac_ctx(
    M, m_h, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap: float, up_cap: float, pm_scale
):
    dt = m_h.dtype
    gate = F.linear(m_h, wg.to(dt)).float()
    up = F.linear(m_h, wu.to(dt)).float()
    act = (torch.tanh(gate / gate_cap) * gate_cap * torch.sigmoid(gate) * (torch.tanh(up / up_cap) * up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    res = M.static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


def sac_ctx_block(M, blk, hidden_states, normed_blocks, messages, meta):
    """PyTorch `create_selective_checkpoint_contexts` (`MUST_SAVE` on `aten.mm` + `sconv`) reference mode."""
    if not torch.is_grad_enabled():
        return blk(hidden_states, normed_blocks, messages, meta)
    import inkling_ckpt as IC
    SAC_STATS["sac_ctx_visits"] += 1
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)

    q, k, v, rel_states, sinks, q_in = IC._pre(M, blk, hidden_states, normed_blocks, messages, meta)
    attn_out = IC._attn(M, blk, q, k, v, rel_states, sinks, meta)
    residual, mlp_blocks, normed_br = _sac_attn_post_and_residual(
        M, blk, attn_out, q_in, hidden_states, normed_blocks, same1, same2, same3, dtype, fused, save_sc=False
    )
    m_h = _sac_mlp_norm(M, blk, mlp_blocks, residual, messages, dtype, fused)
    m_f32 = _torch_ckpt(
        _eager_mlp_normed_for_sac_ctx,
        M, m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
        use_reentrant=False,
        preserve_rng_state=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_sac_ctx_policy),
    )
    return (residual + m_f32).to(dtype), normed_br


# ------------------------------------------------------------------------------
# Calibrated Knapsack Planner (`sac_full` -> `sac_mm` -> `sac_post` -> `mlp_only` -> `fused_split`)
# ------------------------------------------------------------------------------
def _is_cudagraph_active(M) -> bool:
    """Detect active `sr63_cuda_graphs` (`GraphedTrunkEngine`) on checkpointed shapes (`1.2B`) so `sac_auto`
    accounts for the non-shared `torch.cuda.graph_pool_handle()` + static segment I/O surfaces (`~10.25–12.13 GiB`)."""
    sr63_active = getattr(M, "_SR63_GRAPHED_ACTIVE", None)
    if sr63_active is not None and not bool(sr63_active):
        return False
    ckpt_flag = getattr(M, "USE_CUDA_GRAPHS_CKPT", None)
    if ckpt_flag is not None and not bool(ckpt_flag):
        return False
    flag = getattr(M, "USE_CUDA_GRAPHS", None)
    if flag is not None:
        if not bool(flag):
            return False
    elif "sr63_cuda_graphs" not in sys.modules:
        return False
    cg_mod = sys.modules.get("sr63_cuda_graphs")
    if os.environ.get("NANOTB_CUDA_GRAPHS", "1") in ("0", "false", "False"):
        return False
    ckpt_default = "1" if getattr(cg_mod, "CUDA_GRAPHS_CKPT_DEFAULT", True) else "0"
    if os.environ.get("NANOTB_CUDA_GRAPHS_CKPT", ckpt_default) in ("0", "false", "False"):
        return False
    argv = sys.argv
    for idx in range(len(argv) - 1, -1, -1):
        arg = argv[idx]
        if arg == "--cuda_graphs_ckpt" and idx + 1 < len(argv):
            if argv[idx + 1] in ("0", "false", "False"):
                return False
            break
        if arg.startswith("--cuda_graphs_ckpt="):
            if arg.split("=", 1)[1] in ("0", "false", "False"):
                return False
            break
    for idx in range(len(argv) - 1, -1, -1):
        arg = argv[idx]
        if arg == "--cuda_graphs" and idx + 1 < len(argv):
            return argv[idx + 1] not in ("0", "false", "False")
        if arg.startswith("--cuda_graphs="):
            return arg.split("=", 1)[1] not in ("0", "false", "False")
    return True


def _has_sr63_zero_copy_inputs() -> bool:
    cg_mod = sys.modules.get("sr63_cuda_graphs")
    if cg_mod is None:
        return False
    if bool(getattr(cg_mod, "ZERO_COPY_SEG_INPUTS", False)):
        return True
    eng_cls = getattr(cg_mod, "GraphedTrunkEngine", None)
    inst_fn = getattr(eng_cls, "install", None)
    code = getattr(inst_fn, "__code__", None)
    return bool(code is not None and "next_seg_in" in getattr(code, "co_varnames", ()))


def _estimate_cudagraph_overhead_bytes(
    is_sliding: tuple[bool, ...], D: int, H: int, KV: int, hd: int, N: int, zero_copy_inputs: bool | None = None
) -> int:
    """Non-shared pool overhead when `sr63_cuda_graphs` captures `K + 1` Super-Segments into a private
    `graph_pool_handle()` alongside the default PyTorch caching allocator (`~10.25 GiB` on `v2`, `~12.13 GiB` on `v1`)."""
    if zero_copy_inputs is None:
        zero_copy_inputs = _has_sr63_zero_copy_inputs()
    K = sum(1 for sl in is_sliding if not sl)
    full_static_in = K * (3 + K) * N * D * 2
    static_in_default = (K * N * H * hd * 2) if zero_copy_inputs else full_static_in
    static_go_default = (K * (H * hd + 2 * KV * hd + 4 * D) + D) * N * 2
    mempool_io_pin = full_static_in + static_go_default
    pool_isolation_ws = 26 * N * D * 2
    return static_in_default + static_go_default + mempool_io_pin + pool_isolation_ws


def estimate_plan_peak_bytes(
    plan: tuple[str, ...],
    is_sliding: tuple[bool, ...],
    D: int,
    I: int,
    H: int,
    KV: int,
    hd: int,
    N: int,
    a6_saves_act: bool = False,
    a6_slab_bytes: int = 0,
    cg_overhead_bytes: int = 0,
    g2_no_y: bool = False,
) -> int:
    """Calibrated peak `max_memory_allocated` estimate anchored to live 8xH100 `1.2B` measurements
    (`nanotb/747`, `nanotb/758`, & Wave-3 `Job 9`: `legacy_split = 33.66 GiB`, `fused_split = 34.16 GiB`,
    `sac_mm = 64.46 GiB`, `full12_sac6 = 67.33 GiB`, `full16_sac2 = 68.33 GiB`, `sac_full = 68.83 GiB`):
      - `fused_split` (`18/18`): `~35.2 GiB`
      - `mlp_only` (`18/18`):    `~49.5 GiB`
      - `sac_post` (`18/18`):    `~57.0 GiB`
      - `sac12_post6`:           `~62.6 GiB`
      - `sac_mm` (`18/18`):      `~64.4 GiB`
      - `full12_sac6`:           `~67.4 GiB`
      - `full16_sac2`:           `~68.4 GiB`
      - `sac_full` (`18/18`):    `~68.95 GiB` (`~64.4 GiB` when `A4 G2_BWD2>=3` `store_y=False` is active!)
    """
    L = len(plan)
    p_approx = L * (D * (2 * H * hd + 2 * KV * hd + 3 * I)) + 2 * 32768 * D
    static_and_ws = int(17.3 * p_approx) + int(5.0 * (2 ** 30)) + int(a6_slab_bytes) + int(cg_overhead_bytes)
    split_bounds = L * N * (6 * D + 2 * H * hd + 4 * KV * hd + 32 * H + 16)
    ce_transient = max(2 << 30, int(1.2 * N * 4 * D))
    base = static_and_ws + split_bounds + ce_transient

    # Net extra bytes per token beyond `fused_split` boundary tensors (AOTAutograd min-cut measured):
    #   `_sliding_attn_pre` net over `q_in`: +281.6 MiB/layer (~4*D + 2*KV*hd)
    #   `_full_attn_pre` net over `q_in`:    +956.0 MiB/layer (~10*D + 20*KV*hd)
    bpt_pre_sl = 4 * D + 2 * KV * hd + 128
    bpt_pre_fl = 10 * D + 20 * KV * hd + 128
    bpt_sac_attn_and_res = 4 * D  # gate_raw_dt (2D) + proj (2D) + residual_f32 (4D) - attn_out/q_in overlap (4D)
    bpt_mlp_only = 2 * D          # m_h (2D)
    bpt_a6_act = (2 * I) if a6_saves_act else 0
    bpt_sac_mm_mlp = 2 * D + 4 * I + 2 * D + bpt_a6_act  # m_h (2D) + gate_dt (2I) + up_dt (2I) + mlp_out (2D) [+ act (2I)]
    bpt_save_sc = 0 if g2_no_y else (4 * D)  # pa_sc_out (2D) + pm_sc_out (2D) = +256 MiB/layer (0 B under A4 G2_BWD2>=3!)
    bpt_direct_mlp = 6 * D + 14 * I          # 3x FP32 [N, I] (12I) + act (2I) + m_h/out/sconv (6D)

    extra = 0
    for i, m in enumerate(plan):
        b_pre = bpt_pre_sl if is_sliding[i] else bpt_pre_fl
        if m in ("fused_split", "legacy_split"):
            continue
        elif m == "sac_post":
            extra += int(1.03 * N * (bpt_sac_attn_and_res + bpt_sac_mm_mlp))
        elif m == "mlp_only":
            extra += int(1.03 * N * (b_pre + bpt_sac_attn_and_res + bpt_mlp_only))
        elif m in ("sac_mm", "sac_mm_ckpt", "sac_ctx"):
            extra += int(1.03 * N * (b_pre + bpt_sac_attn_and_res + bpt_sac_mm_mlp))
        elif m in ("sac_full", "sac_mm_ns"):
            extra += int(1.03 * N * (b_pre + bpt_sac_attn_and_res + bpt_sac_mm_mlp + bpt_save_sc))
        elif m == "direct":
            extra += int(1.05 * N * (b_pre + 10 * D + bpt_direct_mlp))
    if L > 0:
        if plan[-1] in ("fused_split", "legacy_split", "mlp_only"):
            extra += int(1.04 * N * (4 * D + 12 * I))
        else:
            extra += int(1.04 * N * (4 * D + 10 * I))
    return base + extra


def build_hybrid_plan(
    L: int,
    is_sliding: tuple[bool, ...],
    base_mode: str,
    early_mode: str,
    k_early: int,
) -> tuple[str, ...]:
    """Assign `early_mode` to `k_early` earliest sliding layers ordered block-by-block in ascending
    `BlockAttnRes` depth (`NB = i // 3 + 1`, non-boundary before boundary within each 3-layer group),
    keeping top layers (`L12..L17`) and all full-attention layers (`L3, L9, L15`) on `base_mode` so top
    activations free immediately at backward entry and early `NB=1..3` sliding layers pay minimal replay traffic.
    """
    k = max(0, min(L, int(k_early)))
    is_bd = tuple((((i + 1) % 3 == 0) and (i < L - 1)) for i in range(L))
    early_sl = sorted(
        [i for i in range(max(0, L - 1)) if is_sliding[i]],
        key=lambda i: (i // 3, 1 if is_bd[i] else 0, i),
    )
    early_full = [i for i in range(max(0, L - 1)) if not is_sliding[i]]
    order = early_sl + early_full + ([L - 1] if L > 0 else [])
    early_set = frozenset(order[:k])
    return tuple(early_mode if i in early_set else base_mode for i in range(L))


def auto_select_sac_plan(
    L: int,
    is_sliding: tuple[bool, ...],
    D: int,
    I: int,
    H: int,
    KV: int,
    hd: int,
    N: int,
    budget_bytes: int,
    a6_saves_act: bool = False,
    a6_slab_bytes: int = 0,
    cg_overhead_bytes: int = 0,
    g2_no_y: bool = False,
) -> tuple[str, ...]:
    """Knapsack-ordered selector maximizing saved GEMM & `sconv` replay within `budget_bytes`:
    1. Try `0..L` early sliding layers on `sac_mm` and remaining top/full layers on `sac_full` (`save_sc=True`).
    2. Try `1..L` early sliding layers on `sac_post` (`0` MLP/`wo` GEMM replay on all `L` layers!).
    3. If still above budget (e.g. `micro=2, N=65,536`), step early sliding layers to `mlp_only`, then `fused_split`.
    """
    for k_sac in range(0, L + 1):
        cand = build_hybrid_plan(L, is_sliding, "sac_full", "sac_mm", k_sac)
        if estimate_plan_peak_bytes(cand, is_sliding, D, I, H, KV, hd, N, a6_saves_act, a6_slab_bytes, cg_overhead_bytes, g2_no_y) <= budget_bytes:
            return cand
    for k_post in range(1, L + 1):
        cand = build_hybrid_plan(L, is_sliding, "sac_mm", "sac_post", k_post)
        if estimate_plan_peak_bytes(cand, is_sliding, D, I, H, KV, hd, N, a6_saves_act, a6_slab_bytes, cg_overhead_bytes, g2_no_y) <= budget_bytes:
            return cand
    for k_mlp in range(1, L + 1):
        cand = build_hybrid_plan(L, is_sliding, "sac_post", "mlp_only", k_mlp)
        if estimate_plan_peak_bytes(cand, is_sliding, D, I, H, KV, hd, N, a6_saves_act, a6_slab_bytes, cg_overhead_bytes, g2_no_y) <= budget_bytes:
            return cand
    for k_sp in range(1, L + 1):
        cand = build_hybrid_plan(L, is_sliding, "mlp_only", "fused_split", k_sp)
        if estimate_plan_peak_bytes(cand, is_sliding, D, I, H, KV, hd, N, a6_saves_act, a6_slab_bytes, cg_overhead_bytes, g2_no_y) <= budget_bytes:
            return cand
    return ("fused_split",) * L


_SAC_PLAN_CACHE: dict = {}


def _sac_policy_fn(IC):
    def _policy(M, blk, hidden_states, messages, L: int, is_sl: tuple[bool, ...]) -> tuple[str, ...]:
        mode = IC.MODE
        n_passes = int(getattr(blk, "_a10_num_passes", 1))
        I, D = blk.gate_proj.weight.shape
        ks_cur = getattr(IC, "ACTIVE_KERNEL_SET", None)
        if ks_cur is None:
            ks_cur = str(getattr(M, "ACTIVE_KERNEL_SET", ""))
        is_legacy_ks = ks_cur in getattr(IC, "LEGACY_KERNEL_SETS", {"v2_base"})

        if mode == "legacy_split" or (mode in ("auto", "sac_auto") and is_legacy_ks):
            return ("legacy_split",) * L
        if mode == "fused_split":
            return ("fused_split",) * L
        if mode in ("off", "none", "k0"):
            return ("direct",) * L
        if mode.startswith("k") and mode[1:].isdigit():
            cset = IC.select_ckpt_layers(L, is_sl, int(mode[1:]))
            return tuple("fused_split" if i in cset else "direct" for i in range(L))
        if mode == "sac_mm_ns":
            return ("sac_full",) * L
        if mode in (
            "sac_full",
            "sac_v2_exact",
            "sac_v2",
            "sac_v2_pre",
            "sac_mm",
            "sac_mm_ckpt",
            "sac_post",
            "mlp_only",
            "sac_ctx",
        ):
            return (mode,) * L
        if mode.startswith("full") and "_sac" in mode:
            _lhs, _rhs = mode[4:].split("_sac", 1)
            if _lhs.isdigit() and _rhs.isdigit():
                return build_hybrid_plan(L, is_sl, "sac_full", "sac_mm", int(_rhs))
        if mode.startswith("sac_post") and mode[8:].isdigit():
            return build_hybrid_plan(L, is_sl, "sac_mm", "sac_post", int(mode[8:]))
        if mode.startswith("sac_mlp") and mode[7:].isdigit():
            return build_hybrid_plan(L, is_sl, "sac_mm", "mlp_only", int(mode[7:]))
        if mode.startswith("sac") and "_post" in mode:
            _lhs, _rhs = mode[3:].split("_post", 1)
            if _lhs.isdigit() and _rhs.isdigit():
                return build_hybrid_plan(L, is_sl, "sac_mm", "sac_post", int(_rhs))
        if mode.startswith("sac") and "_mlp" in mode:
            _lhs, _rhs = mode[3:].split("_mlp", 1)
            if _lhs.isdigit() and _rhs.isdigit():
                return build_hybrid_plan(L, is_sl, "sac_mm", "mlp_only", int(_rhs))
        if mode.startswith("dir") and "_sac" in mode:
            _lhs, _rhs = mode[3:].split("_sac", 1)
            if _lhs.isdigit() and _rhs.isdigit():
                n_dir = max(0, min(L, int(_lhs)))
                return tuple("direct" if i >= (L - n_dir) else "sac_mm" for i in range(L))

        # `mode in ("auto", "sac_auto")`:
        if not hidden_states.is_cuda:
            return ("sac_mm",) * L
        if n_passes > 1 or messages is not None:
            return ("sac_post",) * L
        a6 = getattr(M, "_A6_MLP", None)
        a6_active = bool(
            a6 is not None
            and (hasattr(a6, "mlp_core_sac_mm") or hasattr(a6, "mlp_core"))
            and getattr(M, "USE_A6_MLP", True)
            and not is_legacy_ks
        )
        a6_saves_act = bool(a6_active and not hasattr(a6, "mlp_core_sac_mm") and getattr(a6, "SAVES_ACT", True))
        a6_slab_bytes = (L * 3 * I * D * 2) if (a6_active and hasattr(a6, "refresh_model_mlp_cache")) else 0
        g2_no_y = bool(
            getattr(M, "G2_EPILOGUE", False)
            and getattr(M, "G2_KERNEL", False)
            and int(getattr(M, "G2_BWD2", 0)) >= 3
            and _get_g2_sconv_res(M) is not None
        )
        N = int(hidden_states.shape[0])
        H_blk, KV_blk, hd_blk = int(blk.H), int(blk.KV), int(blk.hd)
        cg_overhead_bytes = (
            _estimate_cudagraph_overhead_bytes(is_sl, D, H_blk, KV_blk, hd_blk, N)
            if _is_cudagraph_active(M)
            else 0
        )
        total_vram = IC._device_total_vram(hidden_states.device)
        key = (
            mode, IC.VRAM_UTIL_CAP, L, is_sl, D, I, H_blk, KV_blk, hd_blk,
            N, total_vram, a6_saves_act, a6_slab_bytes, cg_overhead_bytes, g2_no_y,
        )
        cached = _SAC_PLAN_CACHE.get(key)
        if cached is None:
            budget_bytes = int(IC.VRAM_UTIL_CAP * total_vram)
            cached = auto_select_sac_plan(
                L, is_sl, D, I, H_blk, KV_blk, hd_blk, N, budget_bytes,
                a6_saves_act, a6_slab_bytes, cg_overhead_bytes, g2_no_y,
            )
            _SAC_PLAN_CACHE[key] = cached
        return cached

    return _policy


def register_modes(register_fn, model_mod=None) -> None:
    """Part C (`sr59_ckpt_policy.try_autoload_part_b_modes`) 5-arg `(blk, h, nb, msg, meta)` registration hook."""
    if model_mod is None:
        import model as model_mod  # type: ignore
    try:
        import torch._dynamo as _dynamo
        _dynamo.config.recompile_limit = max(int(getattr(_dynamo.config, "recompile_limit", 8)), 64)
        if hasattr(_dynamo.config, "accumulated_recompile_limit"):
            _dynamo.config.accumulated_recompile_limit = max(
                int(getattr(_dynamo.config, "accumulated_recompile_limit", 64)), 256
            )
    except Exception:
        pass
    if torch.cuda.is_available():
        compile_sac_helpers()
    install_a11_sr63_bridge()
    register_fn("sac_full", lambda blk, h, nb, msg, meta, _M=model_mod: sac_full_block(_M, blk, h, nb, msg, meta))
    register_fn(
        "sac_v2_exact", lambda blk, h, nb, msg, meta, _M=model_mod: sac_v2_exact_block(_M, blk, h, nb, msg, meta)
    )
    register_fn("sac_v2", lambda blk, h, nb, msg, meta, _M=model_mod: sac_v2_block(_M, blk, h, nb, msg, meta))
    register_fn("sac_v2_pre", lambda blk, h, nb, msg, meta, _M=model_mod: sac_v2_pre_block(_M, blk, h, nb, msg, meta))
    register_fn("sac_mm_ns", lambda blk, h, nb, msg, meta, _M=model_mod: sac_full_block(_M, blk, h, nb, msg, meta))
    register_fn("sac_mm", lambda blk, h, nb, msg, meta, _M=model_mod: sac_mm_block(_M, blk, h, nb, msg, meta))
    register_fn(
        "sac_mm_ckpt", lambda blk, h, nb, msg, meta, _M=model_mod: sac_mm_ckpt_block(_M, blk, h, nb, msg, meta)
    )
    register_fn("sac_post", lambda blk, h, nb, msg, meta, _M=model_mod: sac_post_block(_M, blk, h, nb, msg, meta))
    register_fn("mlp_only", lambda blk, h, nb, msg, meta, _M=model_mod: mlp_only_block(_M, blk, h, nb, msg, meta))
    register_fn("sac_ctx", lambda blk, h, nb, msg, meta, _M=model_mod: sac_ctx_block(_M, blk, h, nb, msg, meta))


def install(inkling_ckpt_mod, compile_helpers: bool = True) -> None:
    """Register `"sac_full"`, `"sac_v2_exact"`, `"sac_v2"`, `"sac_v2_pre"`, `"sac_mm_ns"`, `"sac_mm"`, `"sac_mm_ckpt"`, `"sac_post"`, `"mlp_only"`, and `"sac_ctx"` into `inkling_ckpt`."""
    try:
        import torch._dynamo as _dynamo
        _dynamo.config.recompile_limit = max(int(getattr(_dynamo.config, "recompile_limit", 8)), 64)
        if hasattr(_dynamo.config, "accumulated_recompile_limit"):
            _dynamo.config.accumulated_recompile_limit = max(
                int(getattr(_dynamo.config, "accumulated_recompile_limit", 64)), 256
            )
    except Exception:
        pass
    if compile_helpers and torch.cuda.is_available():
        compile_sac_helpers()
    install_a11_sr63_bridge()
    inkling_ckpt_mod.register_layer_fn("sac_full", sac_full_block)
    inkling_ckpt_mod.register_layer_fn("sac_v2_exact", sac_v2_exact_block)
    inkling_ckpt_mod.register_layer_fn("sac_v2", sac_v2_block)
    inkling_ckpt_mod.register_layer_fn("sac_v2_pre", sac_v2_pre_block)
    inkling_ckpt_mod.register_layer_fn("sac_mm_ns", sac_full_block)
    inkling_ckpt_mod.register_layer_fn("sac_mm", sac_mm_block)
    inkling_ckpt_mod.register_layer_fn("sac_mm_ckpt", sac_mm_ckpt_block)
    inkling_ckpt_mod.register_layer_fn("sac_post", sac_post_block)
    inkling_ckpt_mod.register_layer_fn("mlp_only", mlp_only_block)
    inkling_ckpt_mod.register_layer_fn("sac_ctx", sac_ctx_block)
    inkling_ckpt_mod.set_policy_fn(_sac_policy_fn(inkling_ckpt_mod))
    cbs = getattr(inkling_ckpt_mod, "_CACHE_RESET_CBS", None)
    if isinstance(cbs, list):
        if _SAC_PLAN_CACHE.clear not in cbs:
            cbs.append(_SAC_PLAN_CACHE.clear)
        if clear_sac_weight_cache not in cbs:
            cbs.append(clear_sac_weight_cache)
    _SAC_PLAN_CACHE.clear()
    clear_sac_weight_cache()
