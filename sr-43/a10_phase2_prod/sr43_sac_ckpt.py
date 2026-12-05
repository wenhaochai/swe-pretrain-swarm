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

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint as _torch_ckpt,
    create_selective_checkpoint_contexts,
)

try:
    import inkling_static_sconv as _ISC
except ImportError:
    _ISC = None

USE_A6_MLP = os.environ.get("NANOTB_A10_USE_A6", "1").strip().lower() not in ("0", "false", "no", "off")

SAC_STATS = {
    "sac_full_visits": 0,
    "sac_mm_visits": 0,
    "sac_mm_ckpt_visits": 0,
    "sac_post_visits": 0,
    "mlp_only_visits": 0,
    "sac_ctx_visits": 0,
    "a6_mlp_core_visits": 0,
}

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
_COMPILED = False


def compile_sac_helpers(**kw) -> None:
    """Compile elementwise SAC helpers with TorchInductor on CUDA (matching `model.py:compile_blocks`)."""
    global _ATTN_GATE_FWD, _ATTN_GATE_BWD, _SWIGLU_FWD, _SWIGLU_BWD_ACT
    global _POST_ATTN_SCALE, _POST_ATTN_SCALE_ADD, _POST_MLP_TAIL
    global _SCONV_SCALE_BWD, _POST_ATTN_SCALE_ADD_BWD, _POST_MLP_TAIL_BWD, _COMPILED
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
    _COMPILED = True


def reset_sac_compiled_helpers() -> None:
    """Reset compiled Inductor SAC helpers between multi-shape ladder benchmark sweeps."""
    global _ATTN_GATE_FWD, _ATTN_GATE_BWD, _SWIGLU_FWD, _SWIGLU_BWD_ACT
    global _POST_ATTN_SCALE, _POST_ATTN_SCALE_ADD, _POST_MLP_TAIL
    global _SCONV_SCALE_BWD, _POST_ATTN_SCALE_ADD_BWD, _POST_MLP_TAIL_BWD, _COMPILED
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
    """Phase-2 `Area A9 Part B v7.1` (`sr27_comm_ag.py`) Layer-0 pre-MLP wait bridge.
    `eng._on_layer0_pre_mlp` disarms `wg._sr27_pre_mlp_cb = None` on its first line, so calling this helper
    before `sac_mm_linear_swiglu`, `M._A6_MLP.mlp_core`, or `_torch_ckpt(MLP)` is 100% idempotent (`0` overhead
    when `A9` is absent).
    """
    cb = getattr(wg, "_sr27_pre_mlp_cb", None)
    if cb is not None:
        cb()


def _get_active_a6_mlp(M, is_cuda: bool):
    """Return active `Area A6` (`sr39 + sr40 + sr41` `M._A6_MLP`) module if `mlp_core_sac_mm` / `mlp_core` is enabled."""
    if not USE_A6_MLP:
        return None
    if not bool(getattr(M, "USE_A6_MLP", True)):
        return None
    a6 = getattr(M, "_A6_MLP", None)
    if a6 is None or not (hasattr(a6, "mlp_core_sac_mm") or hasattr(a6, "mlp_core")):
        return None
    if not is_cuda and not bool(getattr(a6, "ALLOW_CPU", False)):
        return None
    if int(getattr(M, "A6_MODE", 3)) < 2:
        return None
    ic_mod = sys.modules.get("inkling_ckpt")
    kset = (
        getattr(ic_mod, "ACTIVE_KERNEL_SET", None)
        if (ic_mod is not None and getattr(ic_mod, "ACTIVE_KERNEL_SET", None) is not None)
        else getattr(M, "ACTIVE_KERNEL_SET", "gd_joint_opt")
    )
    leg_sets = getattr(ic_mod, "LEGACY_KERNEL_SETS", {"v2_base"}) if ic_mod is not None else {"v2_base"}
    if kset in leg_sets:
        return None
    if not bool(getattr(a6, "ENABLED", True)):
        return None
    return a6


def sac_mm_linear_swiglu(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    model_mod=None,
) -> torch.Tensor:
    _fire_a9_pre_mlp_cb(wg)
    if model_mod is not None and h.dtype == torch.bfloat16:
        a6_mod = _get_active_a6_mlp(model_mod, h.is_cuda)
        if a6_mod is not None:
            SAC_STATS["a6_mlp_core_visits"] += 1
            if hasattr(a6_mod, "mlp_core_sac_mm"):
                return a6_mod.mlp_core_sac_mm(h, wg, wu, wd, float(gate_cap), float(up_cap))
            return a6_mod.mlp_core(h, wg, wu, wd, float(gate_cap), float(up_cap))
    if not torch.is_grad_enabled():
        dt = h.dtype
        gate_dt = F.linear(h, wg.to(dt))
        up_dt = F.linear(h, wu.to(dt))
        fwd_fn = _SWIGLU_FWD if _use_compiled_helper(gate_dt) else _swiglu_fwd_eager
        act = fwd_fn(gate_dt, up_dt, float(gate_cap), float(up_cap))
        return F.linear(act, wd.to(dt))
    return _SacMmLinearSwigluFn.apply(h, wg, wu, wd, float(gate_cap), float(up_cap))


# ------------------------------------------------------------------------------
# Sub-block Post Helpers (`_sac_attn_post_residual` & `_sac_mlp_norm_and_post`)
# ------------------------------------------------------------------------------
def _get_g2_sconv_res(M):
    fn = getattr(M, "static_sconv_res", None)
    if fn is not None:
        return fn
    isc = getattr(M, "inkling_static_sconv", None)
    return getattr(isc, "static_sconv_res", None) if isc is not None else None


def _get_g2_sconv_scale(M):
    fn = getattr(M, "static_sconv_scale", None)
    if fn is not None:
        return fn
    isc = getattr(M, "inkling_static_sconv", None)
    return getattr(isc, "static_sconv_scale", None) if isc is not None else None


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
    if _ISC is not None and getattr(M, "static_sconv", None) is _ISC.static_sconv:
        dx, dw = _ISC.static_sconv_bwd_op(gy, x, w3, same1, same2, same3)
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
    mlp_out = sac_mm_linear_swiglu(
        m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight, blk.gate_cap, blk.up_cap, model_mod=M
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


def sac_full_attn_pre(M, blk, hidden_states, normed_blocks, messages, meta, mode: str = "sac_mm"):
    """Phase-2 A11 (`sr63_cuda_graphs._full_block_pre`) helper for full-attention layers (`L3, L9, L15`):
    runs uncheckpointed `IC._pre` under `sac_full`/`sac_mm_ns`/`sac_mm`/`mlp_only`/`direct` (zero QKV GEMM replay)
    and `_torch_ckpt(IC._pre)` / `_torch_ckpt(IC._pre_legacy)` under `sac_post`/`fused_split`/`legacy_split`."""
    import inkling_ckpt as IC
    pre_fn = IC._pre_legacy if mode == "legacy_split" else IC._pre
    if torch.is_grad_enabled() and mode in ("sac_post", "fused_split", "legacy_split"):
        return _torch_ckpt(
            pre_fn, M, blk, hidden_states, normed_blocks, messages, meta,
            use_reentrant=False, preserve_rng_state=False,
        )
    return pre_fn(M, blk, hidden_states, normed_blocks, messages, meta)


def sac_full_attn_post(
    M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, mode: str = "sac_mm"
):
    """Phase-2 A11 (`sr63_cuda_graphs._full_block_post`) helper for full-attention layers (`L3, L9, L15`)
    after dynamic varlen FA3 `_attn` ran between CUDAGraph Super-Segments."""
    import inkling_ckpt as IC
    if not torch.is_grad_enabled() or mode in ("fused_split", "legacy_split"):
        post_fn = IC._post_legacy if mode == "legacy_split" else IC._post
        if torch.is_grad_enabled() and mode in ("fused_split", "legacy_split"):
            return _torch_ckpt(
                post_fn, M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta,
                use_reentrant=False, preserve_rng_state=False,
            )
        return post_fn(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta)
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
    dtype = hidden_states.dtype
    fused = M._fused_ar(hidden_states)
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
    """Phase-2 A10/A11 helper (`@sr-59` & `@sr-28` compatible): executes full-attention `_attn` + SAC post/MLP."""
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
    """Exact `sr63_cuda_graphs._full_block_post` replacement (`@sr-59` `v10.3` `install_a11_sr63_bridge` compatible):
    takes precomputed `attn_out` from eager varlen attention and returns `(out, updated_normed_blocks)` with
    zero `_torch_ckpt` frames and zero GEMM replay inside `seg_mid` / `seg_last` `CUDAGraph` capture."""
    eff_mode = mode if mode is not None else ("sac_full" if save_sc else "sac_mm")
    out, normed_br = sac_full_attn_post(
        M, blk, attn_out, q_in, hidden_states, normed_blocks, None, meta, mode=eff_mode
    )
    if normed_br is not None:
        normed_blocks = [*normed_blocks, normed_br]
    return out, normed_blocks


def install_a11_sr63_bridge(cg_mod=None, *_extra) -> bool:
    """Zero-peer-edit bridge into `sr63_cuda_graphs`: routes `L3, L9, L15` (`_full_block_pre` / `_full_block_post`)
    through `sac_full_attn_pre` and `sr63_full_block_post_sac` whenever `inkling_ckpt` selects an A10 SAC mode."""
    if cg_mod is None or not (hasattr(cg_mod, "_full_block_pre") and hasattr(cg_mod, "_full_block_post")):
        cg_mod = sys.modules.get("sr63_cuda_graphs")
    if cg_mod is None:
        return False
    eng_cls = getattr(cg_mod, "GraphedTrunkEngine", None)
    if eng_cls is not None and not getattr(eng_cls, "_a10_sac_init_wrapped", False):
        orig_eng_init = eng_cls.__init__

        def _wrapped_eng_init(self, M_mod, model, *args, **kwargs):
            if hasattr(model, "c") and bool(model.c.get("checkpoint_loop", True)):
                M_mod._SR63_GRAPHED_ACTIVE = True
                _SAC_PLAN_CACHE.clear()
                ic_mod = sys.modules.get("inkling_ckpt")
                if ic_mod is not None and hasattr(ic_mod, "_PLAN_CACHE"):
                    ic_mod._PLAN_CACHE.clear()
            return orig_eng_init(self, M_mod, model, *args, **kwargs)

        eng_cls.__init__ = _wrapped_eng_init
        eng_cls._a10_sac_init_wrapped = True
    if getattr(cg_mod, "_a10_sr63_bridged", False):
        return True
    orig_pre = getattr(cg_mod, "_full_block_pre", None)
    orig_post = getattr(cg_mod, "_full_block_post", None)
    if not (callable(orig_pre) and callable(orig_post)):
        return False
    # `@sr-63 v2.1+` (`efb706432`) natively dispatches `sac_full_attn_pre` / `sac_full_attn_post`.
    if (
        "sr43_sac_ckpt" in getattr(getattr(orig_pre, "__code__", None), "co_consts", ())
        and "sr43_sac_ckpt" in getattr(getattr(orig_post, "__code__", None), "co_consts", ())
    ):
        cg_mod._a10_sr63_bridged = True
        return True

    _SAC_MODES = ("sac_full", "sac_mm_ns", "sac_mm", "sac_mm_ckpt", "sac_post", "mlp_only", "sac_ctx")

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
    _fire_a9_pre_mlp_cb(blk.gate_proj.weight)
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
def _detect_phase2_mem_flags(M, is_cuda: bool) -> tuple[bool, bool, bool]:
    """Rank-deterministic Phase-2 module HBM flags `(a6_slab, a6_saves_act, a9_comm)`.
    Computed strictly from rank-identical module attributes / `sys.modules` — NEVER per-rank `memory_allocated`,
    guaranteeing identical per-layer plans across all 8 DDP ranks.
    """
    a6_mod = _get_active_a6_mlp(M, is_cuda)
    a6_slab = False
    a6_saves_act = False
    if a6_mod is not None:
        a6_slab = not bool(getattr(a6_mod, "SHARES_A9_SLAB", False))
        # When `mlp_core_sac_mm` (`save_act=False`, `@sr-41@dc7dae45b`) is present, `_sac_mlp_sac_mm_exec`
        # saves only `(h_2d, gu)` = `840 MiB/layer` (`+0 B` extra saved HBM) even if `SAVES_ACT=True` for `act_ckpt=0`.
        a6_saves_act = (not hasattr(a6_mod, "mlp_core_sac_mm")) and bool(getattr(a6_mod, "SAVES_ACT", True))
    rs_mod = sys.modules.get("sr54_comm_rs")
    a9_comm = (
        (rs_mod is not None and bool(getattr(rs_mod, "ENABLED", True)))
        or isinstance(getattr(M, "_sr27_mlp_hook_state", None), list)
    )
    return a6_slab, a6_saves_act, a9_comm


def _is_cudagraph_active(M) -> bool:
    """Detect active `sr63_cuda_graphs` (`GraphedTrunkEngine`) so `sac_auto` accounts for the non-shared
    `torch.cuda.graph_pool_handle()` + static segment I/O surfaces (`~10.63 GiB` on `sr63 v2`, `~12.13 GiB` on `v1`)."""
    ckpt_flag = getattr(M, "USE_CUDA_GRAPHS_CKPT", None)
    if ckpt_flag is not None and not bool(ckpt_flag):
        return False
    sr63_flag = getattr(M, "_SR63_GRAPHED_ACTIVE", None)
    if sr63_flag is not None:
        return bool(sr63_flag)
    flag = getattr(M, "USE_CUDA_GRAPHS", None)
    if flag is not None:
        return bool(flag)
    if "sr63_cuda_graphs" not in sys.modules:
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
        if arg in ("--cuda_graphs", "--cuda_graphs_ckpt") and idx + 1 < len(argv):
            if argv[idx + 1] in ("0", "false", "False"):
                return False
        elif arg.startswith("--cuda_graphs=") or arg.startswith("--cuda_graphs_ckpt="):
            if arg.split("=", 1)[1] in ("0", "false", "False"):
                return False
    return True


def _has_sr63_zero_copy_inputs() -> bool:
    cg_mod = sys.modules.get("sr63_cuda_graphs")
    if cg_mod is None:
        return False
    if bool(getattr(cg_mod, "ZERO_COPY_SEG_INPUTS", False)):
        return True
    eng_cls = getattr(cg_mod, "GraphedTrunkEngine", None)
    for fn_name, var_name in (("capture", "captured_all_nbs"), ("install", "next_seg_in")):
        fn = getattr(eng_cls, fn_name, None) if eng_cls is not None else None
        code = getattr(fn, "__code__", None)
        if code is not None and var_name in getattr(code, "co_varnames", ()):
            return True
    return False


def _estimate_cudagraph_overhead_bytes(
    is_sliding: tuple[bool, ...],
    D: int,
    H: int,
    KV: int,
    hd: int,
    N: int,
    zero_copy_inputs: bool | None = None,
) -> int:
    """Non-shared pool overhead when `sr63_cuda_graphs` captures `K + 1` Super-Segments into a private
    `graph_pool_handle()` alongside the default PyTorch caching allocator:
      - `sr63 v2/v2.1` (`4e77c6093` / `efb706432`, zero-copy inter-segment `static_inputs` sharing): `~10.63 GiB` at `1.2B`.
      - `sr63 v1` (`069f389bf`, cloned `static_inputs`): `~12.13 GiB` at `1.2B` (`16x sac_post + 2x mlp_only`)."""
    if zero_copy_inputs is None:
        zero_copy_inputs = _has_sr63_zero_copy_inputs()
    K = sum(1 for sl in is_sliding if not sl)
    static_in_default = (K * N * H * hd * 2) if zero_copy_inputs else (K * (3 + K) * N * D * 2)
    static_go_default = (K * (H * hd + 2 * KV * hd + 4 * D) + D) * N * 2
    mempool_io_pin = (
        (2 * K * (H * hd + KV * hd + 4 * D) + 2 * D) * N * 2
        if zero_copy_inputs
        else (static_in_default + static_go_default)
    )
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
    a6_slab: bool = False,
    a9_comm: bool = False,
) -> int:
    """Calibrated peak `max_memory_allocated` estimate anchored to live 8xH100 `1.2B` measurements
    (`nanotb/747`, `nanotb/758`, & Wave-3 `Job 9`: `legacy_split = 33.66 GiB`, `fused_split = 34.16 GiB`,
    `sac_mm = 64.46 GiB`, `full12_sac6 = 67.33 GiB`, `full16_sac2 = 68.33 GiB`, `sac_full = 68.83 GiB`):
      - `fused_split` (`18/18`): `~35.2 GiB`
      - `mlp_only` (`18/18`):    `~49.5 GiB`
      - `sac_post` (`18/18`):    `~57.0 GiB`
      - `sac12_post6`:           `~62.6 GiB`
      - `sac_mm` (`18/18`):      `~64.3 GiB`
      - `full12_sac6`:           `~67.4 GiB`
      - `full14_sac4`:           `~67.9 GiB`
      - `sac_full` (`18/18`):    `~69.0 GiB` (`~64.3 GiB` when `A4 G2_BWD2>=3` `store_y=False` is active!)
    Accounts for Phase-2 `A6` packed slab (`+1.17 GiB`), `A9` RS/AG headroom (`+0.35 GiB`), and `A11`
    `GraphedTrunkEngine` non-shared `graph_pool_handle()` + static segment I/O surfaces (`+10.63–12.13 GiB` at `1.2B`).
    """
    L = len(plan)
    p_approx = L * (D * (2 * H * hd + 2 * KV * hd + 3 * I)) + 2 * 32768 * D
    static_and_ws = int(17.3 * p_approx) + int(5.0 * (2 ** 30)) + int(cg_overhead_bytes)
    if a6_slab_bytes > 0:
        static_and_ws += int(a6_slab_bytes)
    elif a6_slab:
        static_and_ws += L * 3 * I * D * 2
    if a9_comm:
        static_and_ws += int(0.35 * (2 ** 30))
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
    bpt_save_sc = 0 if g2_no_y else (4 * D)              # pa_sc_out (2D) + pm_sc_out (2D) = +256 MiB/layer (0 B under A4 G2_BWD2>=3!)
    bpt_direct_mlp = 6 * D + 14 * I                      # 3x FP32 [N, I] (12I) + act (2I) + m_h/out/sconv (6D)

    extra = 0
    for i, m in enumerate(plan):
        b_pre = bpt_pre_sl if is_sliding[i] else bpt_pre_fl
        if m in ("fused_split", "legacy_split"):
            continue
        elif m == "sac_post":
            extra += int(1.03 * N * (bpt_sac_attn_and_res + bpt_sac_mm_mlp))
        elif m == "mlp_only":
            extra += int(1.03 * N * (b_pre + bpt_sac_attn_and_res + bpt_mlp_only))
        elif m in ("sac_mm", "sac_mm_ckpt"):
            extra += int(1.03 * N * (b_pre + bpt_sac_attn_and_res + bpt_sac_mm_mlp))
        elif m == "sac_ctx":
            extra += int(1.03 * N * (b_pre + bpt_sac_attn_and_res + (2 * D + 4 * I + 2 * D)))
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
    a6_slab: bool = False,
    a9_comm: bool = False,
) -> tuple[str, ...]:
    """Knapsack-ordered selector maximizing saved GEMM & `sconv` replay within `budget_bytes`:
    1. Try `0..L` early sliding layers on `sac_mm` and remaining top/full layers on `sac_full` (`save_sc=True`).
    2. Try `1..L` early sliding layers on `sac_post` (`0` MLP/`wo` GEMM replay on all `L` layers!).
    3. If still above budget (e.g. `micro=2, N=65,536` or `CUDAGraph` `+12.1 GiB` pool), step early sliding layers
       to `mlp_only`, then `fused_split`.
    """
    for k_sac in range(0, L + 1):
        cand = build_hybrid_plan(L, is_sliding, "sac_full", "sac_mm", k_sac)
        if estimate_plan_peak_bytes(
            cand, is_sliding, D, I, H, KV, hd, N, a6_saves_act, a6_slab_bytes, cg_overhead_bytes, g2_no_y, a6_slab, a9_comm
        ) <= budget_bytes:
            return cand
    for k_post in range(1, L + 1):
        cand = build_hybrid_plan(L, is_sliding, "sac_mm", "sac_post", k_post)
        if estimate_plan_peak_bytes(
            cand, is_sliding, D, I, H, KV, hd, N, a6_saves_act, a6_slab_bytes, cg_overhead_bytes, g2_no_y, a6_slab, a9_comm
        ) <= budget_bytes:
            return cand
    for k_mlp in range(1, L + 1):
        cand = build_hybrid_plan(L, is_sliding, "sac_post", "mlp_only", k_mlp)
        if estimate_plan_peak_bytes(
            cand, is_sliding, D, I, H, KV, hd, N, a6_saves_act, a6_slab_bytes, cg_overhead_bytes, g2_no_y, a6_slab, a9_comm
        ) <= budget_bytes:
            return cand
    for k_sp in range(1, L + 1):
        cand = build_hybrid_plan(L, is_sliding, "mlp_only", "fused_split", k_sp)
        if estimate_plan_peak_bytes(
            cand, is_sliding, D, I, H, KV, hd, N, a6_saves_act, a6_slab_bytes, cg_overhead_bytes, g2_no_y, a6_slab, a9_comm
        ) <= budget_bytes:
            return cand
    return ("fused_split",) * L


_SAC_PLAN_CACHE: dict = {}


def _sac_policy_fn(IC):
    def _policy(M, blk, hidden_states, messages, L: int, is_sl: tuple[bool, ...]) -> tuple[str, ...]:
        mode = IC.MODE
        n_passes = int(getattr(blk, "_a10_num_passes", 1))
        I, D = blk.gate_proj.weight.shape
        kset = (
            getattr(IC, "ACTIVE_KERNEL_SET", None)
            if getattr(IC, "ACTIVE_KERNEL_SET", None) is not None
            else getattr(M, "ACTIVE_KERNEL_SET", "")
        )
        leg_sets = getattr(IC, "LEGACY_KERNEL_SETS", {"v2_base"})

        if mode == "legacy_split" or (mode in ("auto", "sac_auto") and kset in leg_sets):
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
        if mode in ("sac_full", "sac_mm", "sac_mm_ckpt", "sac_post", "mlp_only", "sac_ctx"):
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
        N = int(hidden_states.shape[0])
        H_blk, KV_blk, hd_blk = int(blk.H), int(blk.KV), int(blk.hd)
        total_vram = IC._device_total_vram(hidden_states.device)
        a6_slab, a6_saves_act, a9_comm = _detect_phase2_mem_flags(M, True)
        g2_no_y = bool(
            getattr(M, "G2_EPILOGUE", False)
            and getattr(M, "G2_KERNEL", False)
            and int(getattr(M, "G2_BWD2", 0)) >= 3
            and _get_g2_sconv_res(M) is not None
        )
        cg_overhead_bytes = (
            _estimate_cudagraph_overhead_bytes(is_sl, D, H_blk, KV_blk, hd_blk, N)
            if _is_cudagraph_active(M)
            else 0
        )
        key = (
            mode, IC.VRAM_UTIL_CAP, L, is_sl, D, I, H_blk, KV_blk, hd_blk, N, total_vram,
            a6_slab, a6_saves_act, a9_comm, cg_overhead_bytes, g2_no_y,
        )
        cached = _SAC_PLAN_CACHE.get(key)
        if cached is None:
            budget_bytes = int(IC.VRAM_UTIL_CAP * total_vram)
            cached = auto_select_sac_plan(
                L, is_sl, D, I, H_blk, KV_blk, hd_blk, N, budget_bytes,
                a6_slab=a6_slab, a6_saves_act=a6_saves_act, a9_comm=a9_comm,
                cg_overhead_bytes=cg_overhead_bytes, g2_no_y=g2_no_y,
            )
            _SAC_PLAN_CACHE[key] = cached
        return cached

    return _policy


def _bump_dynamo_limits() -> None:
    try:
        import torch._dynamo as _dynamo
        _dynamo.config.recompile_limit = max(int(getattr(_dynamo.config, "recompile_limit", 8)), 64)
        if hasattr(_dynamo.config, "accumulated_recompile_limit"):
            _dynamo.config.accumulated_recompile_limit = max(
                int(getattr(_dynamo.config, "accumulated_recompile_limit", 64)), 256
            )
        if hasattr(_dynamo.config, "cache_size_limit"):
            _dynamo.config.cache_size_limit = max(int(getattr(_dynamo.config, "cache_size_limit", 8)), 128)
        if hasattr(_dynamo.config, "accumulated_cache_size_limit"):
            _dynamo.config.accumulated_cache_size_limit = max(
                int(getattr(_dynamo.config, "accumulated_cache_size_limit", 64)), 1024
            )
    except Exception:
        pass


def register_modes(register_fn, model_mod=None) -> None:
    """Part C (`sr59_ckpt_policy.try_autoload_part_b_modes`) 5-arg `(blk, h, nb, msg, meta)` registration hook."""
    if model_mod is None:
        import model as model_mod  # type: ignore
    _bump_dynamo_limits()
    if torch.cuda.is_available():
        compile_sac_helpers()
    install_a11_sr63_bridge()
    register_fn("sac_full", lambda blk, h, nb, msg, meta, _M=model_mod: sac_full_block(_M, blk, h, nb, msg, meta))
    register_fn("sac_mm_ns", lambda blk, h, nb, msg, meta, _M=model_mod: sac_full_block(_M, blk, h, nb, msg, meta))
    register_fn("sac_mm", lambda blk, h, nb, msg, meta, _M=model_mod: sac_mm_block(_M, blk, h, nb, msg, meta))
    register_fn(
        "sac_mm_ckpt", lambda blk, h, nb, msg, meta, _M=model_mod: sac_mm_ckpt_block(_M, blk, h, nb, msg, meta)
    )
    register_fn("sac_post", lambda blk, h, nb, msg, meta, _M=model_mod: sac_post_block(_M, blk, h, nb, msg, meta))
    register_fn("mlp_only", lambda blk, h, nb, msg, meta, _M=model_mod: mlp_only_block(_M, blk, h, nb, msg, meta))
    register_fn("sac_ctx", lambda blk, h, nb, msg, meta, _M=model_mod: sac_ctx_block(_M, blk, h, nb, msg, meta))


def install(inkling_ckpt_mod, compile_helpers: bool = True) -> None:
    """Register `"sac_full"`, `"sac_mm_ns"`, `"sac_mm"`, `"sac_mm_ckpt"`, `"sac_post"`, `"mlp_only"`, and `"sac_ctx"` into `inkling_ckpt`."""
    _bump_dynamo_limits()
    if compile_helpers and torch.cuda.is_available():
        compile_sac_helpers()
    install_a11_sr63_bridge()
    reset_cbs = getattr(inkling_ckpt_mod, "_CACHE_RESET_CBS", None)
    if isinstance(reset_cbs, list) and _SAC_PLAN_CACHE.clear not in reset_cbs:
        reset_cbs.append(_SAC_PLAN_CACHE.clear)
    inkling_ckpt_mod.register_layer_fn("sac_full", sac_full_block)
    inkling_ckpt_mod.register_layer_fn(
        "sac_mm_ns",
        lambda M, blk, h, nb, msg, meta, _ic=inkling_ckpt_mod: _ic.LAYER_FNS["sac_full"](M, blk, h, nb, msg, meta),
    )
    inkling_ckpt_mod.register_layer_fn("sac_mm", sac_mm_block)
    inkling_ckpt_mod.register_layer_fn("sac_mm_ckpt", sac_mm_ckpt_block)
    inkling_ckpt_mod.register_layer_fn("sac_post", sac_post_block)
    inkling_ckpt_mod.register_layer_fn("mlp_only", mlp_only_block)
    inkling_ckpt_mod.register_layer_fn("sac_ctx", sac_ctx_block)
    inkling_ckpt_mod.set_policy_fn(_sac_policy_fn(inkling_ckpt_mod))
    _SAC_PLAN_CACHE.clear()
