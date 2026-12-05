"""Area A6 (Part C, sr-41): Packed-WeightMLP + Vectorized SM90 softcap_swiglu.

Exact-math acceleration of the Inkling 2 Mini gated-softcap MLP core between
normed hidden states ``h [..., D]`` and pre-``static_sconv`` output ``out [..., D]``:

    gate = F.linear(h, wg.to(dt)).float()
    up   = F.linear(h, wu.to(dt)).float()
    act  = (softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out  = F.linear(act, wd.to(dt))

Key exact-math optimizations (zero FP8, zero TF32 where FP32 was used, zero
polynomial approximation, unchanged ``state_dict()`` keys, ``inference_mode`` safe):
  1. Single-launch per-step BF16 weight cache (``refresh_model_mlp_cache``):
     packs all ``L`` layers' ``(wg, wu) -> w_gu_bf16 [2*I, D]`` and ``wd -> wd_bf16 [D, I]``
     once per optimizer step via ``torch._foreach_copy_``, eliminating redundant
     FP32->BF16 weight casts across microbatches, ``1.2B`` split-checkpoint replays,
     and multi-window ``torch.inference_mode()`` Dev scoring.
  2. CuBLAS ``2 -> 1`` packed ``(gate, up)`` contractions:
     - Forward / replay: ``gu = h @ w_gu.T`` (1 GEMM reading ``h`` once; aligns ``1.2B``
       ``I=5696`` to ``2*I=11392 = 89*128``).
     - Backward ``dgrad``: ``dh = d_gu @ w_gu`` (1 GEMM instead of 2 + ``[N, D]`` ``add``).
     - Backward ``wgrad``: ``dw_gu = (d_gu.T @ h).to(wg.dtype)`` (1 GEMM reading ``h``
       once + 1 cast instead of 2 GEMMs + 2 casts).
  3. Standalone 128-bit vectorized SM90 Triton ``softcap_swiglu`` forward & backward
     kernels (``ld.global.v4.b32`` / ``st.global.v4.b32``, ``38-40`` regs, ``0 B`` spill
     across all 4 ladder shapes ``I in {576, 2688, 3328, 5696}``).
  4. Disjoint plug-in hooks for Area A6 Part A (``@sr-39`` ``sr39_mlp_fwd_gl``) and
     Part B (``@sr-40`` ``sr40_mlp_bwd_gl``).
"""

from __future__ import annotations

import contextlib
import os
import sys
import weakref
from typing import Callable, Optional

import torch
import torch.nn.functional as F

TRITON_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
ALLOW_ATOMIC_FP32_WGRAD = (
    os.environ.get("SR41_ALLOW_ATOMIC_FP32_WGRAD") == "1"
    or os.environ.get("SR40_ALLOW_ATOMIC_FP32_WGRAD") == "1"
)
SAVES_ACT: bool = os.environ.get("SR41_SAVE_ACT", "1") != "0"
USE_SLAB: bool = os.environ.get("NANOTB_A6_USE_SLAB", "1") != "0"


def set_saves_act(enabled: bool) -> None:
    """Toggle default ``save_act`` for ``mlp_core`` (``False`` saves `-6.26 GiB` across 18 layers at `1.2B`)."""
    global SAVES_ACT
    SAVES_ACT = bool(enabled)


def set_use_slab(enabled: bool, model=None) -> None:
    """Toggle persistent step-cached `[2*I, D] + [D, I]` BF16 weight slab (`1.17 GiB` at `1.2B`).
    Setting ``False`` drops persistent slab HBM to `+0.00 GiB` (transient per-layer `66.8 MiB` BF16 pack)."""
    global USE_SLAB
    USE_SLAB = bool(enabled)
    if not USE_SLAB and model is not None:
        clear_model_mlp_cache(model)

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    libdevice = None
    _HAS_TRITON = False


# ==============================================================================
# 1. Plug-In Hooks for Area A6 Part A (@sr-39) & Part B (@sr-40)
# ==============================================================================
_FWD_BACKEND: Optional[Callable] = None
_FWD_HAS_SAVE_GU_KW: bool = False
_FWD_HAS_W_GU_KW: bool = False
_BWD_BACKEND: Optional[Callable] = None
_BWD_AND_ACT_BACKEND: Optional[Callable] = None
_WGRAD_BACKEND: Optional[Callable] = None
_WGRAD_BACKEND_NARGS: int = 6
_TEST_EXT_ON_CPU: bool = os.environ.get("A6_TEST_EXT_ON_CPU", "0") == "1"


def _unpack_backend_arg(args: tuple) -> Optional[Callable]:
    if not args:
        return None
    return args[-1]


def register_fwd_backend(*args) -> None:
    """Register Part A (@sr-39) fused forward backend (accepts ``(fn,)`` or ``(name, fn)``)."""
    global _FWD_BACKEND, _FWD_HAS_SAVE_GU_KW, _FWD_HAS_W_GU_KW
    fn = _unpack_backend_arg(args)
    _FWD_BACKEND = fn
    _FWD_HAS_SAVE_GU_KW = False
    _FWD_HAS_W_GU_KW = False
    if fn is not None:
        import inspect

        try:
            params = inspect.signature(fn).parameters
            _FWD_HAS_SAVE_GU_KW = (
                "save_gu" in params
                and params["save_gu"].kind == inspect.Parameter.KEYWORD_ONLY
            )
            _FWD_HAS_W_GU_KW = "w_gu_bf16" in params
        except (TypeError, ValueError):
            pass


def register_bwd_backend(*args) -> None:
    """Register Part B (@sr-40) fused dact+swiglu_bwd backend (accepts ``(fn,)`` or ``(name, fn)``):
    ``fn(dout_2d, wd_dt, gu, gate_cap, up_cap) -> d_gu | (d_gu, act)``."""
    global _BWD_BACKEND, _BWD_AND_ACT_BACKEND
    fn = _unpack_backend_arg(args)
    _BWD_BACKEND = fn
    if fn is None:
        _BWD_AND_ACT_BACKEND = None


def register_bwd_and_act_backend(*args) -> None:
    """Register Part B (@sr-40) single-pass ``(d_gu, act)`` SAC backward backend:
    ``fn(dout_2d, wd_dt, gu, gate_cap, up_cap) -> (d_gu, act)``."""
    global _BWD_AND_ACT_BACKEND
    _BWD_AND_ACT_BACKEND = _unpack_backend_arg(args)


def register_wgrad_backend(*args) -> None:
    """Register Part B (@sr-40) fused FP32 wgrad backend (accepts ``(fn,)`` or ``(name, fn)``):
    ``fn(dout_2d, act, d_gu, h_2d[, wg_dtype, wd_dtype]) -> (dwg, dwu, dwd)``."""
    global _WGRAD_BACKEND, _WGRAD_BACKEND_NARGS
    fn = _unpack_backend_arg(args)
    _WGRAD_BACKEND = fn
    if fn is not None:
        import inspect

        try:
            params = [
                p
                for p in inspect.signature(fn).parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            _WGRAD_BACKEND_NARGS = len(params)
        except (TypeError, ValueError):
            _WGRAD_BACKEND_NARGS = 4


# ==============================================================================
# 2. Step-Cached Packed BF16 MLP Weights (Zero state_dict / Optimizer Changes)
# ==============================================================================
# Maps (wg_ptr, wu_ptr, wd_ptr, device_index) -> (w_gu_bf16, wd_bf16, wg_v, wu_v, wd_v)
_PTR_TO_PACKED: dict[tuple[int, int, int, int], tuple[torch.Tensor, torch.Tensor, int, int, int]] = {}


def _safe_ver(t: torch.Tensor) -> int:
    return -1 if t.is_inference() else int(t._version)


def _evict_ptr_keys(keys: list[tuple[int, int, int, int]]) -> None:
    for k in keys:
        _PTR_TO_PACKED.pop(k, None)


@torch.no_grad()
def refresh_model_mlp_cache(model) -> None:
    """Pack all ``L`` layers' ``(wg, wu, wd)`` into contiguous BF16 slabs in ONE
    ``torch._foreach_copy_`` launch whenever weights were initialized, loaded, or stepped.

    Invalidation tracks:
      - ``model._ws_dirty`` (set on ``__init__``, ``init_weights``, ``load_state_dict``,
        ``mark_weights_dirty``, ``sync_fp32_to_model``);
      - ``_safe_ver(model.norm)`` (incremented by ``AdamW.step()`` inside every
        ``ShardedInklingMuonH.step()`` even when ``muon_params`` copy into ``p.data``);
      - every layer's ``(wg, wu, wd)`` ``(data_ptr, _safe_ver)`` (catches ``assign=True``
        loads, ``.to(device)``, and direct parameter edits).
    """
    layers = getattr(model, "layers", None)
    if not layers or len(layers) == 0:
        return
    if not USE_SLAB:
        if getattr(model, "_a6_mlp_cache", None) is not None:
            clear_model_mlp_cache(model)
        return
    w0 = layers[0].gate_proj.weight
    if not w0.is_cuda:
        return

    dev_idx = int(w0.device.index or 0)
    norm_p = getattr(model, "norm", None)
    norm_ver = _safe_ver(norm_p) if isinstance(norm_p, torch.Tensor) else -1

    layer_meta = []
    for blk in layers:
        wg = blk.gate_proj.weight
        wu = blk.up_proj.weight
        wd = blk.down_proj.weight
        layer_meta.append(
            (
                int(wg.data_ptr()),
                _safe_ver(wg),
                int(wu.data_ptr()),
                _safe_ver(wu),
                int(wd.data_ptr()),
                _safe_ver(wd),
            )
        )
    state_sig = (dev_idx, norm_ver, tuple(layer_meta))

    cache = getattr(model, "_a6_mlp_cache", None)
    ws_dirty = bool(getattr(model, "_ws_dirty", False))
    if cache is not None and (not ws_dirty) and cache["sig"] == state_sig:
        return

    L = len(layers)
    I, D = int(w0.shape[0]), int(w0.shape[1])
    need_alloc = (
        cache is None
        or cache["device"] != w0.device
        or cache["shape"] != (L, I, D)
    )
    if need_alloc:
        if cache is not None and cache.get("ptr_keys"):
            _evict_ptr_keys(cache["ptr_keys"])
        slab = torch.empty((L * 3 * I * D,), dtype=torch.bfloat16, device=w0.device)
        w_gu_views: list[torch.Tensor] = []
        wd_views: list[torch.Tensor] = []
        copy_dsts: list[torch.Tensor] = []
        step_elems = 3 * I * D
        gu_elems = 2 * I * D
        for li in range(L):
            base = li * step_elems
            w_gu = slab[base : base + gu_elems].view(2 * I, D)
            wd_b = slab[base + gu_elems : base + step_elems].view(D, I)
            w_gu_views.append(w_gu)
            wd_views.append(wd_b)
            copy_dsts.append(w_gu[:I])
            copy_dsts.append(w_gu[I:])
            copy_dsts.append(wd_b)
        cache = {
            "device": w0.device,
            "shape": (L, I, D),
            "slab": slab,
            "w_gu": w_gu_views,
            "wd": wd_views,
            "dsts": copy_dsts,
            "ptr_keys": [],
            "finalizer": None,
            "sig": None,
        }
        object.__setattr__(model, "_a6_mlp_cache", cache)

    copy_srcs: list[torch.Tensor] = []
    for blk in layers:
        copy_srcs.append(blk.gate_proj.weight.detach())
        copy_srcs.append(blk.up_proj.weight.detach())
        copy_srcs.append(blk.down_proj.weight.detach())
    torch._foreach_copy_(cache["dsts"], copy_srcs)

    old_keys = cache["ptr_keys"]
    new_keys: list[tuple[int, int, int, int]] = []
    for li, meta_i in enumerate(layer_meta):
        wg_ptr, wg_v, wu_ptr, wu_v, wd_ptr, wd_v = meta_i
        pk = (wg_ptr, wu_ptr, wd_ptr, dev_idx)
        new_keys.append(pk)
        _PTR_TO_PACKED[pk] = (cache["w_gu"][li], cache["wd"][li], wg_v, wu_v, wd_v)

    if old_keys and old_keys != new_keys:
        stale = [k for k in old_keys if k not in new_keys]
        if stale:
            _evict_ptr_keys(stale)
    if cache["finalizer"] is None or old_keys != new_keys:
        if cache["finalizer"] is not None:
            cache["finalizer"].detach()
        try:
            cache["finalizer"] = weakref.finalize(model, _evict_ptr_keys, list(new_keys))
        except TypeError:
            cache["finalizer"] = None

    cache["ptr_keys"] = new_keys
    cache["sig"] = state_sig
    model._ws_dirty = False


def clear_model_mlp_cache(model) -> None:
    """Free the step-cached BF16 MLP slab (`1.17 GiB` at `1.2B`) when switching to a non-A6 arm."""
    cache = getattr(model, "_a6_mlp_cache", None)
    if cache is not None:
        if cache.get("finalizer") is not None:
            try:
                cache["finalizer"].detach()
            except Exception:
                pass
        if cache.get("ptr_keys"):
            _evict_ptr_keys(cache["ptr_keys"])
        object.__setattr__(model, "_a6_mlp_cache", None)
    model._ws_dirty = True


def _get_packed_weights(
    wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor, dt: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    if USE_SLAB and dt == torch.bfloat16 and not _is_fake_or_compiling(wg):
        dev_idx = int(wg.device.index or 0) if wg.is_cuda else -1
        pk = (int(wg.data_ptr()), int(wu.data_ptr()), int(wd.data_ptr()), dev_idx)
        ent = _PTR_TO_PACKED.get(pk)
        if ent is not None:
            w_gu_b, wd_b, wg_v, wu_v, wd_v = ent
            if _safe_ver(wg) == wg_v and _safe_ver(wu) == wu_v and _safe_ver(wd) == wd_v:
                return w_gu_b, wd_b
    I, D = int(wg.shape[0]), int(wg.shape[1])
    w_gu = torch.empty((2 * I, D), dtype=dt, device=wg.device)
    w_gu[:I].copy_(wg.detach())
    w_gu[I:].copy_(wu.detach())
    wd_dt = wd.detach().to(dt).contiguous()
    return w_gu, wd_dt


# ==============================================================================
# 3. Vectorized SM90 Triton softcap_swiglu Forward & Backward Kernels
# ==============================================================================
def _ref_softcap_swiglu_fwd(gu: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    dt = gu.dtype
    I = gu.shape[-1] // 2
    g = gu[:, :I].float()
    u = gu[:, I:].float()
    act = ((torch.tanh(g / gate_cap) * gate_cap) * torch.sigmoid(g) * (torch.tanh(u / up_cap) * up_cap)).to(dt)
    return act


def _ref_softcap_swiglu_bwd(
    dact: torch.Tensor, gu: torch.Tensor, gate_cap: float, up_cap: float
) -> torch.Tensor:
    dt = gu.dtype
    I = dact.shape[-1]
    da = dact.float()
    g = gu[:, :I].float()
    u = gu[:, I:].float()
    tg = torch.tanh(g / gate_cap)
    sg = torch.sigmoid(g)
    tu = torch.tanh(u / up_cap)
    cg = tg * gate_cap
    cu = tu * up_cap
    du = (da * (cg * sg) * (1.0 - tu * tu)).to(dt)
    dg = (da * (cu * sg) * ((1.0 - tg * tg) + cg * (1.0 - sg))).to(dt)
    return torch.cat([dg, du], dim=-1)


def _ref_softcap_swiglu_bwd_and_act(
    dact: torch.Tensor, gu: torch.Tensor, gate_cap: float, up_cap: float
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = gu.dtype
    I = dact.shape[-1]
    da = dact.float()
    g = gu[:, :I].float()
    u = gu[:, I:].float()
    tg = torch.tanh(g / gate_cap)
    sg = torch.sigmoid(g)
    tu = torch.tanh(u / up_cap)
    cg = tg * gate_cap
    cu = tu * up_cap
    cgsg = cg * sg
    act = (cgsg * cu).to(dt)
    du = (da * cgsg * (1.0 - tu * tu)).to(dt)
    dg = (da * (cu * sg) * ((1.0 - tg * tg) + cg * (1.0 - sg))).to(dt)
    return torch.cat([dg, du], dim=-1), act


if _HAS_TRITON:

    @triton.jit
    def _softcap_swiglu_fwd_2d_kernel(
        GU,
        ACT,
        stride_gum,
        stride_actm,
        N,
        I: tl.constexpr,
        INV_GC: tl.constexpr,
        GC: tl.constexpr,
        INV_UC: tl.constexpr,
        UC: tl.constexpr,
        BM: tl.constexpr,
        BI: tl.constexpr,
        EVEN_I: tl.constexpr,
        USE_LIBDEVICE: tl.constexpr,
        RLOOP: tl.constexpr = 1,
    ):
        pid_m = tl.program_id(0)
        pid_i = tl.program_id(1)
        cols = pid_i * BI + tl.arange(0, BI)
        if RLOOP == 1:
            rows = pid_m * BM + tl.arange(0, BM)
            mask_m = rows < N
            mask = mask_m[:, None] if EVEN_I else (mask_m[:, None] & (cols[None, :] < I))
            row_gu = GU + rows[:, None].to(tl.int64) * stride_gum + cols[None, :]
            g = tl.load(row_gu, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(row_gu + I, mask=mask, other=0.0).to(tl.float32)
            xg = g * INV_GC
            xu = u * INV_UC
            if USE_LIBDEVICE:
                tg = libdevice.tanh(xg)
                tu = libdevice.tanh(xu)
            else:
                eg = tl.exp(-2.0 * tl.abs(xg))
                tg = tl.where(xg >= 0.0, 1.0, -1.0) * (1.0 - eg) / (1.0 + eg)
                eu = tl.exp(-2.0 * tl.abs(xu))
                tu = tl.where(xu >= 0.0, 1.0, -1.0) * (1.0 - eu) / (1.0 + eu)
            sg = tl.sigmoid(g)
            act = ((tg * GC) * sg * (tu * UC)).to(GU.dtype.element_ty)
            tl.store(ACT + rows[:, None].to(tl.int64) * stride_actm + cols[None, :], act, mask=mask)
        else:
            base_m = pid_m * (BM * RLOOP)
            for r in range(RLOOP):
                rows = base_m + r * BM + tl.arange(0, BM)
                mask_m = rows < N
                mask = mask_m[:, None] if EVEN_I else (mask_m[:, None] & (cols[None, :] < I))
                row_gu = GU + rows[:, None].to(tl.int64) * stride_gum + cols[None, :]
                g = tl.load(row_gu, mask=mask, other=0.0).to(tl.float32)
                u = tl.load(row_gu + I, mask=mask, other=0.0).to(tl.float32)
                xg = g * INV_GC
                xu = u * INV_UC
                if USE_LIBDEVICE:
                    tg = libdevice.tanh(xg)
                    tu = libdevice.tanh(xu)
                else:
                    eg = tl.exp(-2.0 * tl.abs(xg))
                    tg = tl.where(xg >= 0.0, 1.0, -1.0) * (1.0 - eg) / (1.0 + eg)
                    eu = tl.exp(-2.0 * tl.abs(xu))
                    tu = tl.where(xu >= 0.0, 1.0, -1.0) * (1.0 - eu) / (1.0 + eu)
                sg = tl.sigmoid(g)
                act = ((tg * GC) * sg * (tu * UC)).to(GU.dtype.element_ty)
                tl.store(ACT + rows[:, None].to(tl.int64) * stride_actm + cols[None, :], act, mask=mask)

    @triton.jit
    def _softcap_swiglu_bwd_2d_kernel(
        DACT,
        GU,
        DGU,
        stride_dam,
        stride_gum,
        stride_dgum,
        N,
        I: tl.constexpr,
        INV_GC: tl.constexpr,
        GC: tl.constexpr,
        INV_UC: tl.constexpr,
        UC: tl.constexpr,
        BM: tl.constexpr,
        BI: tl.constexpr,
        EVEN_I: tl.constexpr,
        USE_LIBDEVICE: tl.constexpr,
        RLOOP: tl.constexpr = 1,
    ):
        pid_m = tl.program_id(0)
        pid_i = tl.program_id(1)
        cols = pid_i * BI + tl.arange(0, BI)
        if RLOOP == 1:
            rows = pid_m * BM + tl.arange(0, BM)
            mask_m = rows < N
            mask = mask_m[:, None] if EVEN_I else (mask_m[:, None] & (cols[None, :] < I))
            da = tl.load(
                DACT + rows[:, None].to(tl.int64) * stride_dam + cols[None, :], mask=mask, other=0.0
            ).to(tl.float32)
            row_gu = GU + rows[:, None].to(tl.int64) * stride_gum + cols[None, :]
            g = tl.load(row_gu, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(row_gu + I, mask=mask, other=0.0).to(tl.float32)
            xg = g * INV_GC
            xu = u * INV_UC
            if USE_LIBDEVICE:
                tg = libdevice.tanh(xg)
                tu = libdevice.tanh(xu)
            else:
                eg = tl.exp(-2.0 * tl.abs(xg))
                tg = tl.where(xg >= 0.0, 1.0, -1.0) * (1.0 - eg) / (1.0 + eg)
                eu = tl.exp(-2.0 * tl.abs(xu))
                tu = tl.where(xu >= 0.0, 1.0, -1.0) * (1.0 - eu) / (1.0 + eu)
            sg = tl.sigmoid(g)
            cg = tg * GC
            cu = tu * UC
            du = (da * (cg * sg) * (1.0 - tu * tu)).to(GU.dtype.element_ty)
            dg = (da * (cu * sg) * ((1.0 - tg * tg) + cg * (1.0 - sg))).to(GU.dtype.element_ty)
            row_dgu = DGU + rows[:, None].to(tl.int64) * stride_dgum + cols[None, :]
            tl.store(row_dgu, dg, mask=mask)
            tl.store(row_dgu + I, du, mask=mask)
        else:
            base_m = pid_m * (BM * RLOOP)
            for r in range(RLOOP):
                rows = base_m + r * BM + tl.arange(0, BM)
                mask_m = rows < N
                mask = mask_m[:, None] if EVEN_I else (mask_m[:, None] & (cols[None, :] < I))
                da = tl.load(
                    DACT + rows[:, None].to(tl.int64) * stride_dam + cols[None, :], mask=mask, other=0.0
                ).to(tl.float32)
                row_gu = GU + rows[:, None].to(tl.int64) * stride_gum + cols[None, :]
                g = tl.load(row_gu, mask=mask, other=0.0).to(tl.float32)
                u = tl.load(row_gu + I, mask=mask, other=0.0).to(tl.float32)
                xg = g * INV_GC
                xu = u * INV_UC
                if USE_LIBDEVICE:
                    tg = libdevice.tanh(xg)
                    tu = libdevice.tanh(xu)
                else:
                    eg = tl.exp(-2.0 * tl.abs(xg))
                    tg = tl.where(xg >= 0.0, 1.0, -1.0) * (1.0 - eg) / (1.0 + eg)
                    eu = tl.exp(-2.0 * tl.abs(xu))
                    tu = tl.where(xu >= 0.0, 1.0, -1.0) * (1.0 - eu) / (1.0 + eu)
                sg = tl.sigmoid(g)
                cg = tg * GC
                cu = tu * UC
                du = (da * (cg * sg) * (1.0 - tu * tu)).to(GU.dtype.element_ty)
                dg = (da * (cu * sg) * ((1.0 - tg * tg) + cg * (1.0 - sg))).to(GU.dtype.element_ty)
                row_dgu = DGU + rows[:, None].to(tl.int64) * stride_dgum + cols[None, :]
                tl.store(row_dgu, dg, mask=mask)
                tl.store(row_dgu + I, du, mask=mask)

    @triton.jit
    def _softcap_swiglu_bwd_act_2d_kernel(
        DACT,
        GU,
        DGU,
        ACT,
        stride_dam,
        stride_gum,
        stride_dgum,
        stride_actm,
        N,
        I: tl.constexpr,
        INV_GC: tl.constexpr,
        GC: tl.constexpr,
        INV_UC: tl.constexpr,
        UC: tl.constexpr,
        BM: tl.constexpr,
        BI: tl.constexpr,
        EVEN_I: tl.constexpr,
        USE_LIBDEVICE: tl.constexpr,
        RLOOP: tl.constexpr = 1,
    ):
        pid_m = tl.program_id(0)
        pid_i = tl.program_id(1)
        cols = pid_i * BI + tl.arange(0, BI)
        if RLOOP == 1:
            rows = pid_m * BM + tl.arange(0, BM)
            mask_m = rows < N
            mask = mask_m[:, None] if EVEN_I else (mask_m[:, None] & (cols[None, :] < I))
            da = tl.load(
                DACT + rows[:, None].to(tl.int64) * stride_dam + cols[None, :], mask=mask, other=0.0
            ).to(tl.float32)
            row_gu = GU + rows[:, None].to(tl.int64) * stride_gum + cols[None, :]
            g = tl.load(row_gu, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(row_gu + I, mask=mask, other=0.0).to(tl.float32)
            xg = g * INV_GC
            xu = u * INV_UC
            if USE_LIBDEVICE:
                tg = libdevice.tanh(xg)
                tu = libdevice.tanh(xu)
            else:
                eg = tl.exp(-2.0 * tl.abs(xg))
                tg = tl.where(xg >= 0.0, 1.0, -1.0) * (1.0 - eg) / (1.0 + eg)
                eu = tl.exp(-2.0 * tl.abs(xu))
                tu = tl.where(xu >= 0.0, 1.0, -1.0) * (1.0 - eu) / (1.0 + eu)
            sg = tl.sigmoid(g)
            cg = tg * GC
            cu = tu * UC
            cgsg = cg * sg
            act_v = (cgsg * cu).to(GU.dtype.element_ty)
            du = (da * cgsg * (1.0 - tu * tu)).to(GU.dtype.element_ty)
            dg = (da * (cu * sg) * ((1.0 - tg * tg) + cg * (1.0 - sg))).to(GU.dtype.element_ty)
            row_dgu = DGU + rows[:, None].to(tl.int64) * stride_dgum + cols[None, :]
            tl.store(row_dgu, dg, mask=mask)
            tl.store(row_dgu + I, du, mask=mask)
            tl.store(ACT + rows[:, None].to(tl.int64) * stride_actm + cols[None, :], act_v, mask=mask)
        else:
            base_m = pid_m * (BM * RLOOP)
            for r in range(RLOOP):
                rows = base_m + r * BM + tl.arange(0, BM)
                mask_m = rows < N
                mask = mask_m[:, None] if EVEN_I else (mask_m[:, None] & (cols[None, :] < I))
                da = tl.load(
                    DACT + rows[:, None].to(tl.int64) * stride_dam + cols[None, :], mask=mask, other=0.0
                ).to(tl.float32)
                row_gu = GU + rows[:, None].to(tl.int64) * stride_gum + cols[None, :]
                g = tl.load(row_gu, mask=mask, other=0.0).to(tl.float32)
                u = tl.load(row_gu + I, mask=mask, other=0.0).to(tl.float32)
                xg = g * INV_GC
                xu = u * INV_UC
                if USE_LIBDEVICE:
                    tg = libdevice.tanh(xg)
                    tu = libdevice.tanh(xu)
                else:
                    eg = tl.exp(-2.0 * tl.abs(xg))
                    tg = tl.where(xg >= 0.0, 1.0, -1.0) * (1.0 - eg) / (1.0 + eg)
                    eu = tl.exp(-2.0 * tl.abs(xu))
                    tu = tl.where(xu >= 0.0, 1.0, -1.0) * (1.0 - eu) / (1.0 + eu)
                sg = tl.sigmoid(g)
                cg = tg * GC
                cu = tu * UC
                cgsg = cg * sg
                act_v = (cgsg * cu).to(GU.dtype.element_ty)
                du = (da * cgsg * (1.0 - tu * tu)).to(GU.dtype.element_ty)
                dg = (da * (cu * sg) * ((1.0 - tg * tg) + cg * (1.0 - sg))).to(GU.dtype.element_ty)
                row_dgu = DGU + rows[:, None].to(tl.int64) * stride_dgum + cols[None, :]
                tl.store(row_dgu, dg, mask=mask)
                tl.store(row_dgu + I, du, mask=mask)
                tl.store(ACT + rows[:, None].to(tl.int64) * stride_actm + cols[None, :], act_v, mask=mask)


def _select_tile_2d(I: int) -> tuple[int, int, int]:
    # 1024 elements/CTA (8 elements/thread at nw=4) -> 128-bit ld.global.v4.b32 & st.global.v4.b32,
    # 37 regs (fwd) / 40 regs (bwd), 0 B spill across all 4 ladder shapes (576, 2688, 3328, 5696).
    if I % 256 == 0:
        return 4, 256, 4
    if I % 128 == 0:
        return 8, 128, 4
    if I % 64 == 0:
        return 16, 64, 4
    return 8, 64, 4


_FWD_CFG_CACHE: dict[tuple[int, int, torch.dtype, int], tuple[int, int, int, int]] = {}
_BWD_CFG_CACHE: dict[tuple[int, int, torch.dtype, int], tuple[int, int, int, int]] = {}


def _fwd_candidates_2d(I: int) -> list[tuple[int, int, int, int]]:
    bm, bi, nw = _select_tile_2d(I)
    return [(bm, bi, nw, 1), (bm * 2, bi, 8, 1), (bm, bi, nw, 4)]


def _bwd_candidates_2d(I: int) -> list[tuple[int, int, int, int]]:
    bm, bi, nw = _select_tile_2d(I)
    return [(bm, bi, nw, 1), (bm * 2, bi, 8, 1)]


def _is_fake_or_compiling(t: torch.Tensor) -> bool:
    if type(t) is not torch.Tensor or getattr(t, "is_meta", False):
        return True
    if hasattr(torch.compiler, "is_compiling") and torch.compiler.is_compiling():
        return True
    return torch._C._functorch.is_functorch_wrapped_tensor(t)


def _pick_fwd_cfg(gu: torch.Tensor, act: torch.Tensor, gate_cap: float, up_cap: float) -> tuple[int, int, int, int]:
    N, two_I = gu.shape
    I = two_I // 2
    bm0, bi0, nw0 = _select_tile_2d(I)
    if (
        not gu.is_cuda
        or TRITON_INTERPRET
        or N < 4096
        or _is_fake_or_compiling(gu)
        or torch.cuda.is_current_stream_capturing()
    ):
        return bm0, bi0, nw0, 1
    n_bkt = 1 << (int(N) - 1).bit_length()
    key = (n_bkt, I, gu.dtype, int(gu.device.index or 0))
    hit = _FWD_CFG_CACHE.get(key)
    if hit is not None:
        return hit
    best_cfg = (bm0, bi0, nw0, 1)
    best_ms = 1e30
    with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(gu.device):
        gu_b = torch.zeros((n_bkt, two_I), dtype=gu.dtype, device=gu.device)
        act_b = torch.empty((n_bkt, I), dtype=gu.dtype, device=gu.device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        for bm, bi, nw, rloop in _fwd_candidates_2d(I):
            grid = (triton.cdiv(n_bkt, bm * rloop), triton.cdiv(I, bi))
            for _ in range(2):
                _softcap_swiglu_fwd_2d_kernel[grid](
                    gu_b, act_b, gu_b.stride(0), act_b.stride(0), n_bkt,
                    I=I, INV_GC=1.0 / float(gate_cap), GC=float(gate_cap),
                    INV_UC=1.0 / float(up_cap), UC=float(up_cap),
                    BM=bm, BI=bi, EVEN_I=(I % bi == 0), USE_LIBDEVICE=True, RLOOP=rloop, num_warps=nw,
                )
            ev0.record()
            for _ in range(8):
                _softcap_swiglu_fwd_2d_kernel[grid](
                    gu_b, act_b, gu_b.stride(0), act_b.stride(0), n_bkt,
                    I=I, INV_GC=1.0 / float(gate_cap), GC=float(gate_cap),
                    INV_UC=1.0 / float(up_cap), UC=float(up_cap),
                    BM=bm, BI=bi, EVEN_I=(I % bi == 0), USE_LIBDEVICE=True, RLOOP=rloop, num_warps=nw,
                )
            ev1.record()
            ev1.synchronize()
            ms = float(ev0.elapsed_time(ev1)) / 8.0
            if ms < best_ms:
                best_ms = ms
                best_cfg = (bm, bi, nw, rloop)
    _FWD_CFG_CACHE[key] = best_cfg
    return best_cfg


def _pick_bwd_cfg(
    dact: torch.Tensor, gu: torch.Tensor, dgu: torch.Tensor, gate_cap: float, up_cap: float
) -> tuple[int, int, int, int]:
    N, I = dact.shape
    bm0, bi0, nw0 = _select_tile_2d(I)
    if (
        not gu.is_cuda
        or TRITON_INTERPRET
        or N < 4096
        or _is_fake_or_compiling(gu)
        or torch.cuda.is_current_stream_capturing()
    ):
        return bm0, bi0, nw0, 1
    n_bkt = 1 << (int(N) - 1).bit_length()
    key = (n_bkt, I, gu.dtype, int(gu.device.index or 0))
    hit = _BWD_CFG_CACHE.get(key)
    if hit is not None:
        return hit
    best_cfg = (bm0, bi0, nw0, 1)
    best_ms = 1e30
    with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(gu.device):
        dact_b = torch.zeros((n_bkt, I), dtype=dact.dtype, device=gu.device)
        gu_b = torch.zeros((n_bkt, 2 * I), dtype=gu.dtype, device=gu.device)
        dgu_b = torch.empty((n_bkt, 2 * I), dtype=dgu.dtype, device=gu.device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        for bm, bi, nw, rloop in _bwd_candidates_2d(I):
            grid = (triton.cdiv(n_bkt, bm * rloop), triton.cdiv(I, bi))
            for _ in range(2):
                _softcap_swiglu_bwd_2d_kernel[grid](
                    dact_b, gu_b, dgu_b, dact_b.stride(0), gu_b.stride(0), dgu_b.stride(0), n_bkt,
                    I=I, INV_GC=1.0 / float(gate_cap), GC=float(gate_cap),
                    INV_UC=1.0 / float(up_cap), UC=float(up_cap),
                    BM=bm, BI=bi, EVEN_I=(I % bi == 0), USE_LIBDEVICE=True, RLOOP=rloop, num_warps=nw,
                )
            ev0.record()
            for _ in range(8):
                _softcap_swiglu_bwd_2d_kernel[grid](
                    dact_b, gu_b, dgu_b, dact_b.stride(0), gu_b.stride(0), dgu_b.stride(0), n_bkt,
                    I=I, INV_GC=1.0 / float(gate_cap), GC=float(gate_cap),
                    INV_UC=1.0 / float(up_cap), UC=float(up_cap),
                    BM=bm, BI=bi, EVEN_I=(I % bi == 0), USE_LIBDEVICE=True, RLOOP=rloop, num_warps=nw,
                )
            ev1.record()
            ev1.synchronize()
            ms = float(ev0.elapsed_time(ev1)) / 8.0
            if ms < best_ms:
                best_ms = ms
                best_cfg = (bm, bi, nw, rloop)
    _BWD_CFG_CACHE[key] = best_cfg
    return best_cfg


def softcap_swiglu_fwd(gu: torch.Tensor, gate_cap: float = 4.0, up_cap: float = 25.0) -> torch.Tensor:
    """Compute ``act [N, I]`` from packed ``gu [N, 2*I]`` in exact FP32 internal math."""
    N, two_I = gu.shape
    I = two_I // 2
    if N == 0 or I == 0:
        return torch.empty((N, I), dtype=gu.dtype, device=gu.device)
    use_triton = _HAS_TRITON and (gu.is_cuda or TRITON_INTERPRET)
    if not use_triton:
        return _ref_softcap_swiglu_fwd(gu, gate_cap, up_cap)
    act = torch.empty((N, I), dtype=gu.dtype, device=gu.device)
    bm, bi, nw, rloop = _pick_fwd_cfg(gu, act, gate_cap, up_cap)
    grid = (triton.cdiv(N, bm * rloop), triton.cdiv(I, bi))
    _softcap_swiglu_fwd_2d_kernel[grid](
        gu,
        act,
        gu.stride(0),
        act.stride(0),
        N,
        I=I,
        INV_GC=1.0 / float(gate_cap),
        GC=float(gate_cap),
        INV_UC=1.0 / float(up_cap),
        UC=float(up_cap),
        BM=bm,
        BI=bi,
        EVEN_I=(I % bi == 0),
        USE_LIBDEVICE=(gu.is_cuda and not TRITON_INTERPRET),
        RLOOP=rloop,
        num_warps=nw,
    )
    return act


def softcap_swiglu_bwd(
    dact: torch.Tensor, gu: torch.Tensor, gate_cap: float = 4.0, up_cap: float = 25.0
) -> torch.Tensor:
    """Compute packed ``d_gu = [dg, du] [N, 2*I]`` from ``dact [N, I]`` and ``gu [N, 2*I]``."""
    N, I = dact.shape
    if N == 0 or I == 0:
        return torch.empty((N, 2 * I), dtype=gu.dtype, device=gu.device)
    use_triton = _HAS_TRITON and (gu.is_cuda or TRITON_INTERPRET)
    if not use_triton:
        return _ref_softcap_swiglu_bwd(dact, gu, gate_cap, up_cap)
    dgu = torch.empty((N, 2 * I), dtype=gu.dtype, device=gu.device)
    bm, bi, nw, rloop = _pick_bwd_cfg(dact, gu, dgu, gate_cap, up_cap)
    grid = (triton.cdiv(N, bm * rloop), triton.cdiv(I, bi))
    _softcap_swiglu_bwd_2d_kernel[grid](
        dact,
        gu,
        dgu,
        dact.stride(0),
        gu.stride(0),
        dgu.stride(0),
        N,
        I=I,
        INV_GC=1.0 / float(gate_cap),
        GC=float(gate_cap),
        INV_UC=1.0 / float(up_cap),
        UC=float(up_cap),
        BM=bm,
        BI=bi,
        EVEN_I=(I % bi == 0),
        USE_LIBDEVICE=(gu.is_cuda and not TRITON_INTERPRET),
        RLOOP=rloop,
        num_warps=nw,
    )
    return dgu


def softcap_swiglu_bwd_and_act(
    dact: torch.Tensor, gu: torch.Tensor, gate_cap: float = 4.0, up_cap: float = 25.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass ``(d_gu [N, 2*I], act [N, I])`` for ``save_act=False`` (`mlp_core_sac_mm`), avoiding a second ``gu`` HBM read."""
    N, I = dact.shape
    if N == 0 or I == 0:
        return (
            torch.empty((N, 2 * I), dtype=gu.dtype, device=gu.device),
            torch.empty((N, I), dtype=gu.dtype, device=gu.device),
        )
    use_triton = _HAS_TRITON and (gu.is_cuda or TRITON_INTERPRET)
    if not use_triton:
        return _ref_softcap_swiglu_bwd_and_act(dact, gu, gate_cap, up_cap)
    dgu = torch.empty((N, 2 * I), dtype=gu.dtype, device=gu.device)
    act = torch.empty((N, I), dtype=gu.dtype, device=gu.device)
    bm, bi, nw, rloop = _pick_bwd_cfg(dact, gu, dgu, gate_cap, up_cap)
    grid = (triton.cdiv(N, bm * rloop), triton.cdiv(I, bi))
    _softcap_swiglu_bwd_act_2d_kernel[grid](
        dact,
        gu,
        dgu,
        act,
        dact.stride(0),
        gu.stride(0),
        dgu.stride(0),
        act.stride(0),
        N,
        I=I,
        INV_GC=1.0 / float(gate_cap),
        GC=float(gate_cap),
        INV_UC=1.0 / float(up_cap),
        UC=float(up_cap),
        BM=bm,
        BI=bi,
        EVEN_I=(I % bi == 0),
        USE_LIBDEVICE=(gu.is_cuda and not TRITON_INTERPRET),
        RLOOP=rloop,
        num_warps=nw,
    )
    return dgu, act


# ==============================================================================
# 4. torch.library Custom Op (compile_blocks & torch.inference_mode Safe)
# ==============================================================================
def _in_outer_ckpt_fwd() -> bool:
    """Return True iff inside ``torch.utils.checkpoint`` (``use_reentrant=False``) outer forward.

    In non-reentrant checkpoint outer forward, ``_checkpoint_hook.pack_hook`` records only
    ``(shape, dtype, device)`` and immediately discards saved tensors without reading their
    data; ``_current_graph_task_id() == -1`` distinguishes outer forward from backward
    recomputation (``>= 0``). Skipping ``gu [N, 2*I]`` HBM writes in ``_FWD_BACKEND`` saves
    ``53.75 GiB/step`` of dead HBM stores on ``1.2B`` (``18`` layers x ``4`` microbatches).
    """
    if not torch._C._autograd._saved_tensors_hooks_is_enabled():
        return False
    if torch._C._current_graph_task_id() != -1:
        return False
    try:
        hooks = torch._C._autograd._top_saved_tensors_default_hooks(False)
    except Exception:
        return False
    if not hooks:
        return False
    return getattr(hooks[0], "__qualname__", "").startswith("_checkpoint_hook.")


@torch.library.custom_op("sr41::mlp_core", mutates_args=())
def _mlp_core_op(
    h_2d: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    need_saved: bool,
    save_act: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = h_2d.dtype
    N, D = h_2d.shape
    I = wg.shape[0]
    if N == 0:
        empty_out = torch.empty((0, D), dtype=dt, device=h_2d.device)
        empty_gu = torch.empty((0, 2 * I if need_saved else 0), dtype=dt, device=h_2d.device)
        empty_act = torch.empty((0, I if (need_saved and save_act) else 0), dtype=dt, device=h_2d.device)
        return empty_out, empty_gu, empty_act

    dev_ctx = torch.cuda.device(h_2d.device) if h_2d.is_cuda else contextlib.nullcontext()
    with dev_ctx:
        w_gu_dt, wd_dt = _get_packed_weights(wg, wu, wd, dt)

        if _FWD_BACKEND is not None and ((h_2d.is_cuda and dt == torch.bfloat16) or _TEST_EXT_ON_CPU):
            save_gu_kernel = bool(need_saved and not _in_outer_ckpt_fwd())
            if _FWD_HAS_SAVE_GU_KW:
                if _FWD_HAS_W_GU_KW:
                    act, gu = _FWD_BACKEND(
                        h_2d, w_gu_dt[:I], w_gu_dt[I:], gate_cap, up_cap, save_gu=save_gu_kernel, w_gu_bf16=w_gu_dt
                    )
                else:
                    act, gu = _FWD_BACKEND(
                        h_2d, w_gu_dt[:I], w_gu_dt[I:], gate_cap, up_cap, save_gu=save_gu_kernel
                    )
            else:
                act, gu = _FWD_BACKEND(h_2d, w_gu_dt[:I], w_gu_dt[I:], gate_cap, up_cap, save_gu_kernel)
            if not need_saved:
                gu = torch.empty((0, 0), dtype=dt, device=h_2d.device)
            elif gu is None or not save_gu_kernel:
                # Unwritten contiguous placeholder discarded immediately by _checkpoint_hook.pack_hook
                gu = torch.empty((N, 2 * I), dtype=dt, device=h_2d.device)
        else:
            gu_full = torch.mm(h_2d, w_gu_dt.t())
            act = softcap_swiglu_fwd(gu_full, gate_cap, up_cap)
            gu = gu_full if need_saved else torch.empty((0, 0), dtype=dt, device=h_2d.device)

        out = torch.mm(act, wd_dt.t())
        saved_act = act if (need_saved and save_act) else torch.empty((0, 0), dtype=dt, device=h_2d.device)
        return out, gu, saved_act


@_mlp_core_op.register_fake
def _(
    h_2d: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    need_saved: bool,
    save_act: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = h_2d.dtype
    N, D = h_2d.shape
    I = wg.shape[0]
    out = h_2d.new_empty((N, D))
    gu = h_2d.new_empty((N, 2 * I)) if need_saved else h_2d.new_empty((0, 0), dtype=dt)
    act = h_2d.new_empty((N, I)) if (need_saved and save_act) else h_2d.new_empty((0, 0), dtype=dt)
    return out, gu, act


def _mlp_core_setup_context(ctx, inputs, output):
    h_2d, wg, wu, wd, gate_cap, up_cap, _need_saved, _save_act = inputs
    if not _need_saved:
        return
    _out, gu, act = output
    ctx.gate_cap = float(gate_cap)
    ctx.up_cap = float(up_cap)
    ctx.wg_dtype = wg.dtype
    ctx.wu_dtype = wu.dtype
    ctx.wd_dtype = wd.dtype
    ctx.save_for_backward(h_2d, wg, wu, wd, gu, act)


@torch.library.custom_op("sr41::mlp_core_bwd", mutates_args=())
def _mlp_core_bwd_op(
    dout_2d: torch.Tensor,
    h_2d: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    gu: torch.Tensor,
    act: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    need_dh: bool,
    need_dwg: bool,
    need_dwu: bool,
    need_dwd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = h_2d.dtype
    N, D = h_2d.shape
    I = wg.shape[0]
    need_dw_gu = need_dwg or need_dwu
    dev_ctx = torch.cuda.device(dout_2d.device) if dout_2d.is_cuda else contextlib.nullcontext()
    with dev_ctx:
        if N == 0:
            dh0 = torch.zeros_like(h_2d) if need_dh else h_2d.new_empty((0, 0))
            dw_gu0 = wg.new_zeros((2 * I, D)) if need_dw_gu else wg.new_empty((0, 0))
            dwd0 = torch.zeros_like(wd) if need_dwd else wd.new_empty((0, 0))
            return dh0, dw_gu0, dwd0

        dout_c = dout_2d.contiguous()
        w_gu_dt, wd_dt = _get_packed_weights(wg, wu, wd, dt)

        bwd_act = None
        need_gu_grad = need_dh or need_dw_gu
        if need_gu_grad:
            if (
                need_dwd
                and act.numel() == 0
                and _BWD_AND_ACT_BACKEND is not None
                and dout_c.is_cuda
                and dt == torch.bfloat16
            ):
                d_gu, bwd_act = _BWD_AND_ACT_BACKEND(dout_c, wd_dt, gu, gate_cap, up_cap)
            elif _BWD_BACKEND is not None and dout_c.is_cuda and dt == torch.bfloat16:
                bwd_ret = _BWD_BACKEND(dout_c, wd_dt, gu, gate_cap, up_cap)
                if isinstance(bwd_ret, tuple):
                    d_gu, bwd_act = bwd_ret
                else:
                    d_gu = bwd_ret
            else:
                dact = torch.mm(dout_c, wd_dt)
                if need_dwd and act.numel() == 0:
                    d_gu, bwd_act = softcap_swiglu_bwd_and_act(dact, gu, gate_cap, up_cap)
                else:
                    d_gu = softcap_swiglu_bwd(dact, gu, gate_cap, up_cap)
        else:
            d_gu = None

        dh = torch.mm(d_gu, w_gu_dt) if need_dh else h_2d.new_empty((0, 0))

        act_for_dwd = None
        if need_dwd:
            if act.numel() > 0:
                act_for_dwd = act
            elif bwd_act is not None and bwd_act.numel() > 0:
                act_for_dwd = bwd_act
            else:
                act_for_dwd = softcap_swiglu_fwd(gu, gate_cap, up_cap)

        if _WGRAD_BACKEND is not None and dout_c.is_cuda and dt == torch.bfloat16:
            if need_dw_gu or need_dwd:
                d_gu_for_w = d_gu if need_dw_gu else None
                h_for_w = h_2d if need_dw_gu else None
                if _WGRAD_BACKEND_NARGS >= 6:
                    dwg, dwu, dwd = _WGRAD_BACKEND(dout_c, act_for_dwd, d_gu_for_w, h_for_w, wg.dtype, wd.dtype)
                else:
                    dwg, dwu, dwd = _WGRAD_BACKEND(dout_c, act_for_dwd, d_gu_for_w, h_for_w)
                if need_dw_gu:
                    if (
                        dwg is not None
                        and dwu is not None
                        and dwg.dtype == wg.dtype
                        and dwu.dtype == wg.dtype
                        and dwg.is_contiguous()
                        and dwu.is_contiguous()
                        and dwg.untyped_storage().data_ptr() == dwu.untyped_storage().data_ptr()
                        and dwu.storage_offset() == dwg.storage_offset() + I * D
                    ):
                        dw_gu_out = torch.as_strided(dwg, (2 * I, D), dwg.stride())
                    else:
                        g_part = (
                            (dwg.to(wg.dtype) if dwg.dtype != wg.dtype else dwg)
                            if (need_dwg and dwg is not None)
                            else wg.new_zeros((I, D))
                        )
                        u_part = (
                            (dwu.to(wg.dtype) if dwu.dtype != wg.dtype else dwu)
                            if (need_dwu and dwu is not None)
                            else wg.new_zeros((I, D))
                        )
                        dw_gu_out = torch.cat((g_part, u_part), dim=0)
                else:
                    dw_gu_out = wg.new_empty((0, 0))
                dwd_out = (
                    (dwd.to(wd.dtype) if dwd.dtype != wd.dtype else dwd) if need_dwd else wd.new_empty((0, 0))
                )
                return dh, dw_gu_out, dwd_out
            return dh, wg.new_empty((0, 0)), wd.new_empty((0, 0))

        # On Hopper SM90 at K = 32K..65K, CUDA_R_32F Split-K uses non-deterministic global FP32 atomicAdd;
        # BF16 Stream-K (torch.mm + .to) is deterministic and avoids L2 atomic RMW contention (#2562dc0 #16).
        if need_dw_gu:
            if ALLOW_ATOMIC_FP32_WGRAD and dout_c.is_cuda and dt == torch.bfloat16 and wg.dtype == torch.float32:
                dw_gu_out = torch.ops.aten.mm.dtype(d_gu.t(), h_2d, torch.float32)
            else:
                dw_gu_raw = torch.mm(d_gu.t(), h_2d)
                dw_gu_out = dw_gu_raw.to(wg.dtype) if dw_gu_raw.dtype != wg.dtype else dw_gu_raw
        else:
            dw_gu_out = wg.new_empty((0, 0))

        if need_dwd:
            if ALLOW_ATOMIC_FP32_WGRAD and dout_c.is_cuda and dt == torch.bfloat16 and wd.dtype == torch.float32:
                dwd_out = torch.ops.aten.mm.dtype(dout_c.t(), act_for_dwd, torch.float32)
            else:
                dwd_raw = torch.mm(dout_c.t(), act_for_dwd)
                dwd_out = dwd_raw.to(wd.dtype) if dwd_raw.dtype != wd.dtype else dwd_raw
        else:
            dwd_out = wd.new_empty((0, 0))

        return dh, dw_gu_out, dwd_out


@_mlp_core_bwd_op.register_fake
def _(
    dout_2d: torch.Tensor,
    h_2d: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    gu: torch.Tensor,
    act: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    need_dh: bool,
    need_dwg: bool,
    need_dwu: bool,
    need_dwd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    I, D = wg.shape
    dh = torch.empty_like(h_2d) if need_dh else h_2d.new_empty((0, 0))
    dw_gu = wg.new_empty((2 * I, D)) if (need_dwg or need_dwu) else wg.new_empty((0, 0))
    dwd = torch.empty_like(wd) if need_dwd else wd.new_empty((0, 0))
    return dh, dw_gu, dwd


def _mlp_core_backward(ctx, dout_2d: torch.Tensor, _d_gu_unused: torch.Tensor, _d_act_unused: torch.Tensor):
    h_2d, wg, wu, wd, gu, act = ctx.saved_tensors
    I = wg.shape[0]
    n0 = bool(ctx.needs_input_grad[0])
    n1 = bool(ctx.needs_input_grad[1])
    n2 = bool(ctx.needs_input_grad[2])
    n3 = bool(ctx.needs_input_grad[3])
    dh, dw_gu, dwd = _mlp_core_bwd_op(
        dout_2d, h_2d, wg, wu, wd, gu, act, ctx.gate_cap, ctx.up_cap, n0, n1, n2, n3
    )
    dwg = (dw_gu[:I].to(ctx.wg_dtype) if dw_gu.dtype != ctx.wg_dtype else dw_gu[:I]) if n1 else None
    dwu = (dw_gu[I:].to(ctx.wu_dtype) if dw_gu.dtype != ctx.wu_dtype else dw_gu[I:]) if n2 else None
    return (
        dh if n0 else None,
        dwg,
        dwu,
        dwd if n3 else None,
        None,
        None,
        None,
        None,
    )


_mlp_core_op.register_autograd(_mlp_core_backward, setup_context=_mlp_core_setup_context)


def mlp_core(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
    save_act: Optional[bool] = None,
) -> torch.Tensor:
    """Drop-in exact replacement for the Inkling 2 Mini gated-softcap MLP projections."""
    orig_shape = h.shape
    D = orig_shape[-1]
    h_2d = h.contiguous().view(-1, D)
    need_saved = torch.is_grad_enabled() and (
        h_2d.requires_grad or wg.requires_grad or wu.requires_grad or wd.requires_grad
    )
    do_save_act = SAVES_ACT if save_act is None else bool(save_act)
    out_2d, _gu, _act = _mlp_core_op(
        h_2d, wg, wu, wd, float(gate_cap), float(up_cap), bool(need_saved), do_save_act
    )
    return out_2d.view(orig_shape)


def mlp_core_sac_mm(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Zero-extra-HBM drop-in replacement for Area A10 ``sac_mm_linear_swiglu`` (`840 MiB/layer` at `1.2B`):
    saves only ``(h_2d, gu)`` and recomputes ``act = softcap_swiglu_fwd(gu)`` via vectorized SM90 Triton in backward."""
    return mlp_core(h, wg, wu, wd, gate_cap, up_cap, save_act=False)


LEGACY_KERNEL_SETS: set[str] = {"v2_base"}
ACTIVE_KERNEL_SET: Optional[str] = None
_USER_SET_LEGACY_KS: bool = False
_PATCHED_MODEL_MODS: list = []


def set_kernel_set(resolved: str, legacy_sets=None, model_mod=None) -> None:
    """Mirror ``inkling_attn_fused.set_kernel_set`` / ``inkling_ckpt.set_kernel_set``:
    when ``legacy_sets`` is supplied (e.g. ``{"v2_base", "gd_joint_opt", "gd_g1h128", "gd_a2", "gd_a10"}``),
    automatically disable A6 on legacy sets and enable A6 on newer sets."""
    global ACTIVE_KERNEL_SET, LEGACY_KERNEL_SETS, _USER_SET_LEGACY_KS
    if legacy_sets is not None:
        LEGACY_KERNEL_SETS = set(legacy_sets)
        _USER_SET_LEGACY_KS = True
    ACTIVE_KERNEL_SET = str(resolved)
    enable = ACTIVE_KERNEL_SET not in LEGACY_KERNEL_SETS
    mods = [model_mod] if model_mod is not None else list(_PATCHED_MODEL_MODS)
    for mod in mods:
        if mod is not None and hasattr(mod, "set_a6_mlp_enabled"):
            mod.set_a6_mlp_enabled(enable)


class _DictModProxy:
    """Attribute proxy over a module ``globals()`` dict so ``patch(globals())`` works without ``sys.modules[__name__]``."""

    def __init__(self, g: dict):
        object.__setattr__(self, "_g", g)

    def __getattr__(self, name: str):
        g = object.__getattribute__(self, "_g")
        if name in g:
            return g[name]
        raise AttributeError(name)

    def __setattr__(self, name: str, val) -> None:
        object.__getattribute__(self, "_g")[name] = val


def patch(
    M,
    enable_part_a: Optional[bool] = None,
    enable_part_b: Optional[bool] = None,
):
    """Idempotently patch stock ``model.py`` (``M`` or ``globals()``) with the 3-way Area A6 MLP stack
    (``sr39_mlp_fwd_gl`` + ``sr40_mlp_bwd_gl`` + ``sr41_mlp_packed``) without modifying ``model.py`` on disk.
    """
    if isinstance(M, dict):
        M = _DictModProxy(M)
    if getattr(M, "_sr41_a6_patched", False):
        return M

    import sr41_mlp_packed as _a6_mod

    use_a = (os.environ.get("A6_ENABLE_PART_A", "1") != "0") if enable_part_a is None else bool(enable_part_a)
    use_b = (os.environ.get("A6_ENABLE_PART_B", "1") != "0") if enable_part_b is None else bool(enable_part_b)

    _sr39_mod = getattr(M, "_SR39_FWD", None)
    if use_a and _sr39_mod is None:
        try:
            import sr39_mlp_fwd_gl as _sr39_mod
            _sr39_mod.register_into(_a6_mod)
        except ImportError:
            _sr39_mod = None
    elif not use_a:
        _a6_mod.register_fwd_backend(None)
        _sr39_mod = None

    _sr40_mod = getattr(M, "_SR40_BWD", None)
    if use_b and _sr40_mod is None:
        try:
            import sr40_mlp_bwd_gl as _sr40_mod
            _sr40_mod.register_into(_a6_mod)
            if os.environ.get("SR40_ENABLE_WGRAD_GL") != "1" or (
                not hasattr(_sr40_mod, "_wgrad_fp32_tma_op")
                and os.environ.get("SR40_ALLOW_ATOMIC_FP32_WGRAD") != "1"
            ):
                _a6_mod.register_wgrad_backend(None)
        except ImportError:
            _sr40_mod = None
    elif not use_b:
        _a6_mod.register_bwd_backend(None)
        _a6_mod.register_bwd_and_act_backend(None)
        _a6_mod.register_wgrad_backend(None)
        _sr40_mod = None

    M._A6_MLP = _a6_mod
    M._SR39_FWD = _sr39_mod
    M._SR40_BWD = _sr40_mod
    M.USE_A6_MLP = True
    M.A6_MODE = 3 if _sr40_mod is not None else 2
    if M not in _PATCHED_MODEL_MODS:
        _PATCHED_MODEL_MODS.append(M)

    orig_configure_ks = getattr(M, "configure_kernel_set", None)
    if callable(orig_configure_ks) and not getattr(orig_configure_ks, "_sr41_a6_wrapped", False):
        def _configure_kernel_set_a6(ks: str = "auto", size: Optional[str] = None):
            ks_req = ks
            ksets = getattr(M, "KERNEL_SETS", ())
            if ks not in ("auto", None, "") and ks not in ksets and ks in ("gd_g1", "gd_g1h128", "gd_a2"):
                ks = "gd_joint_opt"
            res = orig_configure_ks(ks, size=size)
            if _USER_SET_LEGACY_KS and ks_req not in ("auto", None, ""):
                set_kernel_set(ks_req, model_mod=M)
            return res

        _configure_kernel_set_a6._sr41_a6_wrapped = True
        M.configure_kernel_set = _configure_kernel_set_a6

    # If model.py was NOT pre-patched on disk, install _MLP_POST / _MLP_POST_NORMED (+ A4 _MLP_POST_RES*) / compile_blocks / Inkling2Mini hooks
    if not hasattr(M, "_MLP_POST_STOCK"):
        orig_mlp_post = M._mlp_and_sconv
        orig_mlp_post_normed = M._mlp_normed_and_sconv
        orig_mlp_post_res = getattr(M, "_mlp_normed_sconv_res", None)
        orig_mlp_post_res_k = getattr(M, "_mlp_normed_sconv_res_k", None)
        orig_compile_blocks = M.compile_blocks

        def _mlp_and_sconv_a6(
            mlp_in_f32: torch.Tensor,
            ln_w: torch.Tensor,
            wg: torch.Tensor,
            wu: torch.Tensor,
            wd: torch.Tensor,
            pm_sconv_w: torch.Tensor,
            same1: torch.Tensor,
            same2: torch.Tensor,
            same3: torch.Tensor,
            gate_cap: float,
            up_cap: float,
            eps: float,
            pm_scale: torch.Tensor = None,
        ):
            if M.ACTIVE_KERNEL_SET == "v2_base" or not getattr(M, "USE_A6_MLP", True):
                return orig_mlp_post(
                    mlp_in_f32, ln_w, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap, eps, pm_scale
                )
            dt = torch.bfloat16 if mlp_in_f32.is_cuda else torch.float32
            h = M.rms_norm_f32(mlp_in_f32, ln_w, eps).to(dt)
            out = _a6_mod.mlp_core(h, wg, wu, wd, gate_cap, up_cap)
            sconv_sc = getattr(M, "static_sconv_scale", None)
            if (
                pm_scale is not None
                and getattr(M, "G2_KERNEL", False)
                and getattr(M, "G2_BOUNDARY", False)
                and int(getattr(M, "G2_BWD2", 0)) >= 2
                and sconv_sc is not None
                and out.dtype in (torch.bfloat16, torch.float32)
            ):
                return sconv_sc(out, pm_sconv_w, same1, same2, same3, pm_scale)
            res = M.static_sconv(out, pm_sconv_w, same1, same2, same3).float()
            return res * pm_scale.float() if pm_scale is not None else res

        def _mlp_normed_and_sconv_a6(
            h: torch.Tensor,
            wg: torch.Tensor,
            wu: torch.Tensor,
            wd: torch.Tensor,
            pm_sconv_w: torch.Tensor,
            same1: torch.Tensor,
            same2: torch.Tensor,
            same3: torch.Tensor,
            gate_cap: float,
            up_cap: float,
            pm_scale: torch.Tensor = None,
        ):
            if M.ACTIVE_KERNEL_SET == "v2_base" or not getattr(M, "USE_A6_MLP", True):
                return orig_mlp_post_normed(
                    h, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap, pm_scale
                )
            out = _a6_mod.mlp_core(h, wg, wu, wd, gate_cap, up_cap)
            sconv_sc = getattr(M, "static_sconv_scale", None)
            if (
                pm_scale is not None
                and getattr(M, "G2_KERNEL", False)
                and getattr(M, "G2_BOUNDARY", False)
                and int(getattr(M, "G2_BWD2", 0)) >= 2
                and sconv_sc is not None
                and out.dtype in (torch.bfloat16, torch.float32)
            ):
                return sconv_sc(out, pm_sconv_w, same1, same2, same3, pm_scale)
            res = M.static_sconv(out, pm_sconv_w, same1, same2, same3).float()
            return res * pm_scale.float() if pm_scale is not None else res

        M._mlp_and_sconv_stock = orig_mlp_post
        M._mlp_normed_and_sconv_stock = orig_mlp_post_normed
        M._mlp_and_sconv = _mlp_and_sconv_a6
        M._mlp_normed_and_sconv = _mlp_normed_and_sconv_a6
        M._MLP_POST_STOCK = orig_mlp_post
        M._MLP_POST_NORMED_STOCK = orig_mlp_post_normed
        M._MLP_POST_A6 = _mlp_and_sconv_a6
        M._MLP_POST_NORMED_A6 = _mlp_normed_and_sconv_a6
        M._MLP_POST = _mlp_and_sconv_a6
        M._MLP_POST_NORMED = _mlp_normed_and_sconv_a6

        if orig_mlp_post_res is not None:
            def _mlp_normed_sconv_res_a6(
                h: torch.Tensor,
                wg: torch.Tensor,
                wu: torch.Tensor,
                wd: torch.Tensor,
                pm_sconv_w: torch.Tensor,
                same1: torch.Tensor,
                same2: torch.Tensor,
                same3: torch.Tensor,
                gate_cap: float,
                up_cap: float,
                pm_scale: torch.Tensor,
                residual: torch.Tensor,
                out_dtype: torch.dtype,
            ):
                if M.ACTIVE_KERNEL_SET == "v2_base" or not getattr(M, "USE_A6_MLP", True):
                    return orig_mlp_post_res(
                        h, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap, pm_scale, residual, out_dtype
                    )
                return (
                    residual
                    + _mlp_normed_and_sconv_a6(
                        h, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap, pm_scale
                    )
                ).to(out_dtype)

            M._mlp_normed_sconv_res_stock = orig_mlp_post_res
            M._mlp_normed_sconv_res = _mlp_normed_sconv_res_a6
            M._MLP_POST_RES_STOCK = orig_mlp_post_res
            M._MLP_POST_RES_A6 = _mlp_normed_sconv_res_a6
            M._MLP_POST_RES = _mlp_normed_sconv_res_a6

        if orig_mlp_post_res_k is not None:
            def _mlp_normed_sconv_res_k_a6(
                h: torch.Tensor,
                wg: torch.Tensor,
                wu: torch.Tensor,
                wd: torch.Tensor,
                pm_sconv_w: torch.Tensor,
                same1: torch.Tensor,
                same2: torch.Tensor,
                same3: torch.Tensor,
                gate_cap: float,
                up_cap: float,
                pm_scale: torch.Tensor,
                residual: torch.Tensor,
                out_dtype: torch.dtype,
                bwd2: int = 0,
            ):
                if M.ACTIVE_KERNEL_SET == "v2_base" or not getattr(M, "USE_A6_MLP", True):
                    return orig_mlp_post_res_k(
                        h, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap, pm_scale, residual, out_dtype, bwd2
                    )
                out = _a6_mod.mlp_core(h, wg, wu, wd, gate_cap, up_cap)
                return M.static_sconv_res(
                    out, pm_sconv_w, same1, same2, same3, pm_scale, residual, out_dtype == torch.bfloat16, bwd2
                )

            M._mlp_normed_sconv_res_k_stock = orig_mlp_post_res_k
            M._mlp_normed_sconv_res_k = _mlp_normed_sconv_res_k_a6
            M._MLP_POST_RES_K_STOCK = orig_mlp_post_res_k
            M._MLP_POST_RES_K_A6 = _mlp_normed_sconv_res_k_a6
            M._MLP_POST_RES_K = _mlp_normed_sconv_res_k_a6

        def _set_a6_mlp_enabled(enabled: bool) -> None:
            M.USE_A6_MLP = bool(enabled)
            M.A6_MODE = 3 if M.USE_A6_MLP else 0
            M._MLP_POST = M._MLP_POST_A6 if M.USE_A6_MLP else M._MLP_POST_STOCK
            M._MLP_POST_NORMED = M._MLP_POST_NORMED_A6 if M.USE_A6_MLP else M._MLP_POST_NORMED_STOCK
            if hasattr(M, "_MLP_POST_RES_A6"):
                M._MLP_POST_RES = M._MLP_POST_RES_A6 if M.USE_A6_MLP else M._MLP_POST_RES_STOCK
            if hasattr(M, "_MLP_POST_RES_K_A6"):
                M._MLP_POST_RES_K = M._MLP_POST_RES_K_A6 if M.USE_A6_MLP else M._MLP_POST_RES_K_STOCK

        def _set_a6_mode(mode: int) -> None:
            m = int(mode)
            if m <= 0:
                _set_a6_mlp_enabled(False)
                return
            _set_a6_mlp_enabled(True)
            M.A6_MODE = m
            sr39_m = getattr(M, "_SR39_FWD", None)
            sr40_m = getattr(M, "_SR40_BWD", None)
            if sr39_m is not None:
                sr39_m.register_into(_a6_mod)
            if m >= 3 and sr40_m is not None:
                sr40_m.register_into(_a6_mod)
                if os.environ.get("SR40_ENABLE_WGRAD_GL") != "1" or (
                    not hasattr(sr40_m, "_wgrad_fp32_tma_op")
                    and os.environ.get("SR40_ALLOW_ATOMIC_FP32_WGRAD") != "1"
                ):
                    _a6_mod.register_wgrad_backend(None)
            else:
                _a6_mod.register_bwd_backend(None)
                _a6_mod.register_bwd_and_act_backend(None)
                _a6_mod.register_wgrad_backend(None)

        def _compile_blocks_a6(also_stock: bool = False, **kw):
            if also_stock:
                try:
                    torch._dynamo.config.cache_size_limit = max(
                        64, int(getattr(torch._dynamo.config, "cache_size_limit", 8))
                    )
                except Exception:
                    pass
            orig_compile_blocks(**kw)
            M._MLP_POST_A6 = M._MLP_POST
            M._MLP_POST_NORMED_A6 = M._MLP_POST_NORMED
            if hasattr(M, "_MLP_POST_RES_A6"):
                M._MLP_POST_RES_A6 = M._MLP_POST_RES
            if hasattr(M, "_MLP_POST_RES_K_A6"):
                M._MLP_POST_RES_K_A6 = M._MLP_POST_RES_K
            if also_stock:
                M._MLP_POST_NORMED_STOCK = torch.compile(orig_mlp_post_normed, **kw)
                M._MLP_POST_STOCK = torch.compile(orig_mlp_post, **kw)
                if orig_mlp_post_res is not None:
                    M._MLP_POST_RES_STOCK = torch.compile(orig_mlp_post_res, **kw)
                if orig_mlp_post_res_k is not None:
                    M._MLP_POST_RES_K_STOCK = torch.compile(orig_mlp_post_res_k, **kw)
            _set_a6_mlp_enabled(M.USE_A6_MLP)

        M.set_a6_mlp_enabled = _set_a6_mlp_enabled
        M.set_a6_mode = _set_a6_mode
        M.compile_blocks = _compile_blocks_a6

        cls_mdl = getattr(M, "Inkling2Mini", None)
        if cls_mdl is not None and not getattr(cls_mdl, "_sr41_a6_hooked", False):
            orig_init = cls_mdl.__init__
            orig_init_weights = cls_mdl.init_weights
            orig_hidden = cls_mdl.hidden

            def _a6_mdl_init(self, *args, **kwargs):
                orig_init(self, *args, **kwargs)
                self._ws_dirty = True
                self.register_load_state_dict_post_hook(lambda mod, _ik: mod.mark_weights_dirty())

            @torch.no_grad()
            def _a6_init_weights(self, *args, **kwargs):
                res = orig_init_weights(self, *args, **kwargs)
                self._ws_dirty = True
                return res

            def _a6_hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
                a6_m = getattr(M, "_A6_MLP", None)
                if (
                    ids.is_cuda
                    and a6_m is not None
                    and getattr(M, "USE_A6_MLP", True)
                    and getattr(M, "ACTIVE_KERNEL_SET", "") != "v2_base"
                ):
                    a6_m.refresh_model_mlp_cache(self)
                elif a6_m is not None and getattr(self, "_a6_mlp_cache", None) is not None and (
                    not getattr(M, "USE_A6_MLP", True) or getattr(M, "ACTIVE_KERNEL_SET", "") == "v2_base"
                ):
                    a6_m.clear_model_mlp_cache(self)
                return orig_hidden(self, ids, cu_seqlens, max_seqlen, num_passes)

            cls_mdl.__init__ = _a6_mdl_init
            cls_mdl.init_weights = _a6_init_weights
            cls_mdl.hidden = _a6_hidden
            cls_mdl._sr41_a6_hooked = True

    M._sr41_a6_patched = True
    return M


install_a6_into_model = patch


def autotune_and_broadcast(
    M,
    device: torch.device,
    shapes: list[tuple[int, int, int]],
    rank: int = 0,
    world: int = 1,
    is_smoke: bool = False,
    print_rank0: bool = True,
    also_noslab: bool = False,
) -> list[str]:
    """Rank-0 SM90 autotune + ``dist.broadcast_object_list`` for Part A (``sr39``) & Part B (``sr40``).
    Safe on CPU / single-GPU / 8-GPU DDP (`sr-48` collective-safe error propagation).
    """
    import traceback
    import torch.distributed as dist

    all_lines: list[str] = []
    if device.type != "cuda" or getattr(M, "ACTIVE_KERNEL_SET", "") == "v2_base":
        return all_lines

    pk_modes = (True, False) if (also_noslab or not USE_SLAB) else (True,)
    sr39_mod = getattr(M, "_SR39_FWD", None)
    if sr39_mod is not None and hasattr(sr39_mod, "select_fwd_impl"):
        if is_smoke:
            sr39_mod.PICK_REPS = 6
        fwd_obj = [None, [], None]
        if rank == 0:
            try:
                ch39, ln39 = sr39_mod.select_fwd_impl(
                    device,
                    shapes,
                    save_gu_modes=(True, False),
                    has_packed_modes=pk_modes,
                    reps=(6 if is_smoke else 24),
                )
                fwd_obj = [ch39, ln39, None]
            except BaseException:
                fwd_obj = [None, [], traceback.format_exc()]
        if world > 1 and dist.is_available() and dist.is_initialized():
            dist.broadcast_object_list(fwd_obj, src=0)
        if fwd_obj[2] is not None:
            raise RuntimeError(f"sr39 select_fwd_impl failed on rank 0:\n{fwd_obj[2]}")
        sr39_mod.FWD_IMPL.clear()
        sr39_mod.FWD_IMPL.update(fwd_obj[0])
        for line in fwd_obj[1]:
            all_lines.append(line)
            if rank == 0 and print_rank0:
                print(line, flush=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    sr40_mod = getattr(M, "_SR40_BWD", None)
    if sr40_mod is not None and hasattr(sr40_mod, "select_bwd_impl"):
        bwd_obj = [None, [], None]
        if rank == 0:
            try:
                ch40, ln40 = sr40_mod.select_bwd_impl(
                    device,
                    shapes,
                    packed_modes=pk_modes,
                    iters=(6 if is_smoke else 20),
                )
                bwd_obj = [ch40, ln40, None]
            except BaseException:
                bwd_obj = [None, [], traceback.format_exc()]
        if world > 1 and dist.is_available() and dist.is_initialized():
            dist.broadcast_object_list(bwd_obj, src=0)
        if bwd_obj[2] is not None:
            raise RuntimeError(f"sr40 select_bwd_impl failed on rank 0:\n{bwd_obj[2]}")
        sr40_mod.BWD_IMPL.clear()
        sr40_mod.BWD_IMPL.update(bwd_obj[0])
        for line in bwd_obj[1]:
            all_lines.append(line)
            if rank == 0 and print_rank0:
                print(line, flush=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    return all_lines


def check_mlp_determinism_and_parity(
    device: torch.device,
    N: int = 4096,
    D: int = 2048,
    I: int = 5696,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> dict:
    """Block-level determinism (`0.0` rerun diff across fwd+bwd) and BF16-vs-FP64 parity check (#aad67c1 #37/#38)."""
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    g = torch.Generator(device=device)
    g.manual_seed(20261205)
    h0 = torch.randn((N, D), device=device, dtype=dt, generator=g) * 0.5
    wg0 = torch.randn((I, D), device=device, dtype=torch.float32, generator=g) * (D ** -0.5)
    wu0 = torch.randn((I, D), device=device, dtype=torch.float32, generator=g) * (D ** -0.5)
    wd0 = torch.randn((D, I), device=device, dtype=torch.float32, generator=g) * (I ** -0.5)
    dout0 = torch.randn((N, D), device=device, dtype=dt, generator=g) * 0.25

    def _run_stock():
        h = h0.detach().clone().requires_grad_(True)
        wg = wg0.detach().clone().requires_grad_(True)
        wu = wu0.detach().clone().requires_grad_(True)
        wd = wd0.detach().clone().requires_grad_(True)
        gt = F.linear(h, wg.to(dt)).float()
        up = F.linear(h, wu.to(dt)).float()
        act = (torch.tanh(gt / gate_cap) * gate_cap * torch.sigmoid(gt) * (torch.tanh(up / up_cap) * up_cap)).to(dt)
        out = F.linear(act, wd.to(dt))
        out.backward(dout0)
        return out.detach(), h.grad.detach(), wg.grad.detach(), wu.grad.detach(), wd.grad.detach()

    def _run_fp64():
        h = h0.detach().double().requires_grad_(True)
        wg = wg0.detach().double().requires_grad_(True)
        wu = wu0.detach().double().requires_grad_(True)
        wd = wd0.detach().double().requires_grad_(True)
        gt = F.linear(h, wg)
        up = F.linear(h, wu)
        act = torch.tanh(gt / gate_cap) * gate_cap * torch.sigmoid(gt) * (torch.tanh(up / up_cap) * up_cap)
        out = F.linear(act, wd)
        out.backward(dout0.double())
        return out.detach(), h.grad.detach(), wg.grad.detach(), wu.grad.detach(), wd.grad.detach()

    def _run_a6(use_sac: bool, use_slab_flag: bool):
        prev = USE_SLAB
        try:
            set_use_slab(use_slab_flag)
            h = h0.detach().clone().requires_grad_(True)
            wg = wg0.detach().clone().requires_grad_(True)
            wu = wu0.detach().clone().requires_grad_(True)
            wd = wd0.detach().clone().requires_grad_(True)
            if use_slab_flag and device.type == "cuda" and dt == torch.bfloat16:
                w_gu_s = torch.cat([wg.detach().to(dt), wu.detach().to(dt)], dim=0).contiguous()
                wd_s = wd.detach().to(dt).contiguous()
                pk = (int(wg.data_ptr()), int(wu.data_ptr()), int(wd.data_ptr()), int(wg.device.index or 0))
                _PTR_TO_PACKED[pk] = (w_gu_s, wd_s, _safe_ver(wg), _safe_ver(wu), _safe_ver(wd))
            try:
                fn = mlp_core_sac_mm if use_sac else mlp_core
                out = fn(h, wg, wu, wd, gate_cap, up_cap)
                out.backward(dout0)
            finally:
                _PTR_TO_PACKED.clear()
            return out.detach(), h.grad.detach(), wg.grad.detach(), wu.grad.detach(), wd.grad.detach()
        finally:
            set_use_slab(prev)

    def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
        diff = (a.double() - b.double()).norm().item()
        denom = max(1e-12, b.double().norm().item())
        return float(diff / denom)

    s_out, s_dh, s_dwg, s_dwu, s_dwd = _run_stock()
    r_out, r_dh, r_dwg, r_dwu, r_dwd = _run_fp64()
    a1 = _run_a6(use_sac=True, use_slab_flag=True)
    a2 = _run_a6(use_sac=True, use_slab_flag=True)
    a_ns = _run_a6(use_sac=True, use_slab_flag=False)

    with torch.inference_mode():
        inf1 = mlp_core(h0, wg0, wu0, wd0, gate_cap, up_cap)
        inf2 = mlp_core(h0, wg0, wu0, wd0, gate_cap, up_cap)
        inf_rerun_diff = float((inf1.float() - inf2.float()).abs().max().item())

    rerun_diffs = [float((t1.float() - t2.float()).abs().max().item()) for t1, t2 in zip(a1, a2)]
    max_rerun_diff = max(rerun_diffs)
    slab_vs_noslab_fwd = float((a1[0].float() - a_ns[0].float()).abs().max().item())
    a6_vs_stock_fwd_max = float((a1[0].float() - s_out.float()).abs().max().item())
    stock_vs_fp64 = [
        _rel(s_out, r_out), _rel(s_dh, r_dh), _rel(s_dwg, r_dwg), _rel(s_dwu, r_dwu), _rel(s_dwd, r_dwd)
    ]
    a6_vs_fp64 = [
        _rel(a1[0], r_out), _rel(a1[1], r_dh), _rel(a1[2], r_dwg), _rel(a1[3], r_dwu), _rel(a1[4], r_dwd)
    ]
    if max_rerun_diff != 0.0 or inf_rerun_diff != 0.0:
        raise AssertionError(
            f"A6 non-deterministic rerun diff: train={rerun_diffs}, inf={inf_rerun_diff}"
        )
    return {
        "shape": [int(N), int(D), int(I)],
        "max_rerun_diff_fwd_bwd": max_rerun_diff,
        "inf_rerun_diff": inf_rerun_diff,
        "slab_vs_noslab_fwd_max": slab_vs_noslab_fwd,
        "a6_vs_stock_fwd_max": round(a6_vs_stock_fwd_max, 8),
        "stock_rel_fp64_max": round(max(stock_vs_fp64), 6),
        "a6_rel_fp64_max": round(max(a6_vs_fp64), 6),
        "deterministic": True,
    }


