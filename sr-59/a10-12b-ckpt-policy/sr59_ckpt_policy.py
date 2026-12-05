"""Area A10 Part C (`sr-59`): Calibrated HBM-budget selective checkpoint planner,
window-exact microbatch fusion (`micro=2` vs `micro=1`), and segment-boundary resume verifier.

Designed for clean zero-overlap composition with:
  - Part A (`inkling_ckpt.py`: `_IAR2` + `_MLP_POST_NORMED` fused `split_block`), and
  - Part B (`sr43_sac_ckpt.py`: pluggable `"mlp_only"` / `"sac_mm"` modes via `register_ckpt_mode`).

Invariants (Rule 2 & Rule 12):
  - Exact same mathematical function and FP32 internal precision (no FP8, no TF32 where FP32 was used).
  - Leaves `130M`, `300M`, and `520M` (`checkpoint_loop=False`) 100% untouched (`["none"] * L`).
  - Safe under `torch.inference_mode()` (`use_ckpt=False` whenever `not torch.is_grad_enabled()`).
  - Zero changes to checkpoint keys (`model.pt`, `config.json`, `opt.rank_state_dict()`, `mtp_mod`).
"""
from __future__ import annotations

import gc
import math
import os
import sys
from typing import Callable

import torch
import torch.distributed as dist
import torch.nn.functional as F


LADDER_SHAPES: dict[str, dict] = {
    "130m": dict(
        layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64,
        qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0,
    ),
    "300m": dict(
        layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64,
        qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0,
    ),
    "520m": dict(
        layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64,
        qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=0,
    ),
    "1_2b": dict(
        layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128,
        qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=1,
    ),
}
LADDER_SHAPES["1.2b"] = LADDER_SHAPES["1_2b"]


# Pluggable per-layer checkpoint mode registry (for Part B `"mlp_only"`, `"sac_mm"`, etc.)
MODE_DISPATCH: dict[str, Callable] = {}
_BOUND_INKLING_CKPT = None
_BOUND_MODEL_MOD = None


def _sync_layer_fn_to_ckpt(name: str, fn: Callable) -> None:
    if _BOUND_INKLING_CKPT is not None and hasattr(_BOUND_INKLING_CKPT, "register_layer_fn"):
        _BOUND_INKLING_CKPT.register_layer_fn(
            str(name),
            lambda _m, blk, h, nb, msg, mt, _f=fn: _f(blk, h, nb, msg, mt),
        )


def register_ckpt_mode(name: str, fn: Callable) -> None:
    """Register a custom per-layer checkpoint callable `fn(blk, hidden_states, normed_blocks, messages, meta)`."""
    MODE_DISPATCH[str(name)] = fn
    _sync_layer_fn_to_ckpt(str(name), fn)


def bind_inkling_ckpt(model_mod, inkling_ckpt_mod) -> None:
    """Zero-`model.py`-diff binding onto Part A (`inkling_ckpt.py` `set_policy_fn` / `register_layer_fn`).

    Attaches `model.set_layer_ckpt_modes(modes)` at runtime without modifying `model.py` on disk or changing
    `state_dict` keys / `torch.inference_mode()` execution.
    """
    global _BOUND_INKLING_CKPT, _BOUND_MODEL_MOD
    _BOUND_MODEL_MOD = model_mod
    _BOUND_INKLING_CKPT = inkling_ckpt_mod
    try:
        torch._dynamo.config.recompile_limit = max(int(torch._dynamo.config.recompile_limit), 64)
        if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
            torch._dynamo.config.accumulated_recompile_limit = max(int(torch._dynamo.config.accumulated_recompile_limit), 256)
    except Exception:
        pass
    for k, fn in list(MODE_DISPATCH.items()):
        _sync_layer_fn_to_ckpt(k, fn)

    def _set_modes_method(self, modes: list[str] | tuple[str, ...]) -> None:
        apply_ckpt_modes(self, modes, inkling_ckpt_mod=inkling_ckpt_mod)

    model_mod.Inkling2Mini.set_layer_ckpt_modes = _set_modes_method


def apply_ckpt_modes(model, modes: list[str] | tuple[str, ...], inkling_ckpt_mod=None) -> list[str]:
    """Activate per-layer modes `modes[0..L-1]` on `model` via per-model `blk._a10_explicit_plan` + `set_policy_fn`."""
    L = len(model.layers)
    if len(modes) != L:
        raise ValueError(f"Expected {L} layer ckpt modes, got {len(modes)}")
    norm_modes = [str(m) for m in modes]
    model._a10_layer_ckpt_modes = list(norm_modes)
    mapped = tuple(
        "direct" if m in ("none", "off", "direct")
        else ("fused_split" if m == "split" else m)
        for m in norm_modes
    )
    for b in model.layers:
        b._a10_explicit_plan = mapped
    ic = inkling_ckpt_mod if inkling_ckpt_mod is not None else _BOUND_INKLING_CKPT
    if ic is not None and hasattr(ic, "set_policy_fn"):
        for k, fn in list(MODE_DISPATCH.items()):
            _sync_layer_fn_to_ckpt(k, fn)
        ic.set_policy_fn(lambda _M, blk, _h, _msgs, _L, _is_sl, _def=mapped: getattr(blk, "_a10_explicit_plan", _def))
    return norm_modes


def try_autoload_part_b_modes(model_mod=None, compile_cuda: bool = True) -> tuple[str, ...]:
    """Auto-discover optional Part B (`sr43_sac_ckpt`) modes (`sac_mm`, `sac_post`, `mlp_only`, `sac_ctx`)."""
    m_mod = model_mod if model_mod is not None else _BOUND_MODEL_MOD
    try:
        import sr43_sac_ckpt as _sac  # type: ignore
        if compile_cuda and torch.cuda.is_available() and hasattr(_sac, "compile_sac_helpers"):
            _sac.compile_sac_helpers()
        if hasattr(_sac, "register_modes"):
            try:
                _sac.register_modes(register_ckpt_mode, m_mod)
            except TypeError:
                _sac.register_modes(register_ckpt_mode)
        if m_mod is not None:
            for m_name, attr in (
                ("sac_full", "sac_full_block"),
                ("sac_mm_ns", "sac_mm_ns_block"),
                ("sac_mm", "sac_mm_block"),
                ("sac_post", "sac_post_block"),
                ("mlp_only", "mlp_only_block"),
                ("sac_ctx", "sac_ctx_block"),
            ):
                if m_name not in MODE_DISPATCH and hasattr(_sac, attr):
                    fn_raw = getattr(_sac, attr)
                    register_ckpt_mode(
                        m_name,
                        lambda blk, h, nb, msg, mt, _m=m_mod, _fn=fn_raw: _fn(_m, blk, h, nb, msg, mt),
                    )
    except ImportError:
        pass
    base = ["none", "split"]
    for k in MODE_DISPATCH:
        if k not in base:
            base.append(k)
    return tuple(base)


def uninstall(model_mod) -> None:
    """Restore stock `v1_130m` `M.grad_ckpt` and `M.Inkling2Mini.__init__` for unpatched baseline comparisons."""
    if hasattr(model_mod, "_a10_orig_grad_ckpt"):
        model_mod.grad_ckpt = model_mod._a10_orig_grad_ckpt
    if hasattr(model_mod.Inkling2Mini, "_a10_orig_init"):
        model_mod.Inkling2Mini.__init__ = model_mod.Inkling2Mini._a10_orig_init


def layer_unckpt_priority(mcfg: dict) -> list[int]:
    """Order layers `0..L-1` by descending `ms_recomp_saved / GiB_extra` and earliest backward free.

    1. Full-attention layers (`(li % full_every) == full_off`, e.g. `L15, L9, L3` at `1.2B`):
       uncheckpointing eliminates eager `dyn_sconv` (`31.4 ms/step`) + 3-way `_ar_nq` (`15.25 ms/step`)
       + MLP replay, giving ~2.4x higher `ms/GiB` than sliding layers.
    2. Top layer `L - 1` (`L17` at `1.2B`), eliminating the backward-entry `_post` replay HBM spike
       before any layer frees saved activations.
    3. Remaining sliding layers ordered strictly late-to-early (`L16 -> L0`), freeing saved activations
       earliest in reverse-mode autodiff and prioritizing deeper `BlockAttnRes` fan-in (`NB = li // 3`).
    """
    L = int(mcfg["layers"])
    full_every = max(1, int(mcfg.get("full_attn_every", 6)))
    full_off = int(mcfg.get("full_attn_offset", 3)) % full_every

    full_layers = []
    top_layer = []
    other_sliding = []
    for li in range(L - 1, -1, -1):
        is_full = ((li % full_every) == full_off)
        if is_full:
            full_layers.append(li)
        elif li == L - 1:
            top_layer.append(li)
        else:
            other_sliding.append(li)
    return full_layers + top_layer + other_sliding


def build_hybrid_sac_modes(
    mcfg: dict,
    k_primary: int,
    primary_mode: str = "sac_mm",
    secondary_mode: str = "split",
    k_secondary: int | None = None,
    tertiary_mode: str | None = None,
) -> list[str]:
    """Assign `primary_mode` to top `k_primary` priority layers, optional `secondary_mode` to next `k_secondary`
    layers, and `tertiary_mode` (or `secondary_mode`) to the remaining early sliding layers.
    """
    L = int(mcfg["layers"])
    prio = layer_unckpt_priority(mcfg)
    kp = max(0, min(L, int(k_primary)))
    if k_secondary is None or tertiary_mode is None:
        modes = [secondary_mode] * L
        for li in prio[:kp]:
            modes[li] = primary_mode
        return modes
    ks = max(0, min(L - kp, int(k_secondary)))
    modes = [tertiary_mode] * L
    for li in prio[:kp]:
        modes[li] = primary_mode
    for li in prio[kp : kp + ks]:
        modes[li] = secondary_mode
    return modes


def build_k_unckpt_modes(mcfg: dict, k_none: int, fallback_mode: str = "split") -> list[str]:
    """Return `modes[0..L-1]` with the top `k_none` priority layers set to `'none'` and the rest `fallback_mode`."""
    return build_hybrid_sac_modes(mcfg, k_primary=k_none, primary_mode="none", secondary_mode=fallback_mode)


def _is_sr63_cudagraph_active(model_mod) -> bool:
    """Detect whether `sr63_cuda_graphs.GraphedTrunkEngine` is active or configured for checkpointed `1.2B`.

    - Explicit `model_mod._SR63_GRAPHED_ACTIVE` (`True` on `GraphedTrunkEngine.__init__`, `False` on `uninstall_graphed_trunk`)
      takes precedence.
    - Before `GraphedTrunkEngine.__init__` (e.g., during `A11 Part C` `run_parallel_compile_warmup`), checks whether
      `sr63_cuda_graphs` is loaded and `--cuda_graphs` / `NANOTB_CUDA_GRAPHS` / `NANOTB_CUDA_GRAPHS_CKPT` are enabled.
    """
    if model_mod is None:
        return False
    explicit = getattr(model_mod, "_SR63_GRAPHED_ACTIVE", None)
    if explicit is not None:
        return bool(explicit)
    flag = getattr(model_mod, "USE_CUDA_GRAPHS", None)
    if flag is not None:
        return bool(flag)
    if "sr63_cuda_graphs" not in sys.modules:
        return False
    if os.environ.get("NANOTB_CUDA_GRAPHS", "1") in ("0", "false", "False"):
        return False
    if os.environ.get("NANOTB_CUDA_GRAPHS_CKPT", "1") in ("0", "false", "False"):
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


def _estimate_sr63_cudagraph_bytes(
    L: int, full_every: int, full_off: int, D: int, H: int, KV: int, hd: int, N_micro: int
) -> float:
    """Non-shared HBM overhead when `sr63_cuda_graphs` captures `K + 1` Super-Segments into a private
    `torch.cuda.graph_pool_handle()` alongside the default PyTorch caching allocator:
      - `sr63 v2` (`4e77c6093`, zero-copy inter-segment `static_inputs` sharing): `~10.63 GiB` at `1.2B` (`N=32,768`).
      - `sr63 v1` (`069f389bf`, cloned `static_inputs`): `~12.50 GiB` at `1.2B` (`N=32,768`).
    """
    K = sum(1 for li in range(L) if full_every > 0 and ((li - full_off) % full_every == 0))
    N = float(N_micro)
    q_dim = float(H * hd)
    kv_dim = float(KV * hd)
    d_f = float(D)
    sr63 = sys.modules.get("sr63_cuda_graphs")
    zero_copy_v2 = False
    if sr63 is not None:
        eng_cls = getattr(sr63, "GraphedTrunkEngine", None)
        cap_fn = getattr(eng_cls, "capture", None) if eng_cls is not None else None
        if cap_fn is not None and hasattr(cap_fn, "__code__"):
            zero_copy_v2 = "captured_all_nbs" in cap_fn.__code__.co_varnames
    static_in_default = (float(K) * N * q_dim * 2.0) if zero_copy_v2 else (float(K * (3 + K)) * N * d_f * 2.0)
    static_go_default = (float(K) * (q_dim + 2.0 * kv_dim + 4.0 * d_f) + d_f) * N * 2.0
    mempool_io_pin = (2.0 * float(K) * (q_dim + kv_dim + 4.0 * d_f) + 2.0 * d_f) * N * 2.0
    pool_isolation_ws = 26.0 * N * d_f * 2.0
    return static_in_default + static_go_default + mempool_io_pin + pool_isolation_ws


def estimate_peak_hbm_gib(
    mcfg: dict,
    N_micro: int,
    modes: list[str],
    world: int = 8,
    n_micro: int = 4,
    ce_chunk: int = 16384,
    mtp_cap_micro: int = 768,
    mtp_active: bool = True,
) -> float:
    """Calibrated analytical peak HBM estimator (in GiB) anchored to live 8xH100 `1.2B` (`Job 7` `33.49–34.20 GiB`)
    and AOTAutograd min-cut saved-tensor byte measurements (`_ckpt_sconv_and_scale` enabled).

    At `1.2B` (`18L, D=2048, I=5696, H=16/4, hd=128`):
      - `micro=1` (`N=32,768`): `split` `~33.95 GiB`, `mlp_only` `~47.97 GiB`, `sac_post` `~55.12 GiB`,
        `sac14_post4` `~61.07 GiB`, `sac_mm` (`18/18` zero-GEMM-replay) `~62.24 GiB`.
      - `micro=2` (`N=65,536`): `split` `~47.08 GiB`, `m2_mlp11_sp7` `~65.59 GiB`, `m2_sac3_mlp5_sp10` `~66.35 GiB`.
    """
    L = int(mcfg["layers"])
    D = int(mcfg["hidden"])
    I = int(mcfg["inter"])
    H = int(mcfg["heads"])
    KV = int(mcfg["kv_heads"])
    hd = int(mcfg["head_dim"])
    V = int(mcfg.get("vocab", 32768))
    d_rel = int(mcfg.get("d_rel", 16))
    full_every = int(mcfg.get("full_attn_every", 6))
    full_off = int(mcfg.get("full_attn_offset", 3))
    ar_stride = int(mcfg.get("n_layers_per_attn_res_block", 3))
    N = float(N_micro)
    gib = float(2 ** 30)

    q_dim = H * hd
    kv_dim = KV * hd
    rel_dim = H * d_rel
    per_layer_params = (
        D * (q_dim + 2 * kv_dim + H + rel_dim)
        + D * (q_dim + q_dim)
        + D * (2 * I + I)
        + 16 * D
    )
    total_params = 2.0 * V * D + L * per_layer_params
    static_bytes = total_params * (2.0 + 4.0 + 16.0 / max(1, int(world))) + V * D * 2.0

    ce_eff = min(int(ce_chunk), int(N_micro))
    ce_bytes = ce_eff * V * 2.0 + V * D * 4.0 * (2.0 if n_micro > 1 else 1.0)
    mtp_bytes = (int(mtp_cap_micro) * V * 2.0 + 24.0 * D * D * 4.0) if mtp_active else 0.0
    a6_mod = getattr(_BOUND_MODEL_MOD, "_A6_MLP", None) if _BOUND_MODEL_MOD is not None else None
    a6_active = bool(
        a6_mod is not None
        and getattr(_BOUND_MODEL_MOD, "USE_A6_MLP", True)
        and int(getattr(_BOUND_MODEL_MOD, "A6_MODE", 3)) >= 2
        and bool(getattr(a6_mod, "ENABLED", True))
        and getattr(_BOUND_MODEL_MOD, "ACTIVE_KERNEL_SET", "") != "v2_base"
    )
    # `refresh_model_mlp_cache` allocates `L * 3 * I * D * 2` bytes (`+1.17 GiB` at `1.2B`) of packed BF16 weights
    a6_slab_bytes = (float(L) * 3.0 * float(I) * float(D) * 2.0) if a6_active else 0.0
    # `sr63_cuda_graphs.GraphedTrunkEngine` holds static segment I/O + private `graph_pool_handle()`
    sr63_active = bool(mcfg.get("checkpoint_loop", True)) and _is_sr63_cudagraph_active(_BOUND_MODEL_MOD)
    sr63_graphed_bytes = (
        _estimate_sr63_cudagraph_bytes(L, full_every, full_off, D, H, KV, hd, N_micro) if sr63_active else 0.0
    )
    base_floor = static_bytes + ce_bytes + mtp_bytes + a6_slab_bytes + sr63_graphed_bytes + 11.08 * gib

    # Net extra bytes per token OVER `split_b` (AOTAutograd min-cut + Wave-3 `_SacSconv*Fn`)
    a6_saves_act = (
        a6_active
        and (not hasattr(a6_mod, "mlp_core_sac_mm"))
        and bool(getattr(a6_mod, "SAVES_ACT", True))
    )
    a6_extra_bpt = (2.0 * I) if a6_saves_act else 0.0
    bpt_pre_sl = 4.0 * D + 2.0 * kv_dim + 128.0
    bpt_pre_fl = 10.0 * D + 20.0 * kv_dim + 128.0
    bpt_sac_attn_res = 4.0 * D
    bpt_mlp_only = 2.0 * D
    bpt_sac_mm_mlp = 4.0 * D + 4.0 * I + a6_extra_bpt
    # AOTAutograd `_MLP_POST_NORMED` saves 3x FP32 `[N, I]` (`12*I`) + BF16 `act` (`2*I`) + `m_h/out/sconv` (`6*D`)
    bpt_direct_mlp = 10.0 * D + 14.0 * I

    layer_saved: list[float] = []
    layer_spike: list[float] = []
    for li, mode in enumerate(modes):
        is_full = full_every > 0 and ((li - full_off) % full_every == 0)
        is_boundary = ar_stride > 0 and ((li + 1) % ar_stride == 0) and (li < L - 1)
        b_pre = bpt_pre_fl if is_full else bpt_pre_sl
        split_b = N * (4.0 * D + 4.0 * q_dim + 4.0 * kv_dim + 4.0 * H + 2.0 * rel_dim + (2.0 * D if is_boundary else 0.0))
        if mode in ("split", "fused_split", "legacy_split"):
            sav = split_b
            spk = N * (8.0 * I + 10.0 * D)
        elif mode == "sac_post":
            sav = split_b + 1.03 * N * (bpt_sac_attn_res + bpt_sac_mm_mlp)
            spk = N * (3.0 * I + 8.0 * D)
        elif mode == "mlp_only":
            sav = split_b + 1.03 * N * (b_pre + bpt_sac_attn_res + bpt_mlp_only)
            spk = N * (8.0 * I + 6.0 * D)
        elif mode in ("sac_mm_ns", "sac_full"):
            sav = split_b + 1.03 * N * (b_pre + bpt_sac_attn_res + bpt_sac_mm_mlp + 4.0 * D)
            spk = N * (3.0 * I + 5.0 * D)
        elif mode in ("sac_mm", "sac_ctx"):
            sav = split_b + 1.03 * N * (b_pre + bpt_sac_attn_res + bpt_sac_mm_mlp)
            spk = N * (3.0 * I + 5.0 * D)
        else:  # `"none"` / `"direct"`
            sav = split_b + 1.05 * N * (b_pre + bpt_direct_mlp)
            spk = N * (4.0 * I + 6.0 * D)
        layer_saved.append(sav)
        layer_spike.append(spk)

    # Simulate forward/CE peak and reverse-mode autodiff (`L-1 -> 0`) freeing top-layer activations before lower-layer replay
    any_unckpt = any(m not in ("split", "fused_split", "legacy_split") for m in modes)
    live_cal = (2.65 * gib if N_micro >= 65536 else 2.45 * gib) if any_unckpt else 0.0
    cur_act = sum(layer_saved)
    peak = base_floor + live_cal + cur_act + N * 6.0 * D
    for li in range(L - 1, -1, -1):
        peak = max(peak, base_floor + live_cal + cur_act + layer_spike[li])
        cur_act -= 0.90 * layer_saved[li]
    return peak / gib


def plan_layer_modes(
    mcfg: dict,
    N_micro: int,
    world: int = 8,
    n_micro: int = 4,
    mtp_active: bool = True,
    available_modes: tuple[str, ...] = ("none", "split"),
    mem_cap_gib: float = 68.0,
    device_total_gib: float | None = None,
) -> list[str]:
    """Select the fastest per-layer checkpoint schedule fitting strictly within `mem_cap_gib`.

    Leaves `checkpoint_loop=False` (`130M`, `300M`, `520M`) 100% untouched (`["none"] * L`).
    """
    L = int(mcfg["layers"])
    if not bool(mcfg.get("checkpoint_loop", True)):
        return ["none"] * L

    cap = float(mem_cap_gib)
    if device_total_gib is not None and device_total_gib > 0:
        cap = min(cap, float(device_total_gib) - 11.0)

    avail = set(available_modes)
    # 1. Zero-GEMM-replay knapsack (`sac_mm_ns` -> `sac_mm` -> `sac_post` -> `mlp_only` -> `split`) when Part B is loaded
    tier_pairs: list[tuple[str, str]] = []
    top_ns = "sac_mm_ns" if "sac_mm_ns" in avail else ("sac_full" if "sac_full" in avail else None)
    if top_ns is not None and "sac_mm" in avail:
        tier_pairs.append((top_ns, "sac_mm"))
    if "sac_mm" in avail and "sac_post" in avail:
        tier_pairs.append(("sac_mm", "sac_post"))
    if "sac_mm" in avail and "mlp_only" in avail:
        tier_pairs.append(("sac_mm", "mlp_only"))
    if "sac_post" in avail and "mlp_only" in avail:
        tier_pairs.append(("sac_post", "mlp_only"))
    if "mlp_only" in avail:
        tier_pairs.append(("mlp_only", "split"))
    tier_pairs.append(("none", "split"))

    for top_m, fb_m in tier_pairs:
        for k_top in range(L, -1, -1):
            cand = build_hybrid_sac_modes(mcfg, k_primary=k_top, primary_mode=top_m, secondary_mode=fb_m)
            est = estimate_peak_hbm_gib(
                mcfg, N_micro=N_micro, modes=cand, world=world, n_micro=n_micro, mtp_active=mtp_active
            )
            if est <= cap:
                return cand
    return ["split"] * L


_AUTO_POLICY_CACHE: dict[tuple, tuple[str, ...]] = {}


def install_a11_sr63_bridge(model_mod, inkling_ckpt_mod) -> bool:
    """Zero-peer-edit runtime bridge for Area A11 (`sr63_cuda_graphs.GraphedTrunkEngine`):
      1. Marks `model_mod._SR63_GRAPHED_ACTIVE = True` when `GraphedTrunkEngine` is constructed with `use_ckpt=True`
         so `estimate_peak_hbm_gib` reserves `+7.50 GiB` for super-segment static boundary I/O + private `CUDAGraph` pool.
      2. Routes `sr63_cuda_graphs._full_block_pre` & `_full_block_post` (`L3, L9, L15`) through uncheckpointed `_FULL_PRE`
         and `sr43_sac_ckpt.sr63_full_block_post_sac` (`0` `_torch_ckpt` frames, `0` GEMM replay) whenever `plan[idx]` is
         `sac_mm_ns` / `sac_full` / `sac_mm` / `sac_post` / `mlp_only`.
    """
    import sys
    sr63 = sys.modules.get("sr63_cuda_graphs")
    if sr63 is None:
        return False
    if getattr(sr63, "_a10_sr59_bridged", False):
        return True

    eng_cls = getattr(sr63, "GraphedTrunkEngine", None)
    if eng_cls is not None and not getattr(eng_cls, "_a10_init_wrapped", False):
        orig_eng_init = eng_cls.__init__

        def _wrapped_eng_init(self, M_mod, model, opt, N_micro, eos_id, *args, **kwargs):
            if bool(model.c.get("checkpoint_loop", True)):
                M_mod._SR63_GRAPHED_ACTIVE = True
                _AUTO_POLICY_CACHE.clear()
                if hasattr(inkling_ckpt_mod, "_PLAN_CACHE"):
                    inkling_ckpt_mod._PLAN_CACHE.clear()
            return orig_eng_init(self, M_mod, model, opt, N_micro, eos_id, *args, **kwargs)

        eng_cls.__init__ = _wrapped_eng_init
        eng_cls._a10_init_wrapped = True

    orig_uninst = getattr(sr63, "uninstall_graphed_trunk", None)
    if callable(orig_uninst) and not getattr(orig_uninst, "_a10_wrapped", False):
        def _wrapped_uninst(model, opt=None, *args, **kwargs):
            eng = getattr(model, "_cuda_graph_engine", None)
            m_mod = getattr(eng, "M", model_mod)
            if m_mod is not None and hasattr(m_mod, "_SR63_GRAPHED_ACTIVE"):
                m_mod._SR63_GRAPHED_ACTIVE = False
                _AUTO_POLICY_CACHE.clear()
                if hasattr(inkling_ckpt_mod, "_PLAN_CACHE"):
                    inkling_ckpt_mod._PLAN_CACHE.clear()
            return orig_uninst(model, opt=opt, *args, **kwargs)

        _wrapped_uninst._a10_wrapped = True
        sr63.uninstall_graphed_trunk = _wrapped_uninst

    orig_fpre = getattr(sr63, "_full_block_pre", None)
    orig_fpost = getattr(sr63, "_full_block_post", None)
    already_sac_aware = (
        callable(orig_fpost)
        and hasattr(orig_fpost, "__code__")
        and (
            "sac_full_attn_post" in orig_fpost.__code__.co_names
            or "sr63_full_block_post_sac" in orig_fpost.__code__.co_names
        )
    )
    if callable(orig_fpre) and callable(orig_fpost) and not already_sac_aware:
        def _bridged_full_block_pre(M_mod, blk, hidden_states, normed_blocks, meta, use_ckpt):
            if use_ckpt and hasattr(inkling_ckpt_mod, "_resolve_plan"):
                plan = inkling_ckpt_mod._resolve_plan(M_mod, blk, hidden_states, None)
                idx = int(getattr(blk, "layer_idx", -1))
                lmode = plan[idx] if 0 <= idx < len(plan) else "fused_split"
                if lmode in ("direct", "sac_full", "sac_mm_ns", "sac_mm", "mlp_only"):
                    return orig_fpre(M_mod, blk, hidden_states, normed_blocks, meta, False)
            return orig_fpre(M_mod, blk, hidden_states, normed_blocks, meta, use_ckpt)

        def _bridged_full_block_post(M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, meta, use_ckpt):
            if use_ckpt and hasattr(inkling_ckpt_mod, "_resolve_plan"):
                plan = inkling_ckpt_mod._resolve_plan(M_mod, blk, hidden_states, None)
                idx = int(getattr(blk, "layer_idx", -1))
                lmode = plan[idx] if 0 <= idx < len(plan) else "fused_split"
                sac = sys.modules.get("sr43_sac_ckpt")
                if sac is not None and lmode in ("sac_full", "sac_mm_ns", "sac_mm", "sac_post", "mlp_only"):
                    return sac.sr63_full_block_post_sac(
                        M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, meta,
                        save_sc=(lmode in ("sac_full", "sac_mm_ns")), mode=lmode,
                    )
                if lmode == "direct":
                    return orig_fpost(M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, meta, False)
            return orig_fpost(M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, meta, use_ckpt)

        sr63._full_block_pre = _bridged_full_block_pre
        sr63._full_block_post = _bridged_full_block_post

    sr63._a10_sr59_bridged = True
    return True


def install(
    model_mod,
    inkling_ckpt_mod,
    mem_cap_gib: float = 68.0,
    compile_helpers: bool = True,
    compile_cuda: bool | None = None,
) -> tuple[str, ...]:
    """One-line integration for `v1_130m/train.py` or `train_ot_ink.py` (`sr59_ckpt_policy.install(M, inkling_ckpt)`).

    Binds Part A (`inkling_ckpt`) + auto-discovers Part B (`sr43_sac_ckpt`) + installs a cached dynamic `POLICY_FN`
    backed by `plan_layer_modes` so `M.grad_ckpt(blk, ...)` automatically selects the calibrated `<= mem_cap_gib`
    per-layer schedule at `1.2B` while leaving `130M`/`300M`/`520M` (`checkpoint_loop=False`) 100% untouched.
    """
    eff_compile = bool(compile_helpers if compile_cuda is None else compile_cuda)
    try:
        if hasattr(torch._dynamo.config, "cache_size_limit"):
            torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 128)
        if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
            torch._dynamo.config.accumulated_cache_size_limit = max(int(torch._dynamo.config.accumulated_cache_size_limit), 1024)
        if hasattr(torch._dynamo.config, "recompile_limit"):
            torch._dynamo.config.recompile_limit = max(int(torch._dynamo.config.recompile_limit), 128)
        if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
            torch._dynamo.config.accumulated_recompile_limit = max(int(torch._dynamo.config.accumulated_recompile_limit), 1024)
    except Exception:
        pass
    if not hasattr(model_mod, "_a10_orig_grad_ckpt"):
        model_mod._a10_orig_grad_ckpt = model_mod.grad_ckpt
    if not hasattr(model_mod.Inkling2Mini, "_a10_orig_init"):
        model_mod.Inkling2Mini._a10_orig_init = model_mod.Inkling2Mini.__init__
    inkling_ckpt_mod.patch(model_mod)
    bind_inkling_ckpt(model_mod, inkling_ckpt_mod)
    avail = try_autoload_part_b_modes(model_mod, compile_cuda=eff_compile)
    install_a11_sr63_bridge(model_mod, inkling_ckpt_mod)

    def _dynamic_policy(_M, blk, hidden_states: torch.Tensor, messages, L: int, is_sl: tuple[bool, ...]) -> tuple[str, ...]:
        install_a11_sr63_bridge(_M, inkling_ckpt_mod)
        explicit = getattr(blk, "_a10_explicit_plan", None)
        if explicit is not None and len(explicit) == L:
            return explicit
        n_passes = int(getattr(blk, "_a10_num_passes", 1))
        if n_passes > 1 or messages is not None or not hidden_states.is_cuda:
            return ("fused_split",) * L
        I, D = blk.gate_proj.weight.shape
        H, KV, hd = int(blk.H), int(blk.KV), int(blk.hd)
        N = int(hidden_states.shape[0])
        world = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 8
        idx = 0 if hidden_states.device.index is None else int(hidden_states.device.index)
        total_gib = round(float(torch.cuda.get_device_properties(idx).total_memory) / float(2 ** 30), 2)
        a6_m = getattr(_M, "_A6_MLP", None)
        a6_on = bool(
            a6_m is not None
            and getattr(_M, "USE_A6_MLP", True)
            and int(getattr(_M, "A6_MODE", 3)) >= 2
            and bool(getattr(a6_m, "ENABLED", True))
            and getattr(_M, "ACTIVE_KERNEL_SET", "") != "v2_base"
        )
        a6_saves = bool(
            a6_on
            and (not hasattr(a6_m, "mlp_core_sac_mm"))
            and getattr(a6_m, "SAVES_ACT", True)
        )
        sr63_on = _is_sr63_cudagraph_active(_M)
        key = (L, is_sl, D, I, H, KV, hd, N, world, total_gib, round(float(mem_cap_gib), 2), avail, a6_on, a6_saves, sr63_on)
        cached = _AUTO_POLICY_CACHE.get(key)
        if cached is not None:
            return cached
        full_indices = [i for i, s in enumerate(is_sl) if not s]
        full_off = full_indices[0] if full_indices else 3
        full_every = (full_indices[1] - full_indices[0]) if len(full_indices) >= 2 else 6
        mcfg_inferred = {
            "layers": L, "hidden": D, "inter": I, "heads": H, "kv_heads": KV, "head_dim": hd,
            "vocab_size": 32768, "checkpoint_loop": True, "loop_num_passes": n_passes,
            "full_attn_every": full_every, "full_attn_offset": full_off,
        }
        n_micro_est = max(1, (4 * 32768) // max(32768, N))
        modes = plan_layer_modes(
            mcfg_inferred, N_micro=N, world=world, n_micro=n_micro_est,
            mtp_active=True, available_modes=avail, mem_cap_gib=mem_cap_gib, device_total_gib=total_gib,
        )
        mapped = tuple(
            "direct" if m in ("none", "off", "direct")
            else ("fused_split" if m == "split" else m)
            for m in modes
        )
        _AUTO_POLICY_CACHE[key] = mapped
        return mapped

    if hasattr(inkling_ckpt_mod, "set_policy_fn"):
        inkling_ckpt_mod.set_policy_fn(_dynamic_policy)
    return avail


def prepare_window_exact_micro_inputs(
    ids_bl: torch.Tensor,
    cats_bl: torch.Tensor,
    micro: int,
    eos_id: int,
    w_lut_cur: torch.Tensor,
    beta_conj_cur: float,
    phi_lut_gpu: torch.Tensor,
    conj_cat_lut: torch.Tensor,
    mtp_active: bool,
    lam2_cur: float,
    lam3_cur: float,
    mtp_cat_lut: torch.Tensor,
    mtp_cap_per_window: int,
    doc_boundaries_fn: Callable,
):
    """Build `n_micro = bl // micro` microbatches while keeping per-window `mtp` `topk` and RNG draws
    100% bit-identical to `micro = 1` (`1` window per microbatch).
    """
    device = ids_bl.device
    bl, T = ids_bl.shape
    n_micro = bl // micro

    # Step 1: Perform per-window target/mask prep and RNG `jitter` + `topk(k=mtp_cap_per_window)` in exact
    # window order `w = 0 .. bl - 1` (identical RNG call count, shapes, and selected indices as `micro=1`).
    win_records = []
    w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
    w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
    w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)

    for w in range(bl):
        ids_w = ids_bl[w : w + 1]
        cats_w = cats_bl[w : w + 1]

        tgt_w = torch.roll(ids_w, -1, dims=1)
        cat_tgt_w = torch.roll(cats_w, -1, dims=1)
        boundary = (ids_w == eos_id) | (tgt_w == eos_id)
        boundary[:, -1] = True
        valid = (~boundary).reshape(-1)
        vf = valid.to(torch.float32)

        ids_1d = ids_w.reshape(-1)
        tgt_1d = tgt_w.reshape(-1)
        cat_idx = cat_tgt_w.reshape(-1).long()

        w_m = w_lut_cur.index_select(0, cat_idx) * vf
        a_mask_m = ((cat_idx == 6) | (cat_idx == 7)).to(torch.float32) * vf
        w_tot_sum = w_tot_sum + w_m.sum()

        if beta_conj_cur > 0.0:
            raw_phi = phi_lut_gpu.index_select(0, tgt_1d)
            use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
            conj_m = torch.where(use_conj, raw_phi, -1)
        else:
            conj_m = None

        idx2 = idx3 = w2_sel = w3_sel = None
        if mtp_active:
            N_loc = valid.shape[0]
            if lam2_cur > 0.0 and N_loc >= 2:
                valid2 = valid[:-1] & valid[1:]
                w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                k2 = min(int(mtp_cap_per_window), N_loc - 1)
                jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                w2_sel = w2_cand.index_select(0, idx2)
                w2_tot_sum = w2_tot_sum + w2_sel.sum()
            if lam3_cur > 0.0 and N_loc >= 3:
                valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                k3 = min(int(mtp_cap_per_window), N_loc - 2)
                jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                w3_sel = w3_cand.index_select(0, idx3)
                w3_tot_sum = w3_tot_sum + w3_sel.sum()

        win_records.append((ids_1d, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))

    # Step 2: Group `micro` consecutive windows into each microbatch `[micro * T]`.
    micro_inputs = []
    for m_i in range(n_micro):
        w_lo = m_i * micro
        w_hi = w_lo + micro
        ids_2d = ids_bl[w_lo:w_hi]
        cu, mx = doc_boundaries_fn(ids_2d, eos_id=eos_id)
        if micro == 1:
            ids_1d, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel = win_records[w_lo]
        else:
            recs = win_records[w_lo:w_hi]
            ids_1d = torch.cat([r[0] for r in recs], dim=0)
            tgt_1d = torch.cat([r[1] for r in recs], dim=0)
            w_m = torch.cat([r[2] for r in recs], dim=0)
            a_mask_m = torch.cat([r[3] for r in recs], dim=0)
            conj_m = torch.cat([r[4] for r in recs], dim=0) if beta_conj_cur > 0.0 else None
            if mtp_active and lam2_cur > 0.0 and recs[0][5] is not None:
                idx2 = torch.cat([r[5] + j * T for j, r in enumerate(recs) if r[5] is not None], dim=0)
                w2_sel = torch.cat([r[6] for r in recs if r[6] is not None], dim=0)
            else:
                idx2 = w2_sel = None
            if mtp_active and lam3_cur > 0.0 and recs[0][7] is not None:
                idx3 = torch.cat([r[7] + j * T for j, r in enumerate(recs) if r[7] is not None], dim=0)
                w3_sel = torch.cat([r[8] for r in recs if r[8] is not None], dim=0)
            else:
                idx3 = w3_sel = None
        micro_inputs.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))

    return micro_inputs, w_tot_sum, w2_tot_sum, w3_tot_sum


def apply_window_exact_head_dropout(h: torch.Tensor, p: float, T: int, training: bool) -> torch.Tensor:
    """Apply `F.dropout` per `[T, D]` window slice so RNG philox draws match `micro=1` identically."""
    if p <= 0.0 or not training:
        return h
    N = h.shape[0]
    if N <= T or (N % T) != 0:
        return F.dropout(h, p=p, training=True)
    n_win = N // T
    return torch.cat([F.dropout(h[w * T : (w + 1) * T], p=p, training=True) for w in range(n_win)], dim=0)


def make_worst_case_32k_doc_batch(bl: int, T: int, vocab_size: int, eos_id: int, seed: int, rank: int, device: torch.device):
    """Construct a synthetic `[bl, T]` batch with ZERO internal `eos_id` tokens (`max_seqlen = T = 32,768`)
    and dense `<tool_call>` category tags (`cat=6`) to stress peak `FA3` + `TF-MTP-{2,3}` + `FusedDenseBF16CE` HBM.
    """
    g = torch.Generator(device="cpu").manual_seed(91000 + int(seed) * 31 + int(rank))
    ids = torch.randint(0, int(vocab_size) - 1, (bl, T), generator=g, dtype=torch.int64)
    ids = torch.where(ids >= int(eos_id), ids + 1, ids)
    cats = torch.full((bl, T), 6, dtype=torch.uint8)
    return ids.to(device), cats.to(device)


def _capture_local_shared_opt_cpu(opt) -> dict:
    """Capture replicated shared optimizer buffers directly to host RAM on every rank (zero 2.7 GiB NCCL pickle broadcast)."""
    return {
        "w_act_tot": {k: v.detach().cpu().clone() for k, v in opt.w_act_tot.items()},
        "head_act_pad": opt.head_act_pad.detach().cpu().clone(),
        "adam_state": _clone_to_cpu(opt.adam.state_dict()),
        "swa_adam": None if opt.swa_adam is None else [x.detach().cpu().clone() for x in opt.swa_adam],
        "swa_late_adam": None if opt.swa_late_adam is None else [x.detach().cpu().clone() for x in opt.swa_late_adam],
        "ema_fast_adam": None if opt.ema_fast_adam is None else [x.detach().cpu().clone() for x in opt.ema_fast_adam],
        "ema_slow_adam": None if opt.ema_slow_adam is None else [x.detach().cpu().clone() for x in opt.ema_slow_adam],
    }


def capture_segment_snapshot(model, opt, mtp_mod, mtp_opt, rank: int, device: torch.device) -> dict:
    """Capture a full training segment-boundary checkpoint (`model`, `opt.rank_state_dict()`, `mtp_mod`, `mtp_opt`,
    exported folded eval keys, and per-rank CPU/CUDA RNG state) in host memory.
    """
    shared_keys = (
        "w_act_tot", "head_act_pad", "adam_state",
        "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam",
    )
    opt_sd = _clone_to_cpu(opt.rank_state_dict())
    shared_sd = {k: _clone_nested(opt_sd.get(k)) for k in shared_keys} if rank == 0 else _capture_local_shared_opt_cpu(opt)
    folded = opt.export_folded_eval_state_dict(use_ema_slow=False)
    folded_keys = sorted(folded.keys()) if (rank == 0 and folded is not None) else []
    del folded
    return {
        "m": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "opt": opt_sd,
        "shared_opt": shared_sd,
        "mtp": {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()},
        "mtp_opt": _clone_to_cpu(mtp_opt.state_dict()),
        "folded_keys": folded_keys,
        "cpu_rng": torch.get_rng_state().clone(),
        "cuda_rng": torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None,
    }


def restore_and_check_segment_snapshot(
    snap: dict,
    model,
    opt,
    mtp_mod,
    mtp_opt,
    cand_modes: list[str],
    rank: int,
    world: int,
    device: torch.device,
) -> bool:
    """Reload a segment-boundary snapshot across all ranks, switch live to `cand_modes`, and return `key_diff`."""
    seg_opt = snap["opt"]
    seg_shared = snap["shared_opt"]

    model.load_state_dict(snap["m"], strict=True)
    opt.load_rank_state_dict(_clone_nested(seg_opt), _clone_nested(seg_shared))
    if hasattr(opt, "zero_grads"):
        opt.zero_grads()
    mtp_mod.load_state_dict(snap["mtp"], strict=True)
    mtp_mod.zero_grad(set_to_none=False)
    mtp_opt.load_state_dict(_clone_to_device(snap["mtp_opt"], device))
    model.set_layer_ckpt_modes(cand_modes)

    torch.set_rng_state(snap["cpu_rng"])
    if device.type == "cuda" and snap["cuda_rng"] is not None:
        torch.cuda.set_rng_state(snap["cuda_rng"], device)

    cand_m_keys = sorted(model.state_dict().keys())
    cand_opt_keys = sorted(opt.rank_state_dict().keys())
    cand_mtp_keys = sorted(mtp_mod.state_dict().keys())
    folded_cand = opt.export_folded_eval_state_dict(use_ema_slow=False)
    folded_cand_keys = sorted(folded_cand.keys()) if (rank == 0 and folded_cand is not None) else []
    del folded_cand

    return bool(
        (cand_m_keys != sorted(snap["m"].keys()))
        or (cand_opt_keys != sorted(seg_opt.keys()))
        or (cand_mtp_keys != sorted(snap["mtp"].keys()))
        or (folded_cand_keys != snap["folded_keys"])
    )


def verify_segment_resume(
    model,
    opt,
    mtp_mod,
    mtp_opt,
    run_step_fn: Callable,
    b0: tuple[torch.Tensor, torch.Tensor],
    b1: tuple[torch.Tensor, torch.Tensor],
    cand_modes: list[str],
    cand_micro: int,
    base_micro: int,
    seed: int,
    rank: int,
    world: int,
    device: torch.device,
) -> dict:
    """End-to-end 10%-segment-boundary checkpoint save (`legacy_split`/`split` baseline) -> reload & resume under `(cand_modes, cand_micro)`."""
    L = len(model.layers)
    has_legacy = (_BOUND_INKLING_CKPT is not None and hasattr(_BOUND_INKLING_CKPT, "legacy_split_block"))
    base_tag = "legacy_split" if has_legacy else "split"
    base_modes = [base_tag] * L if bool(model.c.get("checkpoint_loop", True)) else ["none"] * L

    def _seed_step(s: int):
        rs = 133700 + int(seed) * 100 + int(rank) + 10007 * int(s)
        torch.manual_seed(rs)
        if device.type == "cuda":
            torch.cuda.manual_seed(rs)

    init_m = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}

    # Step 1 under baseline
    model.set_layer_ckpt_modes(base_modes)
    _seed_step(1)
    loss1_base, _, _, _ = run_step_fn(b0[0], b0[1], step_1idx=1, zero_lr=False, micro_override=base_micro)

    # Save segment-boundary state dicts under baseline
    _seed_step(2)
    snap = capture_segment_snapshot(model, opt, mtp_mod, mtp_opt, rank=rank, device=device)

    # Step 2 continuation under baseline
    loss2_base, _, _, _ = run_step_fn(b1[0], b1[1], step_1idx=2, zero_lr=False, micro_override=base_micro)
    loss2_base_val = float(loss2_base.item())

    # Reload segment-boundary checkpoint & switch live to `(cand_modes, cand_micro)`
    key_diff = restore_and_check_segment_snapshot(
        snap, model, opt, mtp_mod, mtp_opt, cand_modes, rank=rank, world=world, device=device
    )
    loss2_cand, _, _, _ = run_step_fn(b1[0], b1[1], step_1idx=2, zero_lr=False, micro_override=cand_micro)
    loss2_cand_val = float(loss2_cand.item())
    dloss_resume = abs(loss2_cand_val - loss2_base_val)

    # Restore initial clean model & optimizer state
    model.load_state_dict(init_m, strict=True)
    mtp_mod.load_state_dict(init_mtp, strict=True)
    opt.reset_from_model()
    opt.zero_grads()
    mtp_opt.state.clear()
    del init_m, init_mtp, snap
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    ok_flag = int((not key_diff) and (dloss_resume <= 1e-4))
    if world > 1 and dist.is_initialized():
        t_ok = torch.tensor([ok_flag], dtype=torch.int32, device=device)
        dist.all_reduce(t_ok, op=dist.ReduceOp.MIN)
        ok_flag = int(t_ok.item())

    return {
        "resume_ok": bool(ok_flag == 1),
        "key_diff": bool(key_diff),
        "loss1_base": round(float(loss1_base.item()), 6),
        "loss2_base": round(loss2_base_val, 6),
        "loss2_resumed_cand": round(loss2_cand_val, 6),
        "abs_dloss_resume": float(dloss_resume),
    }


def _clone_to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _clone_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_to_cpu(v) for v in obj)
    return obj


def _clone_to_device(obj, device: torch.device):
    if torch.is_tensor(obj):
        return obj.detach().to(device).clone()
    if isinstance(obj, dict):
        return {k: _clone_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_to_device(v, device) for v in obj)
    return obj


def _clone_nested(obj):
    if torch.is_tensor(obj):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: _clone_nested(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_nested(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_nested(v) for v in obj)
    return obj
