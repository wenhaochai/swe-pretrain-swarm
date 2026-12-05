"""Area A8 Live 1.2B (`gd_a2 + sac_full + A4`, Static Zero-Atomic Defaults) Palindrome Benchmark (`#aad67c1 #37/#38`).

Measures exact live `w7880` `70%` switch window (`step 41,980..42,019` of `59,971`) on `1.2B`
(`18L, hidden=2048, inter=5696, 16/4 heads, hd=128, B=32, micro=1, T=32768`) with:
  - `gd_a2` (`inkling_attn_fused.set_a2_attn_mode("a2")`: `GL_FWD_A2 + GL_DQ128 + GL_DKV_A2`)
  - `sac_full` (`sr43_sac_ckpt.install(inkling_ckpt) + inkling_ckpt.MODE = "sac_full"`)
  - `A4` (`gd_joint_opt` static + KV + dynamic sconv with `0` runtime `select_*` calls and all 4
    `inkling_sconv.BWD_IMPL` keys pinned to deterministic zero-atomic `"scan_r32_u1_w1"`)

Primary suite: 8-arm symmetric palindrome `ABCDDCBA` (`A1=off, B1=c_v4, C1=bc_v4, D1=abc_v4,
D2=abc_v4, C2=bc_v4, B2=c_v4, A2=off`, `40` steps/arm) at live `step 41,980..42,019` (`t_frac = 0.7000`,
`mtp_active = False`, `beta_conj = 0.0`, `head_drop = 0.03`, `mom_cd_frac = 0.6154`), with all 4
late-run shard-local FP32 averages (`swa`, `swa_late`, `ema_fast`, `ema_slow`) pre-allocated before
`reset_peak_memory_stats` and updated on exact live cadence (`step % 6 == 0` / `step % 4 == 0`).

Secondary suite (`cold_step1_mtp`): 4-arm `ABBA` (`M1=off, M2=abc_v4, M3=abc_v4, M4=off`, `20` steps/arm)
at `step 1..20` (`mtp_active = True`, `beta_conj = 0.10`) verifying `Part A` MTP hook overlap and
`Part C_v4` `make_mtp_adam_engine` on `8xH100` `1.2B`.

Zero import-time side effects, zero `torch._dynamo.config` mutations, zero runtime selector calls,
and zero collectives inside `finally` blocks.
"""
from __future__ import annotations

import gc
import json
import os
import time
import types

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr43_sac_ckpt

try:
    import sr35_static_sconv_kv
except ImportError:
    sr35_static_sconv_kv = None  # type: ignore[assignment]

LIVE_W7880_TOTAL_STEPS: int = 59971
LIVE_SWITCH_STEP_1IDX: int = 41980

LIVE_1_2B_SPEC: dict = dict(
    label="1.2B",
    size_tag="1.2b",
    layers=18,
    hidden=2048,
    inter=5696,
    heads=16,
    kv_heads=4,
    head_dim=128,
    qk_l2_clip=16.0,
    batch=32,
    micro=1,
    act_ckpt=1,
    host_ref_ms=2631.0,
    host_ref_reserved_gib=64.73,
)

FULL_ARM_PLAN: tuple[tuple[str, str], ...] = (
    ("A1", "off"),
    ("B1", "c_v4"),
    ("C1", "bc_v4"),
    ("D1", "abc_v4"),
    ("D2", "abc_v4"),
    ("C2", "bc_v4"),
    ("B2", "c_v4"),
    ("A2", "off"),
)

SMOKE_ARM_PLAN: tuple[tuple[str, str], ...] = (
    ("A1", "off"),
    ("B1", "c_v4"),
    ("C1", "bc_v4"),
    ("D1", "abc_v4"),
)

FULL_MTP_ARM_PLAN: tuple[tuple[str, str], ...] = (
    ("M1", "off"),
    ("M2", "abc_v4"),
    ("M3", "abc_v4"),
    ("M4", "off"),
)

SMOKE_MTP_ARM_PLAN: tuple[tuple[str, str], ...] = (
    ("M1", "off"),
    ("M2", "abc_v4"),
)


def pin_deterministic_a4(N_micro: int, kv_heads: int, head_dim: int, *, is_cuda: bool) -> dict:
    """Pin static zero-atomic Hopper A4 defaults (`0` runtime `select_*`/`check_*` calls)."""
    inkling_static_sconv.BWD_IMPL.clear()
    inkling_static_sconv.RES_BWD_IMPL.clear()
    inkling_static_sconv.RES3_BWD_IMPL.clear()

    if is_cuda:
        M.G2_EPILOGUE = True
        M.G2_KERNEL = True
        M.G2_BWD2 = 3
        M.G2_BOUNDARY = True
        if sr35_static_sconv_kv is not None:
            sr35_static_sconv_kv.FWD_KV_BY_C.clear()
            sr35_static_sconv_kv.BWD_KV_BY_C.clear()
            sr35_static_sconv_kv.FWD_KV_IMPL = "split_u4_r128_bc128_w4"
            sr35_static_sconv_kv.BWD_KV_IMPL = "split_u4_r128_bc128_w4"
            M.set_kv_sconv_mode(True)
        inkling_sconv.set_mode(1)

    inkling_sconv.FWD_IMPL.clear()
    inkling_sconv.BWD_IMPL.clear()
    if hasattr(inkling_sconv, "PACKED_KV_PROJ"):
        inkling_sconv.PACKED_KV_PROJ.clear()

    # Exact `#dbc99fe #25` Note 4 & `#aad67c1 #37` deterministic Part B backward pin across all 4 lookup keys:
    for bwd_key in (
        ("kv", int(N_micro), int(kv_heads), int(head_dim)),
        ("kv", int(kv_heads), int(head_dim)),
        (int(N_micro), int(kv_heads), int(head_dim)),
        (int(kv_heads), int(head_dim)),
    ):
        inkling_sconv.BWD_IMPL[bwd_key] = "scan_r32_u1_w1"

    bwd_cfg_kv = inkling_sconv._default_bwd_cfg(int(N_micro), int(kv_heads), int(head_dim), paired=True)
    bwd_cfg_1 = inkling_sconv._default_bwd_cfg(int(N_micro), int(kv_heads), int(head_dim), paired=False)
    assert bwd_cfg_kv == ("scan", 32, 1, 1, 2, 0), f"Expected zero-atomic scan_r32_u1_w1 paired cfg, got {bwd_cfg_kv}"
    assert bwd_cfg_1 == ("scan", 32, 1, 1, 2, 0), f"Expected zero-atomic scan_r32_u1_w1 unpaired cfg, got {bwd_cfg_1}"

    return {
        "runtime_selectors_called": 0,
        "static_sconv_bwd_default": "sr54",
        "static_sconv_res_bwd_default": getattr(inkling_static_sconv, "RES_BWD_DEFAULT", "r64_c256w2"),
        "static_sconv_kv_impl": getattr(sr35_static_sconv_kv, "BWD_KV_IMPL", None) if sr35_static_sconv_kv is not None else None,
        "sconv_dyn_fwd": {str(k): v for k, v in inkling_sconv.FWD_IMPL.items()},
        "sconv_dyn_bwd": {str(k): v for k, v in inkling_sconv.BWD_IMPL.items()},
        "sconv_dyn_bwd_cfg_paired": list(bwd_cfg_kv),
        "g2_bwd2": int(getattr(M, "G2_BWD2", 0)),
        "g2_boundary": bool(getattr(M, "G2_BOUNDARY", False)),
    }


def _configure_live_1_2b_stack(
    *,
    device: torch.device,
    rank: int,
    world: int,
    N_micro: int,
    compile_on: bool,
    is_smoke: bool = False,
) -> dict:
    """Configure exact live `w7880` `gd_a2 + sac_full + A4` (`0` runtime selectors, `0` `_dynamo.config` writes)."""
    del rank, world, is_smoke
    kv_heads = int(LIVE_1_2B_SPEC["kv_heads"])
    head_dim = int(LIVE_1_2B_SPEC["head_dim"])

    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)
    sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=bool(compile_on and device.type == "cuda"))
    inkling_ckpt.MODE = "sac_full"
    inkling_ckpt._PLAN_CACHE.clear()
    sr43_sac_ckpt._SAC_PLAN_CACHE.clear()

    kernel_set = M.configure_kernel_set("gd_joint_opt", size="1.2b")
    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = True

    iaf = getattr(M, "inkling_attn_fused", None) or getattr(M, "_FA", None)
    if iaf is not None and hasattr(iaf, "set_a2_attn_mode"):
        iaf.set_a2_attn_mode("a2")
        if hasattr(iaf, "_GL_STATE"):
            iaf._GL_STATE.clear()
        if hasattr(iaf, "_BOUNDS_CACHE"):
            iaf._BOUNDS_CACHE.clear()
        if hasattr(iaf, "_BOUNDS_OWNER"):
            iaf._BOUNDS_OWNER = (None, None, -1, -1)

    a4_pin_info = pin_deterministic_a4(N_micro, kv_heads, head_dim, is_cuda=(device.type == "cuda"))
    info: dict = {
        "kernel_set": kernel_set,
        "ckpt_mode": inkling_ckpt.MODE,
        "a2_attn_mode": getattr(iaf, "A2_ATTN_MODE", None) if iaf is not None else None,
        "gl_fwd_a2": bool(getattr(iaf, "GL_FWD_A2", False)) if iaf is not None else False,
        "gl_dq128": bool(getattr(iaf, "GL_DQ128", False)) if iaf is not None else False,
        "gl_dkv_a2": bool(getattr(iaf, "GL_DKV_A2", False)) if iaf is not None else False,
        **a4_pin_info,
    }

    if device.type == "cuda":
        torch.cuda.empty_cache()

    if compile_on and device.type == "cuda":
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
            torch._dynamo.reset()
        OZ._sr52_stock_compiled = None
        if hasattr(sr43_sac_ckpt, "reset_sac_compiled_helpers"):
            sr43_sac_ckpt.reset_sac_compiled_helpers()
        if hasattr(sr43_sac_ckpt, "compile_sac_helpers"):
            sr43_sac_ckpt.compile_sac_helpers()
        M.compile_blocks()
        OZ.compile_optim_helpers()

    return info


def _pair_diff(a: dict, b: dict, n_steps: int) -> dict:
    dm = [abs(a["ls_mean"][i] - b["ls_mean"][i]) for i in range(n_steps)]
    dr = [abs(a["ls_r0"][i] - b["ls_r0"][i]) for i in range(n_steps)]
    return {
        "step1_abs_dloss_mean": round(dm[0], 8),
        "max_abs_dloss_mean": round(max(dm), 8),
        "final_abs_dloss_mean": round(dm[-1], 8),
        "step1_abs_dloss_r0": round(dr[0], 8),
        "max_abs_dloss_r0": round(max(dr), 8),
        "final_abs_dloss_r0": round(dr[-1], 8),
    }


def _summarize_arms(
    arm_runs: dict[str, dict],
    mode_arm_keys: dict[str, tuple[str, ...]],
    n_steps: int,
    world: int,
) -> dict[str, dict]:
    modes_summary: dict[str, dict] = {}
    mode_to_arms = {m: [arm_runs[k] for k in ks if k in arm_runs] for m, ks in mode_arm_keys.items()}
    off_arms = mode_to_arms["off"]
    off_med = float(np.mean([x["steady_median_ms"] for x in off_arms]))
    off_opt_med = float(np.mean([x["steady_opt_median_ms"] for x in off_arms]))
    off_resv = max(x["peak_reserved_gib_max"] for x in off_arms)
    off_resv_pre = max(x["peak_reserved_pre_swa_ema_gib_max"] for x in off_arms)
    a1_ref = off_arms[0]
    a2_ref = off_arms[1] if len(off_arms) >= 2 else None

    for m_key, a_list in mode_to_arms.items():
        if not a_list:
            continue
        med_ms = float(np.mean([x["steady_median_ms"] for x in a_list]))
        mean_ms = float(np.mean([x["steady_mean_ms"] for x in a_list]))
        opt_ms = float(np.mean([x["steady_opt_median_ms"] for x in a_list]))
        resv_max = max(x["peak_reserved_gib_max"] for x in a_list)
        resv_pre_max = max(x["peak_reserved_pre_swa_ema_gib_max"] for x in a_list)
        alloc_max = max(x["peak_allocated_gib_max"] for x in a_list)
        resv_ranks = [max(x["peak_reserved_gib_per_rank"][r] for x in a_list) for r in range(world)]

        c_x1_a1 = _pair_diff(a_list[0], a1_ref, n_steps)
        cross_max = c_x1_a1["max_abs_dloss_mean"]
        entry: dict = {
            "arms": [x["arm"] for x in a_list],
            "steady_median_ms": round(med_ms, 3),
            "steady_mean_ms": round(mean_ms, 3),
            "delta_ms_vs_off": round(med_ms - off_med, 3),
            "speedup_pct_vs_off": round(100.0 * (off_med - med_ms) / max(1e-6, off_med), 3),
            "steady_opt_exposed_ms": round(opt_ms, 3),
            "opt_exposed_saved_ms_vs_off": round(off_opt_med - opt_ms, 3),
            "peak_reserved_gib_max": round(resv_max, 3),
            "delta_reserved_gib_vs_off": round(resv_max - off_resv, 3),
            "peak_reserved_pre_swa_ema_gib_max": round(resv_pre_max, 3),
            "delta_reserved_pre_swa_ema_gib_vs_off": round(resv_pre_max - off_resv_pre, 3),
            "peak_reserved_gib_per_rank": resv_ranks,
            "peak_allocated_gib_max": round(alloc_max, 3),
            "cross_vs_A1": c_x1_a1,
        }
        if len(a_list) == 2:
            entry["rerun_pair"] = _pair_diff(a_list[0], a_list[1], n_steps)
        if a2_ref is not None and len(a_list) == 2:
            c_x2_a2 = _pair_diff(a_list[1], a2_ref, n_steps)
            c_x1_a2 = _pair_diff(a_list[0], a2_ref, n_steps)
            c_x2_a1 = _pair_diff(a_list[1], a1_ref, n_steps)
            entry["cross_vs_A2"] = c_x2_a2
            entry["cross_1_vs_A2"] = c_x1_a2
            entry["cross_2_vs_A1"] = c_x2_a1
            cross_max = max(
                c_x1_a1["max_abs_dloss_mean"],
                c_x2_a2["max_abs_dloss_mean"],
                c_x1_a2["max_abs_dloss_mean"],
                c_x2_a1["max_abs_dloss_mean"],
            )
        entry["max_cross_abs_dloss_mean"] = round(float(cross_max), 8)
        modes_summary[m_key] = entry
    return modes_summary


def run_live_1_2b_abba_suite(
    *,
    stream,
    ctok,
    canon_lut,
    phi_arr,
    device: torch.device,
    rank: int,
    world: int,
    seed: int,
    lr_mult: float,
    seq_len: int,
    ce_chunk: int,
    mtp_cap: int,
    compile_on: bool,
    is_smoke: bool,
    warmup_steps: int,
    measure_steps: int,
    out_dir: str,
    build_model_config_fn,
    loader_cls,
    mtp_adapter_cls,
    step_wsd_fn,
    aux_sched_fn,
    a8o_mod,
    sr52_mod,
    sr26_mod,
) -> dict:
    del a8o_mod
    t_suite0 = time.perf_counter()
    spec = LIVE_1_2B_SPEC
    B = int(spec["batch"]) if world == 8 else max(world * int(spec["micro"]), world * max(1, int(spec["batch"]) // 8))
    micro = int(spec["micro"])
    B_local = B // world
    n_micro = B_local // micro
    T = int(seq_len)
    N_micro = micro * T
    eos_id = int(ctok.eos_id)

    stack_info = _configure_live_1_2b_stack(
        device=device, rank=rank, world=world, N_micro=N_micro, compile_on=compile_on, is_smoke=is_smoke
    )
    if device.type == "cuda":
        assert inkling_sconv.BWD_IMPL.get(("kv", N_micro, 4, 128)) == "scan_r32_u1_w1"
        assert inkling_sconv.BWD_IMPL.get(("kv", 4, 128)) == "scan_r32_u1_w1"
        assert stack_info["ckpt_mode"] == "sac_full"
        assert stack_info["a2_attn_mode"] == "a2"

    # Static deterministic `_pick_ns_impl` defaults in `sr52_muon_ns.py` (`0` runtime `select_ns_impl` calls!)
    if sr52_mod is not None and hasattr(sr52_mod, "NS_IMPL"):
        sr52_mod.NS_IMPL.clear()
        if hasattr(sr52_mod, "clear_workspaces"):
            sr52_mod.clear_workspaces()

    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        ctok.bos_id,
        ctok.eos_id,
    )
    surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

    shape_ns = types.SimpleNamespace(
        layers=spec["layers"],
        hidden=spec["hidden"],
        inter=spec["inter"],
        heads=spec["heads"],
        kv_heads=spec["kv_heads"],
        head_dim=spec["head_dim"],
        qk_l2_clip=spec["qk_l2_clip"],
        seq_len=T,
        act_ckpt=spec["act_ckpt"],
    )
    mcfg = build_model_config_fn(shape_ns, ctok)
    total_steps_sched = int(LIVE_W7880_TOTAL_STEPS)
    n_run_primary = int(warmup_steps) + int(measure_steps)
    mtp_warmup_steps = int(os.environ.get("NANOTB_A8_MTP_WARMUP", "1" if is_smoke else "5"))
    mtp_measure_steps = int(os.environ.get("NANOTB_A8_MTP_MEASURE", "2" if is_smoke else "15"))
    n_run_mtp = mtp_warmup_steps + mtp_measure_steps

    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(seed)
    model.surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
    model.head_surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

    mtp_cap_micro = max(16, min(int(mtp_cap) // n_micro, N_micro))
    mtp_mod = mtp_adapter_cls(mcfg["hidden"], eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(seed)
    mtp_params = list(mtp_mod.parameters())
    mtp_flat_numel = sum(p.numel() for p in mtp_params)
    mtp_flat_buf = torch.zeros(mtp_flat_numel, dtype=torch.float32, device=device)
    mtp_flat_views = []
    off_m = 0
    for p in mtp_params:
        nm = p.numel()
        fv = mtp_flat_buf[off_m : off_m + nm].view_as(p)
        mtp_flat_views.append(fv)
        p.grad = fv
        off_m += nm

    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}

    mtp_ws = CK.DenseBF16CEWorkspace(
        chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
    )
    mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)
    ce_chunk_eff = min(int(ce_chunk), N_micro)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world,
        surf_rows=model.head_surface_rows,
    )
    gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]
    head_works: list = []

    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(lr_mult) * sde_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    sched_warm = min(200, max(1, total_steps_sched // 100))

    anneal_min = 0.15
    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)

    ev_bwd_end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
    ev_step_end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None

    def _sync_dev():
        if device.type == "cuda":
            torch.cuda.synchronize()

    def _empty_dev():
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def _reset_peak():
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    def _run_arm(
        arm_id: str,
        mode: str,
        *,
        base_step_1idx: int,
        n_steps_arm: int,
        warmup_steps_arm: int,
        enable_swa_ema: bool,
        regime_tag: str,
    ) -> dict:
        use_part_a = (mode == "abc_v4")
        use_part_b = mode in ("bc_v4", "abc_v4")
        use_part_c = mode in ("c_v4", "bc_v4", "abc_v4")

        model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
        mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
        mtp_flat_buf.zero_()
        for fv, p in zip(mtp_flat_views, mtp_params):
            p.grad = fv

        if sr52_mod is not None and hasattr(sr52_mod, "set_sr52_enabled"):
            sr52_mod.set_sr52_enabled(OZ, use_part_b)
        if not use_part_b and sr52_mod is not None and hasattr(sr52_mod, "clear_workspaces"):
            sr52_mod.clear_workspaces()
            _empty_dev()

        prev_ov = os.environ.get("NANOTB_DISABLE_A8_OVERLAP")
        prev_c = os.environ.get("NANOTB_DISABLE_SR26")
        os.environ["NANOTB_DISABLE_A8_OVERLAP"] = "0" if use_part_a else "1"
        os.environ["NANOTB_DISABLE_SR26"] = "0" if use_part_c else "1"
        try:
            opt = OZ.ShardedInklingMuonH(
                model,
                rank=rank,
                world=world,
                horizon_b2=True,
                mom_warm_steps=min(200, max(2, total_steps_sched // 20)),
                emb_wd=0.04,
                muon_wd=0.0,
                head_wd=0.0,
                head_row_eq=0.15,
            )
        finally:
            if prev_ov is None:
                os.environ.pop("NANOTB_DISABLE_A8_OVERLAP", None)
            else:
                os.environ["NANOTB_DISABLE_A8_OVERLAP"] = prev_ov
            if prev_c is None:
                os.environ.pop("NANOTB_DISABLE_SR26", None)
            else:
                os.environ["NANOTB_DISABLE_SR26"] = prev_c

        assert bool(getattr(opt, "_sr26_active", False)) == (use_part_c and device.type == "cuda")
        ov_obj = getattr(opt, "_a8_overlap", None)
        assert bool(ov_obj is not None and ov_obj.enabled) == (use_part_a and device.type == "cuda" and world > 1)
        if ov_obj is not None and ov_obj.enabled:
            ov_obj.bind_mtp_module(mtp_params, mtp_flat_views, mtp_flat_buf)
        if compile_on and device.type == "cuda":
            opt.warmup_compiled_helpers()

        def _make_mtp_opt():
            use_sr26_mtp = use_part_c and (sr26_mod is not None)
            m_opt = torch.optim.AdamW(
                mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                fused=(device.type == "cuda" and not use_sr26_mtp),
            )
            if use_sr26_mtp:
                m_opt._sr26_mtp_engine = sr26_mod.make_mtp_adam_engine(
                    m_opt, mtp_params, mtp_flat_buf, max_grad_norm=1.0
                )
            return m_opt

        mtp_opt = _make_mtp_opt()

        def _step_once(
            ids_bl: torch.Tensor,
            cats_bl: torch.Tensor,
            step_1idx: int,
            *,
            zero_lr: bool = False,
            do_avg_updates: bool = False,
        ):
            t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_fn(
                step_1idx=step_1idx, total_steps=total_steps_sched, peak_lr=peak_lr,
                warmup_steps=sched_warm, anneal_min=anneal_min,
            )
            if zero_lr:
                lr_cur = 0.0
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = aux_sched_fn(
                t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
            )
            w_lut_cur = (
                af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut
                + w6_cur * w_synth_lut + w7_cur * w_copy_lut
            )
            mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)
            micro_inputs = []
            w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)

            for m_i in range(n_micro):
                ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
                cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
                cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
                tgt_2d = torch.roll(ids_2d, -1, dims=1)
                cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
                boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)
                boundary[:, -1] = True
                valid = (~boundary).reshape(-1)
                vf = valid.to(torch.float32)
                ids_1d = ids_2d.reshape(-1)
                tgt_1d = tgt_2d.reshape(-1)
                cat_idx = cat_tgt_2d.reshape(-1).long()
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
                        k2 = min(mtp_cap_micro, N_loc - 1)
                        jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                        _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                        w2_sel = w2_cand.index_select(0, idx2)
                        w2_tot_sum = w2_tot_sum + w2_sel.sum()
                    if lam3_cur > 0.0 and N_loc >= 3:
                        valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                        w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                        k3 = min(mtp_cap_micro, N_loc - 2)
                        jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                        _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                        w3_sel = w3_cand.index_select(0, idx3)
                        w3_tot_sum = w3_tot_sum + w3_sel.sum()
                micro_inputs.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))

            w_stats = torch.stack([w_tot_sum, w2_tot_sum, w3_tot_sum])
            w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None

            opt.zero_grads()
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
            head_works.clear()
            if gW_acc is not None:
                gW_acc.zero_()

            loss_step = torch.zeros((), dtype=torch.float32, device=device)
            W_det = opt.head_act.detach() if mtp_active else None
            emb_det = None
            if mtp_active:
                emb_det = model.embed.weight.detach()
                if model.surface_rows is not None and model.surface_rows.numel() > 0:
                    emb_det = LEX.compose_vocab(emb_det, model.surface_rows)

            for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
                is_last = (m_i == n_micro - 1)
                h = model.hidden(ids_1d, cu, mx)
                if head_drop_cur > 0.0 and model.training:
                    h = F.dropout(h, p=head_drop_cur, training=True)
                if n_micro == 1:
                    loss_m = CK.FusedDenseBF16CE.apply(
                        h, opt.head_act, tgt_1d, w_m, a_mask_m,
                        w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                        conj_m, beta_conj_cur, True, 0.0,
                    )
                else:
                    loss_m = CK.FusedDenseBF16CE.apply(
                        h, opt.head_act, tgt_1d, w_m, a_mask_m,
                        w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws, None, None, args_stats_out,
                        conj_m, beta_conj_cur, True, 0.0,
                    )
                    gW_acc.add_(ce_ws.gW_fp32_pad)
                    if is_last:
                        if world > 1 and dist.get_backend() != "gloo":
                            head_works.append(
                                dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True)
                            )
                        elif world > 1:
                            head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))
                        else:
                            opt.g_head_sh.copy_(gW_acc[: opt.g_head_sh.shape[0]])

                loss_step = loss_step + loss_m.detach()
                tot_m = loss_m
                mtp_used_last: list[torch.nn.Parameter] = []
                if mtp_active:
                    if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt_1d.index_select(0, idx2 + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                            w_stats[1], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0,
                        )
                        tot_m = tot_m + lam2_cur * loss2
                        if is_last:
                            mtp_used_last.extend(mtp_mod.head2.parameters())
                    if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                        m3 = idx3.numel()
                        h3_in = h.index_select(0, idx3)
                        e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                        e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                        z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                        tgt3 = tgt_1d.index_select(0, idx3 + 2)
                        loss3 = CK.FusedDenseBF16CE.apply(
                            z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                            w_stats[2], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0,
                        )
                        tot_m = tot_m + lam3_cur * loss3
                        if is_last:
                            mtp_used_last.extend(mtp_mod.head3.parameters())

                a8_overlapped = False
                if is_last and use_part_a:
                    mtp_lr_cur = (peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))) if (mtp_active and lr_cur > 0.0) else 0.0
                    gW_src = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
                    a8_overlapped = getattr(opt, "begin_backward_overlap", lambda **kw: False)(
                        lr=lr_cur,
                        adam_lr=adam_lr_cur,
                        gW_full_or_pad=gW_src,
                        head_works_list=head_works,
                        mom_cd_frac=mom_cd_cur,
                        batch_mult=batch_mult,
                        fball_radius_scale=1.0,
                        mtp_active=mtp_active,
                        mtp_used_params=mtp_used_last,
                        mtp_opt=mtp_opt,
                        mtp_lr=mtp_lr_cur,
                    )
                tot_m.backward()

            t_bwd_cpu = time.perf_counter()
            if ev_bwd_end is not None:
                ev_bwd_end.record()

            mtp_work = None
            if mtp_active and not a8_overlapped and world > 1:
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        if p.grad is not None:
                            fv.copy_(p.grad)
                        p.grad = fv
                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

            gW_src = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
            opt.step(
                lr_cur, adam_lr_cur, gW_src, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
            )

            if mtp_active and not a8_overlapped:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    mtp_eng = getattr(mtp_opt, "_sr26_mtp_engine", None)
                    if mtp_eng is not None and mtp_eng.use_triton:
                        pg0 = mtp_opt.param_groups[0]
                        b1_m, b2_m = pg0.get("betas", (0.9, 0.98))
                        mtp_eng.step_and_clip(
                            lr_0=mtp_lr, wd_0=float(pg0.get("weight_decay", 0.01)),
                            lr_1=mtp_lr, wd_1=float(pg0.get("weight_decay", 0.01)),
                            b1=float(b1_m), b2=float(b2_m), eps=float(pg0.get("eps", 1e-8)),
                            adam_opt=mtp_opt,
                        )
                    else:
                        mtp_norm = mtp_flat_buf.norm()
                        mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                        for grp in mtp_opt.param_groups:
                            grp["lr"] = mtp_lr
                        mtp_opt.step()

            if do_avg_updates and not zero_lr:
                if step_1idx % 6 == 0:
                    opt.update_swa(include_late=True)
                if step_1idx % 4 == 0:
                    opt.update_ema(beta_fast=0.94, beta_slow=0.98, pema_gamma=2.50)

            if ev_step_end is not None:
                ev_step_end.record()
            return loss_step, (time.perf_counter() - t_bwd_cpu) * 1000.0

        start_step_idx = max(0, int(base_step_1idx) - 1)

        # Untimed zero-LR compile/buffer step + exact state & peak-memory reset
        w_ld = loader_cls(stream, B, rank, world, 42 + seed, start_step=start_step_idx, pin=(device.type == "cuda"))
        wb_ids, wb_cats = w_ld.next(device)
        w_ld.stop()
        model.train()
        _step_once(wb_ids, wb_cats, step_1idx=base_step_1idx, zero_lr=True, do_avg_updates=False)
        _sync_dev()
        del wb_ids, wb_cats

        model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
        mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()
        gc.collect()
        _empty_dev()

        swa_ema_alloc_gib_loc = 0.0
        if enable_swa_ema:
            alloc_before = float(torch.cuda.memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
            opt.update_swa(include_late=True)
            opt.update_ema(beta_fast=0.94, beta_slow=0.98, pema_gamma=2.50)
            _sync_dev()
            alloc_after = float(torch.cuda.memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
            swa_ema_alloc_gib_loc = max(0.0, alloc_after - alloc_before)

        _reset_peak()

        rng_seed = 133700 + seed * 100 + rank + (70000 if base_step_1idx > 1 else 0)
        torch.manual_seed(rng_seed)
        np.random.seed(rng_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(rng_seed)
        ld = loader_cls(stream, B, rank, world, 42 + seed, start_step=start_step_idx, pin=(device.type == "cuda"))
        model.train()

        ms_loc: list[float] = []
        opt_ms_loc: list[float] = []
        ls_gpu: list[torch.Tensor] = []
        for s_i in range(n_steps_arm):
            cur_step_1idx = int(base_step_1idx) + s_i
            ids_b, cats_b = ld.next(device)
            _sync_dev()
            t0 = time.perf_counter()
            ls_v, opt_cpu_ms = _step_once(
                ids_b, cats_b, step_1idx=cur_step_1idx, zero_lr=False, do_avg_updates=enable_swa_ema
            )
            _sync_dev()
            ms_loc.append((time.perf_counter() - t0) * 1000.0)
            opt_ms_loc.append(float(ev_bwd_end.elapsed_time(ev_step_end)) if ev_bwd_end is not None else opt_cpu_ms)
            ls_gpu.append(ls_v.detach())
            if rank == 0 and ((s_i + 1) == 1 or (s_i + 1) % 10 == 0 or (s_i + 1) == n_steps_arm):
                print(
                    "A8_LIVE12B_HEARTBEAT "
                    + json.dumps({
                        "regime": regime_tag,
                        "arm": arm_id,
                        "mode": mode,
                        "step": s_i + 1,
                        "live_step": cur_step_1idx,
                        "n_run": n_steps_arm,
                        "ms_r0": round(ms_loc[-1], 2),
                        "opt_ms_r0": round(opt_ms_loc[-1], 2),
                        "loss_r0": round(float(ls_gpu[-1].item()), 6),
                    }),
                    flush=True,
                )
        ld.stop()

        alloc_gib_loc = float(torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
        resv_gib_loc = float(torch.cuda.max_memory_reserved(device) / (2 ** 30)) if device.type == "cuda" else 0.0
        resv_pre_loc = max(0.0, resv_gib_loc - swa_ema_alloc_gib_loc)
        t_ms = torch.tensor(ms_loc, dtype=torch.float64, device=device)
        t_opt_ms = torch.tensor(opt_ms_loc, dtype=torch.float64, device=device)
        t_mem_loc = torch.tensor([alloc_gib_loc, resv_gib_loc, resv_pre_loc, swa_ema_alloc_gib_loc], dtype=torch.float64, device=device)
        t_ls_r0 = torch.stack(ls_gpu).to(torch.float64)
        t_ls_mean = t_ls_r0.clone()

        mem_per_rank = [t_mem_loc.clone() for _ in range(world)]
        if world > 1:
            dist.all_reduce(t_ms, op=dist.ReduceOp.MAX)
            dist.all_reduce(t_opt_ms, op=dist.ReduceOp.MAX)
            dist.all_reduce(t_ls_mean, op=dist.ReduceOp.AVG)
            dist.all_gather(mem_per_rank, t_mem_loc)

        alloc_per_rank = [round(float(x[0].item()), 3) for x in mem_per_rank]
        resv_per_rank = [round(float(x[1].item()), 3) for x in mem_per_rank]
        resv_pre_per_rank = [round(float(x[2].item()), 3) for x in mem_per_rank]
        swa_ema_gib_max = round(max(float(x[3].item()) for x in mem_per_rank), 3)

        w_idx = min(int(warmup_steps_arm), max(0, len(ms_loc) - 1))
        ms_max_list = t_ms.cpu().tolist()
        opt_ms_max_list = t_opt_ms.cpu().tolist()
        out = {
            "regime": regime_tag,
            "arm": arm_id,
            "mode": mode,
            "live_step_range": [int(base_step_1idx), int(base_step_1idx) + int(n_steps_arm) - 1],
            "swa_ema_enabled": bool(enable_swa_ema),
            "swa_ema_alloc_gib": swa_ema_gib_max,
            "ms_max": ms_max_list,
            "opt_ms_max": opt_ms_max_list,
            "steady_median_ms": round(float(np.median(ms_max_list[w_idx:])), 3),
            "steady_mean_ms": round(float(np.mean(ms_max_list[w_idx:])), 3),
            "steady_opt_median_ms": round(float(np.median(opt_ms_max_list[w_idx:])), 3),
            "peak_allocated_gib_max": round(max(alloc_per_rank), 3),
            "peak_allocated_gib_per_rank": alloc_per_rank,
            "peak_reserved_gib_max": round(max(resv_per_rank), 3),
            "peak_reserved_gib_per_rank": resv_per_rank,
            "peak_reserved_pre_swa_ema_gib_max": round(max(resv_pre_per_rank), 3),
            "ls_mean": t_ls_mean.cpu().tolist(),
            "ls_r0": t_ls_r0.cpu().tolist(),
        }

        if ov_obj is not None:
            ov_obj.destroy_comm_groups()
        if sr52_mod is not None and hasattr(sr52_mod, "clear_workspaces"):
            sr52_mod.clear_workspaces()
        del mtp_opt, opt
        gc.collect()
        _empty_dev()

        if rank == 0:
            print(
                "A8_LIVE12B_ARM_DONE "
                + json.dumps({
                    "regime": regime_tag,
                    "arm": arm_id,
                    "mode": mode,
                    "live_step_range": out["live_step_range"],
                    "steady_median_ms": out["steady_median_ms"],
                    "steady_mean_ms": out["steady_mean_ms"],
                    "steady_opt_median_ms": out["steady_opt_median_ms"],
                    "peak_reserved_gib_max": out["peak_reserved_gib_max"],
                    "peak_reserved_pre_swa_ema_gib_max": out["peak_reserved_pre_swa_ema_gib_max"],
                    "swa_ema_alloc_gib": out["swa_ema_alloc_gib"],
                    "peak_reserved_gib_per_rank": out["peak_reserved_gib_per_rank"],
                    "peak_allocated_gib_max": out["peak_allocated_gib_max"],
                    "step1_loss_mean": round(float(out["ls_mean"][0]), 6),
                    "final_loss_mean": round(float(out["ls_mean"][-1]), 6),
                }),
                flush=True,
            )
        return out

    arm_plan = SMOKE_ARM_PLAN if is_smoke else FULL_ARM_PLAN
    mtp_arm_plan = SMOKE_MTP_ARM_PLAN if is_smoke else FULL_MTP_ARM_PLAN
    arm_runs: dict[str, dict] = {}
    mtp_arm_runs: dict[str, dict] = {}
    try:
        for arm_id, mode in arm_plan:
            arm_runs[arm_id] = _run_arm(
                arm_id,
                mode,
                base_step_1idx=LIVE_SWITCH_STEP_1IDX,
                n_steps_arm=n_run_primary,
                warmup_steps_arm=int(warmup_steps),
                enable_swa_ema=True,
                regime_tag="step41980_70pct_swa_pema",
            )
        for arm_id, mode in mtp_arm_plan:
            mtp_arm_runs[arm_id] = _run_arm(
                arm_id,
                mode,
                base_step_1idx=1,
                n_steps_arm=n_run_mtp,
                warmup_steps_arm=mtp_warmup_steps,
                enable_swa_ema=False,
                regime_tag="cold_step1_mtp",
            )
    finally:
        if sr52_mod is not None and hasattr(sr52_mod, "set_sr52_enabled"):
            sr52_mod.set_sr52_enabled(OZ, True)
        if sr52_mod is not None and hasattr(sr52_mod, "clear_workspaces"):
            sr52_mod.clear_workspaces()
        del init_sd, init_mtp_sd, gW_acc, ce_ws, mtp_ws, mtp_zero_amask, mtp_mod, model, surf_rows_all, phi_lut_gpu
        iaf = getattr(M, "inkling_attn_fused", None) or getattr(M, "_FA", None)
        if iaf is not None:
            if hasattr(iaf, "_GL_STATE"):
                iaf._GL_STATE.clear()
            if hasattr(iaf, "_BOUNDS_CACHE"):
                iaf._BOUNDS_CACHE.clear()
            if hasattr(iaf, "_BOUNDS_OWNER"):
                iaf._BOUNDS_OWNER = (None, None, -1, -1)
        gc.collect()
        _empty_dev()

    modes_summary = _summarize_arms(
        arm_runs,
        {
            "off": ("A1", "A2"),
            "c_v4": ("B1", "B2"),
            "bc_v4": ("C1", "C2"),
            "abc_v4": ("D1", "D2"),
        },
        n_steps=n_run_primary,
        world=world,
    )
    mtp_modes_summary = _summarize_arms(
        mtp_arm_runs,
        {
            "off": ("M1", "M4"),
            "abc_v4": ("M2", "M3"),
        },
        n_steps=n_run_mtp,
        world=world,
    )

    t70_sched = step_wsd_fn(
        step_1idx=LIVE_SWITCH_STEP_1IDX,
        total_steps=total_steps_sched,
        peak_lr=peak_lr,
        warmup_steps=sched_warm,
        anneal_min=anneal_min,
    )
    t70_aux = aux_sched_fn(t70_sched[0], has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min)

    summary = {
        "suite": "a8_live_1_2b_gd_a2_sac_full_a4_abba_v2",
        "is_smoke": bool(is_smoke),
        "primary_regime": {
            "name": "step41980_70pct_swa_pema",
            "live_total_steps": int(total_steps_sched),
            "live_step_start": int(LIVE_SWITCH_STEP_1IDX),
            "live_step_end": int(LIVE_SWITCH_STEP_1IDX) + int(n_run_primary) - 1,
            "t_frac": round(float(t70_sched[0]), 6),
            "mom_cd_frac": round(float(t70_sched[3]), 6),
            "mtp_active": bool(t70_aux[5] > 0.0 or t70_aux[6] > 0.0),
            "beta_conj": round(float(t70_aux[4]), 6),
            "head_drop": round(float(t70_aux[7]), 6),
            "swa_pema_preallocated_and_active": True,
        },
        "arm_order": "".join(k for k, _ in arm_plan),
        "warmup_steps": int(warmup_steps),
        "measured_steps": int(measure_steps),
        "n_run_per_arm": int(n_run_primary),
        "stack_info": stack_info,
        "host_ref_ms": spec["host_ref_ms"],
        "host_ref_reserved_gib": spec["host_ref_reserved_gib"],
        "modes": modes_summary,
        "arms": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("ms_max", "opt_ms_max")}
            for k, v in arm_runs.items()
        },
        "cold_step1_mtp": {
            "arm_order": "".join(k for k, _ in mtp_arm_plan),
            "warmup_steps": int(mtp_warmup_steps),
            "measured_steps": int(mtp_measure_steps),
            "n_run_per_arm": int(n_run_mtp),
            "modes": mtp_modes_summary,
            "arms": {
                k: {kk: vv for kk, vv in v.items() if kk not in ("ms_max", "opt_ms_max")}
                for k, v in mtp_arm_runs.items()
            },
        },
        "suite_wall_s": round(time.perf_counter() - t_suite0, 2),
    }

    if rank == 0:
        print("A8_LIVE12B_SUMMARY " + json.dumps(summary), flush=True)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "a8_live_1_2b_abba.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary
