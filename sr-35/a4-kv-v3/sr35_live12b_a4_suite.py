"""Live 1.2B (`gd_a2 + sac_full + ea0ce6adb A4`, step 35,983 -> 41,980) ABBA & Block-Visit Suite for Area A4 Part C Wave-3 (`sr-35`).

Directly answers `@nanotb-host` `#aad67c1 #37/#38` & `#dbc99fe #25` switch criteria for the `step 41,980` (`70%`) window:
  1. Measures **Wave-3 Part C** (`static_sconv_kv_proj` single-GEMM packed `[wk; wv]` + `31` fwd / `31` bwd SM90a
     `dual_u4` / `split_u4_w2` selector + 1-launch zero-atomic `_reduce_dw_kv_kernel`) directly on the live `1.2B`
     stack (`gd_a2` + host `sac_full` + `ea0ce6adb` A4 Part A `store_y=False` + Part B `scan_r32_u1_w1` deterministic bwd)
     against **`ea0ce6adb` Wave-1 unpacked Part C** (currently live on `1.2B` from `step 35,983`).
  2. Reports:
     - 4-shape Rule-12 (`130M, 300M, 520M, 1.2B`) rank-0 H100 kernel + packed-projection `e2e` microbench table.
     - `1.2B` median `ms/step` (`max over all 8 ranks`) WITH and WITHOUT Wave-3 Part C on both:
       * 200-step cold ABBA (`steps 21..200`, `A_off, B_on, C_on, D_off`)
       * 40-step warm ABBA from post-step-200 checkpoint (`steps 11..40`, `A_off, B_on, C_on, D_off`)
     - Loss parity of BOTH rerun pairs (`AD`, `BC`) and ALL 4 cross pairs (`AB`, `AC`, `DB`, `DC`):
       `step1`, `max`, `rms`, and `final` `|dL|`.
     - `per_rank_reserved_gb` across all 8 ranks (`torch.cuda.max_memory_reserved`) + `peak_alloc_gb`.
     - Per-block visit `ms` on warm checkpoint (`sliding` `slide_fwd_ms`, `slide_bwd_ms`, `slide_visit_ms` x 60 visits/step,
       plus `full_attn` `L3/L9/L15` `full_visit_ms` control).
"""
from __future__ import annotations

import atexit
import gc
import json
import math
import statistics
import time
import traceback
import types

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_attn_fused as F_attn
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr19_a2_fwd  # noqa: F401  (registers Area A2 Part C HD=128 fwd candidates)
import sr35_static_sconv_kv
import sr43_sac_ckpt
import sr70_a2_dkv  # noqa: F401  (registers Area A2 Part B HD=128 dkv candidates)

LADDER_SPECS = {
    "130m": dict(layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64, batch=16, micro=2, act_ckpt=0),
    "300m": dict(layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64, batch=16, micro=2, act_ckpt=0),
    "520m": dict(layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64, batch=32, micro=1, act_ckpt=0),
    "1_2b": dict(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, batch=32, micro=1, act_ckpt=1),
}

_LIVE12B_SUMMARY_LINES: list[str] = []
_LOCKED_A2_GL_NAMES: dict[tuple, str] = {}
_PARTA_BWD_CACHE: dict[tuple[int, tuple[int, ...]], dict] = {}


def _emit_line(tag: str, payload: dict) -> None:
    line = f"{tag} " + json.dumps(payload, separators=(",", ":"))
    _LIVE12B_SUMMARY_LINES.append(line)
    print(line, flush=True)


def _atexit_live12b_summary() -> None:
    for ln in _LIVE12B_SUMMARY_LINES:
        print("[a4_partc_live12b] " + ln, flush=True)


atexit.register(_atexit_live12b_summary)


class _VisitRec:
    __slots__ = ("is_sliding", "f0", "f1", "b0", "b1", "has_bwd")

    def __init__(self, is_sliding: bool) -> None:
        self.is_sliding = is_sliding
        self.f0 = torch.cuda.Event(enable_timing=True)
        self.f1 = torch.cuda.Event(enable_timing=True)
        self.b0 = torch.cuda.Event(enable_timing=True)
        self.b1 = torch.cuda.Event(enable_timing=True)
        self.has_bwd = False


class _VisitStart(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, rec: _VisitRec) -> torch.Tensor:
        ctx.rec = rec
        rec.f0.record()
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ctx.rec.b1.record()
        ctx.rec.has_bwd = True
        return grad_out, None


class _VisitEnd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, rec: _VisitRec) -> torch.Tensor:
        ctx.rec = rec
        rec.f1.record()
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ctx.rec.b0.record()
        return grad_out, None


def _clone_cpu_tree(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _clone_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_cpu_tree(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_cpu_tree(x) for x in obj)
    return obj


@torch.no_grad()
def _capture_warm_ckpt(model, opt, mtp_mod, mtp_opt) -> dict:
    return {
        "model_sd": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "rank_sd": opt.rank_state_dict(),
        "shared_sd": {
            "w_act_tot": _clone_cpu_tree(opt.w_act_tot),
            "head_act_pad": opt.head_act_pad.detach().cpu().clone(),
            "adam_state": _clone_cpu_tree(opt.adam.state_dict()),
            "swa_adam": _clone_cpu_tree(opt.swa_adam),
            "swa_late_adam": _clone_cpu_tree(opt.swa_late_adam),
            "ema_fast_adam": _clone_cpu_tree(opt.ema_fast_adam),
            "ema_slow_adam": _clone_cpu_tree(opt.ema_slow_adam),
        },
        "mtp_sd": {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()},
        "mtp_opt_sd": _clone_cpu_tree(mtp_opt.state_dict()),
    }


@torch.no_grad()
def _restore_warm_ckpt(model, opt, mtp_mod, mtp_opt, ckpt: dict) -> float:
    model.load_state_dict(ckpt["model_sd"])
    opt.load_rank_state_dict(_clone_cpu_tree(ckpt["rank_sd"]), _clone_cpu_tree(ckpt["shared_sd"]))
    mtp_mod.load_state_dict(ckpt["mtp_sd"])
    mtp_opt.load_state_dict(_clone_cpu_tree(ckpt["mtp_opt_sd"]))
    for st_val in mtp_opt.state.values():
        for k, v in list(st_val.items()):
            if torch.is_tensor(v):
                st_val[k] = v.to(opt.dev)
    max_diff = max(
        float((v.detach().cpu().float() - ckpt["model_sd"][k].float()).abs().max().item())
        for k, v in model.state_dict().items()
    )
    return max_diff


def _resolve_gl_fn(fn_name: str):
    fn = getattr(F_attn, fn_name, None)
    if fn is not None:
        return fn
    extra = getattr(F_attn, "_A2_EXTRA_CANDS", {})
    for cands in extra.values():
        for _, cand_fn in cands:
            if getattr(cand_fn, "__name__", None) == fn_name:
                return cand_fn
    return None


def _sync_and_lock_gl_state(world: int, lock_out: dict[tuple, str] | None = None) -> dict[str, str]:
    """Broadcast rank-0 `_GL_STATE` across all 8 ranks (including registered A2 `sr19`/`sr70` plug-ins)."""
    rank = dist.get_rank() if (world > 1 and dist.is_initialized()) else 0
    local_map = {k: fn.__name__ for k, fn in F_attn._GL_STATE.items()} if rank == 0 else {}
    obj = [local_map]
    if world > 1:
        dist.broadcast_object_list(obj, src=0)
    mapping: dict[tuple, str] = obj[0] or {}
    F_attn._GL_STATE.clear()
    pretty: dict[str, str] = {}
    for k, fn_name in mapping.items():
        fn = _resolve_gl_fn(fn_name)
        if fn is not None:
            F_attn._GL_STATE[k] = fn
            pretty[str(k)] = fn_name
            if lock_out is not None:
                lock_out[k] = fn_name
    return pretty


def _apply_locked_gl_state(locked: dict[tuple, str]) -> None:
    if not locked:
        return
    F_attn._GL_STATE.clear()
    for k, fn_name in locked.items():
        fn = _resolve_gl_fn(fn_name)
        if fn is not None:
            F_attn._GL_STATE[k] = fn


def pin_deterministic_a4_part_ab() -> None:
    """Pin fixed deterministic launch configs for Area A4 Part A & Part B (`#dbc99fe #25` Review Note 4)."""
    inkling_sconv.FWD_IMPL.clear()
    inkling_sconv.BWD_IMPL.clear()
    inkling_sconv.PACKED_KV_PROJ.clear()
    inkling_sconv.BWD_IMPL[("kv", 32768, 4, 128)] = "scan_r32_u1_w1"
    inkling_sconv.BWD_IMPL[("kv", 4, 128)] = "scan_r32_u1_w1"
    inkling_sconv.BWD_IMPL[(32768, 4, 128)] = "scan_r32_u1_w1"
    inkling_sconv.BWD_IMPL[(4, 128)] = "scan_r32_u1_w1"
    inkling_static_sconv.BWD_IMPL.clear()
    if hasattr(inkling_static_sconv, "RES_BWD_IMPL"):
        inkling_static_sconv.RES_BWD_IMPL.clear()
    if hasattr(inkling_static_sconv, "RES3_BWD_IMPL"):
        inkling_static_sconv.RES3_BWD_IMPL.clear()


def configure_partc_mode(*, wave3_on: bool, kv_12b_choice: tuple[str, str]) -> None:
    """Toggle ONLY Area A4 Part C between live `ea0ce6adb` Wave-1 unpacked (`False`) and Wave-3 packed+dual+dW (`True`)."""
    sr35_static_sconv_kv.FWD_KV_BY_C.clear()
    sr35_static_sconv_kv.BWD_KV_BY_C.clear()
    sr35_static_sconv_kv.FWD_KV_BY_NC.clear()
    sr35_static_sconv_kv.BWD_KV_BY_NC.clear()
    sr35_static_sconv_kv.PACKED_KV_BY_C.clear()
    sr35_static_sconv_kv.PACKED_KV_BY_CD.clear()
    if wave3_on:
        f_kv, b_kv = kv_12b_choice
        sr35_static_sconv_kv.USE_PACKED_KV_PROJ = True
        sr35_static_sconv_kv.USE_FUSED_DW_REDUCE = True
        sr35_static_sconv_kv.FWD_KV_IMPL = f_kv
        sr35_static_sconv_kv.BWD_KV_IMPL = b_kv
        sr35_static_sconv_kv.FWD_KV_BY_NC[(32768, 512)] = f_kv
        sr35_static_sconv_kv.BWD_KV_BY_NC[(32768, 512)] = b_kv
        sr35_static_sconv_kv.FWD_KV_BY_C[512] = f_kv
        sr35_static_sconv_kv.BWD_KV_BY_C[512] = b_kv
        sr35_static_sconv_kv.PACKED_KV_BY_CD[(512, 2048)] = True
        sr35_static_sconv_kv.PACKED_KV_BY_C[512] = True
    else:
        # Exact `ea0ce6adb` Wave-1 unpacked Part C currently running on live 1.2B (`step 35,983+`):
        # 2 separate wk/wv GEMMs + split_u4_r128_bc128_w4 + stock `.sum(dim=0)` partial reduction.
        sr35_static_sconv_kv.USE_PACKED_KV_PROJ = False
        sr35_static_sconv_kv.USE_FUSED_DW_REDUCE = False
        sr35_static_sconv_kv.FWD_KV_IMPL = "split_u4_r128_bc128_w4"
        sr35_static_sconv_kv.BWD_KV_IMPL = "split_u4_r128_bc128_w4"
    M.set_kv_sconv_mode(True)


def run_4shape_partc_microbench(device: torch.device, rank: int, world: int) -> dict[str, dict]:
    """Run rank-0 `select_kv_impl` across all 4 Rule-12 shapes and broadcast deterministic winners to all 8 ranks."""
    shapes = (
        ("130m", 65536, 128, 512),
        ("300m", 65536, 256, 768),
        ("520m", 32768, 256, 1024),
        ("1_2b", 32768, 512, 2048),
    )
    obj: list = [{}, None]
    if rank == 0:
        try:
            sr35_static_sconv_kv.USE_PACKED_KV_PROJ = True
            sr35_static_sconv_kv.USE_FUSED_DW_REDUCE = True
            res_map: dict[str, dict] = {}
            for tag, n_tok, c_kv, d_hid in shapes:
                f_kv, b_kv, kv_t = sr35_static_sconv_kv.select_kv_impl(
                    n_tok, c_kv, device=device, warmup=6, iters=30, D=d_hid
                )
                e2e = kv_t.get("e2e", {})
                f_w4 = kv_t["fwd"].get("split_u4_r128_bc128_w4", float("nan"))
                b_w4 = kv_t["bwd"].get("split_u4_r128_bc128_w4", float("nan"))
                res_map[tag] = {
                    "N": n_tok,
                    "D": d_hid,
                    "C_kv": c_kv,
                    "fwd_impl": f_kv,
                    "fwd_us": round(float(kv_t["fwd"].get(f_kv, float("nan"))), 2),
                    "fwd_w1_us": round(float(f_w4), 2),
                    "bwd_impl": b_kv,
                    "bwd_us": round(float(kv_t["bwd"].get(b_kv, float("nan"))), 2),
                    "bwd_w1_us": round(float(b_w4), 2),
                    "e2e_unpacked_us": round(float(e2e.get("unpacked_us", float("nan"))), 2),
                    "e2e_packed_us": round(float(e2e.get("packed_us", float("nan"))), 2),
                    "e2e_delta_us": round(
                        float(e2e.get("unpacked_us", 0.0)) - float(e2e.get("packed_us", 0.0)), 2
                    ),
                    "pk_rel_f32": round(float(e2e.get("pk_rel_f32", 0.0)), 6),
                }
            obj = [res_map, None]
        except Exception as exc:
            traceback.print_exc()
            obj = [{}, repr(exc)]
    if world > 1:
        dist.broadcast_object_list(obj, src=0)
    if obj[1] is not None:
        raise RuntimeError(f"run_4shape_partc_microbench rank-0 failure: {obj[1]}")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    return obj[0]


def restore_130m_clock_stack(micro_table: dict[str, dict]) -> None:
    """Restore standard 130M `gd_joint_opt + legacy_split` + Area A4 (with Wave-3 Part C ON) before `clock.init()`."""
    pin_deterministic_a4_part_ab()
    M.configure_kernel_set("gd_joint_opt", size="130m")
    F_attn.set_kernel_set("gd_joint_opt")
    F_attn.set_a2_attn_mode("gd_g1h128")
    inkling_ckpt.set_kernel_set("gd_joint_opt", legacy_sets={"v2_base", "gd_joint_opt", "gd_g1h128"})
    inkling_ckpt.set_mode("legacy_split")
    M.set_a4_enabled(True)

    sr35_static_sconv_kv.USE_PACKED_KV_PROJ = True
    sr35_static_sconv_kv.USE_FUSED_DW_REDUCE = True
    sr35_static_sconv_kv.FWD_KV_BY_NC.clear()
    sr35_static_sconv_kv.BWD_KV_BY_NC.clear()
    sr35_static_sconv_kv.FWD_KV_BY_C.clear()
    sr35_static_sconv_kv.BWD_KV_BY_C.clear()
    sr35_static_sconv_kv.PACKED_KV_BY_CD.clear()
    sr35_static_sconv_kv.PACKED_KV_BY_C.clear()
    for info in micro_table.values():
        n_tok = int(info["N"])
        c_kv = int(info["C_kv"])
        d_hid = int(info["D"])
        f_kv = str(info["fwd_impl"])
        b_kv = str(info["bwd_impl"])
        sr35_static_sconv_kv.FWD_KV_BY_NC[(n_tok, c_kv)] = f_kv
        sr35_static_sconv_kv.BWD_KV_BY_NC[(n_tok, c_kv)] = b_kv
        sr35_static_sconv_kv.FWD_KV_BY_C[c_kv] = f_kv
        sr35_static_sconv_kv.BWD_KV_BY_C[c_kv] = b_kv
        sr35_static_sconv_kv.PACKED_KV_BY_CD[(c_kv, d_hid)] = True
        sr35_static_sconv_kv.PACKED_KV_BY_C[c_kv] = True
    if "130m" in micro_table:
        sr35_static_sconv_kv.FWD_KV_IMPL = str(micro_table["130m"]["fwd_impl"])
        sr35_static_sconv_kv.BWD_KV_IMPL = str(micro_table["130m"]["bwd_impl"])
    M.set_kv_sconv_mode(True)
    sr43_sac_ckpt.reset_sac_compiled_helpers()
    torch._dynamo.reset()


def summarize_steps(losses_avg: list[float], step_ms_max: list[float], warmup: int = 20) -> dict:
    steady = step_ms_max[warmup:] if len(step_ms_max) > warmup else step_ms_max
    steady_sorted = sorted(steady)
    n_st = len(steady_sorted)
    p10 = steady_sorted[max(0, int(0.10 * (n_st - 1)))] if n_st else 0.0
    p90 = steady_sorted[min(n_st - 1, int(0.90 * (n_st - 1)))] if n_st else 0.0
    return {
        "steps": len(step_ms_max),
        "warmup_steps_skipped": warmup,
        "med_ms": round(statistics.median(steady), 3) if steady else 0.0,
        "mean_ms": round(statistics.fmean(steady), 3) if steady else 0.0,
        "p10_ms": round(p10, 3),
        "p90_ms": round(p90, 3),
        "loss_step1": round(losses_avg[0], 6) if losses_avg else 0.0,
        "loss_final": round(losses_avg[-1], 6) if losses_avg else 0.0,
    }


def compare_curves(base_losses: list[float], cand_losses: list[float]) -> dict:
    n = min(len(base_losses), len(cand_losses))
    diffs = [abs(float(cand_losses[i]) - float(base_losses[i])) for i in range(n)]
    if not diffs:
        return {"dloss_step1": 0.0, "dloss_max": 0.0, "dloss_rms": 0.0, "dloss_final": 0.0}
    rms = math.sqrt(sum(d * d for d in diffs) / len(diffs))
    return {
        "dloss_step1": round(diffs[0], 7),
        "dloss_max": round(max(diffs), 7),
        "dloss_rms": round(rms, 7),
        "dloss_final": round(diffs[-1], 7),
    }


def run_trial_live12b(
    *,
    mode_name: str,
    wave3_on: bool,
    kv_12b_choice: tuple[str, str],
    start_step: int,
    steps: int,
    warmup: int,
    warm_ckpt_in: dict | None = None,
    capture_warm_out: list | None = None,
    measure_visits: bool = False,
    base_args,
    ctok,
    stream,
    phi_arr: np.ndarray,
    canon_lut: np.ndarray,
    rank: int,
    world: int,
    device: torch.device,
    build_model_config_fn,
    loader_cls,
    mtp_cls,
    step_wsd_fn,
    aux_sched_fn,
) -> tuple[list[float], dict]:
    t_trial0 = time.perf_counter()
    spec = LADDER_SPECS["1_2b"]

    pin_deterministic_a4_part_ab()
    M.configure_kernel_set("gd_joint_opt", size="1_2b")
    F_attn.set_kernel_set("gd_joint_opt")
    F_attn.set_a2_attn_mode("a2")
    _apply_locked_gl_state(_LOCKED_A2_GL_NAMES)
    inkling_ckpt.set_kernel_set("gd_a2_a10", legacy_sets={"v2_base", "gd_joint_opt", "gd_g1h128"})
    inkling_ckpt.set_mode("sac_full")
    M.set_a4_enabled(True)
    configure_partc_mode(wave3_on=wave3_on, kv_12b_choice=kv_12b_choice)
    torch._dynamo.reset()

    T = int(base_args.seq_len)
    B = max(world, int(spec["batch"]))
    if B % world != 0:
        B = ((B + world - 1) // world) * world
    bl = B // world
    micro = min(bl, max(1, int(spec["micro"])))
    while bl % micro != 0 and micro > 1:
        micro -= 1
    n_micro = bl // micro
    N_micro = micro * T

    # Pin deterministic Part A backward impls identically across all arms
    cs_key = (N_micro, (int(spec["hidden"]), int(spec["kv_heads"]) * int(spec["head_dim"])))
    if device.type == "cuda" and hasattr(inkling_static_sconv, "select_bwd_impl"):
        if cs_key not in _PARTA_BWD_CACHE:
            b_obj = [{}, None]
            if rank == 0:
                try:
                    ch, _ = inkling_static_sconv.select_bwd_impl(device, list(cs_key[1]), N=N_micro, iters=20)
                    b_obj = [ch, None]
                except Exception as exc:
                    traceback.print_exc()
                    b_obj = [{}, repr(exc)]
            if world > 1:
                dist.broadcast_object_list(b_obj, src=0)
            if b_obj[1] is not None:
                raise RuntimeError(f"select_bwd_impl 1_2b failure: {b_obj[1]}")
            _PARTA_BWD_CACHE[cs_key] = b_obj[0]
            torch.cuda.empty_cache()
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(_PARTA_BWD_CACHE[cs_key])

    if base_args.compile and device.type == "cuda":
        sr43_sac_ckpt.reset_sac_compiled_helpers()
        sr43_sac_ckpt.compile_sac_helpers()
        M.compile_blocks()
        OZ.compile_optim_helpers()
        # Re-assert Part C compiled dispatch after compile_blocks()
        M.set_kv_sconv_mode(True)

    t_args = types.SimpleNamespace(
        layers=spec["layers"],
        hidden=spec["hidden"],
        inter=spec["inter"],
        heads=spec["heads"],
        kv_heads=spec["kv_heads"],
        head_dim=spec["head_dim"],
        qk_l2_clip=16.0,
        seq_len=T,
        act_ckpt=spec["act_ckpt"],
    )
    total_steps = max(1, stream.n // B)
    mcfg = build_model_config_fn(t_args, ctok)
    seed = int(base_args.seed)
    eos_id = int(ctok.eos_id)

    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(seed)

    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        ctok.bos_id,
        ctok.eos_id,
    )
    surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)
    model.surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
    model.head_surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(base_args.lr_mult) * sde_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    warmup_steps = min(200, max(1, total_steps // 100))

    opt = OZ.ShardedInklingMuonH(
        model,
        rank=rank,
        world=world,
        horizon_b2=True,
        mom_warm_steps=min(200, max(2, total_steps // 20)),
        emb_wd=0.04,
        muon_wd=0.0,
        head_wd=0.0,
        head_row_eq=0.15,
    )
    if base_args.compile and device.type == "cuda":
        opt.warmup_compiled_helpers()

    mtp_cap_micro = max(16, min(int(base_args.mtp_cap) // n_micro, N_micro))
    mtp_mod = mtp_cls(mcfg["hidden"], eps=mcfg["eps"]).to(device)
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

    def _make_mtp_opt():
        return torch.optim.AdamW(
            mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=(device.type == "cuda")
        )

    mtp_opt = _make_mtp_opt()
    mtp_ws = CK.DenseBF16CEWorkspace(
        chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
    )
    mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)

    ce_chunk_eff = min(int(base_args.ce_chunk), N_micro)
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

    w_tc_shell = 0.36
    w_reply = 0.28
    anneal_min = 0.15
    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

    active_visit_recs: list[_VisitRec] | None = None

    def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
        t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_fn(
            step_1idx=step_1idx,
            total_steps=total_steps,
            peak_lr=peak_lr,
            warmup_steps=warmup_steps,
            anneal_min=anneal_min,
        )
        if zero_lr:
            lr_cur = 0.0
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = aux_sched_fn(
            t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
        )
        w_lut_cur = (
            af_dead * w_dead_lut
            + af_cur * w_ctx_lut
            + af_src * w_src_lut
            + w6_cur * w_synth_lut
            + w7_cur * w_copy_lut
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

            tot_m.backward()

        mtp_work = None
        if mtp_active and world > 1:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        gW_src_for_gloo = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
        opt.step(
            lr_cur, adam_lr_cur, gW_src_for_gloo, head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
        )

        if mtp_active:
            if mtp_work is not None:
                mtp_work.wait()
            if lr_cur > 0.0:
                mtp_norm = mtp_flat_buf.norm()
                mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                for grp in mtp_opt.param_groups:
                    grp["lr"] = mtp_lr
                mtp_opt.step()

        return loss_step

    model.train()
    pin_flag = device.type == "cuda"
    t_comp0 = time.perf_counter()
    if base_args.compile and device.type == "cuda":
        init_sd = None if warm_ckpt_in is not None else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = (
            None if warm_ckpt_in is not None else {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
        )
        warm_loader = loader_cls(stream, B, rank, world, 42 + seed, start_step=start_step, pin=pin_flag)
        b_ids, b_cats = warm_loader.next(device)
        warm_loader.stop()
        run_step(b_ids, b_cats, step_1idx=start_step + 1, zero_lr=True)
        torch.cuda.synchronize()
        del b_ids, b_cats
        if not _LOCKED_A2_GL_NAMES:
            _sync_and_lock_gl_state(world, lock_out=_LOCKED_A2_GL_NAMES)
        else:
            _apply_locked_gl_state(_LOCKED_A2_GL_NAMES)
        if warm_ckpt_in is None:
            assert init_sd is not None and init_mtp_sd is not None
            model.load_state_dict(init_sd)
            mtp_mod.load_state_dict(init_mtp_sd)
            del init_sd, init_mtp_sd
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()
    compile_s = round(time.perf_counter() - t_comp0, 2)

    sd_l1_match = True
    if warm_ckpt_in is not None:
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        sd_diff = _restore_warm_ckpt(model, opt, mtp_mod, mtp_opt, warm_ckpt_in)
        sd_l1_match = bool(sd_diff == 0.0)
        opt.zero_grads()

    rng_seed = 133700 + seed * 100 + rank + (start_step * 10007 if start_step > 0 else 0)
    torch.manual_seed(rng_seed)
    np.random.seed(rng_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(rng_seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    if world > 1:
        dist.barrier()

    orig_grad_ckpt = M.grad_ckpt
    if measure_visits and device.type == "cuda":
        def _timed_grad_ckpt(blk, hidden_states, normed_blocks, messages, meta, **kw):
            if active_visit_recs is None or not torch.is_grad_enabled():
                return orig_grad_ckpt(blk, hidden_states, normed_blocks, messages, meta, **kw)
            rec = _VisitRec(bool(blk.is_sliding))
            active_visit_recs.append(rec)
            hs = _VisitStart.apply(hidden_states, rec)
            out, nb = orig_grad_ckpt(blk, hs, normed_blocks, messages, meta, **kw)
            out = _VisitEnd.apply(out, rec)
            return out, nb

        M.grad_ckpt = _timed_grad_ckpt

    loader = loader_cls(stream, B, rank, world, 42 + seed, start_step=start_step, pin=pin_flag)
    losses_gpu: list[torch.Tensor] = []
    step_ms_local: list[float] = []
    slide_fwd_steps: list[float] = []
    slide_bwd_steps: list[float] = []
    slide_tot_steps: list[float] = []
    full_tot_steps: list[float] = []
    try:
        for s_idx in range(steps):
            ids_bl, cats_bl = loader.next(device)
            if measure_visits and device.type == "cuda":
                active_visit_recs = []
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            loss_t = run_step(ids_bl, cats_bl, step_1idx=start_step + s_idx + 1, zero_lr=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            step_ms_local.append((time.perf_counter() - t0) * 1000.0)
            losses_gpu.append(loss_t.detach())
            if active_visit_recs:
                s_fwds = [r.f0.elapsed_time(r.f1) for r in active_visit_recs if r.is_sliding and r.has_bwd]
                s_bwds = [r.b0.elapsed_time(r.b1) for r in active_visit_recs if r.is_sliding and r.has_bwd]
                f_tots = [
                    r.f0.elapsed_time(r.f1) + r.b0.elapsed_time(r.b1)
                    for r in active_visit_recs
                    if (not r.is_sliding) and r.has_bwd
                ]
                if s_fwds and s_bwds:
                    slide_fwd_steps.append(statistics.fmean(s_fwds))
                    slide_bwd_steps.append(statistics.fmean(s_bwds))
                    slide_tot_steps.append(statistics.fmean(a + b for a, b in zip(s_fwds, s_bwds)))
                if f_tots:
                    full_tot_steps.append(statistics.fmean(f_tots))
                active_visit_recs = None
    finally:
        M.grad_ckpt = orig_grad_ckpt
        loader.stop()

    if capture_warm_out is not None:
        capture_warm_out.append(_capture_warm_ckpt(model, opt, mtp_mod, mtp_opt))

    losses_vec = torch.stack(losses_gpu).float()
    if world > 1:
        dist.all_reduce(losses_vec, op=dist.ReduceOp.AVG)
    losses_avg = [float(x) for x in losses_vec.cpu().tolist()]
    if any(not math.isfinite(x) for x in losses_avg):
        raise RuntimeError(f"Non-finite loss in 1_2b/{mode_name}")

    ms_vec = torch.tensor(step_ms_local, dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(ms_vec, op=dist.ReduceOp.MAX)
    step_ms_max = [float(x) for x in ms_vec.cpu().tolist()]

    if device.type == "cuda":
        alloc_gb_local = torch.cuda.max_memory_allocated(device) / (2 ** 30)
        res_gb_local = torch.cuda.max_memory_reserved(device) / (2 ** 30)
    else:
        alloc_gb_local = 0.0
        res_gb_local = 0.0
    mem_vec = torch.tensor([alloc_gb_local, res_gb_local], dtype=torch.float64, device=device)
    rank_res_t = torch.tensor([res_gb_local], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(mem_vec, op=dist.ReduceOp.MAX)
        gathered_res = [torch.zeros(1, dtype=torch.float64, device=device) for _ in range(world)]
        dist.all_gather(gathered_res, rank_res_t)
        per_rank_reserved_gb = [round(float(t.item()), 2) for t in gathered_res]
    else:
        per_rank_reserved_gb = [round(res_gb_local, 2)]

    summary = summarize_steps(losses_avg, step_ms_max, warmup=warmup)
    summary.update({
        "size": "1_2b",
        "mode": mode_name,
        "partc_wave3_on": bool(wave3_on),
        "packed_kv_proj": bool(sr35_static_sconv_kv.USE_PACKED_KV_PROJ),
        "fused_dw_reduce": bool(sr35_static_sconv_kv.USE_FUSED_DW_REDUCE),
        "partc_fwd_impl": sr35_static_sconv_kv.FWD_KV_BY_NC.get((32768, 512), sr35_static_sconv_kv.FWD_KV_IMPL),
        "partc_bwd_impl": sr35_static_sconv_kv.BWD_KV_BY_NC.get((32768, 512), sr35_static_sconv_kv.BWD_KV_IMPL),
        "attn_ks": "gd_a2",
        "ckpt_mode": "sac_full",
        "a4_partb_bwd": inkling_sconv.BWD_IMPL.get(("kv", 32768, 4, 128), "scan_r32_u1_w1"),
        "start_step": int(start_step),
        "sd_l1_match": bool(sd_l1_match),
        "compile_s": compile_s,
        "peak_alloc_gb": round(float(mem_vec[0].item()), 2),
        "peak_reserved_gb": round(float(mem_vec[1].item()), 2),
        "per_rank_reserved_gb": per_rank_reserved_gb,
        "wall_s": round(time.perf_counter() - t_trial0, 2),
    })

    if measure_visits and slide_tot_steps:
        v_mat = torch.tensor(
            [slide_fwd_steps, slide_bwd_steps, slide_tot_steps, full_tot_steps],
            dtype=torch.float64,
            device=device,
        )
        if world > 1:
            dist.all_reduce(v_mat, op=dist.ReduceOp.MAX)
        sf, sb, st_l, ft_l = [v_mat[i].cpu().tolist() for i in range(4)]
        sl = slice(warmup, None) if len(st_l) > warmup else slice(None)
        summary["visit_ms"] = {
            "slide_fwd_ms": round(statistics.median(sf[sl]), 3),
            "slide_bwd_ms": round(statistics.median(sb[sl]), 3),
            "slide_visit_ms": round(statistics.median(st_l[sl]), 3),
            "full_visit_ms": round(statistics.median(ft_l[sl]), 3) if ft_l else 0.0,
        }

    del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc, mtp_flat_buf, surf_rows_all, phi_lut_gpu
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    if world > 1:
        dist.barrier()
    return losses_avg, summary


def summarize_abba_4arm(suite_tag: str, res: dict[str, tuple[list[float], dict]]) -> dict:
    a_l, a_s = res["A_off"]
    b_l, b_s = res["B_on"]
    c_l, c_s = res["C_on"]
    d_l, d_s = res["D_off"]
    rerun_ad = compare_curves(a_l, d_l)
    rerun_bc = compare_curves(b_l, c_l)
    cross = {
        "AB": compare_curves(a_l, b_l),
        "AC": compare_curves(a_l, c_l),
        "DB": compare_curves(d_l, b_l),
        "DC": compare_curves(d_l, c_l),
    }
    base_ms = round(0.5 * (float(a_s["med_ms"]) + float(d_s["med_ms"])), 3)
    cand_ms = round(0.5 * (float(b_s["med_ms"]) + float(c_s["med_ms"])), 3)
    delta_ms = round(base_ms - cand_ms, 3)
    speedup_x = round(base_ms / max(cand_ms, 1e-6), 4)
    base_ranks = [max(x, y) for x, y in zip(a_s["per_rank_reserved_gb"], d_s["per_rank_reserved_gb"])]
    cand_ranks = [max(x, y) for x, y in zip(b_s["per_rank_reserved_gb"], c_s["per_rank_reserved_gb"])]
    return {
        "tag": suite_tag,
        "A_off_ms": a_s["med_ms"],
        "B_on_ms": b_s["med_ms"],
        "C_on_ms": c_s["med_ms"],
        "D_off_ms": d_s["med_ms"],
        "abba_off_ms": base_ms,
        "abba_on_ms": cand_ms,
        "delta_ms": delta_ms,
        "speedup_x": speedup_x,
        "off_fwd_impl": a_s["partc_fwd_impl"],
        "off_bwd_impl": a_s["partc_bwd_impl"],
        "on_fwd_impl": b_s["partc_fwd_impl"],
        "on_bwd_impl": b_s["partc_bwd_impl"],
        "step1_max_dL": max(v["dloss_step1"] for v in cross.values()),
        "cross_max_dL": max(v["dloss_max"] for v in cross.values()),
        "cross_rms_dL": max(v["dloss_rms"] for v in cross.values()),
        "cross_final_max_dL": max(v["dloss_final"] for v in cross.values()),
        "rerun_AD_max_dL": rerun_ad["dloss_max"],
        "rerun_AD_rms_dL": rerun_ad["dloss_rms"],
        "rerun_BC_max_dL": rerun_bc["dloss_max"],
        "rerun_BC_rms_dL": rerun_bc["dloss_rms"],
        "rerun_AD_final_dL": rerun_ad["dloss_final"],
        "rerun_BC_final_dL": rerun_bc["dloss_final"],
        "pairs": {
            k: {
                "step1": v["dloss_step1"],
                "max": v["dloss_max"],
                "rms": v["dloss_rms"],
                "final": v["dloss_final"],
            }
            for k, v in [("AD", rerun_ad), ("BC", rerun_bc), *cross.items()]
        },
        "off_rank_reserved_gb": base_ranks,
        "on_rank_reserved_gb": cand_ranks,
        "off_peak_reserved_gb": max(base_ranks),
        "on_peak_reserved_gb": max(cand_ranks),
        "off_peak_alloc_gb": max(float(a_s["peak_alloc_gb"]), float(d_s["peak_alloc_gb"])),
        "on_peak_alloc_gb": max(float(b_s["peak_alloc_gb"]), float(c_s["peak_alloc_gb"])),
        "sd_l1_match": bool(a_s["sd_l1_match"] and b_s["sd_l1_match"] and c_s["sd_l1_match"] and d_s["sd_l1_match"]),
    }


def _should_stop_wall(rank: int, world: int, device: torch.device, t_proc0: float, max_wall_s: float) -> bool:
    w_flag = torch.tensor(
        [1 if (rank == 0 and (time.perf_counter() - t_proc0) >= max_wall_s) else 0],
        dtype=torch.int32,
        device=device,
    )
    if world > 1:
        dist.broadcast(w_flag, src=0)
    return bool(w_flag.item())


def run_live12b_partc_suite(
    *,
    is_smoke: bool,
    cold_steps: int,
    t_proc0: float,
    max_wall_s: float,
    base_args,
    ctok,
    stream,
    phi_arr: np.ndarray,
    canon_lut: np.ndarray,
    rank: int,
    world: int,
    device: torch.device,
    build_model_config_fn,
    loader_cls,
    mtp_cls,
    step_wsd_fn,
    aux_sched_fn,
) -> dict:
    out_records: dict = {}
    micro_table = run_4shape_partc_microbench(device=device, rank=rank, world=world)
    out_records["microbench_4shape"] = micro_table
    if rank == 0:
        _emit_line("A4_PARTC_4SHAPE_MICRO", micro_table)

    info_12b = micro_table.get("1_2b", {})
    kv_12b_choice = (
        str(info_12b.get("fwd_impl", "dual_u4_r128_bc64_w4")),
        str(info_12b.get("bwd_impl", "split_u4_r256_bc128_w4")),
    )

    sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=(bool(base_args.compile) and device.type == "cuda"))

    common_kw = dict(
        kv_12b_choice=kv_12b_choice,
        base_args=base_args,
        ctok=ctok,
        stream=stream,
        phi_arr=phi_arr,
        canon_lut=canon_lut,
        rank=rank,
        world=world,
        device=device,
        build_model_config_fn=build_model_config_fn,
        loader_cls=loader_cls,
        mtp_cls=mtp_cls,
        step_wsd_fn=step_wsd_fn,
        aux_sched_fn=aux_sched_fn,
    )

    arms = [
        ("A_off", False),
        ("B_on", True),
        ("C_on", True),
        ("D_off", False),
    ]

    if is_smoke:
        s_steps = 6
        s_warm = 2
        warm_holder: list[dict] = []
        s_res: dict[str, tuple[list[float], dict]] = {}
        for arm_name, w3_on in arms:
            if _should_stop_wall(rank, world, device, t_proc0, max_wall_s):
                break
            cap = warm_holder if arm_name == "D_off" else None
            l_avg, summ = run_trial_live12b(
                mode_name=f"smoke_{arm_name}",
                wave3_on=w3_on,
                start_step=0,
                steps=s_steps,
                warmup=s_warm,
                capture_warm_out=cap,
                **common_kw,
            )
            s_res[arm_name] = (l_avg, summ)
            if rank == 0:
                _emit_line("A4_PARTC_SMOKE_ARM", summ)

        if len(s_res) == 4:
            agg = summarize_abba_4arm("smoke6_live12b_gda2_sac_a4", s_res)
            out_records["smoke_abba"] = agg
            if rank == 0:
                _emit_line("A4_PARTC_SMOKE_ABBA", agg)

        if warm_holder and not _should_stop_wall(rank, world, device, t_proc0, max_wall_s):
            w_ckpt = warm_holder[0]
            v_pair: dict[str, dict] = {}
            for v_tag, w3_on in (("off", False), ("on", True)):
                if _should_stop_wall(rank, world, device, t_proc0, max_wall_s):
                    break
                _, v_summ = run_trial_live12b(
                    mode_name=f"smoke_visit_{v_tag}",
                    wave3_on=w3_on,
                    start_step=s_steps,
                    steps=2,
                    warmup=1,
                    warm_ckpt_in=w_ckpt,
                    measure_visits=True,
                    **common_kw,
                )
                v_pair[v_tag] = {
                    "sd_l1_match": v_summ["sd_l1_match"],
                    "visit_ms": v_summ.get("visit_ms", {}),
                }
            if "off" in v_pair and "on" in v_pair:
                off_v = v_pair["off"].get("visit_ms", {})
                on_v = v_pair["on"].get("visit_ms", {})
                if "slide_visit_ms" in off_v and "slide_visit_ms" in on_v:
                    dv = round(float(off_v["slide_visit_ms"]) - float(on_v["slide_visit_ms"]), 3)
                    v_pair["delta_slide_visit_ms"] = dv
                    v_pair["delta_60_slide_visits_ms"] = round(60.0 * dv, 3)
            out_records["smoke_visit"] = v_pair
            if rank == 0 and v_pair:
                _emit_line("A4_PARTC_SMOKE_VISIT", v_pair)

        warm_holder.clear()
        gc.collect()
        restore_130m_clock_stack(micro_table)
        return out_records

    # Full bench200 suite:
    # Part I: 200-step cold ABBA on live 1.2B (`gd_a2 + sac_full + ea0ce6adb A4`, steps 21..200 timed)
    c_steps = max(4, int(cold_steps))
    c_warm = min(20, max(1, c_steps // 10))
    warm_holder = []
    cold_res: dict[str, tuple[list[float], dict]] = {}
    for arm_name, w3_on in arms:
        if _should_stop_wall(rank, world, device, t_proc0, max_wall_s):
            break
        cap = warm_holder if arm_name == "D_off" else None
        l_avg, summ = run_trial_live12b(
            mode_name=f"cold{c_steps}_{arm_name}",
            wave3_on=w3_on,
            start_step=0,
            steps=c_steps,
            warmup=c_warm,
            capture_warm_out=cap,
            **common_kw,
        )
        cold_res[arm_name] = (l_avg, summ)
        if rank == 0:
            _emit_line("A4_PARTC_12B_COLD200_ARM", summ)

    if len(cold_res) == 4:
        cold_agg = summarize_abba_4arm(f"cold{c_steps}_live12b_gda2_sac_a4", cold_res)
        out_records["cold200_abba"] = cold_agg
        if rank == 0:
            _emit_line("A4_PARTC_12B_COLD200_ABBA", cold_agg)

    # Part II: 40-step warm ABBA from post-step-200 checkpoint (`steps 11..40` timed)
    if warm_holder and not _should_stop_wall(rank, world, device, t_proc0, max_wall_s):
        w_ckpt = warm_holder[0]
        w_steps = min(40, max(4, c_steps // 5))
        w_warm = min(10, max(1, w_steps // 4))
        warm_res: dict[str, tuple[list[float], dict]] = {}
        for arm_name, w3_on in arms:
            if _should_stop_wall(rank, world, device, t_proc0, max_wall_s):
                break
            l_avg, summ = run_trial_live12b(
                mode_name=f"warm{w_steps}_{arm_name}",
                wave3_on=w3_on,
                start_step=c_steps,
                steps=w_steps,
                warmup=w_warm,
                warm_ckpt_in=w_ckpt,
                **common_kw,
            )
            warm_res[arm_name] = (l_avg, summ)
            if rank == 0:
                _emit_line("A4_PARTC_12B_WARM40_ARM", summ)

        if len(warm_res) == 4:
            warm_agg = summarize_abba_4arm(f"warm{w_steps}_live12b_gda2_sac_a4", warm_res)
            out_records["warm40_abba"] = warm_agg
            if rank == 0:
                _emit_line("A4_PARTC_12B_WARM40_ABBA", warm_agg)

        # Part III: 10-step per-block visit breakdown on warm checkpoint (`sliding` x60 vs `full` x12)
        if not _should_stop_wall(rank, world, device, t_proc0, max_wall_s):
            v_steps = min(10, max(3, w_steps // 4))
            v_warm = min(3, max(1, v_steps // 3))
            v_pair = {}
            for v_tag, w3_on in (("off", False), ("on", True)):
                if _should_stop_wall(rank, world, device, t_proc0, max_wall_s):
                    break
                _, v_summ = run_trial_live12b(
                    mode_name=f"visit{v_steps}_{v_tag}",
                    wave3_on=w3_on,
                    start_step=c_steps,
                    steps=v_steps,
                    warmup=v_warm,
                    warm_ckpt_in=w_ckpt,
                    measure_visits=True,
                    **common_kw,
                )
                v_pair[v_tag] = v_summ.get("visit_ms", {})
            if "off" in v_pair and "on" in v_pair and v_pair["off"] and v_pair["on"]:
                dv_s = round(
                    float(v_pair["off"]["slide_visit_ms"]) - float(v_pair["on"]["slide_visit_ms"]), 3
                )
                v_pair["delta_slide_visit_ms"] = dv_s
                v_pair["delta_60_slide_visits_per_step_ms"] = round(60.0 * dv_s, 3)
                v_pair["delta_full_visit_ms"] = round(
                    float(v_pair["off"]["full_visit_ms"]) - float(v_pair["on"]["full_visit_ms"]), 3
                )
            out_records["visit10_breakdown"] = v_pair
            if rank == 0 and v_pair:
                _emit_line("A4_PARTC_12B_BLOCK_VISIT", v_pair)

        del w_ckpt
    warm_holder.clear()
    gc.collect()
    restore_130m_clock_stack(micro_table)
    return out_records
