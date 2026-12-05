"""Area A8 Live 1.2B (`gd_a2 + sac_full + A4`, `scan_r32_u1_w1` pinned) 40-Step Palindrome Benchmark (`#aad67c1 #37/#38`).

Measures exact live `step 35,983 -> 41,980` `1.2B` (`w7880`: `18L, hidden=2048, inter=5696, 16/4 heads, hd=128,
B=32, micro=1, T=32768`) with:
  - `gd_a2` (`inkling_attn_fused.set_a2_attn_mode("a2")`: `GL_FWD_A2 + GL_DQ128 + GL_DKV_A2`)
  - `sac_full` (`sr43_sac_ckpt.install(inkling_ckpt) + inkling_ckpt.MODE = "sac_full"`)
  - `A4` (`gd_joint_opt` static + KV + dynamic sconv with deterministic `scan_r32_u1_w1` backward pinned)

Evaluates 4 optimizer modes from identical `seed = 0` weights, RNG, and data stream in symmetric 8-arm
palindrome order `ABCDDCBA` (`A1=off, B1=c_v4, C1=bc_v4, D1=abc_v4, D2=abc_v4, C2=bc_v4, B2=c_v4, A2=off`):
  - `off`    : stock `optim_zero1` (`gd_a2 + sac_full + A4` live `1.2B` baseline)
  - `c_v4`   : standalone `Part C_v4` (`sr26_optim_elem.py`, `0` `atomic_add`s, `0-line diff` to `optim_zero1.py`)
  - `bc_v4`  : `Part B_v4 + Part C_v4` (`sr52_muon_ns.py` static `_pick_ns_impl` + `sr26_optim_elem.py`, `0-line diff` to `optim_zero1.py`)
  - `abc_v4` : Unified `Part A + Part B_v4 + Part C_v4` (`a8_bwd_overlap.py` + `sr52_muon_ns.py` + `sr26_optim_elem.py`)

Records per-arm steady `ms/step` (steps `11..40`, max over ranks), exposed post-backward `opt_ms`,
per-rank `Peak reserved GiB` (`torch.cuda.max_memory_reserved`) & `Peak allocated GiB`, rerun-pair spreads
(`A1-A2`, `B1-B2`, `C1-C2`, `D1-D2`), and cross-pair spreads vs `off` (`B-A`, `C-A`, `D-A`).
Zero import-time side effects and zero collectives inside `finally` blocks.
"""
from __future__ import annotations

import gc
import json
import os
import time
import traceback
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


def _configure_live_1_2b_stack(
    *,
    device: torch.device,
    rank: int,
    world: int,
    N_micro: int,
    compile_on: bool,
    is_smoke: bool = False,
) -> dict:
    """Configure exact live `step 35,983` `gd_a2 + sac_full + A4` (`scan_r32_u1_w1` pinned)."""
    sel_iters = 5 if is_smoke else 20
    hid_c = int(LIVE_1_2B_SPEC["hidden"])
    kv_heads = int(LIVE_1_2B_SPEC["kv_heads"])
    head_dim = int(LIVE_1_2B_SPEC["head_dim"])
    kv_c = kv_heads * head_dim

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

    info: dict = {
        "kernel_set": kernel_set,
        "ckpt_mode": inkling_ckpt.MODE,
        "a2_attn_mode": getattr(iaf, "A2_ATTN_MODE", None) if iaf is not None else None,
        "gl_fwd_a2": bool(getattr(iaf, "GL_FWD_A2", False)) if iaf is not None else False,
        "gl_dq128": bool(getattr(iaf, "GL_DQ128", False)) if iaf is not None else False,
        "gl_dkv_a2": bool(getattr(iaf, "GL_DKV_A2", False)) if iaf is not None else False,
    }

    if device.type == "cuda":
        if hasattr(inkling_static_sconv, "select_bwd_impl"):
            cs_list = sorted({hid_c, kv_c})
            obj = [{}, [], None]
            if rank == 0:
                try:
                    ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=sel_iters)
                    obj = [ch, ln, None]
                except BaseException as exc:
                    tb_s = traceback.format_exc()
                    traceback.print_exc()
                    obj = [{}, [], f"{exc!r}\n{tb_s}"]
            if world > 1:
                dist.broadcast_object_list(obj, src=0)
            if obj[2] is not None:
                raise RuntimeError(f"rank 0 1.2B select_bwd_impl failed: {obj[2]}")
            inkling_static_sconv.BWD_IMPL.clear()
            inkling_static_sconv.BWD_IMPL.update(obj[0])

        g2_lv = 0
        if hasattr(inkling_static_sconv, "select_res_bwd_impl"):
            o2 = [{}, None]
            if rank == 0:
                try:
                    c2, _ = inkling_static_sconv.select_res_bwd_impl(device, [hid_c], N=N_micro, iters=sel_iters)
                    o2 = [c2, None]
                except BaseException as exc:
                    o2 = [{}, f"{exc!r}\n{traceback.format_exc()}"]
            if world > 1:
                dist.broadcast_object_list(o2, src=0)
            if o2[1] is not None:
                raise RuntimeError(f"rank 0 1.2B select_res_bwd_impl failed: {o2[1]}")
            inkling_static_sconv.RES_BWD_IMPL.clear()
            inkling_static_sconv.RES_BWD_IMPL.update(o2[0])
            if o2[0]:
                g2_lv = 1
        if hasattr(inkling_static_sconv, "select_res3_bwd_impl"):
            o3 = [{}, None]
            if rank == 0:
                try:
                    c3, _ = inkling_static_sconv.select_res3_bwd_impl(device, [hid_c], N=N_micro, iters=sel_iters)
                    o3 = [c3, None]
                except BaseException as exc:
                    o3 = [{}, f"{exc!r}\n{traceback.format_exc()}"]
            if world > 1:
                dist.broadcast_object_list(o3, src=0)
            if o3[1] is not None:
                raise RuntimeError(f"rank 0 1.2B select_res3_bwd_impl failed: {o3[1]}")
            inkling_static_sconv.RES3_BWD_IMPL.clear()
            inkling_static_sconv.RES3_BWD_IMPL.update(o3[0])
            if o3[0]:
                g2_lv = 2
        if g2_lv >= 2 and hasattr(inkling_static_sconv, "check_res4_bwd"):
            o4 = [[], None]
            if rank == 0:
                try:
                    ok4, _ = inkling_static_sconv.check_res4_bwd(device, [hid_c], N=N_micro)
                    o4 = [list(ok4 or []), None]
                except BaseException as exc:
                    o4 = [[], f"{exc!r}\n{traceback.format_exc()}"]
            if world > 1:
                dist.broadcast_object_list(o4, src=0)
            if o4[1] is not None:
                raise RuntimeError(f"rank 0 1.2B check_res4_bwd failed: {o4[1]}")
            if hid_c in (o4[0] or []):
                g2_lv = 3
        if g2_lv >= 3 and hasattr(inkling_static_sconv, "check_scale3"):
            o5 = [[], None]
            if rank == 0:
                try:
                    ok5, _ = inkling_static_sconv.check_scale3(device, [hid_c], N=N_micro)
                    o5 = [list(ok5 or []), None]
                except BaseException as exc:
                    o5 = [[], f"{exc!r}\n{traceback.format_exc()}"]
            if world > 1:
                dist.broadcast_object_list(o5, src=0)
            if o5[1] is not None:
                raise RuntimeError(f"rank 0 1.2B check_scale3 failed: {o5[1]}")
            if hid_c in (o5[0] or []):
                g2_lv = 4

        M.G2_EPILOGUE = True
        M.G2_KERNEL = True
        M.G2_BWD2 = min(g2_lv, 3)
        M.G2_BOUNDARY = (g2_lv >= 4)

        if sr35_static_sconv_kv is not None and hasattr(sr35_static_sconv_kv, "select_kv_impl"):
            kv_o = [sr35_static_sconv_kv.FWD_KV_IMPL, sr35_static_sconv_kv.BWD_KV_IMPL, None]
            if rank == 0:
                try:
                    fk, bk, _ = sr35_static_sconv_kv.select_kv_impl(int(N_micro), kv_c, device=device, warmup=4, iters=sel_iters)
                    kv_o = [fk, bk, None]
                except BaseException as exc:
                    kv_o = [sr35_static_sconv_kv.FWD_KV_IMPL, sr35_static_sconv_kv.BWD_KV_IMPL, f"{exc!r}\n{traceback.format_exc()}"]
            if world > 1:
                dist.broadcast_object_list(kv_o, src=0)
            if kv_o[2] is not None:
                raise RuntimeError(f"rank 0 1.2B select_kv_impl failed: {kv_o[2]}")
            sr35_static_sconv_kv.FWD_KV_IMPL = kv_o[0]
            sr35_static_sconv_kv.BWD_KV_IMPL = kv_o[1]
            sr35_static_sconv_kv.FWD_KV_BY_C[kv_c] = kv_o[0]
            sr35_static_sconv_kv.BWD_KV_BY_C[kv_c] = kv_o[1]
            M.set_kv_sconv_mode(True)

        inkling_sconv.set_mode(1)
        if hasattr(inkling_sconv, "select_impl"):
            cur_dyn_shape = (int(N_micro), kv_heads, head_dim, hid_c)
            d_obj = [{}, {}, None]
            if rank == 0:
                try:
                    f_ch, b_ch, _ = inkling_sconv.select_impl(device, [cur_dyn_shape], N=N_micro, iters=sel_iters)
                    d_obj = [f_ch, b_ch, None]
                except BaseException as exc:
                    d_obj = [{}, {}, f"{exc!r}\n{traceback.format_exc()}"]
            if world > 1:
                dist.broadcast_object_list(d_obj, src=0)
            if d_obj[2] is not None:
                raise RuntimeError(f"rank 0 1.2B inkling_sconv.select_impl failed: {d_obj[2]}")
            inkling_sconv.FWD_IMPL.clear()
            inkling_sconv.FWD_IMPL.update(d_obj[0])
            inkling_sconv.BWD_IMPL.clear()
            inkling_sconv.BWD_IMPL.update(d_obj[1])

        # Exact `#dbc99fe #25` Note 4 & `#aad67c1 #37` deterministic Part B backward pin:
        inkling_sconv.BWD_IMPL[("kv", kv_heads, head_dim)] = "scan_r32_u1_w1"
        inkling_sconv.BWD_IMPL[(kv_heads, head_dim)] = "scan_r32_u1_w1"
        info["sconv_dyn_fwd"] = {str(k): v for k, v in inkling_sconv.FWD_IMPL.items()}
        info["sconv_dyn_bwd"] = {str(k): v for k, v in inkling_sconv.BWD_IMPL.items()}
        info["g2_bwd2"] = int(M.G2_BWD2)
        info["g2_boundary"] = bool(M.G2_BOUNDARY)
        torch.cuda.empty_cache()

    if compile_on and device.type == "cuda":
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
            torch._dynamo.reset()
            torch._dynamo.config.cache_size_limit = max(256, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
            if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
                torch._dynamo.config.accumulated_cache_size_limit = max(
                    1024, int(torch._dynamo.config.accumulated_cache_size_limit)
                )
        OZ._sr52_stock_compiled = None
        if hasattr(sr43_sac_ckpt, "reset_sac_compiled_helpers"):
            sr43_sac_ckpt.reset_sac_compiled_helpers()
        if hasattr(sr43_sac_ckpt, "compile_sac_helpers"):
            sr43_sac_ckpt.compile_sac_helpers()
        M.compile_blocks()
        OZ.compile_optim_helpers()

    return info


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
    total_steps = max(1, stream.n // B)
    n_run = int(warmup_steps) + int(measure_steps)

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
    sched_warm = min(200, max(1, total_steps // 100))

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

    def _run_arm(arm_id: str, mode: str) -> dict:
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
                mom_warm_steps=min(200, max(2, total_steps // 20)),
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

        def _step_once(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
            t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_fn(
                step_1idx=step_1idx, total_steps=total_steps, peak_lr=peak_lr,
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

            if ev_step_end is not None:
                ev_step_end.record()
            return loss_step, (time.perf_counter() - t_bwd_cpu) * 1000.0

        # Untimed zero-LR compile step + exact state & peak-memory reset
        w_ld = loader_cls(stream, B, rank, world, 42 + seed, start_step=0, pin=(device.type == "cuda"))
        wb_ids, wb_cats = w_ld.next(device)
        w_ld.stop()
        model.train()
        _step_once(wb_ids, wb_cats, step_1idx=1, zero_lr=True)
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
        _reset_peak()

        torch.manual_seed(133700 + seed * 100 + rank)
        np.random.seed(133700 + seed * 100 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(133700 + seed * 100 + rank)
        ld = loader_cls(stream, B, rank, world, 42 + seed, start_step=0, pin=(device.type == "cuda"))
        model.train()

        ms_loc: list[float] = []
        opt_ms_loc: list[float] = []
        ls_gpu: list[torch.Tensor] = []
        for s_i in range(n_run):
            ids_b, cats_b = ld.next(device)
            _sync_dev()
            t0 = time.perf_counter()
            ls_v, opt_cpu_ms = _step_once(ids_b, cats_b, step_1idx=s_i + 1, zero_lr=False)
            _sync_dev()
            ms_loc.append((time.perf_counter() - t0) * 1000.0)
            opt_ms_loc.append(float(ev_bwd_end.elapsed_time(ev_step_end)) if ev_bwd_end is not None else opt_cpu_ms)
            ls_gpu.append(ls_v.detach())
            if rank == 0 and ((s_i + 1) == 1 or (s_i + 1) % 10 == 0 or (s_i + 1) == n_run):
                print(
                    "A8_LIVE12B_HEARTBEAT "
                    + json.dumps({
                        "arm": arm_id,
                        "mode": mode,
                        "step": s_i + 1,
                        "n_run": n_run,
                        "ms_r0": round(ms_loc[-1], 2),
                        "opt_ms_r0": round(opt_ms_loc[-1], 2),
                        "loss_r0": round(float(ls_gpu[-1].item()), 6),
                    }),
                    flush=True,
                )
        ld.stop()

        alloc_gib_loc = float(torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
        resv_gib_loc = float(torch.cuda.max_memory_reserved(device) / (2 ** 30)) if device.type == "cuda" else 0.0
        t_ms = torch.tensor(ms_loc, dtype=torch.float64, device=device)
        t_opt_ms = torch.tensor(opt_ms_loc, dtype=torch.float64, device=device)
        t_mem_loc = torch.tensor([alloc_gib_loc, resv_gib_loc], dtype=torch.float64, device=device)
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

        w_idx = min(int(warmup_steps), max(0, len(ms_loc) - 1))
        ms_max_list = t_ms.cpu().tolist()
        opt_ms_max_list = t_opt_ms.cpu().tolist()
        out = {
            "arm": arm_id,
            "mode": mode,
            "ms_max": ms_max_list,
            "opt_ms_max": opt_ms_max_list,
            "steady_median_ms": round(float(np.median(ms_max_list[w_idx:])), 3),
            "steady_mean_ms": round(float(np.mean(ms_max_list[w_idx:])), 3),
            "steady_opt_median_ms": round(float(np.median(opt_ms_max_list[w_idx:])), 3),
            "peak_allocated_gib_max": round(max(alloc_per_rank), 3),
            "peak_allocated_gib_per_rank": alloc_per_rank,
            "peak_reserved_gib_max": round(max(resv_per_rank), 3),
            "peak_reserved_gib_per_rank": resv_per_rank,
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
                    "arm": arm_id,
                    "mode": mode,
                    "steady_median_ms": out["steady_median_ms"],
                    "steady_mean_ms": out["steady_mean_ms"],
                    "steady_opt_median_ms": out["steady_opt_median_ms"],
                    "peak_reserved_gib_max": out["peak_reserved_gib_max"],
                    "peak_reserved_gib_per_rank": out["peak_reserved_gib_per_rank"],
                    "peak_allocated_gib_max": out["peak_allocated_gib_max"],
                    "step1_loss_mean": round(float(out["ls_mean"][0]), 6),
                    "final_loss_mean": round(float(out["ls_mean"][-1]), 6),
                }),
                flush=True,
            )
        return out

    arm_plan = SMOKE_ARM_PLAN if is_smoke else FULL_ARM_PLAN
    arm_runs: dict[str, dict] = {}
    try:
        for arm_id, mode in arm_plan:
            arm_runs[arm_id] = _run_arm(arm_id, mode)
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

    def _pair_diff(a: dict, b: dict) -> dict:
        dm = [abs(a["ls_mean"][i] - b["ls_mean"][i]) for i in range(n_run)]
        dr = [abs(a["ls_r0"][i] - b["ls_r0"][i]) for i in range(n_run)]
        return {
            "step1_abs_dloss_mean": round(dm[0], 8),
            "max_abs_dloss_mean": round(max(dm), 8),
            "final_abs_dloss_mean": round(dm[-1], 8),
            "step1_abs_dloss_r0": round(dr[0], 8),
            "max_abs_dloss_r0": round(max(dr), 8),
            "final_abs_dloss_r0": round(dr[-1], 8),
        }

    modes_summary: dict[str, dict] = {}
    mode_to_arms = {
        "off": [arm_runs[k] for k in ("A1", "A2") if k in arm_runs],
        "c_v4": [arm_runs[k] for k in ("B1", "B2") if k in arm_runs],
        "bc_v4": [arm_runs[k] for k in ("C1", "C2") if k in arm_runs],
        "abc_v4": [arm_runs[k] for k in ("D1", "D2") if k in arm_runs],
    }
    off_med = float(np.mean([x["steady_median_ms"] for x in mode_to_arms["off"]]))
    off_opt_med = float(np.mean([x["steady_opt_median_ms"] for x in mode_to_arms["off"]]))
    off_resv = max(x["peak_reserved_gib_max"] for x in mode_to_arms["off"])

    for m_key, a_list in mode_to_arms.items():
        med_ms = float(np.mean([x["steady_median_ms"] for x in a_list]))
        mean_ms = float(np.mean([x["steady_mean_ms"] for x in a_list]))
        opt_ms = float(np.mean([x["steady_opt_median_ms"] for x in a_list]))
        resv_max = max(x["peak_reserved_gib_max"] for x in a_list)
        alloc_max = max(x["peak_allocated_gib_max"] for x in a_list)
        resv_ranks = [max(x["peak_reserved_gib_per_rank"][r] for x in a_list) for r in range(world)]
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
            "peak_reserved_gib_per_rank": resv_ranks,
            "peak_allocated_gib_max": round(alloc_max, 3),
            "cross_vs_A1": _pair_diff(a_list[0], arm_runs["A1"]),
        }
        if len(a_list) == 2:
            entry["rerun_pair"] = _pair_diff(a_list[0], a_list[1])
        if "A2" in arm_runs and len(a_list) == 2:
            entry["cross_vs_A2"] = _pair_diff(a_list[1], arm_runs["A2"])
        modes_summary[m_key] = entry

    summary = {
        "suite": "a8_live_1_2b_gd_a2_sac_full_a4_abba",
        "is_smoke": bool(is_smoke),
        "arm_order": "".join(k for k, _ in arm_plan),
        "warmup_steps": int(warmup_steps),
        "measured_steps": int(measure_steps),
        "n_run_per_arm": int(n_run),
        "stack_info": stack_info,
        "host_ref_ms": spec["host_ref_ms"],
        "host_ref_reserved_gib": spec["host_ref_reserved_gib"],
        "modes": modes_summary,
        "arms": {
            k: {
                kk: vv for kk, vv in v.items() if kk not in ("ms_max", "opt_ms_max")
            }
            for k, v in arm_runs.items()
        },
        "suite_wall_s": round(time.perf_counter() - t_suite0, 2),
    }

    if rank == 0:
        print("A8_LIVE12B_SUMMARY " + json.dumps(summary), flush=True)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "a8_live_1_2b_abba.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary
