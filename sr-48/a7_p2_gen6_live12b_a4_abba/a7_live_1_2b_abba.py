"""Area A7 Part 2 (`SM90 Gen-6r2` Zero-Atomic `lexical.py`) + Unified 3-Way `Gen-17`
Live `1.2B` (`gd_a2 + sac_full + A4`, `scan_r32_u1_w1` pinned, `step 41,980` `70%` Segment Start)
40-Step Palindrome `ABCCBA` Benchmark (`#aad67c1 #37/#38` & `#dbc99fe #25`).

Measures exact live `step 41,980` `1.2B` (`w7880`: `18L, hidden=2048, inter=5696, 16/4 heads, hd=128,
B=32, micro=1, T=32768`, `total_steps=59,972`, `t_frac=0.7000`) with:
  - `gd_a2` (`inkling_attn_fused.set_a2_attn_mode("a2")`: `GL_FWD_A2 + GL_DQ128 + GL_DKV_A2`)
  - `sac_full` (`sr43_sac_ckpt.install(inkling_ckpt) + inkling_ckpt.MODE = "sac_full"`)
  - `A4` (`gd_joint_opt` static + KV + dynamic sconv with deterministic `scan_r32_u1_w1` backward pinned)

Evaluates 3 modes from identical `seed = 0` weights, RNG, and data stream in symmetric 6-arm
palindrome order `ABCCBA` (`A1=off, B1=p2_gen6, C1=a7_gen17, C2=a7_gen17, B2=p2_gen6, A2=off`):
  - `off`      : genuine live `w7880` baseline (`stock_cuda_kernels` 396-CTA NVRTC CE + `LEX.set_eager_mode(True)` PyTorch eager lexical, zero `begin/finish_step_embed_grad`)
  - `p2_gen6`  : standalone Area A7 Part 2 SM90 Gen-6r2 (`lexical.py` `71cd943a...`, `0` atomics, + 2-line `begin/finish_step_embed_grad(..., n_micro=n_micro)`, paired with `stock_cuda_kernels`)
  - `a7_gen17` : Unified 3-Way Area A7 `Gen-17` (`Part 1 Gen-14r3 cuda_kernels.py` `a9e30f5d...` + `Part 2 Gen-6r2 lexical.py` `71cd943a...` + `Part 3 Gen-4 v15r2 mtp_kernels.py` `79c4b8b2...`, all 3 with `0` backward gradient atomics)

Also runs:
  - 12-step (`4` warm + `8` timed) pre-`65%` (`step 1..12`, `HomoConj-CE` + `TF-MTP-{2,3}` active) check across `off`, `p2_gen6`, and `a7_gen17`.
  - 3-step (`1` warm + `2` timed) late-cooldown (`step 53,000`, `t_frac=0.884`, `SWA + SWA_late + PEMA` all allocated) `< 72 GiB` peak-reserved HBM & parity check across `off`, `p2_gen6`, and `a7_gen17`.
Zero import-time side effects and zero collectives inside `finally` blocks.
"""
from __future__ import annotations

import gc
import json
import math
import os
import statistics
import time
import traceback
import types

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK_A7
import inkling_attn_fused as iaf
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import mtp_kernels as MK
import optim_zero1 as OZ
import sr43_sac_ckpt
import stock_cuda_kernels as CK_STOCK

try:
    import sr35_static_sconv_kv
except ImportError:
    sr35_static_sconv_kv = None  # type: ignore[assignment]


LIVE_1_2B_SPEC: dict = dict(
    label="1.2B",
    size_tag="1_2b",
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
    live_total_steps=59972,
    switch_step_0idx=41980,
    host_ref_ms=2631.0,
    host_ref_reserved_gib=64.73,
    reserved_cap_gib=72.0,
)

FULL_ARM_PLAN: tuple[tuple[str, str], ...] = (
    ("A1", "off"),
    ("B1", "p2_gen6"),
    ("C1", "a7_gen17"),
    ("C2", "a7_gen17"),
    ("B2", "p2_gen6"),
    ("A2", "off"),
)

SMOKE_ARM_PLAN: tuple[tuple[str, str], ...] = (
    ("A1", "off"),
    ("B1", "p2_gen6"),
    ("C1", "a7_gen17"),
    ("A2", "off"),
)


def _summarize_ms(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "median": 0.0, "p10": 0.0, "p90": 0.0, "mean": 0.0}
    sv = sorted(float(x) for x in vals)
    n = len(sv)
    return {
        "n": n,
        "median": round(float(statistics.median(sv)), 3),
        "p10": round(float(sv[max(0, int(0.10 * (n - 1)))]), 3),
        "p90": round(float(sv[min(n - 1, int(0.90 * (n - 1)))]), 3),
        "mean": round(float(sum(sv) / n), 3),
    }


def _max_abs_diff(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    return float(max(abs(float(a[i]) - float(b[i])) for i in range(n)))


def _configure_live_1_2b_stack(
    *,
    spec: dict,
    device: torch.device,
    rank: int,
    world: int,
    N_micro: int,
    compile_on: bool,
    is_smoke: bool = False,
) -> dict:
    """Configure exact live `step 35,983 -> 41,980` `gd_a2 + sac_full + A4` (`scan_r32_u1_w1` pinned)."""
    sel_iters = 5 if is_smoke else 20
    hid_c = int(spec["hidden"])
    kv_heads = int(spec["kv_heads"])
    head_dim = int(spec["head_dim"])
    kv_c = kv_heads * head_dim

    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)
    sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=bool(compile_on and device.type == "cuda"))
    inkling_ckpt.MODE = "sac_full"
    inkling_ckpt._PLAN_CACHE.clear()
    sr43_sac_ckpt._SAC_PLAN_CACHE.clear()

    kernel_set = M.configure_kernel_set("gd_joint_opt", size=str(spec.get("size_tag", "1_2b")))
    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = True

    iaf.set_a2_attn_mode("a2")
    if hasattr(iaf, "_GL_STATE"):
        iaf._GL_STATE.clear()
    if hasattr(iaf, "_BOUNDS_CACHE"):
        iaf._BOUNDS_CACHE.clear()
    if hasattr(iaf, "_BOUNDS_OWNER"):
        iaf._BOUNDS_OWNER = (None, None, -1, -1)
    attn_cls = iaf.InklingAttnFused

    info: dict = {
        "kernel_set": kernel_set,
        "ckpt_mode": inkling_ckpt.MODE,
        "a2_attn_mode": "a2" if (attn_cls.GL_FWD_A2 and attn_cls.GL_DQ128 and attn_cls.GL_DKV_A2) else "other",
        "gl_fwd_a2": bool(attn_cls.GL_FWD_A2),
        "gl_dq128": bool(attn_cls.GL_DQ128),
        "gl_dkv_a2": bool(attn_cls.GL_DKV_A2),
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
                    obj = [{}, [], f"{exc!r}\n{traceback.format_exc()}"]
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
                    fk, bk, _ = sr35_static_sconv_kv.select_kv_impl(
                        int(N_micro), kv_c, device=device, warmup=4, iters=sel_iters
                    )
                    kv_o = [fk, bk, None]
                except BaseException as exc:
                    kv_o = [
                        sr35_static_sconv_kv.FWD_KV_IMPL,
                        sr35_static_sconv_kv.BWD_KV_IMPL,
                        f"{exc!r}\n{traceback.format_exc()}",
                    ]
            if world > 1:
                dist.broadcast_object_list(kv_o, src=0)
            if kv_o[2] is not None:
                raise RuntimeError(f"rank 0 1.2B select_kv_impl failed: {kv_o[2]}")
            sr35_static_sconv_kv.FWD_KV_IMPL = kv_o[0]
            sr35_static_sconv_kv.BWD_KV_IMPL = kv_o[1]
            sr35_static_sconv_kv.FWD_KV_BY_C[kv_c] = kv_o[0]
            sr35_static_sconv_kv.BWD_KV_BY_C[kv_c] = kv_o[1]
            M.set_kv_sconv_mode(True)

        M.set_a4_enabled(True)
        inkling_sconv.set_mode(1)
        if hasattr(inkling_sconv, "set_paired_kv"):
            inkling_sconv.set_paired_kv(True)
        if hasattr(inkling_sconv, "set_packed_kv_proj"):
            inkling_sconv.set_packed_kv_proj(True)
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

        # Exact `#dbc99fe #25` Note 4 & `#aad67c1 #37/#38` all-keys deterministic Part B backward pin:
        inkling_sconv.BWD_IMPL[("kv", kv_heads, head_dim)] = "scan_r32_u1_w1"
        inkling_sconv.BWD_IMPL[(kv_heads, head_dim)] = "scan_r32_u1_w1"
        inkling_sconv.BWD_IMPL[("kv", int(N_micro), kv_heads, head_dim)] = "scan_r32_u1_w1"
        inkling_sconv.BWD_IMPL[(int(N_micro), kv_heads, head_dim)] = "scan_r32_u1_w1"
        inkling_sconv.BWD_IMPL[(int(N_micro), kv_heads, head_dim, hid_c)] = "scan_r32_u1_w1"
        info["sconv_dyn_fwd"] = {str(k): v for k, v in inkling_sconv.FWD_IMPL.items()}
        info["sconv_dyn_bwd"] = {str(k): v for k, v in inkling_sconv.BWD_IMPL.items()}
        info["g2_bwd2"] = int(M.G2_BWD2)
        info["g2_boundary"] = bool(M.G2_BOUNDARY)
        torch.cuda.empty_cache()

    if compile_on and device.type == "cuda":
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
            torch._dynamo.reset()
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
    stock_mtp_cls,
    step_wsd_fn,
    aux_sched_fn,
    spec_override: dict | None = None,
) -> dict:
    t_suite0 = time.perf_counter()
    spec = dict(LIVE_1_2B_SPEC)
    if spec_override:
        spec.update(spec_override)
    B = int(spec["batch"]) if world == 8 else max(world * int(spec["micro"]), world * max(1, int(spec["batch"]) // 8))
    micro = int(spec["micro"])
    B_local = B // world
    n_micro = B_local // micro
    T = int(seq_len)
    N_micro = micro * T
    eos_id = int(ctok.eos_id)
    D = int(spec["hidden"])

    stack_info = _configure_live_1_2b_stack(
        spec=spec, device=device, rank=rank, world=world, N_micro=N_micro, compile_on=compile_on, is_smoke=is_smoke
    )
    assert stack_info["ckpt_mode"] == "sac_full"
    assert stack_info["a2_attn_mode"] == "a2"
    if device.type == "cuda":
        assert inkling_sconv.BWD_IMPL.get(("kv", int(spec["kv_heads"]), int(spec["head_dim"]))) == "scan_r32_u1_w1"
        CK_STOCK.verify_dense_bf16_ce(ctok.vocab_size, D, device)
        CK_A7.verify_dense_bf16_ce(ctok.vocab_size, D, device)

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
        hidden=D,
        inter=spec["inter"],
        heads=spec["heads"],
        kv_heads=spec["kv_heads"],
        head_dim=spec["head_dim"],
        qk_l2_clip=spec["qk_l2_clip"],
        seq_len=T,
        act_ckpt=spec["act_ckpt"],
    )
    mcfg = build_model_config_fn(shape_ns, ctok)
    live_total_steps = int(spec["live_total_steps"])
    mtp_cap_micro = max(16, min(int(mtp_cap) // n_micro, N_micro))
    ce_chunk_eff = min(16384 if D >= 2048 else int(ce_chunk), N_micro)

    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(seed)
    model.surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
    model.head_surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    mtp_stock_ref = stock_mtp_cls(D, eps=mcfg["eps"]).to(device)
    mtp_stock_ref.init_weights(seed)
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_stock_ref.state_dict().items()}
    del mtp_stock_ref

    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / float(D)) ** 0.5) * float(lr_mult) * sde_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    sched_warm = min(200, max(1, live_total_steps // 100))

    anneal_min = 0.15
    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)

    w_dead_np = np.array([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    w_ctx_np = np.array([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=np.float32)
    w_src_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=np.float32)
    w_synth_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    w_copy_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    # Pre-compile Inductor/Triton graphs once before timed arms (`lr = 0`)
    if compile_on and device.type == "cuda":
        LEX.set_eager_mode(False)
        opt_w = OZ.ShardedInklingMuonH(
            model, rank=rank, world=world, horizon_b2=True,
            mom_warm_steps=min(200, max(2, live_total_steps // 20)),
            emb_wd=0.04, muon_wd=0.0, head_wd=0.0, head_row_eq=0.15,
        )
        opt_w.warmup_compiled_helpers()
        ce_w = CK_STOCK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=D, device=device, world=world,
            surf_rows=model.head_surface_rows,
        )
        w_loader = loader_cls(stream, B, rank, world, 42 + seed, start_step=0, pin=True)
        b_ids, b_cats = w_loader.next(device)
        w_loader.stop()
        opt_w.zero_grads()
        LEX.begin_step_embed_grad(model.embed.weight, model.surface_rows, n_micro=n_micro)
        w_stats_tmp = torch.ones(1, dtype=torch.float32, device=device)
        try:
            for m_i in range(n_micro):
                ids_2d = b_ids[m_i * micro : (m_i + 1) * micro]
                cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
                ids_1d = ids_2d.reshape(-1)
                tgt_1d = torch.roll(ids_2d, -1, dims=1).reshape(-1)
                w_m = torch.ones_like(ids_1d, dtype=torch.float32)
                h_w = model.hidden(ids_1d, cu, mx)
                l_w = CK_STOCK.FusedDenseBF16CE.apply(
                    h_w, opt_w.head_act, tgt_1d, w_m, w_m,
                    w_stats_tmp[0], None, 1.0, ce_w, None, None, None, None, 0.0, True, 0.0,
                )
                l_w.backward()
        finally:
            LEX.finish_step_embed_grad()
        torch.cuda.synchronize()
        if hasattr(opt_w, "close"):
            opt_w.close()
        del b_ids, b_cats, ce_w, opt_w, h_w, l_w
        gc.collect()
        torch.cuda.empty_cache()

    def _run_arm(
        arm_id: str,
        mode: str,
        *,
        start_step_0idx: int,
        n_warm: int,
        n_meas: int,
        loader_start_step: int,
        alloc_late_swa_pema: bool = False,
    ) -> dict:
        assert mode in ("off", "p2_gen6", "a7_gen17")
        is_off = (mode == "off")
        is_a7_gen17 = (mode == "a7_gen17")

        LEX.finish_step_embed_grad()
        LEX.set_eager_mode(is_off)

        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
        if hasattr(model, "mark_weights_dirty"):
            model.mark_weights_dirty()
        model.train()

        mtp_mod = stock_mtp_cls(D, eps=mcfg["eps"]).to(device)
        mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
        mtp_mod.head2._use_fused = bool(is_a7_gen17)
        mtp_mod.head3._use_fused = bool(is_a7_gen17)
        mtp_mod.head2._bf16_ver = None
        mtp_mod.head3._bf16_ver = None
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

        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        opt = OZ.ShardedInklingMuonH(
            model,
            rank=rank,
            world=world,
            horizon_b2=True,
            mom_warm_steps=min(200, max(2, live_total_steps // 20)),
            emb_wd=0.04,
            muon_wd=0.0,
            head_wd=0.0,
            head_row_eq=0.15,
        )
        if alloc_late_swa_pema:
            opt.update_swa(include_late=True)
            opt.update_ema(beta_fast=0.94, beta_slow=0.98, pema_gamma=2.50)

        mtp_opt = torch.optim.AdamW(
            mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=(device.type == "cuda")
        )
        if is_a7_gen17:
            ce_ws = CK_A7.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=D, device=device, world=world,
                surf_rows=model.head_surface_rows,
            )
            mtp_ws = CK_A7.DenseBF16CEWorkspace(
                chunk=2 * mtp_cap_micro, vocab=ctok.vocab_size, hidden=D,
                device=device, world=1, alloc_wgrad=False, alloc_z_cat=False,
                shared_buf_bf16=ce_ws.buf_bf16, alloc_gz_cat=True,
            )
            mtp_prep_ws = MK.StepMTPPrepWorkspace(
                n_micro=n_micro, micro=micro, seq_len=T, mtp_cap_micro=mtp_cap_micro,
                phi_lut_gpu=phi_lut_gpu, conj_cat_lut=conj_cat_lut, mtp_cat_lut=mtp_cat_lut,
                eos_id=eos_id, device=device,
            )
            fused_mtp_opt = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, mtp_opt)
            gW_acc = None
            mtp_zero_amask = None
            args_stats_out = None
        else:
            ce_ws = CK_STOCK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=D, device=device, world=world,
                surf_rows=model.head_surface_rows,
            )
            mtp_ws = CK_STOCK.DenseBF16CEWorkspace(
                chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=D, device=device, world=1, alloc_wgrad=False
            )
            mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)
            gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
            args_stats_out = [
                torch.zeros((), dtype=torch.float32, device=device),
                torch.zeros((), dtype=torch.float32, device=device),
            ]
            mtp_prep_ws = None
            fused_mtp_opt = None

        head_works: list = []
        mtp_works: list = []
        mtp_buf_dirty = [False]

        torch.manual_seed(133700 + seed * 100 + rank)
        np.random.seed(133700 + seed * 100 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(133700 + seed * 100 + rank)

        loader = loader_cls(
            stream, B, rank, world, 42 + seed, start_step=loader_start_step, pin=(device.type == "cuda")
        )
        losses: list[float] = []
        step_ms_all: list[float] = []
        n_total = int(n_warm) + int(n_meas)

        try:
            for i_s in range(n_total):
                ids_bl, cats_bl = loader.next(device)
                step_1idx = int(start_step_0idx) + i_s + 1
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_s0 = time.perf_counter()

                t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_fn(
                    step_1idx=step_1idx, total_steps=live_total_steps, peak_lr=peak_lr,
                    warmup_steps=sched_warm, anneal_min=anneal_min,
                )
                adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
                af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = aux_sched_fn(
                    t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
                )
                mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)

                if is_a7_gen17:
                    w_lut_9_np = (
                        np.float32(af_dead) * w_dead_np
                        + np.float32(af_cur) * w_ctx_np
                        + np.float32(af_src) * w_src_np
                        + np.float32(w6_cur) * w_synth_np
                        + np.float32(w7_cur) * w_copy_np
                    )
                    micro_inputs, w_stats = mtp_prep_ws.run_prep(
                        ids_bl, cats_bl, w_lut_9_np.tolist(), beta_conj_cur,
                        lam2_cur, lam3_cur, M.doc_boundaries, defer_doc_sync=True,
                    )
                    w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None
                    opt.zero_grads()
                    if mtp_buf_dirty[0]:
                        mtp_flat_buf.zero_()
                        mtp_buf_dirty[0] = False
                    if mtp_active:
                        mtp_buf_dirty[0] = True
                        for fv, p in zip(mtp_flat_views, mtp_params):
                            if p.grad is not fv:
                                p.grad = fv
                    head_works.clear()
                    mtp_works.clear()
                    ce_ws.reset_step_stats()
                    mtp_ws.release_step_buffers()

                    W_det = opt.head_act.detach() if mtp_active else None
                    e_step_all = None
                    emb_stride_step = 0
                    if mtp_active:
                        t0_ids = micro_inputs[0][13] if micro_inputs else None
                        if t0_ids is not None and t0_ids.numel() > 0:
                            emb_stride_step = int(t0_ids.numel())
                            if t0_ids.data_ptr() == mtp_prep_ws.tok_emb_ids_all.data_ptr():
                                tok_ids_step = mtp_prep_ws.tok_emb_ids_all.view(-1)[: n_micro * emb_stride_step]
                            else:
                                tok_ids_step = torch.cat([mi[13] for mi in micro_inputs], dim=0)
                            e_step_all = LEX.embed(tok_ids_step, model.embed.weight.detach(), model.surface_rows)

                    LEX.begin_step_embed_grad(model.embed.weight, model.surface_rows, n_micro=n_micro)
                    micro_inputs = mtp_prep_ws.resolve_doc_slices(micro_inputs)
                    try:
                        for m_i, (
                            ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m,
                            idx2, w2_sel, tgt2_pre, idx3, w3_sel, tgt3_pre, _tok_ids_m,
                        ) in enumerate(micro_inputs):
                            is_last = (m_i == n_micro - 1)
                            h = model.hidden(ids_1d, cu, mx)
                            if head_drop_cur > 0.0 and model.training:
                                h = F.dropout(h, p=head_drop_cur, training=True)

                            do_m2 = bool(mtp_active and lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0)
                            do_m3 = bool(mtp_active and lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0)
                            if do_m2 or do_m3:
                                h_for_ce, h2_in, h3_in = MK.MTPForkGather.apply(
                                    h, idx2 if do_m2 else None, idx3 if do_m3 else None, True
                                )
                            else:
                                h_for_ce, h2_in, h3_in = h, None, None

                            loss_m = CK_A7.FusedDenseBF16CE.apply(
                                h_for_ce, opt.head_act, tgt_1d, w_m, a_mask_m,
                                w_stats, (w_work if m_i == 0 else None), 1.0, ce_ws,
                                (opt.g_head_sh if is_last else None),
                                (head_works if is_last else None),
                                None,
                                conj_m, beta_conj_cur, True, 0.0,
                                (m_i > 0), is_last, True, 0, True,
                            )

                            if do_m2 or do_m3:
                                e_all = (
                                    e_step_all[m_i * emb_stride_step : (m_i + 1) * emb_stride_step]
                                    if e_step_all is not None
                                    else None
                                )
                                m2 = idx2.numel() if do_m2 else 0
                                m3 = idx3.numel() if do_m3 else 0
                                if do_m2 and do_m3:
                                    mtp_comm = (
                                        (mtp_flat_buf, mtp_works, getattr(opt, "pg_ctrl", None))
                                        if (is_last and world > 1 and dist.get_backend() != "gloo")
                                        else None
                                    )
                                    z2, z3 = MK.horizon_heads_dual_forward(
                                        mtp_mod, h2_in, h3_in,
                                        e_all[:m2], e_all[m2 : m2 + m3], e_all[m2 + m3 : m2 + 2 * m3],
                                        mtp_comm,
                                    )
                                    loss_mtp = CK_A7.FusedBatchedMTPDenseBF16CE.apply(
                                        z2, z3, W_det, tgt2_pre, tgt3_pre, w2_sel, w3_sel, w_stats,
                                        lam2_cur, lam3_cur, 8.0, mtp_ws, True, True,
                                    )
                                    torch.autograd.backward((loss_m, loss_mtp), ce_ws.one_pair)
                                else:
                                    tot_m = loss_m
                                    if do_m2:
                                        z2 = mtp_mod.head2(h2_in, e_all[:m2])
                                        loss2 = CK_A7.FusedDenseBF16CE.apply(
                                            z2, W_det, tgt2_pre, w2_sel, None,
                                            w_stats, None, 8.0, mtp_ws, None, None, None,
                                            None, 0.0, False, 0.0, False, False, True, 1,
                                        )
                                        tot_m = tot_m + lam2_cur * loss2
                                    if do_m3:
                                        z3 = mtp_mod.head3(h3_in, e_all[m2 : m2 + m3], e_all[m2 + m3 : m2 + 2 * m3])
                                        loss3 = CK_A7.FusedDenseBF16CE.apply(
                                            z3, W_det, tgt3_pre, w3_sel, None,
                                            w_stats, None, 8.0, mtp_ws, None, None, None,
                                            None, 0.0, False, 0.0, False, False, True, 2,
                                        )
                                        tot_m = tot_m + lam3_cur * loss3
                                    tot_m.backward()
                            else:
                                torch.autograd.backward((loss_m,), ce_ws.one_single)
                    finally:
                        LEX.finish_step_embed_grad()

                    loss_step_t, _ = ce_ws.read_and_reset_step_stats()
                    mtp_work = mtp_works[0] if mtp_works else None
                    if mtp_work is None and mtp_active and world > 1:
                        for fv, p in zip(mtp_flat_views, mtp_params):
                            if p.grad is not fv:
                                if p.grad is not None:
                                    fv.copy_(p.grad)
                                p.grad = fv
                        mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

                    opt.step(
                        lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                        mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
                    )
                    if mtp_active:
                        if mtp_work is not None:
                            mtp_work.wait()
                        if lr_cur > 0.0:
                            mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                            fused_mtp_opt.clip_and_step(mtp_lr, zero_grad_after_step=True)
                            mtp_buf_dirty[0] = False
                else:
                    w_lut_cur = (
                        af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut
                        + w6_cur * w_synth_lut + w7_cur * w_copy_lut
                    )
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
                    if not is_off:
                        LEX.begin_step_embed_grad(model.embed.weight, model.surface_rows, n_micro=n_micro)
                    mtp_flat_buf.zero_()
                    for fv, p in zip(mtp_flat_views, mtp_params):
                        if p.grad is not fv:
                            p.grad = fv
                    head_works.clear()
                    if gW_acc is not None:
                        gW_acc.zero_()

                    loss_step_t = torch.zeros((), dtype=torch.float32, device=device)
                    W_det = opt.head_act.detach() if mtp_active else None
                    emb_det = None
                    if mtp_active and is_off:
                        emb_det = model.embed.weight.detach()
                        if model.surface_rows is not None and model.surface_rows.numel() > 0:
                            emb_det = LEX.compose_vocab(emb_det, model.surface_rows)

                    try:
                        for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(
                            micro_inputs
                        ):
                            is_last = (m_i == n_micro - 1)
                            h = model.hidden(ids_1d, cu, mx)
                            if head_drop_cur > 0.0 and model.training:
                                h = F.dropout(h, p=head_drop_cur, training=True)
                            if n_micro == 1:
                                loss_m = CK_STOCK.FusedDenseBF16CE.apply(
                                    h, opt.head_act, tgt_1d, w_m, a_mask_m,
                                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                                    conj_m, beta_conj_cur, True, 0.0,
                                )
                            else:
                                loss_m = CK_STOCK.FusedDenseBF16CE.apply(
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

                            loss_step_t = loss_step_t + loss_m.detach()
                            tot_m = loss_m
                            if mtp_active:
                                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                                    m2 = idx2.numel()
                                    h2_in = h.index_select(0, idx2)
                                    if is_off:
                                        e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                                    else:
                                        e1_2 = LEX.gather_mtp(tgt_1d, idx2, 0, model.embed.weight, model.surface_rows)
                                    z2 = mtp_mod.head2(h2_in, e1_2)
                                    tgt2 = tgt_1d.index_select(0, idx2 + 1)
                                    loss2 = CK_STOCK.FusedDenseBF16CE.apply(
                                        z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                                        w_stats[1], None, 8.0, mtp_ws, None, None, None,
                                        None, 0.0, False, 0.0,
                                    )
                                    tot_m = tot_m + lam2_cur * loss2
                                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                                    m3 = idx3.numel()
                                    h3_in = h.index_select(0, idx3)
                                    if is_off:
                                        e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                                        e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                                    else:
                                        e1_3, e2_3 = LEX.gather_mtp(tgt_1d, idx3, (0, 1), model.embed.weight, model.surface_rows)
                                    z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                                    tgt3 = tgt_1d.index_select(0, idx3 + 2)
                                    loss3 = CK_STOCK.FusedDenseBF16CE.apply(
                                        z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                                        w_stats[2], None, 8.0, mtp_ws, None, None, None,
                                        None, 0.0, False, 0.0,
                                    )
                                    tot_m = tot_m + lam3_cur * loss3

                            tot_m.backward()
                    finally:
                        if not is_off:
                            LEX.finish_step_embed_grad()

                    mtp_work = None
                    if mtp_active and world > 1:
                        for fv, p in zip(mtp_flat_views, mtp_params):
                            if p.grad is not fv:
                                if p.grad is not None:
                                    fv.copy_(p.grad)
                                p.grad = fv
                        mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

                    opt.step(
                        lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                        mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
                    )
                    if mtp_active:
                        if mtp_work is not None:
                            mtp_work.wait()
                        if lr_cur > 0.0:
                            torch.nn.utils.clip_grad_norm_(mtp_params, 1.0)
                            mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                            for grp in mtp_opt.param_groups:
                                grp["lr"] = mtp_lr
                            mtp_opt.step()

                if alloc_late_swa_pema:
                    if (step_1idx % 6) == 0:
                        opt.update_swa(include_late=True)
                    if (step_1idx % 4) == 0:
                        opt.update_ema(beta_fast=0.94, beta_slow=0.98, pema_gamma=2.50)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t_s0) * 1000.0

                pair_t = torch.tensor([float(loss_step_t.item()), float(dt_ms)], dtype=torch.float64, device=device)
                if world > 1:
                    loss_avg = pair_t[:1].clone()
                    ms_max = pair_t[1:].clone()
                    dist.all_reduce(loss_avg, op=dist.ReduceOp.AVG)
                    dist.all_reduce(ms_max, op=dist.ReduceOp.MAX)
                    loss_val = float(loss_avg.item())
                    step_ms_max = float(ms_max.item())
                else:
                    loss_val = float(pair_t[0].item())
                    step_ms_max = float(pair_t[1].item())

                if not math.isfinite(loss_val):
                    raise RuntimeError(f"Non-finite loss in arm {arm_id} ({mode}) at step {step_1idx}: {loss_val}")

                losses.append(loss_val)
                step_ms_all.append(step_ms_max)
        finally:
            loader.stop()
            LEX.finish_step_embed_grad()

        if device.type == "cuda":
            alloc_gb = float(torch.cuda.max_memory_allocated(device)) / (2 ** 30)
            res_gb = float(torch.cuda.max_memory_reserved(device)) / (2 ** 30)
        else:
            alloc_gb, res_gb = 0.0, 0.0

        mem_t = torch.tensor([alloc_gb, res_gb], dtype=torch.float64, device=device)
        per_rank_res = [round(res_gb, 4)]
        per_rank_alloc = [round(alloc_gb, 4)]
        if world > 1:
            gathered = [torch.zeros_like(mem_t) for _ in range(world)]
            dist.all_gather(gathered, mem_t)
            per_rank_alloc = [round(float(g[0].item()), 4) for g in gathered]
            per_rank_res = [round(float(g[1].item()), 4) for g in gathered]

        max_res_gb = max(per_rank_res)
        max_alloc_gb = max(per_rank_alloc)
        if device.type == "cuda" and max_res_gb > float(spec["reserved_cap_gib"]):
            raise RuntimeError(
                f"Arm {arm_id} ({mode}) exceeded {spec['reserved_cap_gib']} GiB reserved cap: {per_rank_res}"
            )

        if hasattr(opt, "close"):
            opt.close()
        del opt, ce_ws, mtp_ws, mtp_prep_ws, fused_mtp_opt, mtp_opt, gW_acc, mtp_mod, mtp_flat_buf
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        meas_ms = step_ms_all[int(n_warm) :]
        res_rec = {
            "arm_id": arm_id,
            "mode": mode,
            "start_step_0idx": int(start_step_0idx),
            "n_warm": int(n_warm),
            "n_meas": int(n_meas),
            "ms_stats": _summarize_ms(meas_ms),
            "max_allocated_gib": round(max_alloc_gb, 4),
            "max_reserved_gib": round(max_res_gb, 4),
            "per_rank_reserved_gib": per_rank_res,
            "per_rank_allocated_gib": per_rank_alloc,
            "loss_step1": round(losses[0], 8) if losses else 0.0,
            "loss_last": round(losses[-1], 8) if losses else 0.0,
            "losses": [round(x, 8) for x in losses],
        }
        if rank == 0:
            print(
                "A7_LIVE12B_ARM",
                json.dumps({k: v for k, v in res_rec.items() if k != "losses"}),
                flush=True,
            )
        return res_rec

    arm_plan = SMOKE_ARM_PLAN if is_smoke else FULL_ARM_PLAN
    switch_0idx = int(spec["switch_step_0idx"])
    arms_step41980: dict[str, dict] = {}
    for arm_id, mode in arm_plan:
        arms_step41980[arm_id] = _run_arm(
            arm_id,
            mode,
            start_step_0idx=switch_0idx,
            n_warm=int(warmup_steps),
            n_meas=int(measure_steps),
            loader_start_step=0,
        )

    # Pre-65% (`step 1..12`, HomoConj-CE + TF-MTP-{2,3} active) 3-mode check
    n_w_pre = 1 if is_smoke else 4
    n_m_pre = 2 if is_smoke else 8
    arms_pre65: dict[str, dict] = {}
    for arm_id, mode in (("P_OFF", "off"), ("P_P2", "p2_gen6"), ("P_G17", "a7_gen17")):
        arms_pre65[arm_id] = _run_arm(
            arm_id,
            mode,
            start_step_0idx=0,
            n_warm=n_w_pre,
            n_meas=n_m_pre,
            loader_start_step=0,
        )

    # Late-cooldown (`step 53,000`, `t_frac=0.884`, `SWA + SWA_late + PEMA` all allocated) `< 72 GiB` HBM & parity check
    late88_0idx = max(0, min(live_total_steps - 4, int(round(0.884 * live_total_steps))))
    arms_late88: dict[str, dict] = {}
    for arm_id, mode in (("L_OFF", "off"), ("L_P2", "p2_gen6"), ("L_G17", "a7_gen17")):
        arms_late88[arm_id] = _run_arm(
            arm_id,
            mode,
            start_step_0idx=late88_0idx,
            n_warm=1,
            n_meas=2,
            loader_start_step=0,
            alloc_late_swa_pema=True,
        )

    LEX.set_eager_mode(False)

    # Compute rerun & cross-pair loss spreads (`#aad67c1 #37/#38`)
    parity: dict = {}
    if "A1" in arms_step41980 and "A2" in arms_step41980:
        parity["rerun_off_A1_A2_max_dloss"] = round(
            _max_abs_diff(arms_step41980["A1"]["losses"], arms_step41980["A2"]["losses"]), 8
        )
    if "B1" in arms_step41980 and "B2" in arms_step41980:
        parity["rerun_p2_gen6_B1_B2_max_dloss"] = round(
            _max_abs_diff(arms_step41980["B1"]["losses"], arms_step41980["B2"]["losses"]), 8
        )
    if "C1" in arms_step41980 and "C2" in arms_step41980:
        parity["rerun_a7_gen17_C1_C2_max_dloss"] = round(
            _max_abs_diff(arms_step41980["C1"]["losses"], arms_step41980["C2"]["losses"]), 8
        )
    for b_k in ("B1", "B2"):
        for a_k in ("A1", "A2"):
            if b_k in arms_step41980 and a_k in arms_step41980:
                parity[f"cross_p2_{b_k}_vs_{a_k}_max_dloss"] = round(
                    _max_abs_diff(arms_step41980[b_k]["losses"], arms_step41980[a_k]["losses"]), 8
                )
                parity[f"step1_p2_{b_k}_vs_{a_k}_dloss"] = round(
                    abs(arms_step41980[b_k]["losses"][0] - arms_step41980[a_k]["losses"][0]), 8
                )
    for c_k in ("C1", "C2"):
        for a_k in ("A1", "A2"):
            if c_k in arms_step41980 and a_k in arms_step41980:
                parity[f"cross_g17_{c_k}_vs_{a_k}_max_dloss"] = round(
                    _max_abs_diff(arms_step41980[c_k]["losses"], arms_step41980[a_k]["losses"]), 8
                )
                parity[f"step1_g17_{c_k}_vs_{a_k}_dloss"] = round(
                    abs(arms_step41980[c_k]["losses"][0] - arms_step41980[a_k]["losses"][0]), 8
                )

    parity["pre65_p2_vs_off_max_dloss"] = round(
        _max_abs_diff(arms_pre65["P_P2"]["losses"], arms_pre65["P_OFF"]["losses"]), 8
    )
    parity["pre65_g17_vs_off_max_dloss"] = round(
        _max_abs_diff(arms_pre65["P_G17"]["losses"], arms_pre65["P_OFF"]["losses"]), 8
    )
    parity["late88_p2_vs_off_max_dloss"] = round(
        _max_abs_diff(arms_late88["L_P2"]["losses"], arms_late88["L_OFF"]["losses"]), 8
    )
    parity["late88_g17_vs_off_max_dloss"] = round(
        _max_abs_diff(arms_late88["L_G17"]["losses"], arms_late88["L_OFF"]["losses"]), 8
    )

    modes_agg: dict = {}
    for m_name, keys in (("off", ("A1", "A2")), ("p2_gen6", ("B1", "B2")), ("a7_gen17", ("C1", "C2"))):
        present = [arms_step41980[k] for k in keys if k in arms_step41980]
        if present:
            meds = [float(x["ms_stats"]["median"]) for x in present]
            modes_agg[m_name] = {
                "arm_medians_ms": meds,
                "mean_of_arm_medians_ms": round(sum(meds) / len(meds), 3),
                "max_reserved_gib": max(float(x["max_reserved_gib"]) for x in present),
                "max_allocated_gib": max(float(x["max_allocated_gib"]) for x in present),
            }

    del model, init_sd, init_mtp_sd
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary = {
        "spec": spec,
        "stack_info": stack_info,
        "wall_seconds": round(time.perf_counter() - t_suite0, 3),
        "modes": modes_agg,
        "parity": parity,
        "arms_step41980": arms_step41980,
        "arms_pre65": arms_pre65,
        "arms_late88_swa_pema": arms_late88,
    }
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        out_p = os.path.join(out_dir, "a7_live_1_2b_abba.json")
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(
            "A7_LIVE12B_SUMMARY",
            json.dumps(
                {
                    "modes": modes_agg,
                    "parity": parity,
                    "pre65_ms": {k: v["ms_stats"]["median"] for k, v in arms_pre65.items()},
                    "late88_reserved_gib": {k: v["max_reserved_gib"] for k, v in arms_late88.items()},
                    "wall_seconds": summary["wall_seconds"],
                }
            ),
            flush=True,
        )
    return summary
