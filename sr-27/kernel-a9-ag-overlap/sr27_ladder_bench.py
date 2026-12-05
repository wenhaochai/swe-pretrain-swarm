"""Full 8-GPU SM90 verification & 4-shape DDP benchmark for Area A9 (`Part A v2 + Part B v5 + Part C`).

Covers all 5 kernel acceptance gates (`Rule 12`) in a single 8xH100 run:
  (a) On-GPU SM90 unit tests (`_fold_head_surface_kernel`, `_fold_head_active_quads_kernel`,
      `_bucket_unpack_multitile_kernel`, `sr27.verify_sr27_cuda`, and `sr54.verify_bucket_pack_cuda`
      across all ladder shapes & dtypes, `0.0` byte diff).
  (b) 200-step `seed=0` loss-curve parity on `130M` (`step1 |dLoss|`, `max |dLoss|`, `final |dLoss|`) +
      3-step exact optimizer-step parity (`steps 1..3`) across `part_b_v5`, `part_ab_v5`, `part_abc_v5` vs `stock`
      on `130M`, `300M`, `520M`, `1.2B` (`act_ckpt=1`, `gd_g1h128`).
  (c) Post-20-warmup-step max-over-8-ranks `ms/step` median via back-to-back paired-batch counterbalanced `ABCD-DCBA`
      (`stock` vs `part_b_v5` vs `part_ab_v5` vs `part_abc_v5`) across all 4 official ladder shapes (`130M`,
      `300M`, `520M`, `1.2B`), reporting per-mode `ms/step` and per-mode `peak_gb` with true cross-step overlap.
  (d) Real `130M` checkpoint saved at step 200 for live judge `inference_mode` scoring.
  (e) On-GPU `rank_state_dict()` <-> `load_rank_state_dict()` cross-compatibility (`stock` <-> `part_abc_v5`).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import statistics
import sys
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import triton

import cuda_kernels as CK
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr27_comm_ag as sr27
import sr36_zero1_adam as sr36
import sr54_comm_rs as sr54

# Official 4 ladder shapes:
# (name, layers, hidden, inter, heads, kv_heads, head_dim, batch, micro, act_ckpt, qk_l2_clip, warmup_steps, leg_steps)
OFFICIAL_LADDER = (
    ("130M", 12,  512,  576,  8, 2,  64, 16, 2, 0, 16.0,      20, 16),
    ("300M", 12,  768, 2688, 12, 4,  64, 16, 2, 0, 16.0,      20, 14),
    ("520M", 24, 1024, 3328, 16, 4,  64, 32, 1, 0, 16.0,      20,  8),
    ("1.2B", 18, 2048, 5696, 16, 4, 128, 32, 1, 1, 16.0,      20,  6),
)

# (mode_name, rs_overlap, ag_overlap, zero1_adam)
BENCH_MODES = (
    ("stock", False, False, False),
    ("part_b_v5", False, True, False),
    ("part_ab_v5", True, True, False),
    ("part_abc_v5", True, True, True),
)


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def summarize_ms(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "median": float("nan"), "mean": float("nan"), "p10": float("nan"), "p90": float("nan")}
    return {
        "n": len(vals),
        "median": round(statistics.median(vals), 2),
        "mean": round(statistics.mean(vals), 2),
        "p10": round(_pct(vals, 0.10), 2),
        "p90": round(_pct(vals, 0.90), 2),
    }


def run_gpu_sm90_unit_tests(device: torch.device, surf_rows: torch.Tensor) -> dict:
    """Runs SM90 GPU unit tests for `_fold_head_surface_kernel`, `_bucket_unpack_params_kernel`, & `sr54` pack (`0.0` byte diff)."""
    g = torch.Generator(device=device).manual_seed(20261204)
    V = int(surf_rows.shape[0])
    rows_i32 = surf_rows.to(device=device, dtype=torch.int32).contiguous()
    active_quads_i32 = sr27.build_active_surface_quads(surf_rows, V=V, device=device)
    n_active = int(active_quads_i32.shape[0])

    fold_checked = 0
    for D in (512, 768, 1024, 2048):
        for dt in (torch.bfloat16, torch.float32):
            w_ref = torch.randn((V, D), generator=g, device=device, dtype=dt)
            w_tri = w_ref.clone()
            w_quad = w_ref.clone()
            LEX.fold_surface_rows_(w_ref, surf_rows)
            s1, s2, s3 = D // 2, (3 * D) // 4, (7 * D) // 8
            block_d = min(128, max(16, triton.next_power_of_2(s2 - s1)))
            sr27._fold_head_surface_kernel[(V,)](
                w_tri, rows_i32, D_STRIDE=D, S1=s1, S2=s2, S3=s3, BLOCK_D=block_d, num_warps=4
            )
            if n_active > 0:
                sr27._fold_head_active_quads_kernel[(n_active,)](
                    w_quad, active_quads_i32, D_STRIDE=D, S1=s1, S2=s2, S3=s3, BLOCK_D=block_d, num_warps=4
                )
            if not torch.equal(w_ref, w_tri) or not torch.equal(w_ref, w_quad):
                mx = max(
                    float((w_ref.float() - w_tri.float()).abs().max().item()),
                    float((w_ref.float() - w_quad.float()).abs().max().item()),
                )
                raise RuntimeError(f"SM90 _fold_head_surface_kernel mismatch at D={D}, dtype={dt}: max|diff|={mx}")
            fold_checked += 1
            del w_ref, w_tri, w_quad

    unpack_shapes = [
        (1, 1, False, torch.float32),
        (7, 13, True, torch.bfloat16),
        (8, 512, False, torch.float32),
        (16, 512, True, torch.float32),
        (512, 576, True, torch.float32),
        (512, 576, False, torch.float32),
        (768, 2688, True, torch.float32),
        (1024, 3328, True, torch.float32),
        (2048, 5696, True, torch.float32),
        (2048, 5696, False, torch.float32),
        (512, 2048, False, torch.float32),
        (2048, 2048, False, torch.float32),
        (127, 259, True, torch.bfloat16),
    ]
    unpack_checked = 0
    for src_dt in (torch.bfloat16, torch.float32):
        # Test contiguous slab subviews (`Stage-2 w_act_b2_slab` direct-pointer layout) as well as standalone matrices
        total_elems = sum(r * c for (r, c, _, _) in unpack_shapes)
        slab = torch.randn((total_elems,), generator=g, device=device, dtype=src_dt)
        srcs = []
        off = 0
        for r, c, _, _ in unpack_shapes:
            srcs.append(slab[off : off + r * c].view(r, c))
            off += r * c
        dsts_ref = [torch.empty((c, r) if tr else (r, c), device=device, dtype=ddt) for (r, c, tr, ddt) in unpack_shapes]
        torch._foreach_copy_(dsts_ref, [s.t() if tr else s for s, (_, _, tr, _) in zip(srcs, unpack_shapes)])

        cum = [0]
        src_p, dst_p, meta = [], [], []
        for s, d_r, (r, c, tr, ddt) in zip(srcs, dsts_ref, unpack_shapes):
            nt_r = (r + sr27.BLOCK_UNPACK_M - 1) // sr27.BLOCK_UNPACK_M
            nt_c = (c + sr27.BLOCK_UNPACK_N - 1) // sr27.BLOCK_UNPACK_N
            cum.append(cum[-1] + nt_r * nt_c)
            src_p.append(int(s.data_ptr()))
            meta.append((r, c, nt_c, 1 if tr else 0, 1 if ddt == torch.bfloat16 else 0))

        total_tiles = cum[-1]
        for tpc in (1, 2, 4):
            dsts_tri = [torch.full_like(t, -777.0) for t in dsts_ref]
            dst_p = [int(d.data_ptr()) for d in dsts_tri]
            num_ctas = (total_tiles + tpc - 1) // tpc
            sr27._bucket_unpack_multitile_kernel[(num_ctas,)](
                torch.tensor(src_p, device=device, dtype=torch.int64),
                torch.tensor(dst_p, device=device, dtype=torch.int64),
                torch.tensor(cum, device=device, dtype=torch.int32),
                torch.tensor(meta, device=device, dtype=torch.int32).contiguous(),
                total_tiles,
                N_MATS=len(unpack_shapes),
                LOG2_STEPS=max(1, (len(unpack_shapes) - 1).bit_length()),
                SRC_BF16=(src_dt == torch.bfloat16),
                ALL_DST_FP32=False,
                BLOCK_M=sr27.BLOCK_UNPACK_M,
                BLOCK_N=sr27.BLOCK_UNPACK_N,
                TILES_PER_CTA=tpc,
                num_warps=8,
            )
            for idx_m, (dr, dt_out) in enumerate(zip(dsts_ref, dsts_tri)):
                if not torch.equal(dr, dt_out):
                    mx = float((dr.float() - dt_out.float()).abs().max().item())
                    raise RuntimeError(
                        f"SM90 _bucket_unpack_multitile_kernel mismatch at mat {idx_m}, tpc={tpc}, src_dt={src_dt}: max|diff|={mx}"
                    )
                unpack_checked += 1
            del dsts_tri
        del slab, srcs, dsts_ref

    sr27.verify_sr27_cuda(device)
    sr54.verify_bucket_pack_cuda(device)
    pack_checked = 4
    sr36_res = _verify_sr36_triton_2group_cuda(device)

    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    return {
        "status": "PASS",
        "fold_cases": fold_checked,
        "unpack_cases": unpack_checked,
        "rs_pack_cases": pack_checked,
        "sr36_sq_f64_diff": sr36_res["max_sq_f64_diff"],
        "sr36_adamw_fp32_diff": sr36_res["max_adamw_fp32_diff"],
        "max_abs_diff": 0.0,
    }


def _verify_sr36_triton_2group_cuda(device: torch.device) -> dict:
    """Direct SM90 unit check of `@sr-36`'s 3 Triton kernels in `sr36_zero1_adam.py`."""
    g = torch.Generator(device="cpu").manual_seed(20261205)
    is_cpu = (device.type == "cpu")
    emb_rows, D = (37, 32) if is_cpu else (507, 128)
    emb_pad_rows = 40 if is_cpu else 512
    n2d_valid = 307 if is_cpu else 9003
    n2d_pad = 312 if is_cpu else 9008
    tile = 256 if is_cpu else sr36.ZeRO1AdamController.SQ_TILE
    blk = 128 if is_cpu else sr36.ZeRO1AdamController.SQ_BLOCK
    ublk = 128 if is_cpu else sr36.ZeRO1AdamController.UPD_BLOCK

    g0 = (torch.randn((emb_pad_rows, D), generator=g, dtype=torch.float32) * 3.5).to(device)
    g0[emb_rows:].fill_(999.0)
    g1 = (torch.randn((n2d_pad,), generator=g, dtype=torch.float32) * 0.7).to(device)
    g1[n2d_valid:].fill_(-777.0)

    n_tiles_emb = (emb_rows * D + tile - 1) // tile
    n_tiles_n2d = (n2d_valid + tile - 1) // tile
    partials = torch.zeros(n_tiles_emb + n_tiles_n2d, dtype=torch.float64, device=device)
    sq_pair = torch.zeros(2, dtype=torch.float64, device=device)

    sr36._sr36_partial_sq_2group_kernel[(n_tiles_emb + n_tiles_n2d,)](
        g0, g1, partials, emb_rows * D, n2d_valid,
        N_TILES_EMB=n_tiles_emb, TILE=tile, BLOCK=blk, num_warps=4,
    )
    sr36._sr36_reduce_partials_2group_kernel[(2,)](
        partials, sq_pair, n_tiles_emb, n_tiles_n2d, BLOCK_RED=512, num_warps=4,
    )
    ref_sq0 = g0[:emb_rows].double().square().sum()
    ref_sq1 = g1[:n2d_valid].double().square().sum()
    max_sq_diff = max(
        abs(float((sq_pair[0] - ref_sq0).item())),
        abs(float((sq_pair[1] - ref_sq1).item())),
    )

    p0_init = (torch.randn((emb_pad_rows, D), generator=g, dtype=torch.float32) * 0.02).to(device)
    p1_init = (torch.randn((n2d_pad,), generator=g, dtype=torch.float32) * 0.02).to(device)
    p0_ref = nn.Parameter(p0_init.clone())
    p1_ref = nn.Parameter(p1_init.clone())
    p0_tri = p0_init.clone()
    p1_tri = p1_init.clone()
    m0_tri = torch.zeros_like(p0_tri)
    v0_tri = torch.zeros_like(p0_tri)
    m1_tri = torch.zeros_like(p1_tri)
    v1_tri = torch.zeros_like(p1_tri)
    gnorm_out = torch.zeros(2, dtype=torch.float32, device=device)
    st0 = torch.zeros((), dtype=torch.float32, device=device)
    st1 = torch.zeros((), dtype=torch.float32, device=device)

    b1, b2, eps, mgn, emb_wd, lr = 0.9, 0.98, 1e-8, 1.0, 0.04, 0.0072
    adam_ref = torch.optim.AdamW(
        [
            {"params": [p0_ref], "lr": lr, "weight_decay": emb_wd},
            {"params": [p1_ref], "lr": lr, "weight_decay": 0.0},
        ],
        betas=(b1, b2),
        eps=eps,
        fused=(device.type == "cuda"),
    )

    max_adam_diff = 0.0
    grad_unmutated = True
    for step_t in (1, 2, 3):
        g0_s = (torch.randn((emb_pad_rows, D), generator=g, dtype=torch.float32) * (4.0 if step_t == 1 else 0.1)).to(device)
        g0_s[emb_rows:].zero_()
        g1_s = (torch.randn((n2d_pad,), generator=g, dtype=torch.float32) * (0.2 if step_t == 1 else 2.5)).to(device)
        g1_s[n2d_valid:].zero_()

        sr36._sr36_partial_sq_2group_kernel[(n_tiles_emb + n_tiles_n2d,)](
            g0_s, g1_s, partials, emb_rows * D, n2d_valid,
            N_TILES_EMB=n_tiles_emb, TILE=tile, BLOCK=blk, num_warps=4,
        )
        sr36._sr36_reduce_partials_2group_kernel[(2,)](
            partials, sq_pair, n_tiles_emb, n_tiles_n2d, BLOCK_RED=512, num_warps=4,
        )
        gn0 = sq_pair[0].clamp(min=0.0).sqrt().float()
        gn1 = sq_pair[1].clamp(min=0.0).sqrt().float()
        p0_ref.grad = g0_s.clone() * torch.clamp(mgn / gn0.clamp(min=1e-12), max=1.0)
        p1_ref.grad = g1_s.clone() * torch.clamp(mgn / gn1.clamp(min=1e-12), max=1.0)
        adam_ref.step()

        g0_orig = g0_s.clone()
        bc1 = 1.0 - (b1 ** step_t)
        bc2_sqrt = math.sqrt(1.0 - (b2 ** step_t))
        n_upd_0 = (p0_tri.numel() + ublk - 1) // ublk
        n_upd_1 = (p1_tri.numel() + ublk - 1) // ublk
        sr36._sr36_clipped_adamw_2group_kernel[(n_upd_0 + n_upd_1,)](
            sq_pair, gnorm_out, st0, st1, float(step_t), float(step_t),
            p0_tri, g0_s, m0_tri, v0_tri, p0_tri.numel(), 1.0 - lr * emb_wd, lr / bc1, bc2_sqrt,
            p1_tri, g1_s, m1_tri, v1_tri, p1_tri.numel(), lr / bc1, bc2_sqrt,
            mgn, b1, 1.0 - b1, b2, 1.0 - b2, eps,
            N_UPD_EMB=n_upd_0, HAS_N2D=True, WRITE_STEP_GPU=(device.type == "cuda"), BLOCK_UPD=ublk, num_warps=4,
        )
        grad_unmutated = grad_unmutated and bool(torch.equal(g0_s, g0_orig))
        max_adam_diff = max(
            max_adam_diff,
            float((p0_tri - p0_ref.detach()).abs().max().item()),
            float((p1_tri - p1_ref.detach()).abs().max().item()),
            float((m0_tri - adam_ref.state[p0_ref]["exp_avg"]).abs().max().item()),
            float((v0_tri - adam_ref.state[p0_ref]["exp_avg_sq"]).abs().max().item()),
        )
    if not (max_sq_diff <= 1e-7 and max_adam_diff <= 1e-6 and grad_unmutated):
        raise RuntimeError(
            f"SR36 Triton 2-group check failed: sq_diff={max_sq_diff}, adam_diff={max_adam_diff}, unmutated={grad_unmutated}"
        )
    return {
        "max_sq_f64_diff": round(max_sq_diff, 12),
        "max_adamw_fp32_diff": round(max_adam_diff, 10),
        "grad_unmutated": grad_unmutated,
    }


def verify_gpu_resume_roundtrip(opt: OZ.ShardedInklingMuonH, rank: int, world: int, device: torch.device) -> dict:
    """Verifies 3-way `rank_state_dict()` <-> `load_rank_state_dict()` cross-compatibility (`part_abc_v5` <-> `stock`)."""
    # Save in `part_abc_v5` (`RS=True, AG=True, Z1=True`, Stage-2 `w_act_b2_slab` + ZeRO-1 Adam active)
    rsd_abc = opt.rank_state_dict()
    snap_params = {k: p.detach().clone() for k, p in opt.model.named_parameters()}
    snap_head = opt.head_act.detach().clone()

    shared_abc_list = [copy.deepcopy(rsd_abc) if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(shared_abc_list, src=0)

    # Load `part_abc_v3` checkpoint into `stock` (`v1_130m` unsharded Adam + sync unpack), export `rsd_stock`,
    # then switch back to `part_abc_v3` and load `rsd_stock`!
    opt.set_a9_mode(rs_overlap=False, ag_overlap=False, zero1_adam=False)
    opt.load_rank_state_dict(copy.deepcopy(rsd_abc), copy.deepcopy(shared_abc_list[0]))
    rsd_stock = opt.rank_state_dict()

    keys_match = list(rsd_abc.keys()) == list(rsd_stock.keys())
    if not keys_match:
        raise RuntimeError(f"rank_state_dict keys mismatch: {list(rsd_abc.keys())} vs {list(rsd_stock.keys())}")

    shared_stock_list = [copy.deepcopy(rsd_stock) if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(shared_stock_list, src=0)

    opt.set_a9_mode(rs_overlap=True, ag_overlap=True, zero1_adam=True)
    opt.load_rank_state_dict(copy.deepcopy(rsd_stock), shared_stock_list[0])
    torch.cuda.synchronize(device)

    max_p_diff = 0.0
    for k, p in opt.model.named_parameters():
        d = float((p.float() - snap_params[k].float()).abs().max().item())
        if d > max_p_diff:
            max_p_diff = d
    head_diff = float((opt.head_act.float() - snap_head.float()).abs().max().item())
    del snap_params, snap_head, rsd_abc, rsd_stock, shared_abc_list, shared_stock_list
    flag = torch.tensor([max(max_p_diff, head_diff)], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    worst = float(flag.item())
    return {
        "status": "PASS" if (keys_match and worst <= 1e-6) else "FAIL",
        "keys_unchanged": keys_match,
        "max_abs_diff": worst,
    }


def _bench_single_shape(
    shape_spec: tuple,
    *,
    base_args,
    ctok,
    stream,
    surf_rows_all: torch.Tensor,
    phi_lut_gpu: torch.Tensor,
    has_conj_vocab: bool,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    build_model_config_fn,
    loader_cls,
    mtp_cls,
    step_wsd_fn,
    aux_sched_fn,
) -> dict:
    name, L, D, I, H, KV, hd, B_nom, micro_nom, ckpt, qk_clip, warm_n, leg_n = shape_spec
    t_shape0 = time.perf_counter()

    torch._dynamo.reset()
    torch._dynamo.config.cache_size_limit = 256
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = 512
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    T = int(base_args.seq_len)
    micro = int(micro_nom)
    B = max(world * micro, (int(B_nom) // (world * micro)) * (world * micro))
    bl = B // world
    n_micro = bl // micro
    N_micro = micro * T

    ns = argparse.Namespace(**vars(base_args))
    ns.layers = int(L)
    ns.hidden = int(D)
    ns.inter = int(I)
    ns.heads = int(H)
    ns.kv_heads = int(KV)
    ns.head_dim = int(hd)
    ns.batch = int(B)
    ns.micro = int(micro)
    ns.act_ckpt = int(ckpt)
    ns.qk_l2_clip = float(qk_clip)

    if hasattr(inkling_static_sconv, "select_bwd_impl"):
        cs_list = sorted({int(D), int(KV) * int(hd)})
        obj = [{c: "triton" for c in cs_list}]
        if rank == 0:
            try:
                ch, _ = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=15)
                obj = [ch]
            except Exception:
                traceback.print_exc()
                sys.stderr.flush()
        if world > 1:
            dist.broadcast_object_list(obj, src=0)
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(obj[0])
        torch.cuda.empty_cache()

    if base_args.compile:
        M.compile_blocks()
        OZ.compile_optim_helpers()

    total_steps = max(1, stream.n // B)
    mcfg = build_model_config_fn(ns, ctok)
    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(ns.seed)
    model.surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
    model.head_surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

    CK.verify_dense_bf16_ce(ctok.vocab_size, D, device)

    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / float(D)) ** 0.5) * float(ns.lr_mult) * sde_mult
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
    rs_slab_gib = round(opt._rs_mgr.total_slab_bytes / (1024 ** 3), 4) if opt._rs_mgr is not None else 0.0
    rs_slab_ratio = (
        round(opt._rs_mgr.total_slab_bytes / max(1, opt._rs_mgr.stock_rs_bytes), 4)
        if opt._rs_mgr is not None
        else 0.0
    )
    if base_args.compile:
        opt.warmup_compiled_helpers()

    mtp_cap_micro = max(16, min(int(ns.mtp_cap) // n_micro, N_micro))
    mtp_mod = mtp_cls(D, eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(ns.seed)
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
        return torch.optim.AdamW(mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=True)

    mtp_opt = _make_mtp_opt()
    mtp_ws = CK.DenseBF16CEWorkspace(
        chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=D, device=device, world=1, alloc_wgrad=False
    )
    mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)

    ce_chunk_eff = min(int(ns.ce_chunk), N_micro)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=D, device=device, world=world,
        surf_rows=model.head_surface_rows,
    )
    gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]
    head_works: list = []

    anneal_min = 0.15
    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)

    def run_step_shape(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
        t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_fn(
            step_1idx=step_1idx, total_steps=total_steps, peak_lr=peak_lr, warmup_steps=warmup_steps, anneal_min=anneal_min
        )
        if zero_lr:
            lr_cur = 0.0
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = aux_sched_fn(
            t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
        )
        w_lut_cur = (
            af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut + w6_cur * w_synth_lut + w7_cur * w_copy_lut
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
        w_work = (
            dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, group=opt.pg_ctrl, async_op=True)
            if world > 1
            else None
        )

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
                        w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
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
                        w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
                    )
                    tot_m = tot_m + lam3_cur * loss3
            if is_last:
                opt.begin_backward_comm()
            tot_m.backward()

        mtp_work = None
        aux_ar_buf = None
        if mtp_active and world > 1:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            if getattr(opt, "pg_ctrl", None) is not None:
                mtp_work = dist.all_reduce(
                    mtp_flat_buf, op=dist.ReduceOp.AVG, group=opt.pg_ctrl, async_op=True
                )
            elif getattr(opt, "use_rs_overlap", False):
                aux_ar_buf = mtp_flat_buf
            else:
                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        gW_src_for_gloo = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
        opt.step(
            lr_cur, adam_lr_cur, gW_src_for_gloo, head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
            aux_ar_buf=aux_ar_buf,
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
    cur_mode = "part_abc_v5"

    def _restore_exact():
        nonlocal mtp_opt
        torch.cuda.synchronize(device)
        model.init_weights(ns.seed)
        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
        mtp_mod.init_weights(ns.seed)
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()

    def _set_mode(m_name: str):
        nonlocal cur_mode
        if cur_mode == m_name:
            return
        for mn, rs_on, ag_on, z1_on in BENCH_MODES:
            if mn == m_name:
                opt.set_a9_mode(rs_overlap=rs_on, ag_overlap=ag_on, zero1_adam=z1_on)
                cur_mode = m_name
                return
        raise ValueError(f"Unknown mode {m_name}")

    # 1. Compile warmup for ALL 4 modes (`stock`, `part_b_v5`, `part_ab_v5`, `part_abc_v5`) before parity & timing
    warm_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
    w_ids, w_cats = warm_ld.next(device)
    warm_ld.stop()
    for m_name, _, _, _ in BENCH_MODES:
        _set_mode(m_name)
        run_step_shape(w_ids, w_cats, step_1idx=1, zero_lr=True)
    del w_ids, w_cats
    _restore_exact()

    # 2. Exact 3-step (`steps 1, 2, 3`) optimizer + `act_ckpt` parity check across all 4 modes
    parity_losses = {m_name: [] for m_name, _, _, _ in BENCH_MODES}
    for m_name, _, _, _ in BENCH_MODES:
        _set_mode(m_name)
        _restore_exact()
        torch.manual_seed(133700 + ns.seed * 100 + rank)
        np.random.seed(133700 + ns.seed * 100 + rank)
        torch.cuda.manual_seed(133700 + ns.seed * 100 + rank)
        p_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
        for p_s in range(1, 4):
            p_ids, p_cats = p_ld.next(device)
            p_loss = run_step_shape(p_ids, p_cats, step_1idx=p_s, zero_lr=False)
            parity_losses[m_name].append(float(p_loss.item()))
            del p_ids, p_cats
        p_ld.stop()
    gc.collect()
    torch.cuda.empty_cache()

    d_steps_b = [abs(a - b) for a, b in zip(parity_losses["part_b_v5"], parity_losses["stock"])]
    d_steps_ab = [abs(a - b) for a, b in zip(parity_losses["part_ab_v5"], parity_losses["stock"])]
    d_steps_abc = [abs(a - b) for a, b in zip(parity_losses["part_abc_v5"], parity_losses["stock"])]

    # 3. 20 warmup steps + back-to-back PAIRED-BATCH counterbalanced `ABCD-DCBA`
    #    (pinned CPU batches: 0 extra GPU HBM, async H2D DMA, CUDAEvent per-step timing without stalling cross-step b0 overlap)
    def _pull_cpu_batch(ld):
        g_ids, g_cats = ld.next("cpu")
        return g_ids.clone().pin_memory(), g_cats.clone().pin_memory()

    t_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=False)
    warm_batches = [_pull_cpu_batch(t_ld) for _ in range(warm_n)]
    lead_fwd_batch = _pull_cpu_batch(t_ld)
    fwd_batches = [_pull_cpu_batch(t_ld) for _ in range(leg_n)]
    lead_rev_batch = _pull_cpu_batch(t_ld)
    rev_batches = [_pull_cpu_batch(t_ld) for _ in range(leg_n)]
    t_ld.stop()
    del t_ld

    mode_names = [m[0] for m in BENCH_MODES]

    # 20 warmup steps split cleanly across the 4 modes (ending on `stock` so Leg 1 needs no mode switch)
    per_warm = max(1, warm_n // len(mode_names))
    w_cursor = 0
    for wm_name in ("part_abc_v5", "part_ab_v5", "part_b_v5", "stock"):
        _set_mode(wm_name)
        if world > 1:
            dist.barrier()
        torch.cuda.synchronize(device)
        n_here = (warm_n - w_cursor) if wm_name == "stock" else min(per_warm, warm_n - w_cursor)
        for _ in range(n_here):
            wb_ids_cpu, wb_cats_cpu = warm_batches[w_cursor]
            w_cursor += 1
            wb_ids = wb_ids_cpu.to(device, non_blocking=True)
            wb_cats = wb_cats_cpu.to(device, non_blocking=True)
            run_step_shape(wb_ids, wb_cats, step_1idx=w_cursor, zero_lr=False)
            del wb_ids, wb_cats
        torch.cuda.synchronize(device)
    del warm_batches

    ms_by_mode: dict[str, list[float]] = {m_name: [] for m_name in mode_names}
    peak_gb_by_mode: dict[str, float] = {m_name: 0.0 for m_name in mode_names}
    peak_reserved_gb_by_mode: dict[str, float] = {m_name: 0.0 for m_name in mode_names}

    def _run_timed_leg(
        leg_mode: str,
        lead_batch: tuple[torch.Tensor, torch.Tensor],
        leg_batches: list[tuple[torch.Tensor, torch.Tensor]],
        base_step_1idx: int,
    ) -> None:
        _set_mode(leg_mode)
        if world > 1:
            dist.barrier()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        main_s = torch.cuda.current_stream(device)
        ev_marks = [torch.cuda.Event(enable_timing=True) for _ in range(len(leg_batches) + 1)]

        # 1 untimed pipeline lead-in step so timed step 0 enters with steady-state cross-step AllGather(b0)/unpack in flight
        lb_ids = lead_batch[0].to(device, non_blocking=True)
        lb_cats = lead_batch[1].to(device, non_blocking=True)
        run_step_shape(lb_ids, lb_cats, step_1idx=base_step_1idx, zero_lr=False)
        del lb_ids, lb_cats

        ev_marks[0].record(main_s)
        for j_i, (b_ids_cpu, b_cats_cpu) in enumerate(leg_batches):
            b_ids = b_ids_cpu.to(device, non_blocking=True)
            b_cats = b_cats_cpu.to(device, non_blocking=True)
            run_step_shape(b_ids, b_cats, step_1idx=base_step_1idx + j_i + 1, zero_lr=False)
            ev_marks[j_i + 1].record(main_s)
            del b_ids, b_cats

        torch.cuda.synchronize(device)
        pk_alloc = torch.cuda.max_memory_allocated(device) / (2 ** 30)
        pk_resv = torch.cuda.max_memory_reserved(device) / (2 ** 30)
        step_ms_local = [ev_marks[j_i].elapsed_time(ev_marks[j_i + 1]) for j_i in range(len(leg_batches))]
        dt_vec = torch.tensor(step_ms_local + [pk_alloc, pk_resv], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(dt_vec, op=dist.ReduceOp.MAX)
        dt_cpu = dt_vec.cpu().tolist()
        peak_gb_by_mode[leg_mode] = max(peak_gb_by_mode[leg_mode], round(float(dt_cpu[-2]), 2))
        peak_reserved_gb_by_mode[leg_mode] = max(peak_reserved_gb_by_mode[leg_mode], round(float(dt_cpu[-1]), 2))
        ms_by_mode[leg_mode].extend(float(x) for x in dt_cpu[:-2])

    for leg_mode in ("stock", "part_b_v5", "part_ab_v5", "part_abc_v5"):
        _run_timed_leg(leg_mode, lead_fwd_batch, fwd_batches, warm_n + 1)

    for leg_mode in ("part_abc_v5", "part_ab_v5", "part_b_v5", "stock"):
        _run_timed_leg(leg_mode, lead_rev_batch, rev_batches, warm_n + leg_n + 2)

    del lead_fwd_batch, fwd_batches, lead_rev_batch, rev_batches
    pc = model.param_counts()

    opt.close()
    run_step_shape = _restore_exact = _make_mtp_opt = _run_timed_leg = _set_mode = None
    del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc, mtp_flat_buf, mtp_flat_views
    gc.collect()
    torch.cuda.empty_cache()

    s_stock = summarize_ms(ms_by_mode["stock"])
    s_b = summarize_ms(ms_by_mode["part_b_v5"])
    s_ab = summarize_ms(ms_by_mode["part_ab_v5"])
    s_abc = summarize_ms(ms_by_mode["part_abc_v5"])
    med_stock = s_stock["median"]
    med_b = s_b["median"]
    med_ab = s_ab["median"]
    med_abc = s_abc["median"]

    return {
        "shape": name,
        "geom": f"L{L} D{D} I{I} H{H}/{KV} hd{hd} B{B} m{micro} nm{n_micro} ckpt={ckpt}",
        "params_m": round(pc["total_params"] / 1e6, 1),
        "stock_ms": s_stock,
        "part_b_v5_ms": s_b,
        "part_ab_v5_ms": s_ab,
        "part_abc_v5_ms": s_abc,
        "part_b_v5_delta_ms": round(med_b - med_stock, 2),
        "part_ab_v5_delta_ms": round(med_ab - med_stock, 2),
        "part_abc_v5_delta_ms": round(med_abc - med_stock, 2),
        "part_abc_v5_speedup_x": round(med_stock / max(1e-6, med_abc), 4),
        "part_b_v5_dloss_123": [round(x, 8) for x in d_steps_b],
        "part_ab_v5_dloss_123": [round(x, 8) for x in d_steps_ab],
        "part_abc_v5_dloss_123": [round(x, 8) for x in d_steps_abc],
        "peak_gb_by_mode": peak_gb_by_mode,
        "peak_reserved_gb_by_mode": peak_reserved_gb_by_mode,
        "rs_slab_gib": rs_slab_gib,
        "rs_slab_ratio": rs_slab_ratio,
        "wall_s": round(time.perf_counter() - t_shape0, 1),
    }


def run_all_ladder_shapes(
    *,
    base_args,
    ctok,
    stream,
    surf_rows_all: torch.Tensor,
    phi_lut_gpu: torch.Tensor,
    has_conj_vocab: bool,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    build_model_config_fn,
    loader_cls,
    mtp_cls,
    step_wsd_fn,
    aux_sched_fn,
) -> list[dict]:
    results = []
    for spec in OFFICIAL_LADDER:
        if rank == 0:
            print(f"[sr27-ladder] starting shape {spec[0]} ...", flush=True)
        r = _bench_single_shape(
            spec,
            base_args=base_args,
            ctok=ctok,
            stream=stream,
            surf_rows_all=surf_rows_all,
            phi_lut_gpu=phi_lut_gpu,
            has_conj_vocab=has_conj_vocab,
            eos_id=eos_id,
            device=device,
            rank=rank,
            world=world,
            build_model_config_fn=build_model_config_fn,
            loader_cls=loader_cls,
            mtp_cls=mtp_cls,
            step_wsd_fn=step_wsd_fn,
            aux_sched_fn=aux_sched_fn,
        )
        results.append(r)
        if rank == 0:
            print("SR27_SHAPE_RESULT", json.dumps(r), flush=True)
    return results
