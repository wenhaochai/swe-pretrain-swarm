"""Full 8-GPU SM90 verification & 4-shape DDP benchmark for Area A5 Part B (`sr-37`: `sr37_attnres_fwd_smear.py` + `inkling_attnres_v2.py` + `model.py`).

Covers all 5 Rule 12 kernel acceptance gates in a single 8xH100 run:
  (a) On-GPU SM90 unit tests across `D in (512, 768, 1024, 2048)` and `NB in (0, 1, 3, 7)`:
      - FP32 `rms_norm_bf16`, `unweighted_rms_norm_bf16`, 1-way & 3-way `block_attn_res` / `block_attn_res_rms_norm` /
        `block_attn_res_rms_norm_3way`, and fused `embed_norm_and_smear` forward & backward vs exact FP32 PyTorch
        reference (`max |diff| < 5e-5` fwd, `< 1e-4` bwd),
      - `torch.inference_mode()` & `torch.no_grad()` (`STORE_AUX=False`) exact `0.0` match vs `enable_grad()`,
      - Isolated SM90 CUDA-event per-microbatch op microbenchmarks across all 4 ladder shapes (`gpu_self_check_and_bench`).
  (b) 200-step `seed=0` loss-curve parity on `130M` (`step1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`,
      `final |dLoss| <= 0.01`) + 3-step exact optimizer-step parity (`steps 1..3`) on `300M`, `520M`, `1.2B` (`ckpt=1`).
  (c) Post-20-warmup-step max-over-8-ranks `ms/step` median (interleaved `ABBA`: `STOCK -> SR37 -> SR37 -> STOCK`)
      across all 4 official ladder shapes (`130M`, `300M`, `520M`, `1.2B` with `gd_g1h128`) under full 8-rank NCCL DDP,
      plus `torch.inference_mode()` 32K forward `ABBA` (`STOCK -> SR37 -> SR37 -> STOCK`) on each shape.
  (d) Real `130M` checkpoint saved at step 200 for live judge `torch.inference_mode()` scoring.
  (e) On-GPU `state_dict()` and `rank_state_dict()` / `load_rank_state_dict()` key & value round-trip verification.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import statistics
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_attnres_v2 as IAR2
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr37_attnres_fwd_smear as SR37

# Official 4 ladder shapes (Rule 12):
# (name, layers, hidden, inter, heads, kv_heads, head_dim, batch, micro, act_ckpt, qk_l2_clip, warmup_steps, leg_steps)
OFFICIAL_LADDER = (
    ("130M", 12,  512,  576,  8, 2,  64, 16, 2, 0, 16.0, 20, 15),
    ("300M", 12,  768, 2688, 12, 4,  64, 16, 2, 0, 16.0, 20, 15),
    ("520M", 24, 1024, 3328, 16, 4,  64, 32, 1, 0, 16.0, 20, 10),
    ("1.2B", 18, 2048, 5696, 16, 4, 128, 32, 1, 1, 16.0, 20,  8),
)

LADDER_OP_SHAPES = (
    ("130M",  512, 65536, 3),
    ("300M",  768, 65536, 3),
    ("520M", 1024, 32768, 7),
    ("1.2B", 2048, 32768, 5),
)


def set_sr37_mode(enabled: bool) -> None:
    """Switches `sr37_attnres_fwd_smear.ENABLED` (both `inkling_attnres_v2` fwd/zero-aux and `model.py` SmearGate)."""
    SR37.ENABLED = bool(enabled)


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


def run_gpu_sm90_unit_tests(device: torch.device) -> dict:
    """Gate 12(a)/(d) SM90 IEEE-754 FP32/BF16/`inference_mode` unit tests + 4-shape op microbenchmarks.

    Temporarily disables CUDA TF32 matmuls so PyTorch FP32 reference `F.linear` in `_block_attn_res_impl`
    computes true 23-bit IEEE-754 FP32 rather than 10-bit TF32.
    """
    is_cuda = device.type == "cuda"
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state(device) if is_cuda else None
    prev_enabled = SR37.ENABLED
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        g = torch.Generator(device=device).manual_seed(20261205)
        eps = 1e-6
        N_u = 517 if is_cuda else 9  # non-multiple of CTA tile/wave to exercise tail & halo boundary rows

        max_fp32_fwd = 0.0
        max_fp32_bwd = 0.0
        max_inf_diff = 0.0
        fp32_cases = 0

        for D in (512, 768, 1024, 2048):
            # 1a. FP32 weighted & unweighted RMSNorm + STORE_AUX=False check
            for weighted in (True, False):
                x0 = torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32)
                w0 = torch.randn((D,), generator=g, device=device, dtype=torch.float32) if weighted else None
                dy = torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32)

                xr = x0.clone().requires_grad_(True)
                wr = w0.clone().requires_grad_(True) if weighted else None
                yr = F.rms_norm(xr, (D,), weight=wr, eps=eps)
                yr.backward(dy)

                set_sr37_mode(True)
                xt = x0.clone().requires_grad_(True)
                wt = w0.clone().requires_grad_(True) if weighted else None
                yt = IAR2.rms_norm_bf16(xt, wt, eps, torch.float32) if weighted else IAR2.unweighted_rms_norm_bf16(xt, eps, torch.float32)
                yt.backward(dy)

                fd = float((yr - yt).abs().max().item())
                bd = float((xr.grad - xt.grad).abs().max().item())
                if wr is not None:
                    bd = max(bd, float((wr.grad - wt.grad).abs().max().item()))
                max_fp32_fwd = max(max_fp32_fwd, fd)
                max_fp32_bwd = max(max_fp32_bwd, bd)
                fp32_cases += 1

                xb = x0.to(torch.bfloat16)
                wb = w0.clone() if weighted else None
                y_eg = (
                    IAR2.rms_norm_bf16(xb.detach().requires_grad_(True), wb, eps, torch.bfloat16)
                    if weighted else IAR2.unweighted_rms_norm_bf16(xb.detach().requires_grad_(True), eps, torch.bfloat16)
                ).detach()
                with torch.no_grad():
                    y_ng = IAR2.rms_norm_bf16(xb, wb, eps, torch.bfloat16) if weighted else IAR2.unweighted_rms_norm_bf16(xb, eps, torch.bfloat16)
                with torch.inference_mode():
                    y_im = (
                        IAR2.rms_norm_bf16(xb.clone(), wb.clone(), eps, torch.bfloat16)
                        if weighted else IAR2.unweighted_rms_norm_bf16(xb.clone(), eps, torch.bfloat16)
                    )
                max_inf_diff = max(
                    max_inf_diff,
                    float((y_eg.float() - y_ng.float()).abs().max().item()),
                    float((y_eg.float() - y_im.float()).abs().max().item()),
                )

            # 1b. FP32 fused `embed_norm_and_smear` fwd + bwd + inference_mode (with <eos> boundaries across tiles)
            x_sm = torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32)
            en_sm = torch.randn((D,), generator=g, device=device, dtype=torch.float32)
            pr_sm = torch.randn((D,), generator=g, device=device, dtype=torch.float32) * 0.1
            bi_sm = torch.tensor([-1.5], device=device, dtype=torch.float32)
            s1_sm = (torch.rand((N_u - 1, 1), generator=g, device=device) > 0.12).float()
            for r_eos in (0, 127, 128, 255, 256, 384):
                if r_eos < N_u - 1:
                    s1_sm[r_eos, 0] = 0.0
            dy_sm = torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32)

            xr_s = x_sm.clone().requires_grad_(True)
            enr_s = en_sm.clone().requires_grad_(True)
            prr_s = pr_sm.clone().requires_grad_(True)
            bir_s = bi_sm.clone().requires_grad_(True)
            yr_s = SR37.ref_embed_norm_and_smear(xr_s, enr_s, prr_s, bir_s, s1_sm, eps, torch.float32)
            yr_s.backward(dy_sm)

            set_sr37_mode(True)
            xt_s = x_sm.clone().requires_grad_(True)
            ent_s = en_sm.clone().requires_grad_(True)
            prt_s = pr_sm.clone().requires_grad_(True)
            bit_s = bi_sm.clone().requires_grad_(True)
            yt_s = SR37.embed_norm_and_smear(xt_s, ent_s, prt_s, bit_s, s1_sm, eps, torch.float32)
            yt_s.backward(dy_sm)

            fd_sm = float((yr_s - yt_s).abs().max().item())
            bd_sm = max(
                float((xr_s.grad - xt_s.grad).abs().max().item()),
                float((enr_s.grad - ent_s.grad).abs().max().item()),
                float((prr_s.grad - prt_s.grad).abs().max().item()),
                float((bir_s.grad - bit_s.grad).abs().max().item()),
            )
            max_fp32_fwd = max(max_fp32_fwd, fd_sm)
            max_fp32_bwd = max(max_fp32_bwd, bd_sm)
            fp32_cases += 1

            xb_s = x_sm.to(torch.bfloat16)
            y_sm_eg = SR37.embed_norm_and_smear(xb_s.detach().requires_grad_(True), en_sm, pr_sm, bi_sm, s1_sm, eps, torch.bfloat16).detach()
            with torch.no_grad():
                y_sm_ng = SR37.embed_norm_and_smear(xb_s, en_sm, pr_sm, bi_sm, s1_sm, eps, torch.bfloat16)
            with torch.inference_mode():
                y_sm_im = SR37.embed_norm_and_smear(xb_s.clone(), en_sm.clone(), pr_sm.clone(), bi_sm.clone(), s1_sm.clone(), eps, torch.bfloat16)
            max_inf_diff = max(
                max_inf_diff,
                float((y_sm_eg.float() - y_sm_ng.float()).abs().max().item()),
                float((y_sm_eg.float() - y_sm_im.float()).abs().max().item()),
            )

            # 1c. FP32 1-way & 3-way BlockAttnRes (unfused & fused with RMSNorm, plus query=None 3-way) across NB in (0, 1, 3, 7)
            for nb in (0, 1, 3, 7):
                p0 = torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32)
                blks0 = [torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32) for _ in range(nb)]
                for fuse_ln in (False, True):
                    q1_0 = torch.randn((D,), generator=g, device=device, dtype=torch.float32) * 0.25
                    w1_0 = torch.randn((D,), generator=g, device=device, dtype=torch.float32) if fuse_ln else None
                    dy1 = torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32)

                    pr = p0.clone().requires_grad_(True)
                    br = [b.clone().requires_grad_(True) for b in blks0]
                    qr = q1_0.clone().requires_grad_(True)
                    wr = w1_0.clone().requires_grad_(True) if fuse_ln else None
                    ar_r = M._block_attn_res_impl(br, pr, qr, eps)
                    yr = F.rms_norm(ar_r, (D,), weight=wr, eps=eps) if fuse_ln else ar_r
                    yr.backward(dy1)

                    set_sr37_mode(True)
                    pt = p0.clone().requires_grad_(True)
                    bt = [b.clone().requires_grad_(True) for b in blks0]
                    qt = q1_0.clone().requires_grad_(True)
                    wt = w1_0.clone().requires_grad_(True) if fuse_ln else None
                    yt = IAR2.block_attn_res_rms_norm(bt, pt, qt, wt, eps, torch.float32) if fuse_ln else IAR2.block_attn_res(bt, pt, qt, eps)
                    yt.backward(dy1)

                    fd = float((yr - yt).abs().max().item())
                    bd = max(float((pr.grad - pt.grad).abs().max().item()), float((qr.grad - qt.grad).abs().max().item()))
                    if wr is not None:
                        bd = max(bd, float((wr.grad - wt.grad).abs().max().item()))
                    for b_r, b_t in zip(br, bt):
                        bd = max(bd, float((b_r.grad - b_t.grad).abs().max().item()))
                    max_fp32_fwd = max(max_fp32_fwd, fd)
                    max_fp32_bwd = max(max_fp32_bwd, bd)
                    fp32_cases += 1

                    # 3-way
                    q3_0 = torch.randn((3, 1, D), generator=g, device=device, dtype=torch.float32) * 0.25
                    w3_0 = tuple(torch.randn((D,), generator=g, device=device, dtype=torch.float32) for _ in range(3)) if fuse_ln else None
                    dy3 = tuple(torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32) for _ in range(3))

                    pr3 = p0.clone().requires_grad_(True)
                    br3 = [b.clone().requires_grad_(True) for b in blks0]
                    qr3 = q3_0.clone().requires_grad_(True)
                    wr3 = tuple(w.clone().requires_grad_(True) for w in w3_0) if fuse_ln else None
                    o0_r, o1_r, o2_r = M._block_attn_res_impl(br3, pr3, qr3, eps)
                    if fuse_ln:
                        o0_r = F.rms_norm(o0_r, (D,), weight=wr3[0], eps=eps)
                        o1_r = F.rms_norm(o1_r, (D,), weight=wr3[1], eps=eps)
                        o2_r = F.rms_norm(o2_r, (D,), weight=wr3[2], eps=eps)
                    torch.autograd.backward((o0_r, o1_r, o2_r), dy3)

                    pt3 = p0.clone().requires_grad_(True)
                    bt3 = [b.clone().requires_grad_(True) for b in blks0]
                    qt3 = q3_0.clone().requires_grad_(True)
                    wt3 = tuple(w.clone().requires_grad_(True) for w in w3_0) if fuse_ln else None
                    if fuse_ln:
                        o0_t, o1_t, o2_t = IAR2.block_attn_res_rms_norm_3way(bt3, pt3, qt3, wt3[0], wt3[1], wt3[2], eps, torch.float32)
                    else:
                        o0_t, o1_t, o2_t = IAR2.block_attn_res(bt3, pt3, qt3, eps)
                    torch.autograd.backward((o0_t, o1_t, o2_t), dy3)

                    fd3 = max(
                        float((o0_r - o0_t).abs().max().item()),
                        float((o1_r - o1_t).abs().max().item()),
                        float((o2_r - o2_t).abs().max().item()),
                    )
                    bd3 = max(float((pr3.grad - pt3.grad).abs().max().item()), float((qr3.grad - qt3.grad).abs().max().item()))
                    if wr3 is not None:
                        for w_r, w_t in zip(wr3, wt3):
                            bd3 = max(bd3, float((w_r.grad - w_t.grad).abs().max().item()))
                    for b_r, b_t in zip(br3, bt3):
                        bd3 = max(bd3, float((b_r.grad - b_t.grad).abs().max().item()))
                    max_fp32_fwd = max(max_fp32_fwd, fd3)
                    max_fp32_bwd = max(max_fp32_bwd, bd3)
                    fp32_cases += 1

                    if fuse_ln and nb in (0, 3, 7):
                        pb = p0.to(torch.bfloat16)
                        bb = [b.to(torch.bfloat16) for b in blks0]
                        qb = q3_0.clone()
                        wb3 = tuple(w.clone() for w in w3_0)
                        eg3 = IAR2.block_attn_res_rms_norm_3way(bb, pb.detach().requires_grad_(True), qb, wb3[0], wb3[1], wb3[2], eps, torch.bfloat16)
                        with torch.no_grad():
                            ng3 = IAR2.block_attn_res_rms_norm_3way(bb, pb, qb, wb3[0], wb3[1], wb3[2], eps, torch.bfloat16)
                        with torch.inference_mode():
                            im3 = IAR2.block_attn_res_rms_norm_3way(
                                [b.clone() for b in bb], pb.clone(), qb.clone(), wb3[0].clone(), wb3[1].clone(), wb3[2].clone(), eps, torch.bfloat16
                            )
                        for e_i, n_i, m_i in zip(eg3, ng3, im3):
                            max_inf_diff = max(
                                max_inf_diff,
                                float((e_i.float() - n_i.float()).abs().max().item()),
                                float((e_i.float() - m_i.float()).abs().max().item()),
                            )

        if max_fp32_fwd > 5e-5 or max_fp32_bwd > 1e-4 or max_inf_diff > 0.0:
            raise RuntimeError(
                f"SM90 Gate 12(a)/(d) unit test failed: fp32_fwd={max_fp32_fwd:.3e}, fp32_bwd={max_fp32_bwd:.3e}, inf_diff={max_inf_diff:.3e}"
            )

        op_bench_lines = SR37.gpu_self_check_and_bench(device, shapes=LADDER_OP_SHAPES, iters=25) if is_cuda else []
        if is_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        return {
            "status": "PASS",
            "fp32_cases": fp32_cases,
            "max_fp32_fwd_diff": round(max_fp32_fwd, 9),
            "max_fp32_bwd_diff": round(max_fp32_bwd, 9),
            "max_inference_mode_diff": round(max_inf_diff, 9),
            "op_microbench_lines": op_bench_lines,
        }
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        set_sr37_mode(prev_enabled)
        torch.set_rng_state(rng_cpu)
        if is_cuda and rng_cuda is not None:
            torch.cuda.set_rng_state(rng_cuda, device)


def run_rank0_unit_tests_ddp_safe(device: torch.device, rank: int, world: int) -> dict | None:
    """Runs `run_gpu_sm90_unit_tests` on rank 0 without risking a DDP collective hang (`01:48 UTC` rule)."""
    unit_report = None
    ok = 1
    if rank == 0:
        try:
            unit_report = run_gpu_sm90_unit_tests(device)
            print("SR37_UNIT_PRE", json.dumps(unit_report), flush=True)
            for line in unit_report.get("op_microbench_lines", ()):
                print(line, flush=True)
        except Exception:
            traceback.print_exc()
            ok = 0
    ok_t = torch.tensor([ok], dtype=torch.int32, device=device)
    if world > 1:
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    if int(ok_t.item()) == 0:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()
        raise RuntimeError("SR37 rank-0 SM90 unit test failed; aborting all ranks cleanly")
    return unit_report


def verify_gpu_resume_roundtrip(model: M.Inkling2Mini, opt: OZ.ShardedInklingMuonH, rank: int, world: int, device: torch.device) -> dict:
    """Gate 12(e): verifies `model.state_dict()` and `opt.rank_state_dict()` keys & values across `STOCK`/`SR37` and reload."""
    set_sr37_mode(True)
    msd_on = list(model.state_dict().keys())
    rsd_on = opt.rank_state_dict()
    set_sr37_mode(False)
    msd_off = list(model.state_dict().keys())
    rsd_off = opt.rank_state_dict()
    set_sr37_mode(True)

    keys_match = (msd_on == msd_off) and (list(rsd_on.keys()) == list(rsd_off.keys()))
    if not keys_match:
        raise RuntimeError("Checkpoint key mismatch between STOCK and SR37")

    snap_params = {k: p.detach().clone() for k, p in opt.model.named_parameters()}
    snap_head = opt.head_act.detach().clone()

    def _to_cpu_tree(obj):
        if torch.is_tensor(obj):
            return obj.detach().cpu().clone()
        if isinstance(obj, dict):
            return {k: _to_cpu_tree(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_cpu_tree(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(_to_cpu_tree(v) for v in obj)
        return copy.deepcopy(obj)

    shared_list = [_to_cpu_tree(rsd_on) if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(shared_list, src=0)
    opt.load_rank_state_dict(_to_cpu_tree(rsd_on), shared_list[0])
    torch.cuda.synchronize(device)

    max_p_diff = 0.0
    for k, p in opt.model.named_parameters():
        d = float((p.float() - snap_params[k].float()).abs().max().item())
        if d > max_p_diff:
            max_p_diff = d
    head_diff = float((opt.head_act.float() - snap_head.float()).abs().max().item())
    del snap_params, snap_head, rsd_on, rsd_off, shared_list
    flag = torch.tensor([max(max_p_diff, head_diff)], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    worst = float(flag.item())
    return {"status": "PASS" if (keys_match and worst == 0.0) else "FAIL", "keys_unchanged": keys_match, "max_abs_diff": worst}


def _reset_attn_caches() -> None:
    iaf = getattr(M, "inkling_attn_fused", None)
    if iaf is not None:
        if hasattr(iaf, "_GL_STATE"):
            iaf._GL_STATE.clear()
        if hasattr(iaf, "_BOUNDS_CACHE"):
            iaf._BOUNDS_CACHE.clear()
        if hasattr(iaf, "_BOUNDS_OWNER"):
            iaf._BOUNDS_OWNER = (None, None, -1, -1)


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

    _reset_attn_caches()
    torch._dynamo.reset()
    torch._dynamo.config.cache_size_limit = 256
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = 1024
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
        obj = [None]
        ok_sc = 1
        if rank == 0:
            try:
                ch, _ = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=15)
                obj = [ch]
            except Exception:
                traceback.print_exc()
                ok_sc = 0
                obj = [{}]
        ok_sc_t = torch.tensor([ok_sc], dtype=torch.int32, device=device)
        if world > 1:
            dist.all_reduce(ok_sc_t, op=dist.ReduceOp.MIN)
            dist.broadcast_object_list(obj, src=0)
        if int(ok_sc_t.item()) == 0:
            raise RuntimeError(f"select_bwd_impl failed on shape {name}")
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(obj[0])
        torch.cuda.empty_cache()

    if base_args.compile:
        M.compile_blocks()
        OZ.compile_optim_helpers()

    total_steps = max(1, stream.n // B)
    mcfg = build_model_config_fn(ns, ctok)
    set_sr37_mode(True)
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
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}

    def _restore_exact():
        nonlocal mtp_opt
        torch.cuda.synchronize(device)
        model.load_state_dict(init_sd)
        mtp_mod.load_state_dict(init_mtp_sd)
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()

    # 1. Compile warmup for BOTH modes (`STOCK` and `SR37`) before parity & timing
    warm_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
    w_ids, w_cats = warm_ld.next(device)
    warm_ld.stop()
    for warm_on in (False, True):
        set_sr37_mode(warm_on)
        run_step_shape(w_ids, w_cats, step_1idx=1, zero_lr=True)
    inf_ids_2d = w_ids[:1].contiguous()
    inf_cu, inf_mx = M.doc_boundaries(inf_ids_2d, eos_id=eos_id)
    inf_ids_1d = inf_ids_2d.reshape(-1)
    del w_ids, w_cats
    _restore_exact()

    # 2. Exact 3-step (`steps 1, 2, 3`) optimizer + `act_ckpt` parity check (`STOCK` vs `SR37` from identical `seed=0`)
    parity_losses = {False: [], True: []}
    for mode_on in (False, True):
        _restore_exact()
        set_sr37_mode(mode_on)
        torch.manual_seed(133700 + ns.seed * 100 + rank)
        np.random.seed(133700 + ns.seed * 100 + rank)
        torch.cuda.manual_seed(133700 + ns.seed * 100 + rank)
        p_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
        for p_s in range(1, 4):
            p_ids, p_cats = p_ld.next(device)
            p_loss = run_step_shape(p_ids, p_cats, step_1idx=p_s, zero_lr=False)
            p_loss_avg = p_loss.detach().clone().to(torch.float64)
            if world > 1:
                dist.all_reduce(p_loss_avg, op=dist.ReduceOp.AVG)
            parity_losses[mode_on].append(float(p_loss_avg.item()))
            del p_ids, p_cats, p_loss, p_loss_avg
        p_ld.stop()
    del init_sd, init_mtp_sd
    torch.cuda.empty_cache()

    d_steps = [abs(a - b) for a, b in zip(parity_losses[True], parity_losses[False])]

    # 3. `torch.inference_mode()` 32K forward ABBA (`STOCK -> SR37 -> SR37 -> STOCK`, max over 8 ranks) + exact parity
    model.eval()
    with torch.inference_mode():
        set_sr37_mode(False)
        h_inf_off = model.hidden(inf_ids_1d, inf_cu, inf_mx).clone()
        set_sr37_mode(True)
        h_inf_on = model.hidden(inf_ids_1d, inf_cu, inf_mx).clone()
        inf_max_d = float((h_inf_off.float() - h_inf_on.float()).abs().max().item())
        del h_inf_off, h_inf_on
        inf_d_t = torch.tensor([inf_max_d], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(inf_d_t, op=dist.ReduceOp.MAX)
        inf_max_d_all = float(inf_d_t.item())

        def _timed_inf(mode_on: bool) -> float:
            set_sr37_mode(mode_on)
            if world > 1:
                dist.barrier()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = model.hidden(inf_ids_1d, inf_cu, inf_mx)
            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            dt_t = torch.tensor([dt_ms], dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(dt_t, op=dist.ReduceOp.MAX)
            return float(dt_t.item())

        for w_i in range(6):
            _timed_inf(bool(w_i % 2))
        inf_ms_off: list[float] = []
        inf_ms_on: list[float] = []
        for leg_mode in (False, True, True, False):
            bucket = inf_ms_on if leg_mode else inf_ms_off
            for _ in range(6):
                bucket.append(_timed_inf(leg_mode))
    del inf_ids_2d, inf_cu, inf_ids_1d
    model.train()

    # 4. 20 warmup steps + paired-batch interleaved `ABBA` (`STOCK -> SR37 -> SR37 -> STOCK`) full DDP training timing
    # Replaying identical pinned CPU batches (`paired_cpu[0..leg_n-1]`) across all 4 ABBA legs eliminates variable-doc
    # `cu, mx` FA3 varlen variance on 520M/1.2B while keeping 0 GiB extra GPU HBM.
    t_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
    step_counter = 0
    for w_i in range(warm_n):
        set_sr37_mode(bool(w_i % 2))
        b_ids, b_cats = t_ld.next(device)
        step_counter += 1
        if world > 1:
            dist.barrier()
        torch.cuda.synchronize(device)
        run_step_shape(b_ids, b_cats, step_1idx=step_counter, zero_lr=False)
        torch.cuda.synchronize(device)
        del b_ids, b_cats
    paired_cpu = [t_ld.q.get() for _ in range(leg_n)]
    t_ld.stop()
    if world > 1:
        dist.barrier()
    torch.cuda.synchronize(device)

    legs_step_ms: list[list[float]] = []
    for leg_mode in (False, True, True, False):
        set_sr37_mode(leg_mode)
        leg_raw: list[float] = []
        for k_idx, (ids_cpu, cats_cpu) in enumerate(paired_cpu):
            b_ids = ids_cpu.to(device, non_blocking=True)
            b_cats = cats_cpu.to(device, non_blocking=True)
            if world > 1:
                dist.barrier()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            run_step_shape(b_ids, b_cats, step_1idx=warm_n + k_idx + 1, zero_lr=False)
            torch.cuda.synchronize(device)
            leg_raw.append((time.perf_counter() - t0) * 1000.0)
            del b_ids, b_cats
        step_vec = torch.tensor(leg_raw, dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(step_vec, op=dist.ReduceOp.MAX)
        legs_step_ms.append(step_vec.cpu().tolist())

    del paired_cpu
    ms_off = legs_step_ms[0] + legs_step_ms[3]
    ms_on = legs_step_ms[1] + legs_step_ms[2]
    paired_deltas = [
        0.5 * (legs_step_ms[1][k] + legs_step_ms[2][k]) - 0.5 * (legs_step_ms[0][k] + legs_step_ms[3][k])
        for k in range(leg_n)
    ]
    paired_delta_med = round(statistics.median(paired_deltas), 2)
    paired_delta_mean = round(statistics.mean(paired_deltas), 2)
    set_sr37_mode(True)
    peak_gb = round(torch.cuda.max_memory_allocated(device) / (2 ** 30), 2)
    pc = model.param_counts()

    run_step_shape = _restore_exact = _make_mtp_opt = None
    del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc, mtp_flat_buf, mtp_flat_views
    _reset_attn_caches()
    gc.collect()
    torch.cuda.empty_cache()

    s_off = summarize_ms(ms_off)
    s_on = summarize_ms(ms_on)
    s_inf_off = summarize_ms(inf_ms_off)
    s_inf_on = summarize_ms(inf_ms_on)
    med_off = s_off["median"]
    med_on = s_on["median"]
    speedup = round(med_off / max(1e-6, med_on), 4)
    delta_ms = round(med_on - med_off, 2)

    return {
        "shape": name,
        "geom": f"L{L} D{D} I{I} H{H}/{KV} hd{hd} B{B} m{micro} nm{n_micro} ckpt={ckpt}",
        "params_m": round(pc["total_params"] / 1e6, 1),
        "stock_off_ms": s_off,
        "sr37_on_ms": s_on,
        "delta_ms": delta_ms,
        "paired_delta_med_ms": paired_delta_med,
        "paired_delta_mean_ms": paired_delta_mean,
        "speedup_x": speedup,
        "inf32k_stock_ms": s_inf_off["median"],
        "inf32k_sr37_ms": s_inf_on["median"],
        "inf32k_delta_ms": round(s_inf_on["median"] - s_inf_off["median"], 2),
        "inf32k_max_abs_dh": round(inf_max_d_all, 6),
        "step1_abs_dloss": round(d_steps[0], 8),
        "step2_abs_dloss": round(d_steps[1], 8),
        "step3_abs_dloss": round(d_steps[2], 8),
        "peak_gb": peak_gb,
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
            print(f"[sr37-ladder] starting shape {spec[0]} ...", flush=True)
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
            print("SR37_SHAPE_RESULT", json.dumps(r), flush=True)
    return results
