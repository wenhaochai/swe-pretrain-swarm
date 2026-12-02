"""Per-GPU SM90 H100 equivalence, peak-VRAM, profiler, and 4-arm factorial ABBA suite (`sr-56/d-inkling-msggate-dynsconv-h100`).

Invoked across all 8 GPUs in parallel after distributed training (`--section <name> --out <json>`).
Supports `BENCH_DRY=1` on CPU so local preflight executes every section end-to-end before queueing on 8xH100.
"""
import argparse
import gc
import json
import math
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import model as M  # noqa: E402

STOCK_BLOCK_AR = M._BLOCK_AR
STOCK_ATTN = M._InklingTritonAttn
STOCK_STATIC_SCONV = M.static_sconv
STOCK_DYN_SCONV = M.dynamic_sconv
STOCK_CKPT = M.grad_ckpt

import inkling_attnres  # noqa: E402
import inkling_sconv  # noqa: E402
import inkling_ckpt  # noqa: E402
import inkling_attn_fused  # noqa: E402
import inkling_static_sconv  # noqa: E402
import inkling_inplace_ce  # noqa: E402
import inkling_dyn_sconv  # noqa: E402
import inkling_msg_gate  # noqa: E402
import train as TR  # noqa: E402
from train import (  # noqa: E402
    ChunkedCE,
    MuonH,
    STOCK_BLOCK_FWD,
    STOCK_CKPT_PRE,
    STOCK_MSG_GATE_FN,
    SR56_BLOCK_FWD,
    SR56_CKPT_PRE,
    _ce_chunk,
)

SPLIT_CKPT = M.grad_ckpt

DRY = (os.environ.get("BENCH_DRY") == "1") or (not torch.cuda.is_available())
DEV = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
if DEV.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def clean_mem():
    gc.collect()
    if DEV.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def mem_alloc_gb():
    return (torch.cuda.memory_allocated() / (1024 ** 3)) if DEV.type == "cuda" else 0.0


def max_mem_gb():
    return (torch.cuda.max_memory_allocated() / (1024 ** 3)) if DEV.type == "cuda" else 0.0


def time_fn(fn, reps=5, warmup=2):
    for _ in range(warmup):
        fn()
    sync()
    if DEV.type == "cuda":
        evs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
        for s, e in evs:
            s.record()
            fn()
            e.record()
        sync()
        return [s.elapsed_time(e) for s, e in evs]
    dts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        dts.append((time.perf_counter() - t0) * 1e3)
    return dts


def max_rel(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> float:
    af, bf = a.detach().float(), b.detach().float()
    denom = torch.maximum(bf.abs().amax(), torch.tensor(eps, device=bf.device))
    return float(((af - bf).abs().amax() / denom).item())


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().double().flatten(), b.detach().double().flatten()
    na, nb = torch.linalg.vector_norm(af), torch.linalg.vector_norm(bf)
    if float(na) == 0.0 and float(nb) == 0.0:
        return 1.0
    return float((torch.dot(af, bf) / (na * nb).clamp(min=1e-30)).item())


def bf16_max_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    """Max BF16 ULP on full-scale elements (|b| >= 0.25 * max(|b|)), avoiding sub-scale zero-crossing exponent jumps."""
    assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    bf = b.detach().float().abs()
    top = float(bf.amax().item())
    if top == 0.0:
        return int((a.detach().float() != 0.0).any().item())
    mask = bf >= (0.25 * top)
    ia = a.detach()[mask].view(torch.uint16).to(torch.int32)
    ib = b.detach()[mask].view(torch.uint16).to(torch.int32)
    ia = torch.where(ia >= 0x8000, -(ia - 0x8000), ia)
    ib = torch.where(ib >= 0x8000, -(ib - 0x8000), ib)
    return int((ia - ib).abs().amax().item())


def make_cu_seqlens(N: int, n_docs: int, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    if n_docs <= 1 or N < n_docs * 4:
        return torch.tensor([0, N], device=DEV, dtype=torch.int32)
    cuts = sorted(rng.choice(np.arange(2, N - 1), size=n_docs - 1, replace=False).tolist())
    return torch.tensor([0, *cuts, N], device=DEV, dtype=torch.int32)


def _bind_fn(fn, globs, suffix):
    return types.FunctionType(fn.__code__, globs, f"{fn.__name__}_{suffix}", fn.__defaults__, fn.__closure__)


def dyn_sconv_jitter(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads):
    out = inkling_sconv.dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads)
    out_f = out.float()
    out_f = out_f * (1.0 + 1e-6 * torch.sin(out_f * 12345.6789))
    return out_f.to(x.dtype)


def msg_gate_jitter(h, m, w_down, w_forget, w_msg, eps):
    y = STOCK_MSG_GATE_FN(h, m, w_down, w_forget, w_msg, eps)
    return y * (1.0 + 1e-5 * torch.sin(y * 9876.543))


def build_static_stages(sconv_fn, suffix: str, do_compile: bool):
    globs = dict(M.__dict__, static_sconv=sconv_fn)
    fns = (
        _bind_fn(M._sliding_attn_pre, globs, suffix),
        _bind_fn(M._attn_out_and_sconv, globs, suffix),
        _bind_fn(M._mlp_and_sconv, globs, suffix),
    )
    if do_compile and DEV.type == "cuda":
        return tuple(torch.compile(f) for f in fns)
    return fns


def build_full_pre(dyn_fn, suffix: str, do_compile: bool):
    globs = dict(M.__dict__, dynamic_sconv=dyn_fn)
    fn = _bind_fn(M._full_attn_pre, globs, suffix)
    if do_compile and DEV.type == "cuda":
        return torch.compile(fn)
    return fn


def set_msg_gate_mode(use_sr56: bool, mg_ref_fn):
    if use_sr56:
        M._MSG_GATE = inkling_msg_gate.msg_gate_fused
        M.Block.forward = SR56_BLOCK_FWD
        inkling_ckpt._pre = SR56_CKPT_PRE
    else:
        M._MSG_GATE = mg_ref_fn
        M.Block.forward = STOCK_BLOCK_FWD
        inkling_ckpt._pre = STOCK_CKPT_PRE


def configure_trunk_base(mode: str):
    """mode in {'stock', 'd3', 'd4', 'd6'}."""
    M.Block.forward = STOCK_BLOCK_FWD
    inkling_ckpt._pre = STOCK_CKPT_PRE
    M._MSG_GATE = STOCK_MSG_GATE_FN
    if mode == "stock":
        M._BLOCK_AR = STOCK_BLOCK_AR
        M.static_sconv = STOCK_STATIC_SCONV
        M.dynamic_sconv = STOCK_DYN_SCONV
        M.grad_ckpt = STOCK_CKPT
        M._InklingTritonAttn = STOCK_ATTN
    elif mode in ("d3", "d4", "d6"):
        M.grad_ckpt = SPLIT_CKPT
        M.dynamic_sconv = inkling_sconv.dynamic_sconv
        M.static_sconv = inkling_static_sconv.static_sconv if mode == "d6" else STOCK_STATIC_SCONV
        if DEV.type == "cuda":
            M._BLOCK_AR = inkling_attnres.block_attn_res
            M._InklingTritonAttn = inkling_attn_fused.InklingAttnFused if mode in ("d4", "d6") else STOCK_ATTN
        else:
            M._BLOCK_AR = STOCK_BLOCK_AR
            M._InklingTritonAttn = STOCK_ATTN
    else:
        raise ValueError(mode)


def make_model_cfg(kind: str, vocab: int, seq_len: int):
    if DRY:
        return dict(
            M.CONFIG,
            vocab=512, seq_len=seq_len, layers=6, loop_start=2, loop_end=4, loop_num_passes=3,
            n_layers_per_attn_res_block=2, hidden=64, heads=4, kv_heads=2, head_dim=16,
            inter=128, d_rel=8, rel_extent=64, sliding_window_size=64, loop_gate_rank=16,
        )
    if kind == "D512":
        return dict(M.CONFIG, vocab=vocab, seq_len=seq_len)
    if kind == "D1024":
        return dict(
            M.CONFIG,
            vocab=vocab, seq_len=seq_len,
            hidden=1024, heads=16, kv_heads=4, head_dim=64,
            inter=3072, loop_gate_rank=32,
        )
    raise ValueError(kind)


def prof_lines(tag: str, fn, row_limit: int = 10):
    if DRY or DEV.type != "cuda":
        fn()
        return [f"[profile] {tag}: skipped on CPU/DRY"]
    acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=acts) as prof:
        fn()
        sync()
    tbl = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=row_limit, max_name_column_width=64)
    out = []
    for ln in tbl.splitlines():
        s = ln.strip()
        if s and not s.startswith("---"):
            out.append(f"[profile] {tag}: {s}")
    return out


# --------------------------------------------------------------------------------------------- GPU 0: equiv_dynsconv
def section_equiv_dynsconv():
    summary = []
    details = {"op_cases": [], "train_cases": []}
    N = 128 if DRY else 65536
    specs = (
        [(64, 2, 32), (64, 4, 64)]
        if DRY else
        [(512, 4, 256), (1024, 4, 256), (1024, 8, 512)]
    )
    cu = make_cu_seqlens(N, 5 if DRY else 17, seed=7)
    doc_start, _, _, same1, same2, same3 = M.build_doc_meta(cu, N, 8192, 1.0)

    worst_bf16_ulp = 0
    worst_dx = 0.0
    worst_ddyn = 0.0
    worst_dst = 0.0
    worst_dwproj = 0.0
    worst_fp32_rel = 0.0
    exact_ds_all = True

    for dt_name, dt in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        for D_in, KV, C in specs:
            g = torch.Generator(device=DEV).manual_seed(100 + C + D_in + (0 if dt == torch.bfloat16 else 1))
            x0 = torch.randn((N, C), device=DEV, dtype=dt, generator=g)
            din0 = torch.randn((N, D_in), device=DEV, dtype=torch.bfloat16, generator=g)
            st0 = torch.randn((4, 1, C), device=DEV, dtype=torch.float32, generator=g) * 0.15
            wp0 = torch.randn((KV * 4, D_in), device=DEV, dtype=torch.float32, generator=g) / math.sqrt(D_in)
            gy = torch.randn((N, C), device=DEV, dtype=dt, generator=g)

            xr, dr, sr, pr = (t.clone().requires_grad_(True) for t in (x0, din0, st0, wp0))
            yr = STOCK_DYN_SCONV(xr, dr, sr, pr, same1, same2, same3, KV)
            yr.backward(gy)

            x56, d56, s56, p56 = (t.clone().requires_grad_(True) for t in (x0, din0, st0, wp0))
            y56 = inkling_dyn_sconv.dynamic_sconv(x56, d56, s56, p56, same1, same2, same3, KV)
            y56.backward(gy)

            xds, dds, sds, pds = (t.clone().requires_grad_(True) for t in (x0, din0, st0, wp0))
            yds = inkling_dyn_sconv.dyn_sconv_triton(xds, dds, sds, pds, doc_start, KV)
            yds.backward(gy)

            ds_eq = bool(
                torch.equal(y56, yds)
                and torch.equal(x56.grad, xds.grad)
                and torch.equal(d56.grad, dds.grad)
                and torch.equal(s56.grad, sds.grad)
                and torch.equal(p56.grad, pds.grad)
            )
            exact_ds_all = exact_ds_all and ds_eq
            y_rel = max_rel(y56, yr)
            dx_rel = max_rel(x56.grad, xr.grad)
            dd_rel = max_rel(d56.grad, dr.grad)
            dst_rel = max_rel(s56.grad, sr.grad)
            dwp_rel = max_rel(p56.grad, pr.grad)
            ulp = bf16_max_ulp(y56, yr) if dt == torch.bfloat16 else 0
            if dt == torch.bfloat16:
                worst_bf16_ulp = max(worst_bf16_ulp, ulp)
                worst_dx = max(worst_dx, dx_rel)
                worst_ddyn = max(worst_ddyn, dd_rel)
                worst_dst = max(worst_dst, dst_rel)
                worst_dwproj = max(worst_dwproj, dwp_rel)
            else:
                worst_fp32_rel = max(worst_fp32_rel, y_rel, dx_rel, dd_rel, dst_rel, dwp_rel)
            details["op_cases"].append({
                "dtype": dt_name, "N": N, "D_in": D_in, "KV": KV, "C": C,
                "y_rel": y_rel, "dx_rel": dx_rel, "ddyn_rel": dd_rel, "dst_rel": dst_rel, "dwproj_rel": dwp_rel,
                "y_ulp": ulp, "same_eq_doc_start": ds_eq,
            })

    ok_op = (
        exact_ds_all
        and (worst_bf16_ulp <= 1)
        and (worst_dx <= 5e-3)
        and (worst_ddyn <= 1e-2)
        and (worst_dst <= 5e-3)
        and (worst_dwproj <= 1e-2)
        and (worst_fp32_rel <= 1e-4)
    )
    summary.append(
        f"[equiv dyn_sconv op] N={N}: bf16 max_ulp={worst_bf16_ulp} dx_rel={worst_dx:.2e} ddyn_rel={worst_ddyn:.2e} "
        f"dst_rel={worst_dst:.2e} dwproj_rel={worst_dwproj:.2e}, fp32_rel={worst_fp32_rel:.2e}, "
        f"same==doc_start={exact_ds_all} -> {'PASS' if ok_op else 'FAIL'}"
    )

    # Equal-steps MuonH trajectory parity on D512 (20 steps) and D1024 (10 steps)
    train_specs = [("D512", 64 if DRY else 8192, 2 if DRY else 20)]
    if not DRY:
        train_specs.append(("D1024", 8192, 10))

    for kind, N_tr, n_steps in train_specs:
        clean_mem()
        configure_trunk_base("d6")
        do_comp = (not DRY) and DEV.type == "cuda"
        st_scv = build_static_stages(inkling_static_sconv.static_sconv, f"eq_dyn_{kind}", do_compile=do_comp)
        M._SLIDE_PRE, M._ATTN_POST, M._MLP_POST = st_scv
        mg_ref = torch.compile(STOCK_MSG_GATE_FN) if do_comp else STOCK_MSG_GATE_FN
        set_msg_gate_mode(False, mg_ref)
        fp_71 = build_full_pre(inkling_sconv.dynamic_sconv, f"eq_fp71_{kind}", do_compile=do_comp)
        fp_56 = build_full_pre(inkling_dyn_sconv.dynamic_sconv, f"eq_fp56_{kind}", do_compile=do_comp)
        fp_jt = build_full_pre(dyn_sconv_jitter, f"eq_fpjt_{kind}", do_compile=do_comp)

        cfg = make_model_cfg(kind, vocab=512 if DRY else 4096, seq_len=N_tr // 2)
        batches = []
        rng = np.random.default_rng(910 + N_tr)
        for s in range(n_steps):
            ids_b = torch.from_numpy(rng.integers(0, cfg["vocab"], size=(2, N_tr // 2), dtype=np.int64))
            ids_b[:, 0] = 0
            batches.append((ids_b.flatten().to(DEV), make_cu_seqlens(N_tr, 6, seed=710 + s)))

        w_mask = torch.ones(2, N_tr // 2, device=DEV)
        w_mask[:, -1] = 0
        w_mask = w_mask.flatten()

        arm_losses, arm_g0 = {}, {}
        for arm_name, fp_fn in (("sr71_sconv", fp_71), ("sr56_dynsconv", fp_56), ("jitter", fp_jt)):
            M._FULL_PRE = fp_fn
            m = M.Inkling2Mini(cfg).to(DEV)
            m.init_weights(0)
            g_st = torch.Generator(device=DEV).manual_seed(77)
            with torch.no_grad():
                for blk in m.layers:
                    if not blk.is_sliding:
                        blk.k_sconv_static.copy_(torch.randn(blk.k_sconv_static.shape, device=DEV, generator=g_st) * 0.02)
                        blk.v_sconv_static.copy_(torch.randn(blk.v_sconv_static.shape, device=DEV, generator=g_st) * 0.02)
            opt = MuonH(m)
            gW = torch.zeros_like(m.lm_head.weight)
            ls = []
            for s, (ids_f, cu_b) in enumerate(batches):
                h = m.hidden(ids_f, cu_b, N_tr // 2)
                tgt = torch.roll(ids_f, -1)
                loss = inkling_inplace_ce.InplaceChunkedCE.apply(h, m.lm_head.weight, tgt, w_mask, min(2048, N_tr), gW)
                loss.backward()
                m.lm_head.weight.grad = gW
                if s == 0:
                    arm_g0[arm_name] = torch.cat([p.grad.detach().float().flatten() for p in m.parameters()])
                opt.step(0.01, 0.004)
                for p in m.parameters():
                    p.grad = None
                ls.append(float(loss.detach().item()))
            arm_losses[arm_name] = ls
            del m, opt, gW

        r_l = np.array(arm_losses["sr71_sconv"])
        s_l = np.array(arm_losses["sr56_dynsconv"])
        j_l = np.array(arm_losses["jitter"])
        gap_s = float(np.max(np.abs(s_l - r_l) / np.maximum(np.abs(r_l), 1e-6)))
        gap_j = float(np.max(np.abs(j_l - r_l) / np.maximum(np.abs(r_l), 1e-6)))
        g0_cos = cos_sim(arm_g0["sr56_dynsconv"], arm_g0["sr71_sconv"])
        g0_rel = max_rel(arm_g0["sr56_dynsconv"], arm_g0["sr71_sconv"])
        ok_tr = (g0_cos >= 0.9995) and (gap_s <= max(5.0 * gap_j, 1e-2))
        details["train_cases"].append({
            "kind": kind, "N": N_tr, "steps": n_steps, "g0_cos": g0_cos, "g0_rel": g0_rel,
            "max_rel_loss_gap_sr56": gap_s, "max_rel_loss_gap_jitter": gap_j,
            "losses_sr71": arm_losses["sr71_sconv"], "losses_sr56": arm_losses["sr56_dynsconv"],
        })
        summary.append(
            f"[equiv dyn_sconv {kind} {n_steps}st] step0_grad_cos={g0_cos:.6f} (rel={g0_rel:.2e}), "
            f"max_loss_gap={gap_s:.2e} vs jitter={gap_j:.2e} "
            f"(end {r_l[-1]:.4f} vs {s_l[-1]:.4f}) -> {'PASS' if ok_tr else 'CHECK'}"
        )
        del arm_g0

    return {"summary": summary, "details": details}


# --------------------------------------------------------------------------------------------- GPU 1: equiv_msggate
def section_equiv_msggate():
    summary = []
    details = {"op_cases": [], "train_cases": []}
    N = 128 if DRY else 65536
    specs = [(64, 16)] if DRY else [(512, 16), (1024, 32)]
    eps = 1e-6

    for D, R in specs:
        clean_mem()
        g = torch.Generator(device=DEV).manual_seed(300 + D + R)
        h0 = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, generator=g)
        qm0 = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, generator=g)
        km0 = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, generator=g)
        vm0 = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, generator=g)
        ln0 = torch.ones((D,), device=DEV, dtype=torch.float32) + 0.1 * torch.randn((D,), device=DEV, generator=g)
        gy_f32 = torch.randn((N, D), device=DEV, dtype=torch.float32, generator=g)
        gq = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, generator=g)
        gk = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, generator=g)
        gv = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, generator=g)

        # 1. Standalone blend + extreme saturation (|z| > 60 -> zero NaN/Inf)
        mg_ref = M.MessageGate(D, R, eps).to(DEV)
        mg_fus = M.MessageGate(D, R, eps).to(DEV)
        with torch.no_grad():
            for p in mg_ref.parameters():
                p.copy_(torch.randn(p.shape, device=DEV, generator=g) / math.sqrt(p.shape[1]))
            mg_fus.load_state_dict(mg_ref.state_dict())

        hr, mr = h0.clone().requires_grad_(True), qm0.clone().requires_grad_(True)
        yr = STOCK_MSG_GATE_FN(hr, mr, mg_ref.down_proj.weight, mg_ref.forget_gate_proj.weight, mg_ref.message_gate_proj.weight, eps)
        yr.backward(gy_f32)

        hf, mf = h0.clone().requires_grad_(True), qm0.clone().requires_grad_(True)
        yf = inkling_msg_gate.msg_gate_fused(hf, mf, mg_fus.down_proj.weight, mg_fus.forget_gate_proj.weight, mg_fus.message_gate_proj.weight, eps)
        yf.backward(gy_f32)

        # Saturation check (scale weights by 40x -> |z| > 60)
        with torch.no_grad():
            ysat = inkling_msg_gate.msg_gate_fused(
                h0 * 10.0, qm0 * 10.0,
                mg_fus.down_proj.weight * 8.0, mg_fus.forget_gate_proj.weight * 12.0, mg_fus.message_gate_proj.weight * 12.0, eps,
            )
            sat_finite = bool(torch.isfinite(ysat).all().item())

        # 2. Fused single MessageGate + RMSNorm
        mg_ln_r = M.MessageGate(D, R, eps).to(DEV)
        mg_ln_f = M.MessageGate(D, R, eps).to(DEV)
        mg_ln_r.load_state_dict(mg_ref.state_dict())
        mg_ln_f.load_state_dict(mg_ref.state_dict())
        ln_r, ln_f = ln0.clone().requires_grad_(True), ln0.clone().requires_grad_(True)
        hr2, mr2 = h0.clone().requires_grad_(True), qm0.clone().requires_grad_(True)
        yr2 = M.rms_norm_f32(
            STOCK_MSG_GATE_FN(hr2, mr2, mg_ln_r.down_proj.weight, mg_ln_r.forget_gate_proj.weight, mg_ln_r.message_gate_proj.weight, eps),
            ln_r, eps,
        ).to(torch.bfloat16)
        yr2.backward(gq)

        hf2, mf2 = h0.clone().requires_grad_(True), qm0.clone().requires_grad_(True)
        yf2 = inkling_msg_gate.msg_gate_rms_norm(hf2, mf2, mg_ln_f, ln_f, eps, torch.bfloat16)
        yf2.backward(gq)

        # 3. Shared-h_in 3-way sliding QKV MessageGate + RMSNorm
        q_r, k_r, v_r = M.MessageGate(D, R, eps).to(DEV), M.MessageGate(D, R, eps).to(DEV), M.MessageGate(D, R, eps).to(DEV)
        q_f, k_f, v_f = M.MessageGate(D, R, eps).to(DEV), M.MessageGate(D, R, eps).to(DEV), M.MessageGate(D, R, eps).to(DEV)
        with torch.no_grad():
            for gm in (q_r, k_r, v_r):
                for p in gm.parameters():
                    p.copy_(torch.randn(p.shape, device=DEV, generator=g) / math.sqrt(p.shape[1]))
            q_f.load_state_dict(q_r.state_dict())
            k_f.load_state_dict(k_r.state_dict())
            v_f.load_state_dict(v_r.state_dict())
        ln_qr, ln_qf = ln0.clone().requires_grad_(True), ln0.clone().requires_grad_(True)
        hr3 = h0.clone().requires_grad_(True)
        qmr, kmr, vmr = qm0.clone().requires_grad_(True), km0.clone().requires_grad_(True), vm0.clone().requires_grad_(True)
        qi_r = M.rms_norm_f32(STOCK_MSG_GATE_FN(hr3, qmr, q_r.down_proj.weight, q_r.forget_gate_proj.weight, q_r.message_gate_proj.weight, eps), ln_qr, eps).to(torch.bfloat16)
        ki_r = M.rms_norm_f32(STOCK_MSG_GATE_FN(hr3, kmr, k_r.down_proj.weight, k_r.forget_gate_proj.weight, k_r.message_gate_proj.weight, eps), ln_qr, eps).to(torch.bfloat16)
        vi_r = M.rms_norm_f32(STOCK_MSG_GATE_FN(hr3, vmr, v_r.down_proj.weight, v_r.forget_gate_proj.weight, v_r.message_gate_proj.weight, eps), ln_qr, eps).to(torch.bfloat16)
        torch.autograd.backward((qi_r, ki_r, vi_r), (gq, gk, gv))

        hf3 = h0.clone().requires_grad_(True)
        qmf, kmf, vmf = qm0.clone().requires_grad_(True), km0.clone().requires_grad_(True), vm0.clone().requires_grad_(True)
        qi_f, ki_f, vi_f = inkling_msg_gate.sliding_qkv_msg_gate_norm(hf3, qmf, kmf, vmf, q_f, k_f, v_f, ln_qf, eps, torch.bfloat16)
        torch.autograd.backward((qi_f, ki_f, vi_f), (gq, gk, gv))

        ulp_single = bf16_max_ulp(yf2, yr2)
        ulp_qkv = max(bf16_max_ulp(qi_f, qi_r), bf16_max_ulp(ki_f, ki_r), bf16_max_ulp(vi_f, vi_r))
        dh_cos = min(cos_sim(hf.grad, hr.grad), cos_sim(hf2.grad, hr2.grad), cos_sim(hf3.grad, hr3.grad))
        dw_cos = min(
            cos_sim(mg_fus.down_proj.weight.grad, mg_ref.down_proj.weight.grad),
            cos_sim(mg_fus.forget_gate_proj.weight.grad, mg_ref.forget_gate_proj.weight.grad),
            cos_sim(q_f.down_proj.weight.grad, q_r.down_proj.weight.grad),
            cos_sim(q_f.forget_gate_proj.weight.grad, q_r.forget_gate_proj.weight.grad),
            cos_sim(ln_qf.grad, ln_qr.grad),
        )
        y_single_rel = max_rel(yf2, yr2)
        y_qkv_rel = max(max_rel(qi_f, qi_r), max_rel(ki_f, ki_r), max_rel(vi_f, vi_r))
        y_blend_rel = max_rel(yf, yr)
        ok_case = (
            sat_finite
            and (y_single_rel <= 1e-2)
            and (y_qkv_rel <= 1e-2)
            and (ulp_single <= 8)
            and (ulp_qkv <= 8)
            and (dh_cos >= 0.9999)
            and (dw_cos >= 0.9999)
        )
        details["op_cases"].append({
            "N": N, "D": D, "R": R, "y_blend_rel": y_blend_rel,
            "y_single_rel": y_single_rel, "y_qkv_rel": y_qkv_rel,
            "ulp_single": ulp_single, "ulp_qkv": ulp_qkv,
            "dh_cos": dh_cos, "dw_cos": dw_cos, "sat_finite": sat_finite, "ok": ok_case,
        })
        summary.append(
            f"[equiv msg_gate op D={D} R={R}] rel(blend={y_blend_rel:.2e},1g={y_single_rel:.2e},qkv={y_qkv_rel:.2e}) "
            f"ulp(1g={ulp_single},qkv={ulp_qkv}) dh_cos={dh_cos:.6f} dw_cos={dw_cos:.6f} "
            f"sat_finite={sat_finite} -> {'PASS' if ok_case else 'FAIL'}"
        )

    # Equal-steps looped Inkling2Mini + MuonH trajectory parity (D512 20st + D1024 10st)
    train_specs = [("D512", 64 if DRY else 8192, 2 if DRY else 20)]
    if not DRY:
        train_specs.append(("D1024", 8192, 10))

    for kind, N_tr, n_steps in train_specs:
        clean_mem()
        configure_trunk_base("d6")
        do_comp = (not DRY) and DEV.type == "cuda"
        st_scv = build_static_stages(inkling_static_sconv.static_sconv, f"eq_mg_{kind}", do_compile=do_comp)
        M._SLIDE_PRE, M._ATTN_POST, M._MLP_POST = st_scv
        M._FULL_PRE = build_full_pre(inkling_dyn_sconv.dynamic_sconv, f"eq_mg_fp_{kind}", do_compile=do_comp)
        mg_comp = torch.compile(STOCK_MSG_GATE_FN) if do_comp else STOCK_MSG_GATE_FN
        mg_jit = torch.compile(msg_gate_jitter) if do_comp else msg_gate_jitter

        cfg = make_model_cfg(kind, vocab=512 if DRY else 4096, seq_len=N_tr // 2)
        batches = []
        rng = np.random.default_rng(950 + N_tr)
        for s in range(n_steps):
            ids_b = torch.from_numpy(rng.integers(0, cfg["vocab"], size=(2, N_tr // 2), dtype=np.int64))
            ids_b[:, 0] = 0
            batches.append((ids_b.flatten().to(DEV), make_cu_seqlens(N_tr, 6, seed=750 + s)))

        w_mask = torch.ones(2, N_tr // 2, device=DEV)
        w_mask[:, -1] = 0
        w_mask = w_mask.flatten()

        arm_losses, arm_g0 = {}, {}
        for arm_name, use_56, mg_fn in (
            ("comp_msggate", False, mg_comp),
            ("sr56_msggate", True, mg_comp),
            ("jitter_1e5", False, mg_jit),
        ):
            set_msg_gate_mode(use_56, mg_fn)
            m = M.Inkling2Mini(cfg).to(DEV)
            m.init_weights(0)
            g_mq = torch.Generator(device=DEV).manual_seed(88)
            with torch.no_grad():
                m.message_queries.copy_(torch.randn(m.message_queries.shape, device=DEV, generator=g_mq) * 0.15)
            opt = MuonH(m)
            gW = torch.zeros_like(m.lm_head.weight)
            ls = []
            for s, (ids_f, cu_b) in enumerate(batches):
                h = m.hidden(ids_f, cu_b, N_tr // 2)
                tgt = torch.roll(ids_f, -1)
                loss = inkling_inplace_ce.InplaceChunkedCE.apply(h, m.lm_head.weight, tgt, w_mask, min(2048, N_tr), gW)
                loss.backward()
                m.lm_head.weight.grad = gW
                if s == 0:
                    arm_g0[arm_name] = torch.cat([p.grad.detach().float().flatten() for p in m.parameters()])
                opt.step(0.01, 0.004)
                for p in m.parameters():
                    p.grad = None
                ls.append(float(loss.detach().item()))
            arm_losses[arm_name] = ls
            del m, opt, gW

        r_l = np.array(arm_losses["comp_msggate"])
        s_l = np.array(arm_losses["sr56_msggate"])
        j_l = np.array(arm_losses["jitter_1e5"])
        gap_s = float(np.max(np.abs(s_l - r_l) / np.maximum(np.abs(r_l), 1e-6)))
        gap_j = float(np.max(np.abs(j_l - r_l) / np.maximum(np.abs(r_l), 1e-6)))
        g0_cos = cos_sim(arm_g0["sr56_msggate"], arm_g0["comp_msggate"])
        g0_rel = max_rel(arm_g0["sr56_msggate"], arm_g0["comp_msggate"])
        ok_tr = (g0_cos >= 0.999) and (gap_s <= max(5.0 * gap_j, 1e-2))
        details["train_cases"].append({
            "kind": kind, "N": N_tr, "steps": n_steps, "g0_cos": g0_cos, "g0_rel": g0_rel,
            "max_rel_loss_gap_sr56": gap_s, "max_rel_loss_gap_jitter": gap_j,
            "losses_ref": arm_losses["comp_msggate"], "losses_sr56": arm_losses["sr56_msggate"],
        })
        summary.append(
            f"[equiv msg_gate {kind} {n_steps}st] step0_grad_cos={g0_cos:.6f} (rel={g0_rel:.2e}), "
            f"max_loss_gap={gap_s:.2e} vs jitter={gap_j:.2e} "
            f"(end {r_l[-1]:.4f} vs {s_l[-1]:.4f}) -> {'PASS' if ok_tr else 'CHECK'}"
        )
        del arm_g0

    return {"summary": summary, "details": details}


# --------------------------------------------------------------------------------------------- GPU 2: iso_dynsconv
def section_iso_dynsconv():
    summary = []
    prof_out = []
    details = {"op_abba": [], "stage_abba": []}
    N = 128 if DRY else 65536
    specs = [(64, 2, 32)] if DRY else [(512, 4, 256), (1024, 4, 256), (1024, 8, 512)]
    cu = make_cu_seqlens(N, 5 if DRY else 17, seed=11)
    doc_start, _, log_scale, same1, same2, same3 = M.build_doc_meta(cu, N, 8192, 1.0)
    c_dyn = torch.compile(STOCK_DYN_SCONV) if (DEV.type == "cuda" and not DRY) else STOCK_DYN_SCONV

    for D_in, KV, C in specs:
        clean_mem()
        x = torch.randn((N, C), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        din = torch.randn((N, D_in), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        st = (torch.randn((4, 1, C), device=DEV, dtype=torch.float32) * 0.02).detach().requires_grad_(True)
        wp = (torch.randn((KV * 4, D_in), device=DEV, dtype=torch.float32) / math.sqrt(D_in)).detach().requires_grad_(True)
        gy = torch.randn((N, C), device=DEV, dtype=torch.bfloat16)

        def _clr():
            x.grad = din.grad = st.grad = wp.grad = None

        def r_eager():
            _clr()
            STOCK_DYN_SCONV(x, din, st, wp, same1, same2, same3, KV).backward(gy)

        def r_comp():
            _clr()
            c_dyn(x, din, st, wp, same1, same2, same3, KV).backward(gy)

        def r_sr71():
            _clr()
            inkling_sconv.dynamic_sconv(x, din, st, wp, same1, same2, same3, KV).backward(gy)

        def r_sr56():
            _clr()
            inkling_dyn_sconv.dynamic_sconv(x, din, st, wp, same1, same2, same3, KV).backward(gy)

        def r_sr56_ds():
            _clr()
            inkling_dyn_sconv.dyn_sconv_triton(x, din, st, wp, doc_start, KV).backward(gy)

        order = [("eager", r_eager), ("comp", r_comp), ("sr71", r_sr71), ("sr56", r_sr56), ("sr56_ds", r_sr56_ds)]
        extra_gb = {}
        for k, fn in order:
            clean_mem()
            b0 = mem_alloc_gb()
            fn()
            sync()
            extra_gb[k] = max_mem_gb() - b0
        agg = {k: [] for k, _ in order}
        reps = 1 if DRY else 6
        cycles = 1 if DRY else 4
        for _ in range(cycles):
            for k, fn in order + list(reversed(order)):
                agg[k].extend(time_fn(fn, reps=reps, warmup=0))
        med = {k: float(np.median(v)) for k, v in agg.items()}
        details["op_abba"].append({"N": N, "D_in": D_in, "KV": KV, "C": C, "median_ms": med, "extra_gb": extra_gb})
        summary.append(
            f"[iso dyn_sconv N={N} D={D_in} C={C} fwd+bwd] eager={med['eager']:.2f}ms, comp={med['comp']:.2f}ms, "
            f"sr71={med['sr71']:.2f}ms/{extra_gb['sr71']*1024:.0f}MiB, "
            f"sr56={med['sr56']:.2f}ms/{extra_gb['sr56']*1024:.0f}MiB "
            f"({med['sr71']/max(med['sr56'],1e-9):.2f}x vs sr71, {med['comp']/max(med['sr56'],1e-9):.2f}x vs comp), "
            f"sr56_ds={med['sr56_ds']:.2f}ms"
        )

    # Full-attention pre-stage (_FULL_PRE) ABBA at D=512 and D=1024 (4 visits/step -> 8 dynamic_sconv calls/step)
    stage_kinds = ["D512"] if DRY else ["D512", "D1024"]
    for kind in stage_kinds:
        clean_mem()
        cfg = make_model_cfg(kind, vocab=512, seq_len=N // 2)
        blk = M.Block(cfg, 5).to(DEV)   # layer 5 is full-attention
        do_comp = (not DRY) and DEV.type == "cuda"
        fp_own = build_full_pre(STOCK_DYN_SCONV, f"iso_fpown_{kind}", do_compile=do_comp)
        fp_71 = build_full_pre(inkling_sconv.dynamic_sconv, f"iso_fp71_{kind}", do_compile=do_comp)
        fp_56 = build_full_pre(inkling_dyn_sconv.dynamic_sconv, f"iso_fp56_{kind}", do_compile=do_comp)
        D, H, KV, hd = cfg["hidden"], cfg["heads"], cfg["kv_heads"], cfg["head_dim"]
        qin = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        kin = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        vin = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        gq = torch.randn((N, H, hd), device=DEV, dtype=torch.bfloat16)
        gk = torch.randn((N, KV, hd), device=DEV, dtype=torch.bfloat16)

        def make_fp_runner(fp_fn):
            def _run():
                blk.zero_grad(set_to_none=True)
                qin.grad = kin.grad = vin.grad = None
                q, k, v, _rs, _sk = fp_fn(
                    qin, kin, vin,
                    blk.q_proj.weight, blk.q_scale,
                    blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
                    blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
                    blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                    log_scale, same1, same2, same3,
                    blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
                )
                torch.autograd.backward((q, k, v), (gq, gk, gk))
            return _run

        r_own, r_71, r_56 = make_fp_runner(fp_own), make_fp_runner(fp_71), make_fp_runner(fp_56)
        order_st = [("owner_comp", r_own), ("sr71_comp", r_71), ("sr56_comp", r_56)]
        for _, fn in order_st:
            time_fn(fn, reps=1, warmup=1)
        agg_st = {k: [] for k, _ in order_st}
        for _ in range(1 if DRY else 4):
            for k, fn in order_st + list(reversed(order_st)):
                agg_st[k].extend(time_fn(fn, reps=(1 if DRY else 4), warmup=0))
        med_st = {k: float(np.median(v)) for k, v in agg_st.items()}
        details["stage_abba"].append({"kind": kind, "N": N, "full_pre_ms": med_st})
        summary.append(
            f"[iso _FULL_PRE {kind} N={N}] owner={med_st['owner_comp']:.2f}ms, sr71={med_st['sr71_comp']:.2f}ms, "
            f"sr56={med_st['sr56_comp']:.2f}ms ({med_st['sr71_comp']/max(med_st['sr56_comp'],1e-9):.2f}x vs sr71) | "
            f"4-visit step: {4*med_st['sr71_comp']:.1f}->{4*med_st['sr56_comp']:.1f}ms "
            f"({4*(med_st['sr56_comp']-med_st['sr71_comp']):+.1f}ms)"
        )
        if kind == "D1024":
            prof_out.extend(prof_lines("D1024_FULL_PRE_sr71", r_71, row_limit=8))
            prof_out.extend(prof_lines("D1024_FULL_PRE_sr56", r_56, row_limit=8))

    return {"summary": prof_out + summary, "details": details}


# --------------------------------------------------------------------------------------------- GPU 3: iso_msggate
def section_iso_msggate():
    summary = []
    prof_out = []
    details = {"cases": []}
    N = 128 if DRY else 65536
    specs = [(64, 16)] if DRY else [(512, 16), (1024, 32)]
    eps = 1e-6
    do_comp = (not DRY) and DEV.type == "cuda"
    c_mg = torch.compile(STOCK_MSG_GATE_FN) if do_comp else STOCK_MSG_GATE_FN

    def _comp_single_ln(h, m, wd, wf, wm, ln_w):
        return M.rms_norm_f32(STOCK_MSG_GATE_FN(h, m, wd, wf, wm, eps), ln_w, eps).to(torch.bfloat16)

    c_single_ln = torch.compile(_comp_single_ln) if do_comp else _comp_single_ln

    for D, R in specs:
        clean_mem()
        h = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        qm = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        km = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        vm = torch.randn((N, D), device=DEV, dtype=torch.bfloat16, requires_grad=True)
        ln_w = torch.ones((D,), device=DEV, dtype=torch.float32, requires_grad=True)
        gq = torch.randn((N, D), device=DEV, dtype=torch.bfloat16)
        gk = torch.randn((N, D), device=DEV, dtype=torch.bfloat16)
        gv = torch.randn((N, D), device=DEV, dtype=torch.bfloat16)
        gy_f32 = torch.randn((N, D), device=DEV, dtype=torch.float32)

        q_g = M.MessageGate(D, R, eps).to(DEV)
        k_g = M.MessageGate(D, R, eps).to(DEV)
        v_g = M.MessageGate(D, R, eps).to(DEV)

        def _clr():
            h.grad = qm.grad = km.grad = vm.grad = ln_w.grad = None
            q_g.zero_grad(set_to_none=True)
            k_g.zero_grad(set_to_none=True)
            v_g.zero_grad(set_to_none=True)

        # (A) 3-way sliding QKV MessageGate + shared input_layernorm (10 visits/step = 30/48 gates)
        def qkv_eager():
            _clr()
            qi = M.rms_norm_f32(STOCK_MSG_GATE_FN(h, qm, q_g.down_proj.weight, q_g.forget_gate_proj.weight, q_g.message_gate_proj.weight, eps), ln_w, eps).to(torch.bfloat16)
            ki = M.rms_norm_f32(STOCK_MSG_GATE_FN(h, km, k_g.down_proj.weight, k_g.forget_gate_proj.weight, k_g.message_gate_proj.weight, eps), ln_w, eps).to(torch.bfloat16)
            vi = M.rms_norm_f32(STOCK_MSG_GATE_FN(h, vm, v_g.down_proj.weight, v_g.forget_gate_proj.weight, v_g.message_gate_proj.weight, eps), ln_w, eps).to(torch.bfloat16)
            torch.autograd.backward((qi, ki, vi), (gq, gk, gv))

        def qkv_comp():
            _clr()
            qi = M.rms_norm_f32(c_mg(h, qm, q_g.down_proj.weight, q_g.forget_gate_proj.weight, q_g.message_gate_proj.weight, eps), ln_w, eps).to(torch.bfloat16)
            ki = M.rms_norm_f32(c_mg(h, km, k_g.down_proj.weight, k_g.forget_gate_proj.weight, k_g.message_gate_proj.weight, eps), ln_w, eps).to(torch.bfloat16)
            vi = M.rms_norm_f32(c_mg(h, vm, v_g.down_proj.weight, v_g.forget_gate_proj.weight, v_g.message_gate_proj.weight, eps), ln_w, eps).to(torch.bfloat16)
            torch.autograd.backward((qi, ki, vi), (gq, gk, gv))

        def qkv_sr56():
            _clr()
            qi, ki, vi = inkling_msg_gate.sliding_qkv_msg_gate_norm(h, qm, km, vm, q_g, k_g, v_g, ln_w, eps, torch.bfloat16)
            torch.autograd.backward((qi, ki, vi), (gq, gk, gv))

        # (B) Single MessageGate + RMSNorm (6 full-attn Q/K/V gates/step)
        def sng_comp():
            _clr()
            c_single_ln(h, qm, q_g.down_proj.weight, q_g.forget_gate_proj.weight, q_g.message_gate_proj.weight, ln_w).backward(gq)

        def sng_sr56():
            _clr()
            inkling_msg_gate.msg_gate_rms_norm(h, qm, q_g, ln_w, eps, torch.bfloat16).backward(gq)

        # (C) Standalone MLP MessageGate blend (12 mlp_msg_gate calls/step)
        def mlp_comp():
            _clr()
            c_mg(h, qm, q_g.down_proj.weight, q_g.forget_gate_proj.weight, q_g.message_gate_proj.weight, eps).backward(gy_f32)

        def mlp_sr56():
            _clr()
            inkling_msg_gate.msg_gate_fused(h, qm, q_g.down_proj.weight, q_g.forget_gate_proj.weight, q_g.message_gate_proj.weight, eps).backward(gy_f32)

        qkv_arms = [("eager", qkv_eager), ("comp", qkv_comp), ("sr56_qkv", qkv_sr56)]
        qkv_mem = {}
        for k, fn in qkv_arms:
            clean_mem()
            b0 = mem_alloc_gb()
            fn()
            sync()
            qkv_mem[k] = max_mem_gb() - b0
        qkv_agg = {k: [] for k, _ in qkv_arms}
        for _ in range(1 if DRY else 4):
            for k, fn in qkv_arms + list(reversed(qkv_arms)):
                qkv_agg[k].extend(time_fn(fn, reps=(1 if DRY else 4), warmup=0))
        qkv_med = {k: float(np.median(v)) for k, v in qkv_agg.items()}

        for fn in (sng_comp, sng_sr56, mlp_comp, mlp_sr56):
            time_fn(fn, reps=1, warmup=1)
        sng_c, sng_56, mlp_c, mlp_56 = [], [], [], []
        for _ in range(1 if DRY else 4):
            sng_c.extend(time_fn(sng_comp, reps=(1 if DRY else 5), warmup=0))
            sng_56.extend(time_fn(sng_sr56, reps=(1 if DRY else 5), warmup=0))
            sng_56.extend(time_fn(sng_sr56, reps=(1 if DRY else 5), warmup=0))
            sng_c.extend(time_fn(sng_comp, reps=(1 if DRY else 5), warmup=0))
            mlp_c.extend(time_fn(mlp_comp, reps=(1 if DRY else 5), warmup=0))
            mlp_56.extend(time_fn(mlp_sr56, reps=(1 if DRY else 5), warmup=0))
            mlp_56.extend(time_fn(mlp_sr56, reps=(1 if DRY else 5), warmup=0))
            mlp_c.extend(time_fn(mlp_comp, reps=(1 if DRY else 5), warmup=0))

        m_sc, m_s56 = float(np.median(sng_c)), float(np.median(sng_56))
        m_mc, m_m56 = float(np.median(mlp_c)), float(np.median(mlp_56))
        # 12 message visits: 10 sliding QKV + 6 full Q/K/V + 12 MLP
        est_comp = 10 * qkv_med["comp"] + 6 * m_sc + 12 * m_mc
        est_sr56 = 10 * qkv_med["sr56_qkv"] + 6 * m_s56 + 12 * m_m56

        details["cases"].append({
            "N": N, "D": D, "R": R, "qkv_med_ms": qkv_med, "qkv_extra_gb": qkv_mem,
            "single_ln_ms": {"comp": m_sc, "sr56": m_s56},
            "mlp_blend_ms": {"comp": m_mc, "sr56": m_m56},
            "est_48gate_ms": {"comp": est_comp, "sr56": est_sr56},
        })
        summary.append(
            f"[iso msg_gate N={N} D={D:4d} R={R:2d}] slide_qkv: eager={qkv_med['eager']:.2f}ms/{qkv_mem['eager']:.2f}GiB, "
            f"comp={qkv_med['comp']:.2f}ms/{qkv_mem['comp']:.2f}GiB, "
            f"sr56={qkv_med['sr56_qkv']:.2f}ms/{qkv_mem['sr56_qkv']:.2f}GiB "
            f"({qkv_med['comp']/max(qkv_med['sr56_qkv'],1e-9):.2f}x) | "
            f"full_1g {m_sc:.2f}->{m_s56:.2f}ms ({m_sc/max(m_s56,1e-9):.2f}x) | "
            f"mlp_1g {m_mc:.2f}->{m_m56:.2f}ms ({m_mc/max(m_m56,1e-9):.2f}x) | "
            f"48-gate sum: {est_comp:.1f}->{est_sr56:.1f}ms ({est_sr56 - est_comp:+.1f}ms)"
        )
        if D == 1024:
            prof_out.extend(prof_lines("D1024_qkv_msggate_comp", qkv_comp, row_limit=8))
            prof_out.extend(prof_lines("D1024_qkv_msggate_sr56", qkv_sr56, row_limit=8))

    return {"summary": prof_out + summary, "details": details}


# --------------------------------------------------------------------------------------------- Whole-step helper
def run_e2e_factorial(
    tag: str,
    kind: str,
    vocab: int,
    base_mode: str,
    anchor_mode: str | None = None,
    do_score_fwd: bool = False,
    do_prof: bool = False,
):
    summary = []
    prof_out = []
    T = 32 if DRY else 32768
    B_loc = 2
    N = B_loc * T
    chunk = 32 if DRY else 8192
    do_comp = (not DRY) and DEV.type == "cuda"
    TR._ce_chunk_c = torch.compile(_ce_chunk) if do_comp else None

    clean_mem()
    configure_trunk_base(base_mode)
    st_owner = build_static_stages(STOCK_STATIC_SCONV, f"{tag}_st_own", do_compile=do_comp)
    st_sr54 = build_static_stages(inkling_static_sconv.static_sconv, f"{tag}_st_54", do_compile=do_comp)
    fp_71 = build_full_pre(inkling_sconv.dynamic_sconv, f"{tag}_fp_71", do_compile=do_comp)
    fp_56 = build_full_pre(inkling_dyn_sconv.dynamic_sconv, f"{tag}_fp_56", do_compile=do_comp)
    mg_comp = torch.compile(STOCK_MSG_GATE_FN) if do_comp else STOCK_MSG_GATE_FN

    cfg = make_model_cfg(kind, vocab=vocab, seq_len=T)
    m = M.Inkling2Mini(cfg).to(DEV)
    m.init_weights(0)
    opt = MuonH(m)
    gW = torch.zeros_like(m.lm_head.weight)

    rng = np.random.default_rng(500)
    ids_b = torch.from_numpy(rng.integers(0, cfg["vocab"], size=(B_loc, T), dtype=np.int64))
    ids_b[:, 0] = 0
    ids_f = ids_b.flatten().to(DEV)
    cu = make_cu_seqlens(N, 8, seed=600)
    tgt = torch.roll(ids_f, -1)
    w_mask = torch.ones(B_loc, T, device=DEV)
    w_mask[:, -1] = 0
    w_mask = w_mask.flatten()

    def _mode_assets(mname: str):
        if mname in ("d3", "d4"):
            return st_owner, ChunkedCE
        if mname == "d6":
            return st_sr54, inkling_inplace_ce.InplaceChunkedCE
        raise ValueError(mname)

    p = base_mode
    st_base, ce_base = _mode_assets(base_mode)
    arms = []
    if anchor_mode is not None:
        st_anc, ce_anc = _mode_assets(anchor_mode)
        arms.append((f"{anchor_mode}_base", anchor_mode, st_anc, fp_71, False, ce_anc))
    arms.extend([
        (f"{p}_base",     base_mode, st_base, fp_71, False, ce_base),
        (f"{p}_dynsconv", base_mode, st_base, fp_56, False, ce_base),
        (f"{p}_msggate",  base_mode, st_base, fp_71, True,  ce_base),
        (f"{p}_both",     base_mode, st_base, fp_56, True,  ce_base),
    ])

    def step_once(mode_name, stages, fp_fn, use_sr56_mg, ce_cls):
        if DEV.type == "cuda":
            M._InklingTritonAttn = inkling_attn_fused.InklingAttnFused if mode_name in ("d4", "d6") else STOCK_ATTN
            M._BLOCK_AR = inkling_attnres.block_attn_res
        M.grad_ckpt = SPLIT_CKPT
        M._SLIDE_PRE, M._ATTN_POST, M._MLP_POST = stages
        M._FULL_PRE = fp_fn
        set_msg_gate_mode(use_sr56_mg, mg_comp)
        h = m.hidden(ids_f, cu, T)
        loss = ce_cls.apply(h, m.lm_head.weight, tgt, w_mask, chunk, gW)
        loss.backward()
        m.lm_head.weight.grad = gW
        opt.step(0.0, 0.0)   # lr=0 keeps weights/norms stationary across ABBA while executing full MuonH+AdamH+Adam
        for param in m.parameters():
            param.grad = None

    peak_gb = {}
    live_arms = []
    for arm in arms:
        aname, mode_name, stages, fp_fn, use_mg, ce_cls = arm
        clean_mem()
        try:
            step_once(mode_name, stages, fp_fn, use_mg, ce_cls)
            sync()
            clean_mem()
            step_once(mode_name, stages, fp_fn, use_mg, ce_cls)
            sync()
            peak_gb[aname] = max_mem_gb()
            live_arms.append(arm)
        except torch.cuda.OutOfMemoryError:
            peak_gb[aname] = float("nan")
            for param in m.parameters():
                param.grad = None
            clean_mem()
            summary.append(f"[e2e {tag}] {aname}: OOM at N={N}")

    agg = {a[0]: [] for a in live_arms}
    cycles = 1 if DRY else (2 if kind == "D1024" else 3)
    for _ in range(cycles):
        for aname, mode_name, stages, fp_fn, use_mg, ce_cls in live_arms + list(reversed(live_arms)):
            agg[aname].extend(
                time_fn(lambda mn=mode_name, st=stages, fp=fp_fn, um=use_mg, cc=ce_cls: step_once(mn, st, fp, um, cc),
                        reps=1, warmup=0)
            )

    med = {k: float(np.median(v)) for k, v in agg.items()}
    mean = {k: float(np.mean(v)) for k, v in agg.items()}
    base_key = f"{p}_base"
    base_ms = med.get(base_key, 0.0)
    base_mem = peak_gb.get(base_key, 0.0)
    anc_key = f"{anchor_mode}_base" if anchor_mode else None
    anc_ms = med.get(anc_key, 0.0) if anc_key else 0.0
    for aname, _, _, _, _, _ in live_arms:
        ms = med[aname]
        sp = (base_ms / ms) if (base_ms > 0 and ms > 0) else 1.0
        anc_str = f", {anc_ms/ms:.4f}x vs {anc_key}" if (anc_ms > 0 and ms > 0 and aname != anc_key) else ""
        summary.append(
            f"[e2e {tag} N={N}] {aname:11s}: median {ms:7.1f} ms (mean {mean[aname]:7.1f} ms, "
            f"{ms - base_ms:+6.1f} ms, {sp:.4f}x vs {base_key}{anc_str}), peak {peak_gb[aname]:5.2f} GiB "
            f"({peak_gb[aname] - base_mem:+5.2f} GiB)"
        )

    if do_prof and len(live_arms) >= 2:
        b_list = [a for a in live_arms if a[0] == base_key]
        f_list = [a for a in live_arms if a[0] == f"{p}_both"]
        if b_list and f_list:
            b_a, f_a = b_list[0], f_list[0]
            prof_out.extend(prof_lines(f"{tag}_{b_a[0]}", lambda: step_once(b_a[1], b_a[2], b_a[3], b_a[4], b_a[5]), row_limit=10))
            prof_out.extend(prof_lines(f"{tag}_{f_a[0]}", lambda: step_once(f_a[1], f_a[2], f_a[3], f_a[4], f_a[5]), row_limit=10))

    score_meds = {}
    if do_score_fwd:
        ids_1w = ids_f[:T]
        cu_1w = make_cu_seqlens(T, 4, seed=601)
        m.eval()

        st_stock_e = build_static_stages(STOCK_STATIC_SCONV, f"{tag}_sref_e", do_compile=False)
        fp_stock_e = build_full_pre(STOCK_DYN_SCONV, f"{tag}_fref_e", do_compile=False)
        st_56_e = build_static_stages(
            inkling_static_sconv.static_sconv if base_mode == "d6" else STOCK_STATIC_SCONV, f"{tag}_s56_e", do_compile=False
        )
        fp_56_e = build_full_pre(inkling_dyn_sconv.dynamic_sconv, f"{tag}_f56_e", do_compile=False)

        @torch.no_grad()
        def run_score(mname, stages, fp_fn, use_sr56_mg: bool, mg_fn):
            configure_trunk_base(mname)
            M._SLIDE_PRE, M._ATTN_POST, M._MLP_POST = stages
            M._FULL_PRE = fp_fn
            set_msg_gate_mode(use_sr56_mg, mg_fn)
            return m.hidden(ids_1w, cu_1w, T)

        h_stock = run_score("stock", st_stock_e, fp_stock_e, False, STOCK_MSG_GATE_FN).clone()
        h_sr56 = run_score(base_mode, st_56_e, fp_56_e, True, STOCK_MSG_GATE_FN).clone()
        s_rel = max_rel(h_sr56, h_stock)
        s_ulp = bf16_max_ulp(h_sr56, h_stock)
        del h_stock, h_sr56

        s_arms = [
            ("stock_eager", "stock", st_stock_e, fp_stock_e, False, STOCK_MSG_GATE_FN),
            (f"{p}_eager_sr56", base_mode, st_56_e, fp_56_e, True, STOCK_MSG_GATE_FN),
            (f"{p}_comp_base", base_mode, st_base, fp_71, False, mg_comp),
            (f"{p}_comp_sr56", base_mode, st_base, fp_56, True, mg_comp),
        ]
        for sname, smode, sst, sfp, smg, smfn in s_arms:
            time_fn(lambda mn=smode, st=sst, fp=sfp, um=smg, mf=smfn: run_score(mn, st, fp, um, mf), reps=1, warmup=1)
        s_agg = {a[0]: [] for a in s_arms}
        s_reps = 1 if DRY else 4
        for _ in range(1 if DRY else 3):
            for sname, smode, sst, sfp, smg, smfn in s_arms + list(reversed(s_arms)):
                s_agg[sname].extend(
                    time_fn(lambda mn=smode, st=sst, fp=sfp, um=smg, mf=smfn: run_score(mn, st, fp, um, mf),
                            reps=s_reps, warmup=0)
                )
        score_meds = {k: float(np.median(v)) for k, v in s_agg.items()}
        st_ms = score_meds["stock_eager"]
        summary.append(
            f"[score hidden {kind} T={T} rel={s_rel:.2e} ulp={s_ulp}] "
            + ", ".join(f"{k}={v:.2f}ms ({st_ms/max(v,1e-9):.2f}x)" for k, v in score_meds.items())
        )

    del m, opt, gW
    clean_mem()
    return {
        "summary": prof_out + summary,
        "details": {"tag": tag, "kind": kind, "vocab": vocab, "N": N, "median_ms": med,
                    "mean_ms": mean, "peak_gb": peak_gb, "score_hidden_ms": score_meds},
    }


SECTIONS = {
    "equiv_dynsconv": section_equiv_dynsconv,
    "equiv_msggate": section_equiv_msggate,
    "iso_dynsconv": section_iso_dynsconv,
    "iso_msggate": section_iso_msggate,
    "e2e_d512_d4": lambda: run_e2e_factorial(
        "D512_V128k_d4", "D512", 128256, "d4", anchor_mode="d3", do_score_fwd=True
    ),
    "e2e_d512_d6": lambda: run_e2e_factorial(
        "D512_V128k_d6", "D512", 128256, "d6", anchor_mode="d4", do_score_fwd=True, do_prof=True
    ),
    "e2e_d1024_v32k_d4": lambda: run_e2e_factorial(
        "D1024_V32k_d4", "D1024", 32768, "d4", anchor_mode="d3", do_score_fwd=True, do_prof=True
    ),
    "e2e_d1024_v32k_d6": lambda: run_e2e_factorial(
        "D1024_V32k_d6", "D1024", 32768, "d6", anchor_mode="d4", do_score_fwd=True, do_prof=True
    ),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", required=True, choices=sorted(SECTIONS.keys()))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    res = SECTIONS[args.section]()
    res["section"] = args.section
    res["elapsed_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    for ln in res["summary"]:
        print(ln, flush=True)


if __name__ == "__main__":
    main()
