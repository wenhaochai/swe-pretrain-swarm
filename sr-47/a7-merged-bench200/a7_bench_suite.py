"""Area A7 Unified 3-Mode (`stock_gd_g1` vs `cand_a7_p1` vs `cand_a7_merged`, `#90c1a4b`)
Multi-Shape 8xH100 200-Step Parity, Timing & Isolated Area-A7 Microbench Suite.

Executes inside a single `nanotb` 8xH100 run (`budget.json: {"seconds": 9000, "smoke": false}`):
  1. GPU FP32 & BF16 forward/backward unit-test verification across all 4 ladder widths (`D = 512, 768, 1024, 2048`)
     plus `torch.inference_mode()` safety across ALL THREE parts (`test_a7_fp32.py`, `test_a7_part3_fp32.py`,
     `test_a7_merged_e2e.py`).
  2. Isolated 8-GPU DDP Full-Area-A7 microbenchmark (`LEX.embed` fwd+bwd + `LEX.fold_surface_rows_` +
     `StepMTPPrepWorkspace` + `MTPForkGather` + `head2`/`head3` + `FusedDenseBF16CE` + `TF-MTP-{2,3}` CE +
     `FusedMTPAdamW`), comparing `stock_gd_g1` vs `cand_a7_p1` (Part 1 Gen-12c) vs `cand_a7_merged` (3-Way Merged:
     Part 1 Gen-12c + Part 2 Gen-2 + Part 3 SM90 NVRTC) across all 4 ladder shapes (`130m`, `300m`, `520m`, `1_2b`).
  3. Co-located 8-GPU DDP 200-step `seed=0` benchmark (`stock_gd_g1` vs `cand_a7_p1` vs `cand_a7_merged`) across
     `130m -> 520m -> 1_2b -> 300m`:
       - Exact step-1 `|dLoss|`, 200-step `max |dLoss|`, `final |dLoss|` for BOTH `Part 1` and `3-Way Merged`,
       - Post-20-warmup `med_step_ms_post20` (`all_reduce(MAX)` across 8 ranks), `p10`, `p90`, `mean`,
       - Peak `max_memory_allocated` & `max_memory_reserved` (`MAX` across 8 ranks),
       - `ShardedInklingMuonH` + `FusedMTPAdamW` 8-GPU DDP live-vs-resumed step-201 exactness check,
       - Spec 8.2 `130m` checkpoint export to `args.out` so Dev judge scoring (`roundtrip`, `offsets`, `causal`,
         `stateless`) runs under `torch.inference_mode()`.
"""
from __future__ import annotations

import copy
import gc
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanotb import clock
import cuda_kernels as CK
import cuda_kernels_stock as CK_STOCK
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import lexical_stock as LEX_STOCK
import model as M
import mtp_kernels as MK
import optim_zero1 as OZ
import test_a7_fp32 as T_A7
import test_a7_merged_e2e as T_A7_MRG
import test_a7_part3_fp32 as T_A7_P3


LADDER_SHAPES: dict[str, dict] = {
    "130m": dict(
        layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64,
        batch=16, micro=2, act_ckpt=0, qk_l2_clip=16.0, est_3mode_s=200.0,
    ),
    "300m": dict(
        layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64,
        batch=16, micro=2, act_ckpt=0, qk_l2_clip=16.0, est_3mode_s=280.0,
    ),
    "520m": dict(
        layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64,
        batch=32, micro=1, act_ckpt=0, qk_l2_clip=16.0, est_3mode_s=1260.0,
    ),
    "1_2b": dict(
        layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128,
        batch=32, micro=1, act_ckpt=1, qk_l2_clip=16.0, est_3mode_s=2650.0,
    ),
}

DEFAULT_SHAPE_ORDER = ("130m", "520m", "1_2b", "300m")


def _cpu_clone_tree(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _cpu_clone_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_clone_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_clone_tree(v) for v in obj)
    return copy.deepcopy(obj)


def _set_lex_impl(use_cand: bool) -> None:
    impl = LEX if use_cand else LEX_STOCK
    M.LEX = impl
    OZ.LEX = impl
    CK.LEX = impl
    CK_STOCK.LEX = LEX_STOCK


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def _rank0_checked(rank: int, world: int, fn, tag: str = "rank0"):
    """Runs `fn()` on rank 0; if rank 0 raises, prints traceback and broadcasts error so all ranks fail together."""
    res = None
    err_msg = None
    if rank == 0:
        try:
            res = fn()
        except BaseException:
            import traceback
            err_msg = f"[{tag}] rank-0 exception:\n{traceback.format_exc()}"
            print(err_msg, flush=True)
    if world > 1 and dist.is_initialized():
        box = [err_msg, res]
        dist.broadcast_object_list(box, src=0)
        err_msg, res = box[0], box[1]
    if err_msg is not None:
        raise RuntimeError(err_msg)
    return res


def _max_over_ranks_f64(vals: list[float], device: torch.device, world: int) -> list[float]:
    if not vals:
        return []
    t = torch.tensor(vals, dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.cpu().tolist()


def _max_scalar_over_ranks(val: float, device: torch.device, world: int) -> float:
    t = torch.tensor([float(val)], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def _summarize_ms(post_warmup_ms: list[float]) -> dict:
    if not post_warmup_ms:
        return {"med_ms": 0.0, "mean_ms": 0.0, "p10_ms": 0.0, "p90_ms": 0.0, "n": 0}
    arr = np.asarray(post_warmup_ms, dtype=np.float64)
    return {
        "med_ms": round(float(np.median(arr)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p10_ms": round(float(np.percentile(arr, 10)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "n": int(arr.size),
    }


def run_full_a7_microbench(
    shapes: list[str],
    vocab: int,
    eos_id: int,
    phi_arr: np.ndarray,
    surf_rows_all: torch.Tensor,
    ToolCallMTPAdapterCls,
    device: torch.device,
    rank: int,
    world: int,
    warmup: int = 8,
    iters: int = 25,
    T_override: int = 32768,
) -> dict[str, dict]:
    """Isolated 8-GPU DDP Area-A7 microbenchmark (`stock_gd_g1` vs `cand_a7_p1` vs `cand_a7_merged`)."""
    out: dict[str, dict] = {}
    T = int(T_override)
    mtp_cap = min(3072, max(16, T // 2))
    act_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    w_lut_9 = [0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42]
    w_lut_t = torch.tensor(w_lut_9, dtype=torch.float32, device=device)

    for sname in shapes:
        sc = LADDER_SHAPES[sname]
        D = int(sc["hidden"])
        B = max(world, int(sc["batch"]))
        micro = min(B // world, int(sc["micro"]))
        bl = B // world
        n_micro = max(1, bl // micro)
        N_micro = micro * T
        k_mtp = max(8, min(mtp_cap // n_micro, max(8, N_micro - 2)))
        head_per_rank = (vocab + world - 1) // world

        if device.type == "cuda":
            CK.get_dense_bf16_ce_kernel(vocab)
            CK_STOCK.get_dense_bf16_ce_kernel(vocab)
            MK.get_mtp_kernels()

        gen = torch.Generator(device="cpu").manual_seed(9000 + D + rank)
        ids_bl = torch.randint(4, vocab, (bl, T), generator=gen, dtype=torch.long).to(device)
        ids_bl[:, T // 2] = eos_id
        cats_bl = torch.randint(0, 9, (bl, T), generator=gen, dtype=torch.uint8).to(device)

        emb_w = (torch.randn((vocab, D), generator=gen, dtype=torch.float32) * 0.02).to(device)
        LEX.zero_non_owner_(emb_w, surf_rows_all)
        emb_w.requires_grad_(True)
        emb_grad_buf = torch.zeros_like(emb_w)
        emb_w.grad = emb_grad_buf

        W_act = (torch.randn((vocab, D), generator=gen, dtype=torch.float32) * 0.02).to(
            device=device, dtype=act_dt
        )
        g_head_sh = torch.zeros((head_per_rank, D), dtype=torch.float32, device=device)
        h_trunk = [
            (torch.randn((N_micro, D), generator=gen, dtype=torch.float32) * 0.5).to(
                device=device, dtype=act_dt
            )
            for _ in range(n_micro)
        ]

        mtp_mod = ToolCallMTPAdapterCls(D, eps=1e-6).to(device)
        mtp_mod.init_weights(seed=42)
        mtp_params = list(mtp_mod.parameters())
        mtp_flat_buf = torch.zeros(sum(p.numel() for p in mtp_params), dtype=torch.float32, device=device)
        mtp_flat_views = []
        off_m = 0
        for p in mtp_params:
            nm = p.numel()
            fv = mtp_flat_buf[off_m : off_m + nm].view_as(p)
            mtp_flat_views.append(fv)
            p.grad = fv
            off_m += nm
        mtp_opt = torch.optim.AdamW(
            mtp_params, lr=1e-3, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=(device.type == "cuda")
        )

        def _prep_eager():
            micro_in = []
            wt = torch.zeros((), dtype=torch.float32, device=device)
            w2t = torch.zeros((), dtype=torch.float32, device=device)
            w3t = torch.zeros((), dtype=torch.float32, device=device)
            for m_i in range(n_micro):
                ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
                cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
                _ = M.doc_boundaries(ids_2d, eos_id=eos_id)
                tgt_2d = torch.roll(ids_2d, -1, dims=1)
                cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
                boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)
                boundary[:, -1] = True
                valid = (~boundary).reshape(-1)
                vf = valid.float()
                ids_1d = ids_2d.reshape(-1)
                tgt_1d = tgt_2d.reshape(-1)
                cat_idx = cat_tgt_2d.reshape(-1).long()
                w_m = w_lut_t.index_select(0, cat_idx) * vf
                am_m = ((cat_idx == 6) | (cat_idx == 7)).float() * vf
                wt = wt + w_m.sum()
                conj_m = torch.where(conj_cat_lut.index_select(0, cat_idx) & valid, phi_lut_gpu.index_select(0, tgt_1d), -1)
                valid2 = valid[:-1] & valid[1:]
                w2_c = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.float()
                _, idx2 = torch.topk(w2_c + torch.rand_like(w2_c) * (1e-4 * (w2_c > 0.0).float()), k=k_mtp, largest=True, sorted=False)
                w2_s = w2_c.index_select(0, idx2)
                w2t = w2t + w2_s.sum()
                valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                w3_c = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.float()
                _, idx3 = torch.topk(w3_c + torch.rand_like(w3_c) * (1e-4 * (w3_c > 0.0).float()), k=k_mtp, largest=True, sorted=False)
                w3_s = w3_c.index_select(0, idx3)
                w3t = w3t + w3_s.sum()
                micro_in.append((ids_1d, tgt_1d, w_m, am_m, conj_m, idx2, w2_s, idx3, w3_s))
            w_stats = torch.stack([wt, w2t, w3t])
            w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None
            return micro_in, w_stats, w_work

        def _time_fn(fn):
            for _ in range(warmup):
                fn()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if world > 1 and dist.is_initialized():
                dist.barrier()
            ts = []
            for _ in range(iters):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                fn()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ts.append((time.perf_counter() - t0) * 1000.0)
            return ts

        # --- 1) Stock Area A7 (`lexical_stock` + `cuda_kernels_stock` + eager MTP) ---
        _set_lex_impl(False)
        mtp_mod.head2._use_fused = False
        mtp_mod.head3._use_fused = False
        _cleanup_cuda(device)
        mem_base_s = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        ws_s = CK_STOCK.DenseBF16CEWorkspace(
            chunk=min(16384, N_micro), vocab=vocab, hidden=D, device=device, world=world, surf_rows=surf_rows_all
        )
        mtp_ws_s = CK_STOCK.DenseBF16CEWorkspace(
            chunk=min(16384, k_mtp), vocab=vocab, hidden=D, device=device, world=1, alloc_wgrad=False
        )
        gW_acc_s = torch.zeros_like(ws_s.gW_fp32_pad) if n_micro > 1 else None
        args_out_s = [torch.zeros((), dtype=torch.float32, device=device) for _ in range(2)]
        zero_am_s = torch.zeros(k_mtp, dtype=torch.float32, device=device)
        hw_s: list = []

        def _step_stock_a7():
            hw_s.clear()
            emb_grad_buf.zero_()
            emb_w.grad = emb_grad_buf
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                p.grad = fv
            if gW_acc_s is not None:
                gW_acc_s.zero_()

            micro_in, w_stats, w_work = _prep_eager()
            W_det = W_act.detach()
            emb_det = LEX_STOCK.compose_vocab(emb_w.detach(), surf_rows_all)

            for m_i, (ids_1d, tgt_1d, w_m, am_m, conj_m, idx2, w2_s, idx3, w3_s) in enumerate(micro_in):
                is_last = (m_i == n_micro - 1)
                e_tok = LEX_STOCK.embed(ids_1d, emb_w, surf_rows_all).to(act_dt)
                hm = h_trunk[m_i] + e_tok
                if n_micro == 1:
                    lm = CK_STOCK.FusedDenseBF16CE.apply(
                        hm, W_act, tgt_1d, w_m, am_m, w_stats[0], w_work, 1.0, ws_s, g_head_sh, hw_s, args_out_s,
                        conj_m, 0.10, True, 0.0,
                    )
                else:
                    lm = CK_STOCK.FusedDenseBF16CE.apply(
                        hm, W_act, tgt_1d, w_m, am_m, w_stats[0], (w_work if m_i == 0 else None), 1.0, ws_s, None, None, args_out_s,
                        conj_m, 0.10, True, 0.0,
                    )
                    gW_acc_s.add_(ws_s.gW_fp32_pad)
                    if is_last:
                        if world > 1 and dist.get_backend() != "gloo":
                            hw_s.append(dist.reduce_scatter_tensor(g_head_sh, gW_acc_s, op=dist.ReduceOp.AVG, async_op=True))
                        elif world > 1:
                            hw_s.append(dist.all_reduce(gW_acc_s, op=dist.ReduceOp.AVG, async_op=True))
                z2 = mtp_mod.head2(hm.index_select(0, idx2), emb_det.index_select(0, tgt_1d.index_select(0, idx2)))
                l2 = CK_STOCK.FusedDenseBF16CE.apply(
                    z2, W_det, tgt_1d.index_select(0, idx2 + 1), w2_s, zero_am_s, w_stats[1], None, 8.0, mtp_ws_s,
                    None, None, None, None, 0.0, False, 0.0,
                )
                z3 = mtp_mod.head3(
                    hm.index_select(0, idx3),
                    emb_det.index_select(0, tgt_1d.index_select(0, idx3)),
                    emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1)),
                )
                l3 = CK_STOCK.FusedDenseBF16CE.apply(
                    z3, W_det, tgt_1d.index_select(0, idx3 + 2), w3_s, zero_am_s, w_stats[2], None, 8.0, mtp_ws_s,
                    None, None, None, None, 0.0, False, 0.0,
                )
                (lm + 0.12 * l2 + 0.06 * l3).backward()

            mtp_w = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None
            for w in hw_s:
                w.wait()
            LEX_STOCK.fold_surface_rows_(W_act, surf_rows_all)
            if mtp_w is not None:
                mtp_w.wait()
            mtp_norm = mtp_flat_buf.norm()
            mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
            mtp_opt.step()

        t_stock = _time_fn(_step_stock_a7)
        stock_ws_mib = ((torch.cuda.max_memory_allocated(device) - mem_base_s) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
        del ws_s, mtp_ws_s, gW_acc_s, args_out_s, zero_am_s, hw_s
        _cleanup_cuda(device)

        # --- 2) Candidate Part 1 Alone (`cand_a7_p1`: Gen-12c SM90 CE/wgrad + batched MTP CE + `unit_grad_out`) ---
        _set_lex_impl(False)
        mtp_mod.head2._use_fused = False
        mtp_mod.head3._use_fused = False
        _cleanup_cuda(device)
        mem_base_p1 = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        ws_p1 = CK.DenseBF16CEWorkspace(
            chunk=min(32768, N_micro), vocab=vocab, hidden=D, device=device, world=world, surf_rows=surf_rows_all
        )
        mtp_ws_p1 = CK.DenseBF16CEWorkspace(
            chunk=2 * k_mtp, vocab=vocab, hidden=D, device=device, world=1, alloc_wgrad=False, alloc_z_cat=True
        )
        hw_p1: list = []

        def _step_p1_a7():
            hw_p1.clear()
            emb_grad_buf.zero_()
            emb_w.grad = emb_grad_buf
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                p.grad = fv
            ws_p1.reset_step_stats()

            micro_in, w_stats, w_work = _prep_eager()
            W_det = W_act.detach()
            emb_det = LEX_STOCK.compose_vocab(emb_w.detach(), surf_rows_all)

            for m_i, (ids_1d, tgt_1d, w_m, am_m, conj_m, idx2, w2_s, idx3, w3_s) in enumerate(micro_in):
                is_last = (m_i == n_micro - 1)
                e_tok = LEX_STOCK.embed(ids_1d, emb_w, surf_rows_all).to(act_dt)
                hm = h_trunk[m_i] + e_tok
                lm = CK.FusedDenseBF16CE.apply(
                    hm, W_act, tgt_1d, w_m, am_m,
                    w_stats, (w_work if m_i == 0 else None), 1.0, ws_p1,
                    (g_head_sh if is_last else None), (hw_p1 if is_last else None), None,
                    conj_m, 0.10, True, 0.0, (m_i > 0), is_last, True, 0, True,
                )
                z2 = mtp_mod.head2(hm.index_select(0, idx2), emb_det.index_select(0, tgt_1d.index_select(0, idx2)))
                z3 = mtp_mod.head3(
                    hm.index_select(0, idx3),
                    emb_det.index_select(0, tgt_1d.index_select(0, idx3)),
                    emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1)),
                )
                l_mtp = CK.FusedBatchedMTPDenseBF16CE.apply(
                    z2, z3, W_det,
                    tgt_1d.index_select(0, idx2 + 1),
                    tgt_1d.index_select(0, idx3 + 2),
                    w2_s, w3_s, w_stats, 0.12, 0.06, 8.0, mtp_ws_p1, True, True,
                )
                (lm + l_mtp).backward()

            _, _, _ = ws_p1.read_step_stats()
            mtp_w = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None
            for w in hw_p1:
                w.wait()
            LEX_STOCK.fold_surface_rows_(W_act, surf_rows_all)
            if mtp_w is not None:
                mtp_w.wait()
            mtp_norm = mtp_flat_buf.norm()
            mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
            mtp_opt.step()

        t_p1 = _time_fn(_step_p1_a7)
        p1_ws_mib = ((torch.cuda.max_memory_allocated(device) - mem_base_p1) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
        del ws_p1, mtp_ws_p1, hw_p1
        _cleanup_cuda(device)

        # --- 3) Candidate Unified 3-Way Area A7 (`Part 1 Gen-12c + Part 2 Gen-2 + Part 3 SM90 NVRTC`) ---
        _set_lex_impl(True)
        mtp_mod.head2._use_fused = True
        mtp_mod.head3._use_fused = True
        fused_mtp_opt = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, mtp_opt)
        prep_ws = MK.StepMTPPrepWorkspace(
            n_micro=n_micro, micro=micro, seq_len=T, mtp_cap_micro=k_mtp,
            phi_lut_gpu=phi_lut_gpu, conj_cat_lut=conj_cat_lut, mtp_cat_lut=mtp_cat_lut,
            eos_id=eos_id, device=device,
        )
        _cleanup_cuda(device)
        mem_base_c = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        ws_c = CK.DenseBF16CEWorkspace(
            chunk=min(32768, N_micro), vocab=vocab, hidden=D, device=device, world=world, surf_rows=surf_rows_all
        )
        mtp_ws_c = CK.DenseBF16CEWorkspace(
            chunk=2 * k_mtp, vocab=vocab, hidden=D, device=device, world=1, alloc_wgrad=False, alloc_z_cat=True
        )
        hw_c: list = []

        def _step_cand_a7():
            hw_c.clear()
            emb_grad_buf.zero_()
            emb_w.grad = emb_grad_buf
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                p.grad = fv
            ws_c.reset_step_stats()

            micro_in, w_stats = prep_ws.run_prep(
                ids_bl, cats_bl, w_lut_9, 0.10, 0.12, 0.06, M.doc_boundaries, defer_doc_sync=True
            )
            w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None
            W_det = W_act.detach()
            emb_det_raw = emb_w.detach()
            t0_ids = micro_in[0][13]
            emb_stride_step = int(t0_ids.numel())
            if t0_ids.data_ptr() == prep_ws.tok_emb_ids_all.data_ptr():
                tok_ids_step = prep_ws.tok_emb_ids_all.view(-1)[: n_micro * emb_stride_step]
            else:
                tok_ids_step = torch.cat([mi[13] for mi in micro_in], dim=0)
            e_step_all = LEX.embed(tok_ids_step, emb_det_raw, surf_rows_all)

            LEX.begin_step_embed_grad(emb_w, surf_rows_all)
            try:
                micro_in = prep_ws.resolve_doc_slices(micro_in)
                for m_i, (
                    ids_1d, _cu, _mx, tgt_1d, w_m, am_m, conj_m,
                    idx2, w2_s, t2_pre, idx3, w3_s, t3_pre, _tok_ids_m,
                ) in enumerate(micro_in):
                    is_last = (m_i == n_micro - 1)
                    e_tok = LEX.embed(ids_1d, emb_w, surf_rows_all).to(act_dt)
                    hm = h_trunk[m_i] + e_tok
                    h_for_ce, h2_in, h3_in = MK.MTPForkGather.apply(hm, idx2, idx3, True)
                    lm = CK.FusedDenseBF16CE.apply(
                        h_for_ce, W_act, tgt_1d, w_m, am_m,
                        w_stats, (w_work if m_i == 0 else None), 1.0, ws_c,
                        (g_head_sh if is_last else None), (hw_c if is_last else None), None,
                        conj_m, 0.10, True, 0.0, (m_i > 0), is_last, True, 0, True,
                    )
                    e_all = e_step_all[m_i * emb_stride_step : (m_i + 1) * emb_stride_step]
                    m2, m3 = idx2.numel(), idx3.numel()
                    z2, z3 = MK.horizon_heads_dual_forward(
                        mtp_mod, h2_in, h3_in, e_all[:m2], e_all[m2 : m2 + m3], e_all[m2 + m3 : m2 + 2 * m3]
                    )
                    l_mtp = CK.FusedBatchedMTPDenseBF16CE.apply(
                        z2, z3, W_det, t2_pre, t3_pre, w2_s, w3_s, w_stats,
                        0.12, 0.06, 8.0, mtp_ws_c, True, True,
                    )
                    (lm + l_mtp).backward()
            finally:
                LEX.finish_step_embed_grad()

            _, _, _ = ws_c.read_step_stats()
            mtp_w = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None
            for w in hw_c:
                w.wait()
            LEX.fold_surface_rows_(W_act, surf_rows_all)
            if mtp_w is not None:
                mtp_w.wait()
            fused_mtp_opt.clip_and_step(1e-3)

        t_cand = _time_fn(_step_cand_a7)
        cand_ws_mib = ((torch.cuda.max_memory_allocated(device) - mem_base_c) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
        del ws_c, mtp_ws_c, prep_ws, fused_mtp_opt, hw_c, ids_bl, cats_bl, emb_w, emb_grad_buf, W_act, g_head_sh, h_trunk, mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views
        _cleanup_cuda(device)

        s_stat = _summarize_ms(_max_over_ranks_f64(t_stock, device, world))
        p1_stat = _summarize_ms(_max_over_ranks_f64(t_p1, device, world))
        c_stat = _summarize_ms(_max_over_ranks_f64(t_cand, device, world))
        rec = {
            "shape": sname,
            "stock_a7_med_ms": s_stat["med_ms"],
            "p1_a7_med_ms": p1_stat["med_ms"],
            "merged_a7_med_ms": c_stat["med_ms"],
            "delta_p1_ms": round(s_stat["med_ms"] - p1_stat["med_ms"], 3),
            "delta_merged_ms": round(s_stat["med_ms"] - c_stat["med_ms"], 3),
            "p1_a7_speedup_x": round(s_stat["med_ms"] / max(1e-6, p1_stat["med_ms"]), 4),
            "merged_a7_speedup_x": round(s_stat["med_ms"] / max(1e-6, c_stat["med_ms"]), 4),
            "stock_ws_peak_mib": round(_max_scalar_over_ranks(stock_ws_mib, device, world), 1),
            "p1_ws_peak_mib": round(_max_scalar_over_ranks(p1_ws_mib, device, world), 1),
            "merged_ws_peak_mib": round(_max_scalar_over_ranks(cand_ws_mib, device, world), 1),
        }
        out[sname] = rec
        if rank == 0:
            print("A7_FULL_ISOLATED_BENCH", json.dumps(rec), flush=True)

    return out


def _run_single_mode_200(
    *,
    shape_name: str,
    mode: str,
    n_steps: int,
    base_args,
    ctok,
    ctok_path: str,
    stream,
    phi_arr: np.ndarray,
    canon_lut: np.ndarray,
    sconv_bwd_choice: dict,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    t_proc0: float,
    save_ckpt_to_out: bool,
    verify_resume: bool,
    ToolCallMTPAdapterCls,
    build_model_config_fn,
    InklingLoaderCls,
    step_wsd_schedule_fn,
    compute_aux_schedules_fn,
    save_submission_checkpoint_fn,
) -> dict:
    """Runs `n_steps` of exact `seed=0` training in `stock_gd_g1`, `cand_a7_p1`, or `cand_a7_merged` mode."""
    assert mode in ("stock_gd_g1", "cand_a7_p1", "cand_a7_merged")
    use_p1 = mode in ("cand_a7_p1", "cand_a7_merged")
    use_p2_p3 = (mode == "cand_a7_merged")
    _set_lex_impl(use_p2_p3)
    lex_cur = LEX if use_p2_p3 else LEX_STOCK
    sc = LADDER_SHAPES[shape_name]

    s_args = copy.copy(base_args)
    s_args.layers = int(sc["layers"])
    s_args.hidden = int(sc["hidden"])
    s_args.inter = int(sc["inter"])
    s_args.heads = int(sc["heads"])
    s_args.kv_heads = int(sc["kv_heads"])
    s_args.head_dim = int(sc["head_dim"])
    s_args.batch = int(sc["batch"])
    s_args.micro = int(sc["micro"])
    s_args.act_ckpt = int(sc["act_ckpt"])
    s_args.qk_l2_clip = float(sc["qk_l2_clip"])

    T = int(s_args.seq_len)
    B = max(world, int(s_args.batch))
    if B % world != 0:
        B = ((B + world - 1) // world) * world
    bl = B // world
    micro = min(bl, max(1, int(s_args.micro)))
    while bl % micro != 0 and micro > 1:
        micro -= 1
    n_micro = bl // micro
    N_micro = micro * T
    eos_id = int(ctok.eos_id)

    kernel_set = M.configure_kernel_set(s_args.kernel_set, size=shape_name)
    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set == "gd_joint_opt")
    inkling_static_sconv.BWD_IMPL.clear()
    inkling_static_sconv.BWD_IMPL.update(sconv_bwd_choice)

    _cleanup_cuda(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    total_steps = max(1, stream.n // B)
    mcfg = build_model_config_fn(s_args, ctok)
    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(s_args.seed)

    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        ctok.bos_id,
        ctok.eos_id,
    )
    surf_rows_all = lex_cur.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)
    model.surface_rows = surf_rows_all
    lex_cur.zero_non_owner_(model.embed.weight.data, surf_rows_all)
    model.head_surface_rows = surf_rows_all
    lex_cur.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(s_args.lr_mult) * sde_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    warmup_steps = min(200, max(1, total_steps // 100))
    mom_warm = min(200, max(2, total_steps // 20))

    opt = OZ.ShardedInklingMuonH(
        model,
        rank=rank,
        world=world,
        horizon_b2=True,
        mom_warm_steps=mom_warm,
        emb_wd=0.04,
        muon_wd=0.0,
        head_wd=0.0,
        head_row_eq=0.15,
    )
    if s_args.compile and device.type == "cuda":
        opt.warmup_compiled_helpers()

    mtp_cap_micro = max(8, min(int(s_args.mtp_cap) // n_micro, max(8, N_micro - 2)))
    mtp_mod = ToolCallMTPAdapterCls(mcfg["hidden"], eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(s_args.seed)
    mtp_mod.head2._use_fused = use_p2_p3
    mtp_mod.head3._use_fused = use_p2_p3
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
            mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
            fused=(device.type == "cuda"),
        )

    mtp_opt = _make_mtp_opt()
    fused_mtp_opt = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, mtp_opt) if use_p2_p3 else None

    w_tc_shell = 0.36
    w_reply = 0.28
    anneal_min = 0.15
    w_dead_np = np.array([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    w_ctx_np = np.array([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=np.float32)
    w_src_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=np.float32)
    w_synth_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    w_copy_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    w_dead_lut = torch.from_numpy(w_dead_np).to(device=device)
    w_ctx_lut = torch.from_numpy(w_ctx_np).to(device=device)
    w_src_lut = torch.from_numpy(w_src_np).to(device=device)
    w_synth_lut = torch.from_numpy(w_synth_np).to(device=device)
    w_copy_lut = torch.from_numpy(w_copy_np).to(device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

    if use_p1:
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=min(32768, N_micro), vocab=ctok.vocab_size, hidden=mcfg["hidden"],
            device=device, world=world, surf_rows=model.head_surface_rows,
        )
        mtp_ws = CK.DenseBF16CEWorkspace(
            chunk=2 * mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"],
            device=device, world=1, alloc_wgrad=False, alloc_z_cat=True,
        )
        gW_acc = None
        args_stats_out = None
        mtp_zero_amask = None
    else:
        ce_ws = CK_STOCK.DenseBF16CEWorkspace(
            chunk=min(16384, N_micro), vocab=ctok.vocab_size, hidden=mcfg["hidden"],
            device=device, world=world, surf_rows=model.head_surface_rows,
        )
        mtp_ws = CK_STOCK.DenseBF16CEWorkspace(
            chunk=min(16384, mtp_cap_micro), vocab=ctok.vocab_size, hidden=mcfg["hidden"],
            device=device, world=1, alloc_wgrad=False,
        )
        gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]
        mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)

    mtp_prep_ws = (
        MK.StepMTPPrepWorkspace(
            n_micro=n_micro, micro=micro, seq_len=T, mtp_cap_micro=mtp_cap_micro,
            phi_lut_gpu=phi_lut_gpu, conj_cat_lut=conj_cat_lut, mtp_cat_lut=mtp_cat_lut,
            eos_id=eos_id, device=device,
        )
        if use_p2_p3
        else None
    )

    head_works: list = []

    def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
        t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_schedule_fn(
            step_1idx=step_1idx,
            total_steps=total_steps,
            peak_lr=peak_lr,
            warmup_steps=warmup_steps,
            anneal_min=anneal_min,
        )
        if zero_lr:
            lr_cur = 0.0
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_schedules_fn(
            t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
        )
        mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)

        if use_p2_p3:
            w_lut_9_np = (
                np.float32(af_dead) * w_dead_np
                + np.float32(af_cur) * w_ctx_np
                + np.float32(af_src) * w_src_np
                + np.float32(w6_cur) * w_synth_np
                + np.float32(w7_cur) * w_copy_np
            )
            micro_inputs, w_stats = mtp_prep_ws.run_prep(
                ids_bl, cats_bl, w_lut_9_np.tolist(),
                beta_conj_cur, lam2_cur, lam3_cur, M.doc_boundaries, defer_doc_sync=True,
            )
            w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None

            opt.zero_grads()
            if mtp_active:
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        p.grad = fv
            head_works.clear()
            ce_ws.reset_step_stats()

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

            LEX.begin_step_embed_grad(model.embed.weight, model.surface_rows)
            try:
                micro_inputs = mtp_prep_ws.resolve_doc_slices(micro_inputs)
                for m_i, (
                    ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m,
                    idx2, w2_sel, tgt2_pre, idx3, w3_sel, tgt3_pre, tok_ids_m,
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

                    loss_m = CK.FusedDenseBF16CE.apply(
                        h_for_ce, opt.head_act, tgt_1d, w_m, a_mask_m,
                        w_stats, (w_work if m_i == 0 else None), 1.0, ce_ws,
                        (opt.g_head_sh if is_last else None),
                        (head_works if is_last else None),
                        None,
                        conj_m, beta_conj_cur, True, 0.0,
                        (m_i > 0), is_last, True, 0, True,
                    )
                    tot_m = loss_m
                    if do_m2 or do_m3:
                        e_all = (
                            e_step_all[m_i * emb_stride_step : (m_i + 1) * emb_stride_step]
                            if e_step_all is not None
                            else None
                        )
                        m2 = idx2.numel() if do_m2 else 0
                        m3 = idx3.numel() if do_m3 else 0
                        if do_m2 and do_m3:
                            z2, z3 = MK.horizon_heads_dual_forward(
                                mtp_mod,
                                h2_in,
                                h3_in,
                                e_all[:m2],
                                e_all[m2 : m2 + m3],
                                e_all[m2 + m3 : m2 + 2 * m3],
                            )
                            loss_mtp = CK.FusedBatchedMTPDenseBF16CE.apply(
                                z2, z3, W_det, tgt2_pre, tgt3_pre, w2_sel, w3_sel, w_stats,
                                lam2_cur, lam3_cur, 8.0, mtp_ws, True, True,
                            )
                            tot_m = tot_m + loss_mtp
                        else:
                            if do_m2:
                                z2 = mtp_mod.head2(h2_in, e_all[:m2])
                                loss2 = CK.FusedDenseBF16CE.apply(
                                    z2, W_det, tgt2_pre, w2_sel, None,
                                    w_stats, None, 8.0, mtp_ws, None, None, None,
                                    None, 0.0, False, 0.0, False, False, True, 1,
                                )
                                tot_m = tot_m + lam2_cur * loss2
                            if do_m3:
                                z3 = mtp_mod.head3(h3_in, e_all[m2 : m2 + m3], e_all[m2 + m3 : m2 + 2 * m3])
                                loss3 = CK.FusedDenseBF16CE.apply(
                                    z3, W_det, tgt3_pre, w3_sel, None,
                                    w_stats, None, 8.0, mtp_ws, None, None, None,
                                    None, 0.0, False, 0.0, False, False, True, 2,
                                )
                                tot_m = tot_m + lam3_cur * loss3
                    tot_m.backward()
            finally:
                LEX.finish_step_embed_grad()
            loss_step, args_nll_sum, args_cnt_sum = ce_ws.read_step_stats()
            gW_src_for_gloo = ce_ws.gW_fp32_pad
        else:
            w_lut_cur = (
                af_dead * w_dead_lut
                + af_cur * w_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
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
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
            head_works.clear()

            W_det = opt.head_act.detach() if mtp_active else None
            emb_det = None
            if mtp_active:
                emb_det = model.embed.weight.detach()
                if model.surface_rows is not None and model.surface_rows.numel() > 0:
                    emb_det = LEX_STOCK.compose_vocab(emb_det, model.surface_rows)

            if use_p1:
                ce_ws.reset_step_stats()
                for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
                    is_last = (m_i == n_micro - 1)
                    h = model.hidden(ids_1d, cu, mx)
                    if head_drop_cur > 0.0 and model.training:
                        h = F.dropout(h, p=head_drop_cur, training=True)

                    loss_m = CK.FusedDenseBF16CE.apply(
                        h, opt.head_act, tgt_1d, w_m, a_mask_m,
                        w_stats, (w_work if m_i == 0 else None), 1.0, ce_ws,
                        (opt.g_head_sh if is_last else None),
                        (head_works if is_last else None),
                        None,
                        conj_m, beta_conj_cur, True, 0.0,
                        (m_i > 0), is_last, True, 0, True,
                    )
                    tot_m = loss_m
                    if mtp_active:
                        has_2 = (lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0)
                        has_3 = (lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0)
                        if has_2 and has_3:
                            h2_in = h.index_select(0, idx2)
                            e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                            z2 = mtp_mod.head2(h2_in, e1_2)
                            tgt2 = tgt_1d.index_select(0, idx2 + 1)

                            h3_in = h.index_select(0, idx3)
                            e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                            e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                            z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                            tgt3 = tgt_1d.index_select(0, idx3 + 2)

                            loss_mtp = CK.FusedBatchedMTPDenseBF16CE.apply(
                                z2, z3, W_det, tgt2, tgt3, w2_sel, w3_sel, w_stats,
                                lam2_cur, lam3_cur, 8.0, mtp_ws, True, True,
                            )
                            tot_m = tot_m + loss_mtp
                        else:
                            if has_2:
                                h2_in = h.index_select(0, idx2)
                                e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                                z2 = mtp_mod.head2(h2_in, e1_2)
                                tgt2 = tgt_1d.index_select(0, idx2 + 1)
                                loss2 = CK.FusedDenseBF16CE.apply(
                                    z2, W_det, tgt2, w2_sel, None,
                                    w_stats, None, 8.0, mtp_ws, None, None, None,
                                    None, 0.0, False, 0.0, False, False, True, 1,
                                )
                                tot_m = tot_m + lam2_cur * loss2
                            if has_3:
                                h3_in = h.index_select(0, idx3)
                                e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                                e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                                z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                                tgt3 = tgt_1d.index_select(0, idx3 + 2)
                                loss3 = CK.FusedDenseBF16CE.apply(
                                    z3, W_det, tgt3, w3_sel, None,
                                    w_stats, None, 8.0, mtp_ws, None, None, None,
                                    None, 0.0, False, 0.0, False, False, True, 2,
                                )
                                tot_m = tot_m + lam3_cur * loss3
                    tot_m.backward()
                loss_step, args_nll_sum, args_cnt_sum = ce_ws.read_step_stats()
                gW_src_for_gloo = ce_ws.gW_fp32_pad
            else:
                if gW_acc is not None:
                    gW_acc.zero_()
                loss_step = torch.zeros((), dtype=torch.float32, device=device)
                args_nll_sum = torch.zeros((), dtype=torch.float32, device=device)
                args_cnt_sum = torch.zeros((), dtype=torch.float32, device=device)
                for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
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

                    args_nll_sum = args_nll_sum + args_stats_out[0]
                    args_cnt_sum = args_cnt_sum + args_stats_out[1]
                    loss_step = loss_step + loss_m.detach()
                    tot_m = loss_m
                    if mtp_active:
                        if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                            m2 = idx2.numel()
                            h2_in = h.index_select(0, idx2)
                            e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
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
                            e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                            e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                            z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                            tgt3 = tgt_1d.index_select(0, idx3 + 2)
                            loss3 = CK_STOCK.FusedDenseBF16CE.apply(
                                z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                                w_stats[2], None, 8.0, mtp_ws, None, None, None,
                                None, 0.0, False, 0.0,
                            )
                            tot_m = tot_m + lam3_cur * loss3
                    tot_m.backward()
                gW_src_for_gloo = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad

        mtp_work = None
        if mtp_active and world > 1:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        st = opt.step(
            lr_cur, adam_lr_cur, gW_src_for_gloo, head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
        )

        if mtp_active:
            if mtp_work is not None:
                mtp_work.wait()
            if lr_cur > 0.0:
                mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                if use_p2_p3:
                    fused_mtp_opt.clip_and_step(mtp_lr)
                else:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                    mtp_opt.step()

        args_nll_out = (
            (args_nll_sum / args_cnt_sum.clamp(min=1.0)).detach()
            if use_p2_p3
            else float((args_nll_sum / args_cnt_sum.clamp(min=1.0)).item())
        )
        return loss_step, args_nll_out, lr_cur / max(1e-12, peak_lr), st

    t_comp0 = time.perf_counter()
    if s_args.compile and device.type == "cuda":
        warm_loader = InklingLoaderCls(stream, B, rank, world, 42 + s_args.seed, start_step=0, pin=True)
        b_ids, b_cats = warm_loader.next(device)
        warm_loader.stop()
        run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
        torch.cuda.synchronize(device)
        del b_ids, b_cats
        model.init_weights(s_args.seed)
        lex_cur.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        lex_cur.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
        if hasattr(model, "mark_weights_dirty"):
            model.mark_weights_dirty()
        mtp_mod.init_weights(s_args.seed)
        mtp_opt = _make_mtp_opt()
        if use_p2_p3:
            fused_mtp_opt = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, mtp_opt)
            mtp_mod.head2._bf16_ver = None
            mtp_mod.head3._bf16_ver = None
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()
    compile_s = round(time.perf_counter() - t_comp0, 2)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    if world > 1 and dist.is_initialized():
        dist.barrier()

    torch.manual_seed(133700 + s_args.seed * 100 + rank)
    np.random.seed(133700 + s_args.seed * 100 + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed(133700 + s_args.seed * 100 + rank)

    loader = InklingLoaderCls(stream, B, rank, world, 42 + s_args.seed, start_step=0, pin=(device.type == "cuda"))
    model.train()
    loss_tensors = []
    step_wall_ms = []
    last_args_nll = 0.0

    for step_idx in range(n_steps):
        ids_bl, cats_bl = loader.next(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_s0 = time.perf_counter()
        clock.start()
        loss_t, args_nll_raw, _, _ = run_step(ids_bl, cats_bl, step_1idx=step_idx + 1, zero_lr=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        _ = clock.stop()
        dt_ms = (time.perf_counter() - t_s0) * 1000.0
        step_wall_ms.append(dt_ms)
        loss_tensors.append(loss_t.detach())

        if (step_idx + 1) in (1, 50, 100, 150, n_steps):
            args_nll = float(args_nll_raw.item()) if isinstance(args_nll_raw, torch.Tensor) else float(args_nll_raw)
            last_args_nll = args_nll
            lv_t = loss_t.detach().float().clone()
            if use_ddp and dist.is_initialized() and world > 1:
                dist.all_reduce(lv_t, op=dist.ReduceOp.AVG)
            lv = float(lv_t.item())
            if not math.isfinite(lv):
                raise RuntimeError(f"non-finite loss in {shape_name}/{mode} at step {step_idx + 1}")
            if rank == 0:
                print(
                    json.dumps(
                        {
                            "bench_shape": shape_name,
                            "mode": mode,
                            "step": step_idx + 1,
                            "loss": round(lv, 6),
                            "args_nll": round(args_nll, 6),
                            "last_step_ms": round(dt_ms, 2),
                            "wall_s": round(time.perf_counter() - t_proc0, 2),
                        }
                    ),
                    flush=True,
                )

    alloc_gib = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
    resv_gib = (torch.cuda.max_memory_reserved(device) / (2 ** 30)) if device.type == "cuda" else 0.0
    peak_alloc_gib = round(_max_scalar_over_ranks(alloc_gib, device, world), 3)
    peak_resv_gib = round(_max_scalar_over_ranks(resv_gib, device, world), 3)

    loss_vec = torch.stack(loss_tensors).float()
    if use_ddp and dist.is_initialized() and world > 1:
        dist.all_reduce(loss_vec, op=dist.ReduceOp.AVG)
    losses_list = [round(float(x), 6) for x in loss_vec.cpu().tolist()]

    warmup_cut = min(20, max(0, len(step_wall_ms) - 1))
    post20_rank_max = _max_over_ranks_f64(step_wall_ms[warmup_cut:], device, world)
    ms_stats = _summarize_ms(post20_rank_max)

    meta_ckpt = None
    if save_ckpt_to_out:
        tok_step = B * T
        meta_ckpt = {
            "variant": "v1_130m",
            "seed": int(s_args.seed),
            "frac": float(s_args.frac),
            "step": int(n_steps),
            "total_steps": int(total_steps),
            "tokens_seen": int(n_steps * tok_step),
            "stream_sessions": int(stream.sessions),
            "stream_tokens": int(stream.tokens),
            "clock_seconds": round(float(clock.total()), 3),
            "wall_seconds": round(time.perf_counter() - t_proc0, 3),
            "med_step_ms_post20": ms_stats["med_ms"],
            "stop_reason": "a7_merged_bench200_ckpt",
            "kernel_set": kernel_set,
            "ctok_path": os.path.basename(ctok_path),
        }
        save_submission_checkpoint_fn(s_args.out, rank, world, opt, mcfg, meta_ckpt)

    resume_diff = None
    if verify_resume:
        ids_next, cats_next = loader.next(device)
        if fused_mtp_opt is not None:
            fused_mtp_opt.sync_to_torch_opt()
        sd_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        mtp_snap = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
        mtp_opt_snap = _cpu_clone_tree(mtp_opt.state_dict())
        rsd_snap = opt.rank_state_dict()
        shared_keys = (
            "w_act_tot", "head_act_pad", "adam_state", "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam"
        )
        shared_obj = [{k: _cpu_clone_tree(rsd_snap[k]) for k in shared_keys} if rank == 0 else None]
        if world > 1 and dist.is_initialized():
            dist.broadcast_object_list(shared_obj, src=0)
        shared_snap = shared_obj[0]
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None

        l_live, _, _, _ = run_step(ids_next, cats_next, step_1idx=n_steps + 1, zero_lr=False)
        lv_live = l_live.detach().float().clone()
        if world > 1 and dist.is_initialized():
            dist.all_reduce(lv_live, op=dist.ReduceOp.AVG)

        model.load_state_dict({k: v.to(device) for k, v in sd_snap.items()})
        if hasattr(model, "mark_weights_dirty"):
            model.mark_weights_dirty()
        mtp_mod.load_state_dict({k: v.to(device) for k, v in mtp_snap.items()})
        mtp_opt.load_state_dict(mtp_opt_snap)
        if fused_mtp_opt is not None:
            fused_mtp_opt.sync_from_torch_opt()
        opt.load_rank_state_dict(rsd_snap, shared_snap)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)

        l_res, _, _, _ = run_step(ids_next, cats_next, step_1idx=n_steps + 1, zero_lr=False)
        lv_res = l_res.detach().float().clone()
        if world > 1 and dist.is_initialized():
            dist.all_reduce(lv_res, op=dist.ReduceOp.AVG)
        resume_diff = float((lv_live - lv_res).abs().item())
        if resume_diff > 1e-5:
            raise RuntimeError(f"Rule 12(e) rank_state_dict resume mismatch: |dLoss|={resume_diff}")
        del sd_snap, mtp_snap, mtp_opt_snap, rsd_snap, ids_next, cats_next

    loader.stop()
    del loader, model, opt, mtp_mod, mtp_opt, fused_mtp_opt, mtp_prep_ws, mtp_flat_buf, mtp_flat_views, ce_ws, mtp_ws, gW_acc
    _cleanup_cuda(device)
    if world > 1 and dist.is_initialized():
        dist.barrier()

    return {
        "shape": shape_name,
        "mode": mode,
        "steps": n_steps,
        "compile_s": compile_s,
        "med_step_ms_post20": ms_stats["med_ms"],
        "mean_step_ms_post20": ms_stats["mean_ms"],
        "p10_step_ms_post20": ms_stats["p10_ms"],
        "p90_step_ms_post20": ms_stats["p90_ms"],
        "peak_alloc_gib": peak_alloc_gib,
        "peak_reserved_gib": peak_resv_gib,
        "s1": losses_list[0] if losses_list else None,
        "s50": losses_list[49] if len(losses_list) >= 50 else None,
        "s100": losses_list[99] if len(losses_list) >= 100 else None,
        "s150": losses_list[149] if len(losses_list) >= 150 else None,
        "s200": losses_list[-1] if losses_list else None,
        "last_args_nll": round(last_args_nll, 6),
        "resume_step201_abs_dloss": resume_diff,
        "losses": losses_list,
        "meta_ckpt": meta_ckpt,
    }


def _build_pair_summary(shape_name: str, n_steps: int, res_stock: dict, res_cand: dict, a7_iso: dict | None, label: str) -> tuple[dict, str]:
    s_losses = res_stock["losses"]
    c_losses = res_cand["losses"]
    diffs = [abs(c - s) for c, s in zip(c_losses, s_losses)]
    signed_tail = [c - s for c, s in zip(c_losses[max(0, len(c_losses) - 50) :], s_losses[max(0, len(s_losses) - 50) :])]
    stock_ms = res_stock["med_step_ms_post20"]
    cand_ms = res_cand["med_step_ms_post20"]
    speedup_x = round(stock_ms / max(1e-6, cand_ms), 4)
    delta_ms = round(stock_ms - cand_ms, 3)

    iso_str = ""
    if a7_iso is not None:
        if res_cand["mode"] == "cand_a7_p1":
            iso_str = f"A7_iso {a7_iso['stock_a7_med_ms']:.2f} -> {a7_iso['p1_a7_med_ms']:.2f} ms [{a7_iso['p1_a7_speedup_x']:.3f}x]; "
        else:
            iso_str = f"A7_iso {a7_iso['stock_a7_med_ms']:.2f} -> {a7_iso['merged_a7_med_ms']:.2f} ms [{a7_iso['merged_a7_speedup_x']:.3f}x]; "

    r12_line = (
        f"{label}: {speedup_x:.4f} times faster at {shape_name} "
        f"({stock_ms:.2f} -> {cand_ms:.2f} ms/step, {delta_ms:+.2f} ms/step; "
        f"{iso_str}"
        f"HBM {res_stock['peak_alloc_gib']:.2f} -> {res_cand['peak_alloc_gib']:.2f} GiB; "
        f"dLoss1={diffs[0]:.6f}, max|dLoss|={max(diffs):.6f}, final|dLoss|={diffs[-1]:.6f})"
    )
    summary = {
        "shape": shape_name,
        "mode": res_cand["mode"],
        "steps": n_steps,
        "stock_med_ms_post20": stock_ms,
        "cand_med_ms_post20": cand_ms,
        "delta_ms": delta_ms,
        "speedup_x": speedup_x,
        "stock_mean_ms_post20": res_stock["mean_step_ms_post20"],
        "cand_mean_ms_post20": res_cand["mean_step_ms_post20"],
        "stock_peak_alloc_gib": res_stock["peak_alloc_gib"],
        "cand_peak_alloc_gib": res_cand["peak_alloc_gib"],
        "delta_alloc_gib": round(res_cand["peak_alloc_gib"] - res_stock["peak_alloc_gib"], 3),
        "stock_peak_reserved_gib": res_stock["peak_reserved_gib"],
        "cand_peak_reserved_gib": res_cand["peak_reserved_gib"],
        "dloss_step1": round(diffs[0], 6),
        "max_abs_dloss_200": round(max(diffs), 6),
        "final_abs_dloss_200": round(diffs[-1], 6),
        "mean_signed_dloss_last50": round(float(np.mean(signed_tail)), 6) if signed_tail else 0.0,
        "stock_s1": res_stock["s1"],
        "cand_s1": res_cand["s1"],
        "stock_s200": res_stock["s200"],
        "cand_s200": res_cand["s200"],
        "resume_step201_abs_dloss": res_cand["resume_step201_abs_dloss"],
        "rule12_line": r12_line,
    }
    return summary, r12_line


def run_all_shapes_suite(
    *,
    args,
    ctok,
    ctok_path: str,
    stream,
    phi_arr: np.ndarray,
    canon_lut: np.ndarray,
    surf_rows_all: torch.Tensor,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    t_proc0: float,
    wall_stop_s: float,
    ToolCallMTPAdapterCls,
    build_model_config_fn,
    InklingLoaderCls,
    step_wsd_schedule_fn,
    compute_aux_schedules_fn,
    save_submission_checkpoint_fn,
) -> dict:
    """Runs GPU unit tests across Parts 1/2/3 + Full-A7 microbench + 4-shape 200-step 3-mode comparison."""
    shape_names = [s.strip() for s in str(args.a7_bench_shapes).split(",") if s.strip() in LADDER_SHAPES]
    if not shape_names:
        shape_names = list(DEFAULT_SHAPE_ORDER)
    n_steps = int(args.a7_bench_steps)
    bench_modes = {
        m.strip()
        for m in str(os.environ.get("A7_BENCH_MODES", "stock_gd_g1,cand_a7_merged")).split(",")
        if m.strip()
    }
    run_p1_200 = ("cand_a7_p1" in bench_modes)

    torch._dynamo.config.cache_size_limit = max(128, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = max(
            512, int(getattr(torch._dynamo.config, "accumulated_cache_size_limit", 64))
        )

    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)
    if args.compile and device.type == "cuda":
        M.compile_blocks()
        OZ.compile_optim_helpers()

    # 1) Rule 12(a) & 12(d): GPU FP32/BF16 reference unit tests + `inference_mode` across ALL 3 parts & 4 widths
    def _run_unit_tests():
        t_u0 = time.perf_counter()
        _set_lex_impl(True)
        for D in T_A7.LADDER_WIDTHS:
            if not CK.verify_dense_bf16_ce(ctok.vocab_size, D, device):
                raise RuntimeError(f"CK.verify_dense_bf16_ce failed at D={D}")
        T_A7.test_part1_head_and_mtp(device)
        T_A7.test_part2_and_part3_interfaces(device)
        T_A7_P3.run_all_a7_part3_tests(device=device, verbose=False)
        T_A7_MRG.test_three_way_a7_e2e()
        print(
            "A7_MERGED_GPU_UNIT_TESTS_PASS",
            json.dumps({"widths": list(T_A7.LADDER_WIDTHS), "sec": round(time.perf_counter() - t_u0, 2)}),
            flush=True,
        )

    _rank0_checked(rank, world, _run_unit_tests, tag="a7_merged_unit_tests")
    _cleanup_cuda(device)
    if world > 1 and dist.is_initialized():
        dist.barrier()

    # 2) Isolated 8-GPU DDP Area-A7 microbenchmark (`stock` vs `p1` vs `merged`) across all target shapes
    a7_iso_results = run_full_a7_microbench(
        shapes=shape_names,
        vocab=ctok.vocab_size,
        eos_id=int(ctok.eos_id),
        phi_arr=phi_arr,
        surf_rows_all=surf_rows_all,
        ToolCallMTPAdapterCls=ToolCallMTPAdapterCls,
        device=device,
        rank=rank,
        world=world,
    )

    # 3) Co-located 8-GPU DDP 200-step `stock_gd_g1` vs `cand_a7_p1` vs `cand_a7_merged` across all 4 ladder shapes
    p1_summaries: dict[str, dict] = {}
    merged_summaries: dict[str, dict] = {}
    rule12_p1_lines: list[str] = []
    rule12_merged_lines: list[str] = []
    saved_meta_end = None

    for idx_s, sname in enumerate(shape_names):
        sc = LADDER_SHAPES[sname]
        rem_s = wall_stop_s - (time.perf_counter() - t_proc0)
        est_need_s = sc["est_3mode_s"] * (0.65 if run_p1_200 else 0.45)
        go_flag = torch.tensor(
            [1 if (rank == 0 and rem_s >= est_need_s) else 0], dtype=torch.int32, device=device
        )
        if world > 1 and dist.is_initialized():
            dist.broadcast(go_flag, src=0)
        if not bool(go_flag.item()) and idx_s > 0:
            if rank == 0:
                print("A7_BENCH_WALL_SKIP", json.dumps({"skipped_shape": sname, "rem_s": round(rem_s, 1)}), flush=True)
            break

        N_micro_s = int(sc["micro"]) * int(args.seq_len)
        sconv_choice_s = {}
        if device.type == "cuda" and hasattr(inkling_static_sconv, "select_bwd_impl"):
            cs_list = sorted({int(sc["hidden"]), int(sc["kv_heads"]) * int(sc["head_dim"])})
            ch_ln = _rank0_checked(
                rank, world,
                lambda: inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro_s, iters=20),
                tag=f"select_bwd_impl_{sname}",
            )
            sconv_choice_s = ch_ln[0]

        common_kw = dict(
            shape_name=sname,
            n_steps=n_steps,
            base_args=args,
            ctok=ctok,
            ctok_path=ctok_path,
            stream=stream,
            phi_arr=phi_arr,
            canon_lut=canon_lut,
            sconv_bwd_choice=sconv_choice_s,
            device=device,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            t_proc0=t_proc0,
            ToolCallMTPAdapterCls=ToolCallMTPAdapterCls,
            build_model_config_fn=build_model_config_fn,
            InklingLoaderCls=InklingLoaderCls,
            step_wsd_schedule_fn=step_wsd_schedule_fn,
            compute_aux_schedules_fn=compute_aux_schedules_fn,
            save_submission_checkpoint_fn=save_submission_checkpoint_fn,
        )

        res_stock = _run_single_mode_200(mode="stock_gd_g1", save_ckpt_to_out=False, verify_resume=False, **common_kw)
        res_p1 = (
            _run_single_mode_200(mode="cand_a7_p1", save_ckpt_to_out=False, verify_resume=False, **common_kw)
            if run_p1_200
            else None
        )
        res_mrg = _run_single_mode_200(
            mode="cand_a7_merged",
            save_ckpt_to_out=(sname == "130m" or saved_meta_end is None),
            verify_resume=(sname == "130m"),
            **common_kw,
        )
        if res_mrg["meta_ckpt"] is not None:
            saved_meta_end = res_mrg["meta_ckpt"]

        if res_p1 is not None:
            p1_sum, p1_line = _build_pair_summary(
                sname, n_steps, res_stock, res_p1, a7_iso_results.get(sname),
                "A7 Part 1 (Gen-12c SM90 smem256 CE + fp32 addmm wgrad + batched MTP CE + zero-copy bwd)",
            )
            p1_summaries[sname] = p1_sum
            rule12_p1_lines.append(p1_line)
        mrg_sum, mrg_line = _build_pair_summary(
            sname, n_steps, res_stock, res_mrg, a7_iso_results.get(sname),
            "Area A7 True Gen-14 3-Way Merged (Part1 Gen-12c + Part2 Gen-4 DualSurface + Part3 Gen-2 SM90 MTP)",
        )
        if res_p1 is not None:
            mrg_sum["p1_med_ms_post20"] = res_p1["med_step_ms_post20"]
            mrg_sum["delta_vs_p1_ms"] = round(res_p1["med_step_ms_post20"] - res_mrg["med_step_ms_post20"], 3)
        mrg_sum["full_a7_isolated"] = a7_iso_results.get(sname)

        merged_summaries[sname] = mrg_sum
        rule12_merged_lines.append(mrg_line)

        if rank == 0:
            if res_p1 is not None:
                print("A7_P1_SHAPE_PARITY200", json.dumps(p1_sum), flush=True)
            print("A7_MERGED_SHAPE_PARITY200", json.dumps(mrg_sum), flush=True)

    _set_lex_impl(True)

    full_report = {
        "agent": "sr-47",
        "area": "A7_CoLocated_Part1_and_3Way_Merged",
        "shapes_completed": list(merged_summaries.keys()),
        "full_a7_isolated": a7_iso_results,
        "part1_end_to_end_200": p1_summaries,
        "merged_end_to_end_200": merged_summaries,
        "rule12_p1_lines": rule12_p1_lines,
        "rule12_merged_lines": rule12_merged_lines,
        "wall_seconds": round(time.perf_counter() - t_proc0, 2),
        "clock_seconds": round(float(clock.total()), 2),
    }
    def _write_summary():
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "a7_merged_bench200.json"), "w", encoding="utf-8") as f:
            json.dump(full_report, f, indent=2)
        for ln in rule12_p1_lines:
            print("A7_RULE12_P1 " + ln, flush=True)
        for ln in rule12_merged_lines:
            print("A7_RULE12_MERGED " + ln, flush=True)
        print("A7_MERGED_BENCH200_ALL_SHAPES_SUMMARY", json.dumps(full_report), flush=True)

    _rank0_checked(rank, world, _write_summary, tag="a7_merged_write_summary")

    return saved_meta_end or {"status": "ok"}
