"""Post-checkpoint 8-GPU DDP Rule-12 Multi-Shape Timing & Parity Sweep for Area A6 (`sr41_mlp_packed`).

Runs after `save_submission_checkpoint()` has already persisted the primary 200-step `model.pt` for the judge
scorer, so `model.pt` and `clock.total()` are 100% untouched. Measures exact Rule-12(c) steady-state `ms/step`
(`ReduceOp.MAX` across all 8 ranks after 20 warm-up steps), paired interleaved `ABBA` `ms/step`, and `seed=0`
loss parity (`step-1 |dLoss|`, `max |dLoss|`, `final |dLoss|`) across the remaining ladder shapes (`130m`,
`300m`, `1_2b`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_attn_fused
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr41_mlp_packed

sr41_mlp_packed.patch(M)


def _run_one_shape(
    shape_name: str,
    shape_cfg: dict,
    *,
    stream,
    ctok,
    eos_id: int,
    surf_specials: tuple,
    canon_lut: np.ndarray,
    phi_arr: np.ndarray,
    T: int,
    seed: int,
    lr_mult: float,
    ce_chunk_arg: int,
    mtp_cap_arg: int,
    sweep_steps: int,
    four_arm: bool = False,
    out_dir: str = "",
    compile_enabled: bool,
    rank: int,
    world: int,
    device: torch.device,
    build_model_config,
    InklingLoader,
    ToolCallMTPAdapter,
    step_wsd_schedule,
    compute_aux_schedules,
) -> list[str]:
    out_lines: list[str] = []
    if compile_enabled and device.type == "cuda":
        torch._dynamo.reset()
    if hasattr(M, "_SR40_BWD") and M._SR40_BWD is not None:
        if hasattr(M._SR40_BWD, "reset_compiled_fallbacks"):
            M._SR40_BWD.reset_compiled_fallbacks()
        else:
            M._SR40_BWD._COMPILED_SWIGLU_SPLIT_TO_PACKED = None
            M._SR40_BWD._COMPILED_SWIGLU_PACKED = None
    if hasattr(inkling_attn_fused, "_BOUNDS_CACHE"):
        inkling_attn_fused._BOUNDS_CACHE.clear()
    if hasattr(inkling_attn_fused, "_BOUNDS_OWNER"):
        inkling_attn_fused._BOUNDS_OWNER = (None, None, -1, -1)
    if hasattr(inkling_attn_fused, "_GL_STATE"):
        inkling_attn_fused._GL_STATE.clear()
    if hasattr(M, "_A6_MLP") and M._A6_MLP is not None and hasattr(M._A6_MLP, "_PTR_TO_PACKED"):
        M._A6_MLP._PTR_TO_PACKED.clear()
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    B = max(world, int(shape_cfg["batch"]))
    if B % world != 0:
        B = ((B + world - 1) // world) * world
    bl = B // world
    micro = min(bl, max(1, int(shape_cfg["micro"])))
    while bl % micro != 0 and micro > 1:
        micro -= 1
    n_micro = bl // micro
    N_micro = micro * T

    kernel_set = M.configure_kernel_set("gd_joint_opt", size=shape_name)
    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set != "v2_base")

    if device.type == "cuda" and hasattr(inkling_static_sconv, "select_bwd_impl"):
        cs_list = sorted({int(shape_cfg["hidden"]), int(shape_cfg["kv_heads"]) * int(shape_cfg["head_dim"])})
        obj = [None]
        err_obj = [None]
        if rank == 0:
            try:
                ch, _ = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                obj[0] = ch
            except BaseException as exc:
                err_obj[0] = repr(exc)
        if world > 1:
            dist.broadcast_object_list(err_obj, src=0)
        if err_obj[0] is not None:
            raise RuntimeError(f"select_bwd_impl failed on {shape_name}: {err_obj[0]}")
        if world > 1:
            dist.broadcast_object_list(obj, src=0)
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(obj[0])

    sr39_mod = getattr(M, "_SR39_FWD", None)
    if device.type == "cuda" and sr39_mod is not None and hasattr(sr39_mod, "select_fwd_impl"):
        fwd39_obj = [None, [], None]
        if rank == 0:
            try:
                ch39, ln39 = sr39_mod.select_fwd_impl(
                    device,
                    [(N_micro, int(shape_cfg["hidden"]), int(shape_cfg["inter"]))],
                    save_gu_modes=(True, False),
                    has_packed_modes=(True,),
                    reps=24,
                )
                fwd39_obj = [ch39, ln39, None]
            except BaseException as exc:
                fwd39_obj = [None, [], repr(exc)]
        if world > 1:
            dist.broadcast_object_list(fwd39_obj, src=0)
        if fwd39_obj[2] is not None:
            raise RuntimeError(f"sr39 select_fwd_impl failed on {shape_name}: {fwd39_obj[2]}")
        if hasattr(sr39_mod, "_FWD_STATE"):
            sr39_mod._FWD_STATE.clear()
        sr39_mod.FWD_IMPL.clear()
        sr39_mod.FWD_IMPL.update(fwd39_obj[0])
        if rank == 0:
            for line in fwd39_obj[1]:
                print(line, flush=True)
                out_lines.append(line)

    sr40_mod = getattr(M, "_SR40_BWD", None)
    if device.type == "cuda" and sr40_mod is not None and hasattr(sr40_mod, "select_bwd_impl"):
        bwd40_obj = [None, [], None]
        if rank == 0:
            try:
                ch40, ln40 = sr40_mod.select_bwd_impl(
                    device,
                    [(N_micro, int(shape_cfg["hidden"]), int(shape_cfg["inter"]))],
                    packed_modes=(True,),
                    iters=20,
                )
                bwd40_obj = [ch40, ln40, None]
            except BaseException as exc:
                bwd40_obj = [None, [], repr(exc)]
        if world > 1:
            dist.broadcast_object_list(bwd40_obj, src=0)
        if bwd40_obj[2] is not None:
            raise RuntimeError(f"sr40 select_bwd_impl failed on {shape_name}: {bwd40_obj[2]}")
        if hasattr(sr40_mod, "_BWD_STATE"):
            sr40_mod._BWD_STATE.clear()
        sr40_mod.BWD_IMPL.clear()
        sr40_mod.BWD_IMPL.update(bwd40_obj[0])
        if rank == 0:
            for line in bwd40_obj[1]:
                print(line, flush=True)
                out_lines.append(line)

    total_steps = max(1, stream.n // B)
    sh_args = argparse.Namespace(
        layers=int(shape_cfg["layers"]),
        hidden=int(shape_cfg["hidden"]),
        inter=int(shape_cfg["inter"]),
        heads=int(shape_cfg["heads"]),
        kv_heads=int(shape_cfg["kv_heads"]),
        head_dim=int(shape_cfg["head_dim"]),
        qk_l2_clip=float(shape_cfg["qk_l2_clip"]),
        seq_len=int(T),
        act_ckpt=int(shape_cfg["act_ckpt"]),
    )
    mcfg = build_model_config(sh_args, ctok)

    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(seed)
    surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)
    model.surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
    model.head_surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

    if device.type == "cuda":
        CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device)

    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(lr_mult) * sde_mult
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
    if compile_enabled and device.type == "cuda":
        opt.warmup_compiled_helpers()

    mtp_cap_micro = max(16, min(int(mtp_cap_arg) // n_micro, N_micro))
    mtp_mod = ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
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
            mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
            fused=(device.type == "cuda"),
        )

    mtp_opt = _make_mtp_opt()
    mtp_ws = CK.DenseBF16CEWorkspace(
        chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
    )
    mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)
    ce_chunk_eff = min(int(ce_chunk_arg), N_micro)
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

    anneal_min = 0.15
    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

    def _run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
        t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_schedule(
            step_1idx=step_1idx, total_steps=total_steps, peak_lr=peak_lr,
            warmup_steps=warmup_steps, anneal_min=anneal_min,
        )
        if zero_lr:
            lr_cur = 0.0
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_schedules(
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
        model.mark_weights_dirty()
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

    def _seed_rng():
        torch.manual_seed(133700 + seed * 100 + rank)
        np.random.seed(133700 + seed * 100 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(133700 + seed * 100 + rank)

    def _reset_init():
        nonlocal mtp_opt
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        model.init_weights(seed)
        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
        mtp_mod.init_weights(seed)
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        for fv, p in zip(mtp_flat_views, mtp_params):
            p.grad = fv
        opt.reset_from_model()
        opt.zero_grads()
        model.mark_weights_dirty()
        _seed_rng()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if world > 1:
            dist.barrier()

    model.train()
    w_loader = InklingLoader(stream, B, rank, world, 42 + seed, start_step=0, pin=(device.type == "cuda"))
    w_ids, w_cats = w_loader.next(device)
    w_loader.stop()
    for arm_w in (False, True):
        M.set_a6_mlp_enabled(arm_w)
        _run_step(w_ids, w_cats, step_1idx=1, zero_lr=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    _reset_init()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    ms_buf = torch.zeros(1, dtype=torch.float64, device=device)
    gl_buf = torch.zeros(1, dtype=torch.float64, device=device)

    def _timed(ids_b: torch.Tensor, cats_b: torch.Tensor, s_1idx: int) -> tuple[float, float]:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        lt = _run_step(ids_b, cats_b, step_1idx=s_1idx, zero_lr=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ms_buf[0] = dt_ms
        gl_buf[0] = float(lt.item())
        if world > 1:
            dist.all_reduce(ms_buf, op=dist.ReduceOp.MAX)
            dist.all_reduce(gl_buf, op=dist.ReduceOp.AVG)
        return float(ms_buf[0].item()), float(gl_buf[0].item())

    def _deep_cpu_clone(obj):
        if torch.is_tensor(obj):
            return obj.detach().cpu().clone()
        if isinstance(obj, dict):
            return {k: _deep_cpu_clone(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_deep_cpu_clone(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(_deep_cpu_clone(v) for v in obj)
        return obj

    def _copy_np_rng(st):
        return (st[0], st[1].copy(), st[2], st[3], st[4])

    n_run = min(max(2, int(sweep_steps)), total_steps)
    resume_s = min(100, n_run - 1) if n_run >= 2 else 0
    resume_snap = None

    arm_mem_stats: dict[str, tuple[float, float]] = {}

    def _run_arm(arm_name: str, use_a6: bool, capture_resume: bool = False) -> tuple[list[float], list[float]]:
        nonlocal resume_snap
        _reset_init()
        M.set_a6_mlp_enabled(use_a6)
        if not use_a6 and hasattr(M, "_A6_MLP") and M._A6_MLP is not None:
            M._A6_MLP.clear_model_mlp_cache(model)
        model.mark_weights_dirty()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        ldr = InklingLoader(stream, B, rank, world, 42 + seed, start_step=0, pin=(device.type == "cuda"))
        arm_ms: list[float] = []
        arm_gl: list[float] = []
        for s_i in range(1, n_run + 1):
            ib, cb = ldr.next(device)
            sm, gl_v = _timed(ib, cb, s_i)
            arm_ms.append(sm)
            arm_gl.append(gl_v)
            if capture_resume and resume_s > 0 and s_i == resume_s:
                rsd_c = _deep_cpu_clone(opt.rank_state_dict())
                shared_pt = os.path.join(out_dir or "/tmp", f"_a6_sweep_resume_{shape_name}_s{resume_s}.pt")
                snap_err = [None]
                if world > 1 and rank == 0:
                    try:
                        sh_keys = (
                            "w_act_tot", "head_act_pad", "adam_state",
                            "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam",
                        )
                        torch.save({k: rsd_c.get(k) for k in sh_keys}, shared_pt)
                    except BaseException:
                        snap_err[0] = traceback.format_exc()
                if world > 1:
                    dist.broadcast_object_list(snap_err, src=0)
                    if snap_err[0] is not None:
                        raise RuntimeError(f"sweep resume_snap save failed on {shape_name}:\n{snap_err[0]}")
                    dist.barrier()
                resume_snap = {
                    "step": resume_s,
                    "model_sd": _deep_cpu_clone(model.state_dict()),
                    "mtp_sd": _deep_cpu_clone(mtp_mod.state_dict()),
                    "mtp_opt_sd": _deep_cpu_clone(mtp_opt.state_dict()),
                    "opt_rsd": rsd_c,
                    "shared_pt": shared_pt,
                    "cpu_rng": torch.get_rng_state().clone(),
                    "cuda_rng": torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None,
                    "np_rng": _copy_np_rng(np.random.get_state()),
                }
            if rank == 0 and (s_i <= 2 or s_i % 50 == 0 or s_i == n_run):
                print(
                    json.dumps({
                        "sweep_shape": shape_name,
                        "arm": arm_name,
                        "step": s_i,
                        "loss_global": round(gl_v, 6),
                        "step_ms": round(sm, 2),
                    }),
                    flush=True,
                )
        ldr.stop()
        if device.type == "cuda":
            _mv = torch.tensor(
                [
                    torch.cuda.max_memory_allocated(device) / (2 ** 30),
                    torch.cuda.max_memory_reserved(device) / (2 ** 30),
                ],
                dtype=torch.float64,
                device=device,
            )
            if world > 1:
                dist.all_reduce(_mv, op=dist.ReduceOp.MAX)
            arm_mem_stats[arm_name] = (float(_mv[0].item()), float(_mv[1].item()))
        else:
            arm_mem_stats[arm_name] = (0.0, 0.0)
        return arm_ms, arm_gl

    if four_arm:
        cnd1_ms, cnd1_gl = _run_arm("a6_1", True, capture_resume=False)
        ref1_ms, ref1_gl = _run_arm("stock_1", False, capture_resume=True)
        ref2_ms, ref2_gl = _run_arm("stock_2", False, capture_resume=False)
        cnd2_ms, cnd2_gl = _run_arm("a6_2", True, capture_resume=False)
        ref_gl = ref1_gl
        cnd_gl = cnd2_gl
    else:
        ref1_ms, ref1_gl = _run_arm("stock", False, capture_resume=True)
        cnd2_ms, cnd2_gl = _run_arm("a6", True, capture_resume=False)
        cnd1_ms, cnd1_gl = cnd2_ms, cnd2_gl
        ref2_ms, ref2_gl = ref1_ms, ref1_gl
        ref_gl = ref1_gl
        cnd_gl = cnd2_gl

    w_skip = 20 if n_run > 20 else max(0, n_run // 2)
    if rank == 0:
        r1_med = statistics.median(ref1_ms[w_skip:])
        c2_med = statistics.median(cnd2_ms[w_skip:])
        if four_arm:
            c1_med = statistics.median(cnd1_ms[w_skip:])
            r2_med = statistics.median(ref2_ms[w_skip:])
            s_med = 0.5 * (r1_med + r2_med)
            c_med = 0.5 * (c1_med + c2_med)
            s_self = [abs(b - a) for a, b in zip(ref1_gl, ref2_gl)]
            c_self = [abs(b - a) for a, b in zip(cnd1_gl, cnd2_gl)]
        else:
            s_med = r1_med
            c_med = c2_med
            s_self = []
            c_self = []
        dg = [abs(c - r) for c, r in zip(cnd_gl, ref_gl)]
        mem_gb = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
        st_m_key = "stock_2" if "stock_2" in arm_mem_stats else ("stock_1" if "stock_1" in arm_mem_stats else "stock")
        a6_m_key = "a6_2" if "a6_2" in arm_mem_stats else ("a6_1" if "a6_1" in arm_mem_stats else "a6")
        st_alloc_gb, st_res_gb = arm_mem_stats.get(st_m_key, (0.0, 0.0))
        a6_alloc_gb, a6_res_gb = arm_mem_stats.get(a6_m_key, (mem_gb, 0.0))
        rec = {
            "shape": shape_name,
            "order": ("BAAB_4arm" if four_arm else "AB_2arm"),
            "kernel_set": kernel_set,
            "attn_set": ("gd_g1h128" if int(shape_cfg["head_dim"]) == 128 else "gd_g1"),
            "steps": n_run,
            "steady_window": f"{w_skip + 1}..{n_run}",
            "stock_med_maxrank_ms": round(s_med, 3),
            "a6_med_maxrank_ms": round(c_med, 3),
            "delta_ms": round(c_med - s_med, 3),
            "speedup": round(s_med / max(1e-6, c_med), 4),
            "step1_dloss_global": round(dg[0], 8),
            "max_dloss_global": round(max(dg), 6),
            "final_dloss_global": round(dg[-1], 6),
            "stock_mem_gb": round(st_alloc_gb, 2),
            "stock_reserved_gb": round(st_res_gb, 2),
            "a6_mem_gb": round(a6_alloc_gb, 2),
            "a6_reserved_gb": round(a6_res_gb, 2),
            "mem_gb": round(mem_gb, 2),
        }
        if four_arm:
            rec.update(
                arm_med_ms={
                    "a6_1": round(c1_med, 3),
                    "stock_1": round(r1_med, 3),
                    "stock_2": round(r2_med, 3),
                    "a6_2": round(c2_med, 3),
                },
                stock_self_rerun_max_dloss=round(max(s_self), 6),
                stock_self_rerun_final_dloss=round(s_self[-1], 6),
                a6_self_rerun_max_dloss=round(max(c_self), 6),
                a6_self_rerun_final_dloss=round(c_self[-1], 6),
            )
        ln = "[a6_ladder_shape] " + json.dumps(rec)
        print(ln, flush=True)
        out_lines.append(ln)

    if resume_snap is not None:
        r_step = int(resume_snap["step"])
        keys_ok = (list(model.state_dict().keys()) == list(resume_snap["model_sd"].keys()))
        if world > 1:
            dist.barrier()
            shared_sd = torch.load(resume_snap["shared_pt"], map_location="cpu", weights_only=False)
        else:
            shared_sd = resume_snap["opt_rsd"]
        model.load_state_dict({k: v.to(device) for k, v in resume_snap["model_sd"].items()})
        mtp_mod.load_state_dict({k: v.to(device) for k, v in resume_snap["mtp_sd"].items()})
        mtp_opt = _make_mtp_opt()
        mtp_opt.load_state_dict(resume_snap["mtp_opt_sd"])
        for st_v in mtp_opt.state.values():
            for k_s, v_s in list(st_v.items()):
                if torch.is_tensor(v_s):
                    st_v[k_s] = v_s.to(device)
        mtp_flat_buf.zero_()
        for fv, p in zip(mtp_flat_views, mtp_params):
            p.grad = fv
        opt.load_rank_state_dict(resume_snap["opt_rsd"], shared_sd)
        opt.zero_grads()
        model.mark_weights_dirty()
        torch.set_rng_state(resume_snap["cpu_rng"])
        if device.type == "cuda" and resume_snap["cuda_rng"] is not None:
            torch.cuda.set_rng_state(resume_snap["cuda_rng"], device)
        np.random.set_state(resume_snap["np_rng"])
        M.set_a6_mlp_enabled(True)
        r_ldr = InklingLoader(stream, B, rank, world, 42 + seed, start_step=r_step, pin=(device.type == "cuda"))
        r_ids, r_cats = r_ldr.next(device)
        r_ldr.stop()
        r_lt = _run_step(r_ids, r_cats, step_1idx=r_step + 1, zero_lr=False)
        r_gl = torch.tensor([float(r_lt.item())], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(r_gl, op=dist.ReduceOp.AVG)
        res_loss = float(r_gl[0].item())
        ref_next_loss = float(ref_gl[r_step])
        res_dloss = abs(res_loss - ref_next_loss)
        if rank == 0:
            if os.path.isfile(resume_snap["shared_pt"]):
                os.remove(resume_snap["shared_pt"])
            res_rec = {
                "shape": shape_name,
                "resume_from_step": r_step,
                "verified_step": r_step + 1,
                "checkpoint_keys_identical": bool(keys_ok),
                "stock_loss_next": round(ref_next_loss, 6),
                "resumed_a6_loss_next": round(res_loss, 6),
                "resume_step1_dloss_global": round(res_dloss, 8),
                "pass_resume_le_1e4": bool(keys_ok and res_dloss <= 1e-4),
            }
            ln_r = "[a6_resume] " + json.dumps(res_rec)
            print(ln_r, flush=True)
            out_lines.append(ln_r)
        del resume_snap
        resume_snap = None

    _run_step = None
    _make_mtp_opt = None
    del model, opt, mtp_mod, mtp_opt, ce_ws, mtp_ws, gW_acc, mtp_flat_buf, mtp_flat_views, mtp_params
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if world > 1:
        dist.barrier()
    return out_lines


def _shape_wall_need_s(sh: str, sweep_steps: int) -> tuple[float, float]:
    scale = max(0.25, float(sweep_steps) / 200.0)
    if sh == "1_2b":
        return 3600.0 * scale + 350.0, 1900.0 * scale + 350.0
    if sh == "520m":
        return 1900.0 * scale + 300.0, 1050.0 * scale + 300.0
    if sh == "300m":
        return 520.0 * scale + 250.0, 340.0 * scale + 250.0
    return 420.0 * scale + 250.0, 280.0 * scale + 250.0


def run_other_ladder_shapes(
    *,
    primary_shape: str,
    ladder_shapes: dict[str, dict],
    shapes_order: tuple[str, ...] = ("130m", "300m", "520m", "1_2b"),
    sweep_steps: int = 45,
    four_arm: bool = False,
    out_dir: str = "",
    t_proc0: float,
    wall_stop_s: float,
    **kw,
) -> list[str]:
    rank = kw["rank"]
    world = kw["world"]
    device = kw["device"]
    lines: list[str] = []
    for sh in shapes_order:
        if sh == primary_shape or sh not in ladder_shapes:
            continue
        need_4_s, need_2_s = _shape_wall_need_s(sh, sweep_steps)
        rem_s = wall_stop_s - (time.perf_counter() - t_proc0)
        mode_val = 0
        if rank == 0:
            if device.type != "cuda":
                mode_val = 2 if four_arm else 1
            elif four_arm and rem_s >= need_4_s:
                mode_val = 2
            elif rem_s >= need_2_s:
                mode_val = 1
            else:
                mode_val = 0
        mode_t = torch.tensor([mode_val], dtype=torch.int32, device=device)
        if world > 1:
            dist.broadcast(mode_t, src=0)
        m_pick = int(mode_t.item())
        if m_pick == 0:
            if rank == 0:
                print(f"[a6_ladder_shape] skipping {sh} due to wall guard (rem_s={rem_s:.1f})", flush=True)
            continue
        cfg_sh = dict(ladder_shapes[sh])
        if device.type != "cuda" and os.environ.get("A6_CPU_MINI_SWEEP", "0") == "1":
            cfg_sh.update(layers=2, hidden=128, inter=192, heads=4, kv_heads=2, head_dim=32, batch=max(world, 2), micro=1)
        lines.extend(
            _run_one_shape(
                sh,
                cfg_sh,
                sweep_steps=sweep_steps,
                four_arm=(m_pick == 2),
                out_dir=out_dir,
                **kw,
            )
        )
    M.configure_kernel_set("gd_joint_opt", size=primary_shape)
    M.set_a6_mlp_enabled(True)
    return lines
