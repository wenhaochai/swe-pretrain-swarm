"""Co-located 8-GPU DDP 4-Shape A6 Benchmark & 200-Step Parity Suite (`130m`, `520m`, `1_2b`, + main `300m`).

Runs before `clock.init()` in `a6_sr39_abc_parity200/train.py`, reusing the single shared `FracInklingStream`
(`data_prep` runs once) so all 4 Rule-12 ladder shapes get full 8-GPU DDP `run_step` `ABCD-DCBA` ablation,
200-step `seed=0` parity (`stock` vs `a6abc`), max-rank median `ms/step` after 20 warm-up steps, and Gate-(e)
checkpoint key + mid-training DDP step-(N+1) resume verification inside a single `9,000 s` GPU submission.
"""
from __future__ import annotations

import copy
import gc
import json
import os
import statistics
import sys
import time
import traceback

import numpy as np
import torch
import torch._dynamo
import torch.distributed as dist
import torch.nn.functional as F

EST_SHAPE_SECONDS = {
    "130m": 220.0,
    "300m": 340.0,
    "520m": 960.0,
    "1_2b": 1950.0,
    "1.2b": 1950.0,
}


def _bump_dynamo_cache_limits() -> None:
    if hasattr(torch._dynamo.config, "cache_size_limit"):
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = max(
            256, int(torch._dynamo.config.accumulated_cache_size_limit)
        )


def _select_kernels_for_shape(
    *,
    M,
    inkling_static_sconv,
    device: torch.device,
    rank: int,
    world: int,
    hidden: int,
    inter: int,
    kv_heads: int,
    head_dim: int,
    n_micro_toks: int,
    act_ckpt: bool,
    kernel_set: str,
    summary_lines: list[str] | None = None,
) -> dict:
    sconv_choice: dict = {}
    if device.type != "cuda" or kernel_set != "gd_joint_opt":
        return sconv_choice

    if hasattr(inkling_static_sconv, "select_bwd_impl"):
        cs_list = sorted({int(hidden), int(kv_heads) * int(head_dim)})
        obj = [{}, [], None]
        if rank == 0:
            try:
                ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=n_micro_toks, iters=16)
                obj = [ch, ln, None]
            except BaseException as exc:  # noqa: BLE001
                traceback.print_exc()
                sys.stdout.flush()
                sys.stderr.flush()
                obj = [{}, [], f"sconv select_bwd_impl failed: {type(exc).__name__}: {exc}"]
        if world > 1:
            dist.broadcast_object_list(obj, src=0)
        if obj[2] is not None:
            raise RuntimeError(obj[2])
        sconv_choice = obj[0]
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(sconv_choice)
        if rank == 0:
            for line in obj[1]:
                print(line, flush=True)

    if getattr(M, "sr39_mlp_fwd_gl", None) is not None and hasattr(M.sr39_mlp_fwd_gl, "select_fwd_impl"):
        fwd39_obj = [{}, [], None]
        save_modes = (True, False) if act_ckpt else (True,)
        if rank == 0:
            try:
                ch39, ln39 = M.sr39_mlp_fwd_gl.select_fwd_impl(
                    device,
                    [(n_micro_toks, int(hidden), int(inter))],
                    save_gu_modes=save_modes,
                    has_packed_modes=(True, False),
                    reps=16,
                )
                fwd39_obj = [ch39, ln39, None]
            except BaseException as exc:  # noqa: BLE001
                traceback.print_exc()
                sys.stdout.flush()
                sys.stderr.flush()
                fwd39_obj = [{}, [], f"sr39 select_fwd_impl failed: {type(exc).__name__}: {exc}"]
        if world > 1:
            dist.broadcast_object_list(fwd39_obj, src=0)
        if fwd39_obj[2] is not None:
            raise RuntimeError(fwd39_obj[2])
        M.sr39_mlp_fwd_gl.FWD_IMPL.update(fwd39_obj[0])
        if rank == 0:
            for line in fwd39_obj[1]:
                print(line, flush=True)
                if summary_lines is not None:
                    summary_lines.append(line)

    if getattr(M, "sr40_mlp_bwd_gl", None) is not None and hasattr(M.sr40_mlp_bwd_gl, "select_bwd_impl"):
        bwd40_obj = [{}, [], None]
        if rank == 0:
            try:
                ch40, ln40 = M.sr40_mlp_bwd_gl.select_bwd_impl(
                    device,
                    [(n_micro_toks, int(hidden), int(inter))],
                    packed_modes=(True,),
                    iters=12,
                )
                bwd40_obj = [ch40, ln40, None]
            except BaseException as exc:  # noqa: BLE001
                traceback.print_exc()
                sys.stdout.flush()
                sys.stderr.flush()
                bwd40_obj = [{}, [], f"sr40 select_bwd_impl failed: {type(exc).__name__}: {exc}"]
        if world > 1:
            dist.broadcast_object_list(bwd40_obj, src=0)
        if bwd40_obj[2] is not None:
            raise RuntimeError(bwd40_obj[2])
        M.sr40_mlp_bwd_gl.BWD_IMPL.update(bwd40_obj[0])
        if rank == 0:
            for line in bwd40_obj[1]:
                print(line, flush=True)
                if summary_lines is not None:
                    summary_lines.append(line)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    return sconv_choice


def _run_single_shape_ddp(
    *,
    shape_name: str,
    preset: dict,
    base_args,
    ctok,
    stream,
    eos_id: int,
    phi_arr: np.ndarray,
    surf_rows_all: torch.Tensor,
    build_model_config,
    InklingLoader,
    ToolCallMTPAdapter,
    step_wsd_schedule,
    compute_aux_schedules,
    free_cuda_tensors_fn,
    M,
    LEX,
    OZ,
    CK,
    inkling_static_sconv,
    device: torch.device,
    rank: int,
    world: int,
    t_proc0: float,
    wall_stop_s: float,
    reserve_main_s: float,
) -> list[str]:
    summary_lines: list[str] = []
    s_args = copy.copy(base_args)
    for k_p, v_p in preset.items():
        setattr(s_args, k_p, v_p)
    if os.environ.get("A6_CPU_TINY_SUITE_TEST") == "1":
        s_args.layers = 2
        s_args.hidden = 64
        s_args.inter = 128
        s_args.heads = 2
        s_args.kv_heads = 1
        s_args.head_dim = 32
        s_args.seq_len = 64
        s_args.batch = max(world, 4)
        s_args.micro = 1
        s_args.window = 32
        s_args.compile = 0

    sname = "1_2b" if shape_name == "1.2b" else shape_name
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
    total_steps = max(1, stream.n // B)
    cand_mode = int(s_args.a6_cand_mode)

    kernel_set = M.configure_kernel_set(s_args.kernel_set, size=sname)
    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set == "gd_joint_opt")
    _select_kernels_for_shape(
        M=M,
        inkling_static_sconv=inkling_static_sconv,
        device=device,
        rank=rank,
        world=world,
        hidden=int(s_args.hidden),
        inter=int(s_args.inter),
        kv_heads=int(s_args.kv_heads),
        head_dim=int(s_args.head_dim),
        n_micro_toks=N_micro,
        act_ckpt=bool(s_args.act_ckpt),
        kernel_set=kernel_set,
        summary_lines=summary_lines,
    )

    _bump_dynamo_cache_limits()
    if s_args.compile and device.type == "cuda":
        torch._dynamo.reset()
        M.compile_blocks(all_a6_modes=True)
        OZ.compile_optim_helpers()

    mcfg = build_model_config(s_args, ctok)
    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(s_args.seed)
    surf_rows_loc = surf_rows_all.clone()
    model.surface_rows = surf_rows_loc
    LEX.zero_non_owner_(model.embed.weight.data, surf_rows_loc)
    model.head_surface_rows = surf_rows_loc
    LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_loc)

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

    mtp_cap_micro = max(16, min(int(s_args.mtp_cap) // n_micro, N_micro))
    mtp_mod = ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(s_args.seed)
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

    ce_chunk_eff = min(int(s_args.ce_chunk), N_micro)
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

    def run_step_s(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
        t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_schedule(
            step_1idx=step_1idx,
            total_steps=total_steps,
            peak_lr=peak_lr,
            warmup_steps=warmup_steps,
            anneal_min=anneal_min,
        )
        if zero_lr:
            lr_cur = 0.0
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_schedules(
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
        args_nll_sum = torch.zeros((), dtype=torch.float32, device=device)
        args_cnt_sum = torch.zeros((), dtype=torch.float32, device=device)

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
        st = opt.step(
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

        args_nll = float((args_nll_sum / args_cnt_sum.clamp(min=1.0)).item())
        return loss_step, args_nll, lr_cur / max(1e-12, peak_lr), st

    def _reset_rng():
        torch.manual_seed(133700 + s_args.seed * 100 + rank)
        np.random.seed(133700 + s_args.seed * 100 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(133700 + s_args.seed * 100 + rank)

    def _restore_initial():
        nonlocal mtp_opt
        model.init_weights(s_args.seed)
        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_loc)
        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_loc)
        model.mark_weights_dirty()
        mtp_mod.init_weights(s_args.seed)
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()
        _reset_rng()

    def _timed_step(ids_t: torch.Tensor, cats_t: torch.Tensor, step_1idx: int, zero_lr: bool) -> tuple[float, float]:
        if device.type == "cuda":
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            ls_t, _, _, _ = run_step_s(ids_t, cats_t, step_1idx=step_1idx, zero_lr=zero_lr)
            e1.record()
            e1.synchronize()
            ms_loc = float(e0.elapsed_time(e1))
        else:
            t0_c = time.perf_counter()
            ls_t, _, _, _ = run_step_s(ids_t, cats_t, step_1idx=step_1idx, zero_lr=zero_lr)
            ms_loc = (time.perf_counter() - t0_c) * 1000.0
        vl = ls_t.detach().float().clone()
        if world > 1:
            dist.all_reduce(vl, op=dist.ReduceOp.AVG)
        vm = torch.tensor([ms_loc], dtype=torch.float32, device=device)
        if world > 1:
            dist.all_reduce(vm, op=dist.ReduceOp.MAX)
        return float(vl.item()), float(vm.item())

    try:
        pin_mem = (device.type == "cuda")
        warm_loader = InklingLoader(stream, B, rank, world, 42 + s_args.seed, start_step=0, pin=pin_mem)
        b_ids, b_cats = warm_loader.next(device)
        warm_loader.stop()

        model.train()
        warm_modes = (0, 1, 2, 3) if device.type == "cuda" else (0, 3)
        for wm in warm_modes:
            M.set_a6_mode(wm)
            model.mark_weights_dirty()
            run_step_s(b_ids, b_cats, step_1idx=1, zero_lr=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        _restore_initial()

        # Phase 0: Drift-cancelled ABCD-DCBA 4-mode DDP step timing
        abba_slots = (0, 1, 2, 3, 3, 2, 1, 0) if device.type == "cuda" else (0, 3, 3, 0)
        abba_reps = 2 if sname == "1_2b" else (3 if device.type == "cuda" else 1)
        abba_ms: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}
        for m_slot in abba_slots:
            M.set_a6_mode(m_slot)
            model.mark_weights_dirty()
            if device.type == "cuda":
                run_step_s(b_ids, b_cats, step_1idx=1, zero_lr=True)
                torch.cuda.synchronize(device)
            for _ in range(abba_reps):
                _, step_ms = _timed_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                abba_ms[m_slot].append(step_ms)
        if rank == 0:
            m0 = round(statistics.median(abba_ms[0]), 2)
            m3 = round(statistics.median(abba_ms[3]), 2)
            m1 = round(statistics.median(abba_ms[1]), 2) if abba_ms[1] else m0
            m2 = round(statistics.median(abba_ms[2]), 2) if abba_ms[2] else m3
            abba_obj = {
                "shape": sname,
                "stock_ms": m0,
                "sr39_partA_ms": m1,
                "sr39_sr41_a6ac_ms": m2,
                "sr39_sr40_sr41_a6abc_ms": m3,
                "sr39_delta_ms": round(m1 - m0, 2),
                "a6ac_delta_ms": round(m2 - m0, 2),
                "a6abc_delta_ms": round(m3 - m0, 2),
                "a6abc_speedup": round(m0 / max(1e-6, m3), 4),
            }
            ln_abba = "[a6_ddp_abba] " + json.dumps(abba_obj)
            print(ln_abba, flush=True)
            summary_lines.append(ln_abba)
        del b_ids, b_cats
        _restore_initial()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        n_target = min(int(s_args.a6_bench_steps), total_steps)

        # Phase 1: Stock Reference (`mode 0`)
        M.set_a6_mode(0)
        model.train()
        ref_losses: list[float] = []
        ref_max_ms: list[float] = []
        ref_loader = InklingLoader(stream, B, rank, world, 42 + s_args.seed, start_step=0, pin=pin_mem)
        try:
            for s_i in range(1, n_target + 1):
                r_ids, r_cats = ref_loader.next(device)
                g_ls_r, g_ms_r = _timed_step(r_ids, r_cats, step_1idx=s_i, zero_lr=False)
                ref_losses.append(g_ls_r)
                ref_max_ms.append(g_ms_r)
                if rank == 0 and (s_i <= 3 or s_i % 50 == 0 or s_i == n_target):
                    print(
                        json.dumps(
                            {
                                "shape": sname,
                                "phase": "stock_ref",
                                "step": s_i,
                                "loss": round(g_ls_r, 6),
                                "max_rank_ms": round(g_ms_r, 2),
                            }
                        ),
                        flush=True,
                    )
                if s_i % 10 == 0:
                    wf = torch.tensor(
                        [1 if (rank == 0 and (time.perf_counter() - t_proc0) + reserve_main_s >= wall_stop_s) else 0],
                        dtype=torch.int32,
                        device=device,
                    )
                    if world > 1:
                        dist.broadcast(wf, src=0)
                    if bool(wf.item()):
                        break
        finally:
            ref_loader.stop()
        ref_peak_gb = round(torch.cuda.max_memory_allocated(device) / (2 ** 30), 2) if device.type == "cuda" else 0.0
        folded_stock_keys = None
        folded_stock_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)
        if rank == 0 and folded_stock_sd is not None:
            folded_stock_keys = [(k, tuple(v.shape), str(v.dtype)) for k, v in folded_stock_sd.items()]
        del folded_stock_sd
        _restore_initial()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        # Phase 2: Candidate (`cand_mode`, default 3 = Full A+B+C)
        M.set_a6_mode(cand_mode)
        model.mark_weights_dirty()
        model.train()
        cand_losses: list[float] = []
        cand_max_ms: list[float] = []
        n_cand_target = len(ref_losses)
        cand_loader = InklingLoader(stream, B, rank, world, 42 + s_args.seed, start_step=0, pin=pin_mem)
        next_resume_batch = None
        try:
            for s_i in range(1, n_cand_target + 1):
                c_ids, c_cats = cand_loader.next(device)
                g_ls_c, g_ms_c = _timed_step(c_ids, c_cats, step_1idx=s_i, zero_lr=False)
                cand_losses.append(g_ls_c)
                cand_max_ms.append(g_ms_c)
                if rank == 0 and (s_i <= 3 or s_i % 50 == 0 or s_i == n_cand_target):
                    print(
                        json.dumps(
                            {
                                "shape": sname,
                                "phase": "a6_cand",
                                "mode": cand_mode,
                                "step": s_i,
                                "loss": round(g_ls_c, 6),
                                "max_rank_ms": round(g_ms_c, 2),
                            }
                        ),
                        flush=True,
                    )
            if sname == "130m" and n_cand_target < total_steps:
                r_ids_next, r_cats_next = cand_loader.next(device)
                next_resume_batch = (r_ids_next, r_cats_next)
        finally:
            cand_loader.stop()
        cand_peak_gb = round(torch.cuda.max_memory_allocated(device) / (2 ** 30), 2) if device.type == "cuda" else 0.0

        # Phase 3: Gate-(e) folded checkpoint key/load invariance + live DDP step-(N+1) resume check
        folded_cand_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)
        gate_e_obj = [True, None]
        if rank == 0:
            try:
                assert folded_cand_sd is not None
                cand_keys = [(k, tuple(v.shape), str(v.dtype)) for k, v in folded_cand_sd.items()]
                assert folded_stock_keys == cand_keys, "Folded checkpoint key/shape/dtype mismatch vs stock!"
                cfg_chk = dict(mcfg, checkpoint_loop=False)
                with torch.device("meta"):
                    m_meta = M.Inkling2Mini(cfg_chk)
                meta_keys = [(k, tuple(v.shape), str(v.dtype)) for k, v in m_meta.state_dict().items()]
                assert cand_keys == meta_keys, "Folded checkpoint keys/shapes differ from Inkling2Mini!"
            except BaseException as exc:  # noqa: BLE001
                traceback.print_exc()
                sys.stdout.flush()
                sys.stderr.flush()
                gate_e_obj = [False, f"Gate-(e) folded key check failed on {sname}: {type(exc).__name__}: {exc}"]
        del folded_cand_sd
        if world > 1:
            dist.broadcast_object_list(gate_e_obj, src=0)
        if gate_e_obj[1] is not None:
            raise RuntimeError(gate_e_obj[1])
        gate_e_pass = bool(gate_e_obj[0])
        resume_abs_dloss = None

        if next_resume_batch is not None:
            r_ids_201, r_cats_201 = next_resume_batch
            saved_mdl_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            saved_rank_sd = opt.rank_state_dict()
            saved_shared_sd = {
                "w_act_tot": {k: v.detach().cpu().clone() for k, v in opt.w_act_tot.items()},
                "head_act_pad": opt.head_act_pad.detach().cpu().clone(),
                "adam_state": copy.deepcopy(opt.adam.state_dict()),
                "swa_adam": None,
                "swa_late_adam": None,
                "ema_fast_adam": None,
                "ema_slow_adam": None,
            }
            saved_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
            saved_mtp_opt_sd = copy.deepcopy(mtp_opt.state_dict())
            saved_cpu_rng = torch.get_rng_state()
            saved_cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            saved_np_rng = np.random.get_state()

            g_ls_cont, _ = _timed_step(r_ids_201, r_cats_201, step_1idx=n_cand_target + 1, zero_lr=False)

            _restore_initial()
            model.load_state_dict({k: v.to(device) for k, v in saved_mdl_sd.items()}, strict=True)
            opt.load_rank_state_dict(saved_rank_sd, saved_shared_sd)
            model.mark_weights_dirty()
            mtp_mod.load_state_dict({k: v.to(device) for k, v in saved_mtp_sd.items()}, strict=True)
            mtp_opt.load_state_dict(saved_mtp_opt_sd)
            for st_v in mtp_opt.state.values():
                for k_s, v_s in list(st_v.items()):
                    if torch.is_tensor(v_s):
                        st_v[k_s] = v_s.to(device)
            torch.set_rng_state(saved_cpu_rng)
            if saved_cuda_rng is not None:
                torch.cuda.set_rng_state(saved_cuda_rng, device)
            np.random.set_state(saved_np_rng)

            g_ls_res, _ = _timed_step(r_ids_201, r_cats_201, step_1idx=n_cand_target + 1, zero_lr=False)
            resume_abs_dloss = abs(g_ls_cont - g_ls_res)
            gate_e_pass = gate_e_pass and (resume_abs_dloss <= 1e-6)
            del saved_mdl_sd, saved_rank_sd, saved_shared_sd, saved_mtp_sd, saved_mtp_opt_sd, r_ids_201, r_cats_201

        if rank == 0 and cand_losses and ref_losses:
            n_cmp = min(len(cand_losses), len(ref_losses))
            diffs = [abs(cand_losses[i] - ref_losses[i]) for i in range(n_cmp)]
            warm_k = 20 if n_cmp > 25 else 0
            ref_med_ms = statistics.median(ref_max_ms[warm_k:n_cmp])
            cand_med_ms = statistics.median(cand_max_ms[warm_k:n_cmp])
            p200 = {
                "shape": sname,
                "cand_mode": cand_mode,
                "steps_compared": n_cmp,
                "step1_abs_dloss": round(diffs[0], 7),
                "max_abs_dloss": round(max(diffs), 6),
                "final_abs_dloss": round(diffs[-1], 6),
                "gate_b_pass": bool(diffs[0] <= 1e-4 and max(diffs) <= 0.14 and diffs[-1] <= 0.01),
                "gate_e_pass": bool(gate_e_pass),
                "gate_e_resume_step_abs_dloss": (round(resume_abs_dloss, 8) if resume_abs_dloss is not None else None),
                "stock_med_ms_after20": round(ref_med_ms, 2),
                "cand_med_ms_after20": round(cand_med_ms, 2),
                "delta_ms_step": round(cand_med_ms - ref_med_ms, 2),
                "speedup": round(ref_med_ms / max(1e-6, cand_med_ms), 4),
                "stock_peak_mem_gb": ref_peak_gb,
                "cand_peak_mem_gb": cand_peak_gb,
            }
            ln_p200 = "[a6_parity200] " + json.dumps(p200)
            print(ln_p200, flush=True)
            summary_lines.append(ln_p200)
            try:
                os.makedirs(s_args.out, exist_ok=True)
                with open(os.path.join(s_args.out, f"a6_parity200_{sname}.json"), "w", encoding="utf-8") as f_p:
                    json.dump(
                        {
                            "summary": p200,
                            "ref_losses": [round(x, 6) for x in ref_losses[:n_cmp]],
                            "cand_losses": [round(x, 6) for x in cand_losses[:n_cmp]],
                            "ref_max_ms": [round(x, 2) for x in ref_max_ms[:n_cmp]],
                            "cand_max_ms": [round(x, 2) for x in cand_max_ms[:n_cmp]],
                        },
                        f_p,
                        indent=2,
                    )
            except OSError:
                pass
    finally:
        model.surface_rows = None
        model.head_surface_rows = None
        ce_ws.surf_rows = None
        if getattr(M, "sr41_mlp_packed", None) is not None and hasattr(M.sr41_mlp_packed, "_PTR_TO_PACKED"):
            M.sr41_mlp_packed._PTR_TO_PACKED.clear()
        free_cuda_tensors_fn(opt, mtp_opt, mtp_mod, ce_ws, mtp_ws, gW_acc, model)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

    return summary_lines


def run_preclock_ddp_shapes(
    *,
    shape_names: list[str],
    presets: dict[str, dict],
    args,
    ctok,
    stream,
    eos_id: int,
    phi_arr: np.ndarray,
    surf_rows_all: torch.Tensor,
    build_model_config,
    InklingLoader,
    ToolCallMTPAdapter,
    step_wsd_schedule,
    compute_aux_schedules,
    free_cuda_tensors_fn,
    M,
    LEX,
    OZ,
    CK,
    inkling_static_sconv,
    device: torch.device,
    rank: int,
    world: int,
    t_proc0: float,
    wall_stop_s: float,
) -> list[str]:
    all_lines: list[str] = []
    reserve_main_s = 900.0 if device.type == "cuda" else 5.0
    try:
        for sname in shape_names:
            if sname not in presets:
                continue
            est_s = EST_SHAPE_SECONDS.get(sname, 900.0) if device.type == "cuda" else 2.0
            can_run = torch.tensor(
                [1 if (rank == 0 and (time.perf_counter() - t_proc0) + est_s + reserve_main_s < wall_stop_s) else 0],
                dtype=torch.int32,
                device=device,
            )
            if world > 1:
                dist.broadcast(can_run, src=0)
            if not bool(can_run.item()):
                if rank == 0:
                    print(
                        f"[a6_ddp_suite] skipping {sname}: elapsed={time.perf_counter() - t_proc0:.1f}s "
                        f"est={est_s:.1f}s wall_stop={wall_stop_s:.1f}s",
                        flush=True,
                    )
                continue
            t_s0 = time.perf_counter()
            if rank == 0:
                print(f"[a6_ddp_suite] === starting 8-GPU DDP suite for shape={sname} ===", flush=True)
            lines = _run_single_shape_ddp(
                shape_name=sname,
                preset=presets[sname],
                base_args=args,
                ctok=ctok,
                stream=stream,
                eos_id=eos_id,
                phi_arr=phi_arr,
                surf_rows_all=surf_rows_all,
                build_model_config=build_model_config,
                InklingLoader=InklingLoader,
                ToolCallMTPAdapter=ToolCallMTPAdapter,
                step_wsd_schedule=step_wsd_schedule,
                compute_aux_schedules=compute_aux_schedules,
                free_cuda_tensors_fn=free_cuda_tensors_fn,
                M=M,
                LEX=LEX,
                OZ=OZ,
                CK=CK,
                inkling_static_sconv=inkling_static_sconv,
                device=device,
                rank=rank,
                world=world,
                t_proc0=t_proc0,
                wall_stop_s=wall_stop_s,
                reserve_main_s=reserve_main_s,
            )
            all_lines.extend(lines)
            if world > 1:
                dist.barrier()
            if rank == 0:
                print(
                    f"[a6_ddp_suite] === finished shape={sname} in {time.perf_counter() - t_s0:.1f}s ===",
                    flush=True,
                )
    except BaseException:
        if rank == 0 and all_lines:
            for ln_p in all_lines:
                print("[a6_partial_summary] " + ln_p, flush=True)
            sys.stdout.flush()
        raise
    return all_lines
