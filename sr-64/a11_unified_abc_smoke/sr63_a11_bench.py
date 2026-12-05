"""Self-contained Rule 12 200-step timing, seed-0 loss parity & ckpt-key harness (`130m, 300m, 520m, 1_2b`).

Runs stock `gd_g1` / `gd_g1h128` (`use_cuda_graphs=False`) vs `+ sr63_cuda_graphs` (`use_cuda_graphs=True`) on the
exact same 8xH100 node from identical restored `init_sd`, `init_mtp_sd`, `ShardedInklingMuonH`, `mtp_opt`, per-rank
RNG seed `133700 + seed * 100 + rank`, and `start_step = 0` data stream:
  - Per-step `ms/step` via telescoping CUDA boundary events (`max` over all ranks, median over steps `21..N_steps`
    after 20 warm-up steps, zero extra host syncs during steps `21..N_steps`) + synchronized `t20 -> tN` wall mean.
  - Seed-0 loss parity (`step1_abs_dloss <= 1e-4`, `max_abs_dloss <= 0.14`, `final_abs_dloss <= 0.01`) for both
    world-average and rank-0 step loss.
  - Folded checkpoint keys & optimizer `rank_state_dict` keys invariance (`Rule 12(e)`).
"""
from __future__ import annotations

import copy
import gc
import json
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_attn_fused as IA
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr62_a11_pipeline as A11
import sr63_cuda_graphs as CG
import sr64_startup_compile as SC


def _seed_all(seed: int, rank: int, device: torch.device) -> None:
    s = 133700 + int(seed) * 100 + int(rank)
    torch.manual_seed(s)
    np.random.seed(s)
    if device.type == "cuda":
        torch.cuda.manual_seed(s)


def _clear_ia_bounds() -> None:
    IA._BOUNDS_CACHE.clear()
    IA._BOUNDS_OWNER = (None, None, -1, -1)
    if hasattr(IA, "_BOUNDS_DOC"):
        IA._BOUNDS_DOC = None


def run_shape_pair(
    train_hooks,
    shape_name: str,
    base_args,
    ctok,
    stream,
    phi_arr: np.ndarray,
    canon_lut: np.ndarray,
    device: torch.device,
    rank: int,
    world: int,
    n_steps: int = 200,
    warmup_timed: int = 20,
    t_proc0: float = 0.0,
    wall_stop_s: float = 1e9,
) -> dict:
    assert device.type == "cuda"
    n_steps = max(warmup_timed + 2, int(n_steps))
    args = copy.copy(base_args)
    train_hooks.apply_shape_preset(args, shape_name)

    T = int(args.seq_len)
    B = max(world, int(args.batch))
    if B % world != 0:
        B = ((B + world - 1) // world) * world
    bl = B // world
    micro = min(bl, max(1, int(args.micro)))
    while bl % micro != 0 and micro > 1:
        micro -= 1
    n_micro = bl // micro
    N_micro = micro * T
    eos_id = int(ctok.eos_id)

    torch._dynamo.reset()
    IA._GL_STATE.clear()
    _clear_ia_bounds()
    torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
    try:
        import torch._inductor.config as _ind_cfg
        _ind_cfg.cpp_cache_precompile_headers = False
    except Exception:
        pass

    kernel_set = M.configure_kernel_set(args.kernel_set, size=shape_name)
    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set == "gd_joint_opt")

    if kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
        import sys
        import traceback

        cs_list = sorted({int(args.hidden), int(args.kv_heads) * int(args.head_dim)})
        obj = [None, [], 0]
        if rank == 0:
            try:
                ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                obj = [ch, ln, 0]
            except Exception:
                traceback.print_exc(file=sys.stdout)
                sys.stdout.flush()
                obj = [{}, [], 1]
        if world > 1:
            dist.broadcast_object_list(obj, src=0)
        if int(obj[2]) != 0:
            raise RuntimeError(f"inkling_static_sconv.select_bwd_impl failed on rank 0 at shape {shape_name}")
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(obj[0])
        torch.cuda.empty_cache()
    else:
        inkling_static_sconv.BWD_IMPL.clear()

    if args.compile:
        M.compile_blocks()
        OZ.compile_optim_helpers()

    total_steps = max(1, stream.n // B)
    mcfg = train_hooks.build_model_config(args, ctok)
    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(args.seed)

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

    CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device)

    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(args.lr_mult) * sde_mult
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

    mtp_cap_micro = max(16, min(int(args.mtp_cap) // n_micro, N_micro))
    mtp_mod = train_hooks.ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(args.seed)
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
            mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=True
        )

    mtp_opt = _make_mtp_opt()
    mtp_ws = CK.DenseBF16CEWorkspace(
        chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
    )
    mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)

    ce_chunk_eff = min(int(args.ce_chunk), N_micro)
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

    def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
        t_frac, lr_cur, af_cur, mom_cd_cur = train_hooks.step_wsd_schedule(
            step_1idx=step_1idx,
            total_steps=total_steps,
            peak_lr=peak_lr,
            warmup_steps=warmup_steps,
            anneal_min=anneal_min,
        )
        if zero_lr:
            lr_cur = 0.0
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = train_hooks.compute_aux_schedules(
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
        pre_cu_mx = getattr(ids_bl, "_a11_micro_cu_mx", None) if A11.ENABLED else None

        for m_i in range(n_micro):
            ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
            cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
            if pre_cu_mx is not None:
                cu, mx = pre_cu_mx[m_i]
            else:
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

        args_nll_t = args_nll_sum / args_cnt_sum.clamp(min=1.0)
        args_nll = args_nll_t if A11.ENABLED else float(args_nll_t.item())
        return loss_step, args_nll, st

    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}

    def _make_arm_loader(use_a11: bool, start_step: int = 0):
        if use_a11:
            return A11.FastInklingLoader(
                stream,
                B,
                rank,
                world,
                42 + int(args.seed),
                start_step=start_step,
                pin=True,
                micro=micro,
                eos_id=eos_id,
                window=mcfg["sliding_window_size"],
                rel_ext=mcfg["rel_extent"],
                device=device,
            )
        return train_hooks.InklingLoader(stream, B, rank, world, 42 + int(args.seed), start_step=start_step, pin=True)

    # One untimed Triton/Inductor/Gluon-pick warmup step so all ABBA arms start with identical compiled caches
    A11.ENABLED = False
    warm_ld = _make_arm_loader(use_a11=False, start_step=0)
    b_ids_warm, b_cats_warm = warm_ld.next(device)
    warm_ld.stop()
    sample_ids_2d = b_ids_warm[:micro].detach().clone()
    sample_cu, _ = M.doc_boundaries(sample_ids_2d, eos_id=eos_id)
    sample_ids_1d = sample_ids_2d.reshape(-1)
    if args.compile:
        if world > 1:
            if rank == 0:
                try:
                    gl_names = SC.preselect_gl_state_rank0(
                        IA, model, M, sample_ids_2d.contiguous(), mcfg, device
                    )
                    aux_state = SC.export_aux_selector_state(IA)
                    opt.warmup_compiled_helpers()
                    gl_payload = [gl_names, aux_state, os.environ.get("TRITON_CACHE_DIR", ""), None]
                except BaseException as exc:  # noqa: BLE001
                    import traceback

                    traceback.print_exc()
                    gl_payload = [{}, {}, "", f"bench Stage-1 preselect error: {exc!r}"]
            else:
                opt.warmup_compiled_helpers()
                gl_payload = [None, None, "", None]
            dist.broadcast_object_list(gl_payload, src=0)
            gl_rx, aux_rx, r0_tc, r0_err = gl_payload
            if r0_err:
                raise RuntimeError(r0_err)
            if rank != 0:
                if isinstance(gl_rx, dict):
                    SC.import_gl_state_names(IA, gl_rx)
                if isinstance(aux_rx, dict) and aux_rx:
                    SC.import_aux_selector_state(IA, aux_rx, device)
                my_tc = os.environ.get("TRITON_CACHE_DIR", "")
                if r0_tc and my_tc:
                    SC._hardlink_seed_tree(r0_tc, my_tc)
        else:
            opt.warmup_compiled_helpers()
        run_step(b_ids_warm, b_cats_warm, step_1idx=1, zero_lr=True)
        torch.cuda.synchronize()
    del b_ids_warm, b_cats_warm

    cpu_pg = getattr(train_hooks, "cpu_pg", None)
    w_flag_cpu = getattr(train_hooks, "w_flag_cpu", None)

    def _run_arm(use_cuda_graphs: bool) -> dict:
        nonlocal mtp_opt
        CG.uninstall_graphed_trunk(model, opt)
        A11.ENABLED = bool(use_cuda_graphs)
        _clear_ia_bounds()
        model.load_state_dict(init_sd)
        mtp_mod.load_state_dict(init_mtp_sd)
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()
        model.train()

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        if world > 1:
            dist.barrier()

        capture_s_max = 0.0
        n_segments = 0
        if use_cuda_graphs:
            # Pre-warm Part A SM90 `_build_doc_meta_kernel` + `_build_far_idx_kernel` before graph capture
            sample_pre_cu, _ = A11.build_preseed_cu_gpu(
                sample_ids_2d, eos_id=eos_id, window=mcfg["sliding_window_size"], rel_ext=mcfg["rel_extent"]
            )
            t_cap0 = time.perf_counter()
            eng = CG.install_graphed_trunk(
                M,
                model,
                opt,
                N_micro=N_micro,
                eos_id=eos_id,
                sample_ids_1d=sample_ids_1d,
                sample_cu=sample_pre_cu,
            )
            n_segments = len(eng.segments)
            cap_t = torch.tensor([time.perf_counter() - t_cap0], dtype=torch.float32, device=device)
            if world > 1:
                dist.all_reduce(cap_t, op=dist.ReduceOp.MAX)
            capture_s_max = float(cap_t.item())
            opt.zero_grads()
            del sample_pre_cu
            torch.cuda.reset_peak_memory_stats(device)
            if world > 1:
                dist.barrier()

        _seed_all(args.seed, rank, device)
        ld = _make_arm_loader(use_a11=use_cuda_graphs, start_step=0)
        evs = [torch.cuda.Event(enable_timing=True) for _ in range(n_steps + 1)]
        cur_stream = torch.cuda.current_stream(device)
        losses_t = []
        win_losses = []
        steps_ran = 0
        t_after_warm = time.perf_counter()

        try:
            with SC.StepTimingAndGcGuard(enabled=bool(use_cuda_graphs)):
                torch.cuda.synchronize()
                if world > 1:
                    dist.barrier()
                evs[0].record(cur_stream)
                for s in range(n_steps):
                    if s == warmup_timed:
                        torch.cuda.synchronize()
                        if world > 1:
                            dist.barrier()
                        t_after_warm = time.perf_counter()
                        evs[s].record(cur_stream)

                    ids_bl, cats_bl = ld.next(device)
                    loss_s, args_nll_s, _ = run_step(ids_bl, cats_bl, step_1idx=s + 1, zero_lr=False)
                    losses_t.append(loss_s)
                    win_losses.append(loss_s)
                    steps_ran = s + 1

                    # Match real `train.py` logging & wall-guard cadence (`log_every = 50`, `step % 10 == 0`)
                    if steps_ran % int(args.log_every) == 0 or steps_ran <= 3 or steps_ran == n_steps:
                        _ = torch.stack(win_losses).float().mean().item()
                        if isinstance(args_nll_s, torch.Tensor):
                            _ = float(args_nll_s.item())
                        win_losses = []

                    if steps_ran % 10 == 0:
                        over = 1 if (rank == 0 and (time.perf_counter() - t_proc0) >= wall_stop_s) else 0
                        if use_cuda_graphs and cpu_pg is not None and w_flag_cpu is not None:
                            w_flag_cpu[0] = over
                            if world > 1:
                                dist.broadcast(w_flag_cpu, src=0, group=cpu_pg)
                            stop_wall = bool(int(w_flag_cpu[0]))
                        else:
                            w_flag = torch.tensor([over], dtype=torch.int32, device=device)
                            if world > 1:
                                dist.broadcast(w_flag, src=0)
                            stop_wall = bool(w_flag.item())
                        if stop_wall:
                            evs[steps_ran].record(cur_stream)
                            break

                    evs[steps_ran].record(cur_stream)

                torch.cuda.synchronize()
                if world > 1:
                    dist.barrier()
                t_end = time.perf_counter()

            mem_t = torch.tensor([torch.cuda.max_memory_allocated(device) / float(2 ** 30)], dtype=torch.float32, device=device)
            if world > 1:
                dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
            peak_mem_gb = float(mem_t.item())

            sd_folded = opt.export_folded_eval_state_dict(use_ema_slow=False)
            folded_keys = list(sd_folded.keys()) if (rank == 0 and sd_folded is not None) else []
            del sd_folded
            rank_state_keys = list(opt.rank_state_dict().keys())
        finally:
            ld.stop()
            if use_cuda_graphs:
                CG.uninstall_graphed_trunk(model, opt)
            A11.ENABLED = False
            _clear_ia_bounds()

        loss_vec_r0 = torch.stack(losses_t).float()
        loss_vec_avg = loss_vec_r0.clone()
        if world > 1:
            dist.all_reduce(loss_vec_avg, op=dist.ReduceOp.AVG)

        n_timed = max(1, steps_ran - warmup_timed)
        step_ms_local = torch.tensor(
            [evs[warmup_timed + i].elapsed_time(evs[warmup_timed + i + 1]) for i in range(n_timed)],
            dtype=torch.float32,
            device=device,
        )
        step_ms_max = step_ms_local.clone()
        if world > 1:
            dist.all_reduce(step_ms_max, op=dist.ReduceOp.MAX)
        ms_np = step_ms_max.cpu().numpy()

        wall_dt = torch.tensor([(t_end - t_after_warm) * 1000.0 / float(n_timed)], dtype=torch.float32, device=device)
        if world > 1:
            dist.all_reduce(wall_dt, op=dist.ReduceOp.MAX)

        loss_r0_np = loss_vec_r0.cpu().numpy()
        loss_avg_np = loss_vec_avg.cpu().numpy()
        wall_mean_val = float(wall_dt.item())
        del losses_t, win_losses, loss_vec_r0, loss_vec_avg, evs, step_ms_local, step_ms_max, wall_dt
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "steps_ran": steps_ran,
            "n_timed": n_timed,
            "median_ms": float(np.median(ms_np)),
            "mean_ms": float(np.mean(ms_np)),
            "p10_ms": float(np.percentile(ms_np, 10)),
            "p90_ms": float(np.percentile(ms_np, 90)),
            "wall_mean_ms": wall_mean_val,
            "peak_mem_gb": peak_mem_gb,
            "capture_s": capture_s_max,
            "n_segments": n_segments,
            "loss_r0": loss_r0_np,
            "loss_avg": loss_avg_np,
            "folded_keys": folded_keys,
            "rank_state_keys": rank_state_keys,
        }

    stock_res = _run_arm(use_cuda_graphs=False)
    cand_res = _run_arm(use_cuda_graphs=True)

    run_abba_flag = torch.tensor(
        [1 if (rank == 0 and (time.perf_counter() - t_proc0) < (wall_stop_s - 1800.0)) else 0],
        dtype=torch.int32,
        device=device,
    )
    if world > 1:
        dist.broadcast(run_abba_flag, src=0)
    cand_res2 = None
    stock_res2 = None
    if bool(int(run_abba_flag.item()) == 1):
        cand_res2 = _run_arm(use_cuda_graphs=True)
        stock_res2 = _run_arm(use_cuda_graphs=False)

    if rank == 0:
        print(
            "SR63_A11_BENCH_ARMS "
            + json.dumps(
                {
                    "shape": shape_name,
                    "stock_medians_ms": [
                        round(stock_res["median_ms"], 2),
                        *([round(stock_res2["median_ms"], 2)] if stock_res2 is not None else []),
                    ],
                    "cand_medians_ms": [
                        round(cand_res["median_ms"], 2),
                        *([round(cand_res2["median_ms"], 2)] if cand_res2 is not None else []),
                    ],
                    "cand_capture_s": round(cand_res["capture_s"], 2),
                    "stock_peak_mem_gb": round(stock_res["peak_mem_gb"], 2),
                    "cand_peak_mem_gb": round(cand_res["peak_mem_gb"], 2),
                }
            ),
            flush=True,
        )

    # Live DDP checkpoint save -> disk `torch.load` + `load_rank_state_dict` resume -> eager vs graphed+PartA step-21 mode-switch check (`Rule 12(e)`)
    def _verify_live_resume_switch() -> float:
        nonlocal mtp_opt
        CG.uninstall_graphed_trunk(model, opt)
        A11.ENABLED = True
        _clear_ia_bounds()
        model.load_state_dict(init_sd)
        mtp_mod.load_state_dict(init_mtp_sd)
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()
        model.train()
        gc.collect()
        torch.cuda.empty_cache()
        sample_pre_cu, _ = A11.build_preseed_cu_gpu(
            sample_ids_2d, eos_id=eos_id, window=mcfg["sliding_window_size"], rel_ext=mcfg["rel_extent"]
        )
        CG.install_graphed_trunk(
            M, model, opt, N_micro=N_micro, eos_id=eos_id, sample_ids_1d=sample_ids_1d, sample_cu=sample_pre_cu
        )
        opt.zero_grads()
        _seed_all(args.seed, rank, device)
        ld_r = _make_arm_loader(use_a11=True, start_step=19)
        try:
            ids_20, cats_20 = ld_r.next(device)
            l20, _, _ = run_step(ids_20, cats_20, step_1idx=20, zero_lr=False)
            del l20
            torch.cuda.synchronize()
        finally:
            ld_r.stop()
        del ids_20, cats_20
        CG.uninstall_graphed_trunk(model, opt)

        def _to_cpu_tree(obj):
            if torch.is_tensor(obj):
                return obj.detach().cpu().clone()
            if isinstance(obj, dict):
                return {k: _to_cpu_tree(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_to_cpu_tree(v) for v in obj]
            if isinstance(obj, tuple):
                return tuple(_to_cpu_tree(v) for v in obj)
            return obj

        saved_model_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        saved_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
        saved_mtp_opt_sd = _to_cpu_tree(mtp_opt.state_dict())
        saved_rank_sd = _to_cpu_tree(opt.rank_state_dict())
        shared_keys = (
            "w_act_tot", "head_act_pad", "adam_state",
            "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam",
        )
        os.makedirs(args.out, exist_ok=True)
        tmp_shared_pt = os.path.join(args.out, f"_sr63_resume_shared_{shape_name}.pt")
        save_err = 0
        if rank == 0:
            try:
                torch.save({k: saved_rank_sd.get(k) for k in shared_keys}, tmp_shared_pt)
            except Exception:
                import traceback
                traceback.print_exc(file=sys.stdout)
                sys.stdout.flush()
                save_err = 1
        if world > 1:
            err_t = torch.tensor([save_err], dtype=torch.int32, device=device)
            dist.all_reduce(err_t, op=dist.ReduceOp.MAX)
            if int(err_t.item()) != 0:
                raise RuntimeError("rank 0 failed writing temporary resume checkpoint")
            dist.barrier()
        saved_shared_sd = torch.load(tmp_shared_pt, map_location="cpu", weights_only=False)
        if world > 1:
            dist.barrier()
        if rank == 0:
            try:
                os.remove(tmp_shared_pt)
            except OSError:
                pass

        losses_21 = []
        for resume_graphed in (False, True):
            CG.uninstall_graphed_trunk(model, opt)
            A11.ENABLED = bool(resume_graphed)
            _clear_ia_bounds()
            model.load_state_dict(saved_model_sd)
            mtp_mod.load_state_dict(saved_mtp_sd)
            mtp_opt = _make_mtp_opt()
            mtp_opt.load_state_dict(copy.deepcopy(saved_mtp_opt_sd))
            mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.load_rank_state_dict(copy.deepcopy(saved_rank_sd), copy.deepcopy(saved_shared_sd))
            opt.zero_grads()
            model.train()
            gc.collect()
            torch.cuda.empty_cache()
            if resume_graphed:
                CG.install_graphed_trunk(
                    M, model, opt, N_micro=N_micro, eos_id=eos_id, sample_ids_1d=sample_ids_1d, sample_cu=sample_pre_cu
                )
                opt.zero_grads()
                ld_a11 = _make_arm_loader(use_a11=True, start_step=20)
                try:
                    ids_21_use, cats_21_use = ld_a11.next(device)
                    _seed_all(int(args.seed) + 21, rank, device)
                    l21, _, _ = run_step(ids_21_use, cats_21_use, step_1idx=21, zero_lr=False)
                    torch.cuda.synchronize()
                    del ids_21_use, cats_21_use
                finally:
                    ld_a11.stop()
            else:
                ld_plain = _make_arm_loader(use_a11=False, start_step=20)
                try:
                    ids_21_plain, cats_21_plain = ld_plain.next(device)
                    _seed_all(int(args.seed) + 21, rank, device)
                    l21, _, _ = run_step(ids_21_plain, cats_21_plain, step_1idx=21, zero_lr=False)
                    torch.cuda.synchronize()
                    del ids_21_plain, cats_21_plain
                finally:
                    ld_plain.stop()
            l21_avg = l21.detach().float().clone()
            if world > 1:
                dist.all_reduce(l21_avg, op=dist.ReduceOp.AVG)
            losses_21.append(float(l21_avg.item()))
            del l21, l21_avg
            if resume_graphed:
                CG.uninstall_graphed_trunk(model, opt)
            gc.collect()
            torch.cuda.empty_cache()
        A11.ENABLED = False
        _clear_ia_bounds()
        del saved_model_sd, saved_mtp_sd, saved_mtp_opt_sd, saved_rank_sd, saved_shared_sd, sample_pre_cu
        gc.collect()
        torch.cuda.empty_cache()
        return abs(losses_21[0] - losses_21[1])

    resume_switch_abs_dloss = _verify_live_resume_switch()

    arms_all = [stock_res, cand_res] + ([cand_res2, stock_res2] if (cand_res2 is not None and stock_res2 is not None) else [])
    k_common = min(int(r["steps_ran"]) for r in arms_all)
    diff_avg = np.abs(stock_res["loss_avg"][:k_common] - cand_res["loss_avg"][:k_common])
    diff_r0 = np.abs(stock_res["loss_r0"][:k_common] - cand_res["loss_r0"][:k_common])

    if cand_res2 is not None and stock_res2 is not None:
        base_self_diff = np.abs(stock_res["loss_avg"][:k_common] - stock_res2["loss_avg"][:k_common])
        cand_self_diff = np.abs(cand_res["loss_avg"][:k_common] - cand_res2["loss_avg"][:k_common])
        cross_maxes = [
            float(np.abs(s_r["loss_avg"][:k_common] - c_r["loss_avg"][:k_common]).max())
            for s_r in (stock_res, stock_res2)
            for c_r in (cand_res, cand_res2)
        ]
        stock_med_eff = 0.5 * (float(stock_res["median_ms"]) + float(stock_res2["median_ms"]))
        cand_med_eff = 0.5 * (float(cand_res["median_ms"]) + float(cand_res2["median_ms"]))
        stock_wall_eff = 0.5 * (float(stock_res["wall_mean_ms"]) + float(stock_res2["wall_mean_ms"]))
        cand_wall_eff = 0.5 * (float(cand_res["wall_mean_ms"]) + float(cand_res2["wall_mean_ms"]))
        stock_arm_medians = [round(stock_res["median_ms"], 2), round(stock_res2["median_ms"], 2)]
        cand_arm_medians = [round(cand_res["median_ms"], 2), round(cand_res2["median_ms"], 2)]
        base_self_max = float(base_self_diff.max())
        base_self_final = float(base_self_diff[-1])
        cand_self_max = float(cand_self_diff.max())
        cand_self_final = float(cand_self_diff[-1])
        cross_min_max = float(min(cross_maxes))
        cross_max_max = float(max(cross_maxes))
    else:
        stock_med_eff = float(stock_res["median_ms"])
        cand_med_eff = float(cand_res["median_ms"])
        stock_wall_eff = float(stock_res["wall_mean_ms"])
        cand_wall_eff = float(cand_res["wall_mean_ms"])
        stock_arm_medians = [round(stock_res["median_ms"], 2)]
        cand_arm_medians = [round(cand_res["median_ms"], 2)]
        base_self_max = None
        base_self_final = None
        cand_self_max = None
        cand_self_final = None
        cross_min_max = float(diff_avg.max())
        cross_max_max = float(diff_avg.max())

    keys_ok_local = 1 if (
        stock_res["rank_state_keys"] == cand_res["rank_state_keys"]
        and (rank != 0 or stock_res["folded_keys"] == cand_res["folded_keys"])
        and resume_switch_abs_dloss <= 1e-3
    ) else 0
    keys_t = torch.tensor([keys_ok_local], dtype=torch.int32, device=device)
    if world > 1:
        dist.all_reduce(keys_t, op=dist.ReduceOp.MIN)
    ckpt_keys_unchanged = bool(int(keys_t.item()) == 1)

    rec = {
        "shape": shape_name,
        "candidate": "A11_ABC_unified",
        "base_stack": "gd_g1h128" if int(args.head_dim) == 128 else "gd_g1",
        "protocol": "4arm_ABBA" if (cand_res2 is not None and stock_res2 is not None) else "2arm_AB",
        "spec": dict(train_hooks.LADDER_SHAPES[shape_name]),
        "steps_compared": k_common,
        "warmup_steps": warmup_timed,
        "n_super_segments": int(cand_res["n_segments"]),
        "cand_capture_s": round(cand_res["capture_s"], 2),
        "stock_median_ms": round(stock_med_eff, 2),
        "cand_median_ms": round(cand_med_eff, 2),
        "stock_arm_medians_ms": stock_arm_medians,
        "cand_arm_medians_ms": cand_arm_medians,
        "delta_ms": round(stock_med_eff - cand_med_eff, 2),
        "speedup_x": round(stock_med_eff / max(1e-6, cand_med_eff), 4),
        "stock_p10_p90_ms": [round(stock_res["p10_ms"], 2), round(stock_res["p90_ms"], 2)],
        "cand_p10_p90_ms": [round(cand_res["p10_ms"], 2), round(cand_res["p90_ms"], 2)],
        "stock_wall_mean_ms": round(stock_wall_eff, 2),
        "cand_wall_mean_ms": round(cand_wall_eff, 2),
        "stock_peak_mem_gb": round(stock_res["peak_mem_gb"], 2),
        "cand_peak_mem_gb": round(cand_res["peak_mem_gb"], 2),
        "step1_abs_dloss": float(diff_avg[0]),
        "max_abs_dloss": float(diff_avg.max()),
        "final_abs_dloss": float(diff_avg[-1]),
        "base_self_max_dloss": base_self_max,
        "base_self_final_dloss": base_self_final,
        "cand_self_max_dloss": cand_self_max,
        "cand_self_final_dloss": cand_self_final,
        "cross_min_max_dloss": cross_min_max,
        "cross_max_max_dloss": cross_max_max,
        "step1_abs_dloss_r0": float(diff_r0[0]),
        "max_abs_dloss_r0": float(diff_r0.max()),
        "final_abs_dloss_r0": float(diff_r0[-1]),
        "resume_switch_abs_dloss": float(resume_switch_abs_dloss),
        "ckpt_keys_unchanged": ckpt_keys_unchanged,
        "stock_loss_1_50_100_end": [
            round(float(stock_res["loss_avg"][i]), 6)
            for i in sorted({0, min(49, k_common - 1), min(99, k_common - 1), k_common - 1})
        ],
        "cand_loss_1_50_100_end": [
            round(float(cand_res["loss_avg"][i]), 6)
            for i in sorted({0, min(49, k_common - 1), min(99, k_common - 1), k_common - 1})
        ],
    }
    if rank == 0:
        print("SR63_A11_BENCH " + json.dumps(rec), flush=True)

    del init_sd, init_mtp_sd, sample_ids_2d, sample_cu, sample_ids_1d
    del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    if world > 1:
        dist.barrier()
    return rec
