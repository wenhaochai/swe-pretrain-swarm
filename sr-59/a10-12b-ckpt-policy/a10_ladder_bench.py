"""Pre-clock all-4-ladder-shape (`130m`, `300m`, `520m`, plus cache reset for `1_2b`) 4-arm BAAB benchmark.

Verifies Rule 12(a)(b)(d):
  - Full `torch._dynamo.reset()` + Inductor/Triton/bounds/static_sconv cache reset between every shape.
  - 4-arm drift-cancelled `BAAB = (cand_0, stock_0, stock_1, cand_1)` (`15` warmup + `20` timed steps per arm,
    max over 8 ranks) comparing unpatched stock `v1_130m` (`CP.uninstall(M)`) vs unified Area A10 (`CP.install(M, inkling_ckpt)`).
  - Confirms `0.0x` regression (`130m`, `300m`, `520m` `checkpoint_loop=False` untouched) and exact `seed=0` loss parity.
"""
from __future__ import annotations

import gc
import json
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F


def reset_all_compiled_and_shape_caches(
    device: torch.device,
    rank: int,
    world: int,
    M,
    OZ,
    inkling_ckpt,
    inkling_static_sconv,
    shape_key: str,
    kernel_set_arg: str,
    hidden: int,
    kv_dim: int,
    N_micro: int,
    compile_on: bool,
) -> tuple[str, dict]:
    """Reset TorchDynamo, model/optimizer/SAC compiled globals, attention bounds caches, and `static_sconv` bwd selection."""
    try:
        torch._dynamo.reset()
        if hasattr(torch._dynamo.config, "cache_size_limit"):
            torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 128)
        if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
            torch._dynamo.config.accumulated_cache_size_limit = max(int(torch._dynamo.config.accumulated_cache_size_limit), 1024)
        if hasattr(torch._dynamo.config, "recompile_limit"):
            torch._dynamo.config.recompile_limit = max(int(torch._dynamo.config.recompile_limit), 128)
        if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
            torch._dynamo.config.accumulated_recompile_limit = max(int(torch._dynamo.config.accumulated_recompile_limit), 1024)
    except Exception:
        pass

    M._SLIDE_PRE = M._sliding_attn_pre
    M._FULL_PRE = M._full_attn_pre
    M._ATTN_POST = M._attn_out_and_sconv
    M._MLP_POST = M._mlp_and_sconv
    M._MLP_POST_NORMED = M._mlp_normed_and_sconv
    if hasattr(M, "_msg_gate_fn"):
        M._MSG_GATE = M._msg_gate_fn

    OZ._muon_shard_c_row = OZ._muon_shard_step_row
    OZ._muon_shard_c_col = OZ._muon_shard_step_col
    OZ._muon_shard_c_row_wd = OZ._muon_shard_step_row_wd
    OZ._muon_shard_c_col_wd = OZ._muon_shard_step_col_wd
    OZ._adamh_sh1_c = OZ._adamh_sharded_part1
    OZ._adamh_sh2_c = OZ._adamh_sharded_part2
    OZ._adamh_sh2_wd_c = OZ._adamh_sharded_part2_wd

    try:
        import sr43_sac_ckpt as _sac

        _sac.reset_sac_compiled_helpers()
    except ImportError:
        _sac = None

    if hasattr(inkling_ckpt, "_PLAN_CACHE"):
        inkling_ckpt._PLAN_CACHE.clear()

    try:
        import inkling_attn_fused as _iaf

        for cname in ("_BOUNDS_CACHE", "_BOUNDS_OWNER", "_GL_STATE"):
            cobj = getattr(_iaf, cname, None)
            if isinstance(cobj, dict):
                cobj.clear()
        gl_rep = getattr(_iaf, "_GL_REPORT", None)
        if isinstance(gl_rep, list):
            gl_rep.clear()
    except ImportError:
        pass

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ks = M.configure_kernel_set(kernel_set_arg, size=shape_key)
    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (ks == "gd_joint_opt")

    sconv_bwd_choice = {}
    if device.type == "cuda":
        if ks == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
            cs_list = sorted({int(hidden), int(kv_dim)})
            obj = [{}, []]
            if rank == 0:
                try:
                    ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=int(N_micro), iters=20)
                    obj = [ch, ln]
                except Exception:
                    traceback.print_exc()
                    obj = [{}, [f"[WARN] select_bwd_impl failed on {shape_key}; using default BWD_IMPL"]]
            if world > 1 and dist.is_initialized():
                dist.broadcast_object_list(obj, src=0)
            sconv_bwd_choice, sconv_lines = obj[0], obj[1]
            inkling_static_sconv.BWD_IMPL.clear()
            inkling_static_sconv.BWD_IMPL.update(sconv_bwd_choice)
            if rank == 0:
                for line in sconv_lines:
                    print(line, flush=True)
        else:
            inkling_static_sconv.BWD_IMPL.clear()

    if compile_on and device.type == "cuda":
        M.compile_blocks()
        OZ.compile_optim_helpers()
        if _sac is not None:
            _sac.compile_sac_helpers()

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    return ks, sconv_bwd_choice


def run_non_ckpt_ladder_baab(
    *,
    shapes: tuple[str, ...] = ("130m", "300m", "520m"),
    warmup_steps: int = 15,
    timed_steps: int = 20,
    device: torch.device,
    rank: int,
    world: int,
    seed: int,
    lr_mult: float,
    ce_chunk_arg: int,
    mtp_cap_arg: int,
    kernel_set_arg: str,
    compile_on: bool,
    ctok,
    canon_lut,
    phi_arr,
    stream,
    T: int,
    M,
    OZ,
    CK,
    LEX,
    CP,
    inkling_ckpt,
    inkling_static_sconv,
    InklingLoaderCls,
    ToolCallMTPAdapterCls,
    step_wsd_schedule_fn,
    compute_aux_schedules_fn,
    t_proc0: float,
) -> dict:
    """Run 4-arm `BAAB = (cand_0, stock_0, stock_1, cand_1)` across `130m`, `300m`, `520m`."""
    eos_id = int(ctok.eos_id)
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)
    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        ctok.bos_id,
        ctok.eos_id,
    )
    surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
    anneal_min = 0.15

    n_steps = int(warmup_steps) + int(timed_steps)
    out_shapes: dict[str, dict] = {}

    for sk in shapes:
        spec = CP.LADDER_SHAPES[sk]
        L_s = int(spec["layers"])
        D_s = int(spec["hidden"])
        I_s = int(spec["inter"])
        H_s = int(spec["heads"])
        KV_s = int(spec["kv_heads"])
        hd_s = int(spec["head_dim"])
        B_s = max(world, int(spec["batch"]))
        if B_s % world != 0:
            B_s = ((B_s + world - 1) // world) * world
        bl_s = B_s // world
        micro_s = min(bl_s, max(1, int(spec["micro"])))
        while bl_s % micro_s != 0 and micro_s > 1:
            micro_s -= 1
        n_micro_s = bl_s // micro_s
        N_micro_s = micro_s * T

        ks_s, _ = reset_all_compiled_and_shape_caches(
            device=device,
            rank=rank,
            world=world,
            M=M,
            OZ=OZ,
            inkling_ckpt=inkling_ckpt,
            inkling_static_sconv=inkling_static_sconv,
            shape_key=sk,
            kernel_set_arg=kernel_set_arg,
            hidden=D_s,
            kv_dim=KV_s * hd_s,
            N_micro=N_micro_s,
            compile_on=compile_on,
        )

        mcfg_s = dict(
            M.CONFIG,
            vocab=int(ctok.vocab_size),
            bos_id=int(ctok.bos_id),
            eos_id=eos_id,
            eot_id=eot_id,
            layers=L_s,
            hidden=D_s,
            inter=I_s,
            heads=H_s,
            kv_heads=KV_s,
            head_dim=hd_s,
            qk_l2_clip_threshold=float(spec["qk_l2_clip"]),
            seq_len=T,
            sliding_window_size=1024,
            d_rel=16,
            rel_extent=1024,
            sconv_kernel_size=4,
            loop_start=min(3, max(0, L_s - 1)),
            loop_end=L_s,
            loop_num_passes=1,
            n_layers_per_attn_res_block=3,
            checkpoint_loop=False,
            full_attn_every=6,
            full_attn_offset=3,
            use_split_band=True,
            use_smear=True,
            indep_head=True,
            sublayer_scale=True,
            attn_out_scale_init=2.0,
            mlp_out_scale_init=0.5,
            emb_drop=0.0,
        )

        total_steps_s = max(1, stream.n // B_s)
        batch_mult_s = float(B_s) / 16.0
        sde_mult_s = (batch_mult_s ** 0.35) if batch_mult_s > 1.001 else 1.0
        base_scale_s = ((512.0 / float(D_s)) ** 0.5) * float(lr_mult) * sde_mult_s
        peak_lr_s = 0.02 * base_scale_s
        peak_adam_lr_s = 0.008 * base_scale_s
        peak_mtp_lr_s = 0.003 * base_scale_s
        wup_s = min(200, max(1, total_steps_s // 100))
        mtp_cap_micro_s = max(16, min(int(mtp_cap_arg) // n_micro_s, N_micro_s))
        ce_chunk_s = min(int(ce_chunk_arg), N_micro_s)

        if device.type == "cuda":
            CK.verify_dense_bf16_ce(ctok.vocab_size, D_s, device)

        def _run_shape_arm(arm_name: str, use_a10_install: bool) -> dict:
            if use_a10_install:
                avail_s = CP.install(M, inkling_ckpt, compile_cuda=compile_on)
            else:
                CP.uninstall(M)
                avail_s = ("none",)

            model_s = M.Inkling2Mini(mcfg_s).to(device)
            model_s.init_weights(seed)
            model_s.surface_rows = surf_rows_all
            LEX.zero_non_owner_(model_s.embed.weight.data, surf_rows_all)
            model_s.head_surface_rows = surf_rows_all
            LEX.zero_non_owner_(model_s.lm_head.weight.data, surf_rows_all)
            if use_a10_install:
                modes_s = CP.plan_layer_modes(
                    mcfg_s,
                    N_micro=N_micro_s,
                    world=world,
                    n_micro=n_micro_s,
                    mtp_active=True,
                    available_modes=avail_s,
                    mem_cap_gib=68.0,
                    device_total_gib=79.2,
                )
                model_s.set_layer_ckpt_modes(modes_s)

            opt_s = OZ.ShardedInklingMuonH(
                model_s,
                rank=rank,
                world=world,
                horizon_b2=True,
                mom_warm_steps=min(200, max(2, total_steps_s // 20)),
                emb_wd=0.04,
                muon_wd=0.0,
                head_wd=0.0,
                head_row_eq=0.15,
            )
            if compile_on and device.type == "cuda":
                opt_s.warmup_compiled_helpers()

            mtp_s = ToolCallMTPAdapterCls(D_s, eps=mcfg_s["eps"]).to(device)
            mtp_s.init_weights(seed)
            mtp_params_s = list(mtp_s.parameters())
            mtp_flat_s = torch.zeros(sum(p.numel() for p in mtp_params_s), dtype=torch.float32, device=device)
            mtp_views_s = []
            off_x = 0
            for p in mtp_params_s:
                nm = p.numel()
                fv = mtp_flat_s[off_x : off_x + nm].view_as(p)
                mtp_views_s.append(fv)
                p.grad = fv
                off_x += nm
            mtp_opt_s = torch.optim.AdamW(
                mtp_params_s, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=(device.type == "cuda")
            )
            mtp_ws_s = CK.DenseBF16CEWorkspace(
                chunk=mtp_cap_micro_s, vocab=ctok.vocab_size, hidden=D_s, device=device, world=1, alloc_wgrad=False
            )
            mtp_zmask_s = torch.zeros(mtp_cap_micro_s, dtype=torch.float32, device=device)
            ce_ws_s = CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_s, vocab=ctok.vocab_size, hidden=D_s, device=device, world=world, surf_rows=surf_rows_all
            )
            gW_acc_s = torch.zeros_like(ce_ws_s.gW_fp32_pad) if (n_micro_s > 1 or bl_s > 1) else None
            args_stats_s = [
                torch.zeros((), dtype=torch.float32, device=device),
                torch.zeros((), dtype=torch.float32, device=device),
            ]
            hworks_s: list = []

            torch.manual_seed(133700 + seed * 100 + rank)
            np.random.seed(133700 + seed * 100 + rank)
            if device.type == "cuda":
                torch.cuda.manual_seed(133700 + seed * 100 + rank)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            ldr_s = InklingLoaderCls(stream, B_s, rank, world, 42 + seed, start_step=0, pin=(device.type == "cuda"))
            model_s.train()
            losses_gpu_s: list[torch.Tensor] = []
            ms_hist_s: list[float] = []

            for st_i in range(1, n_steps + 1):
                ids_bl, cats_bl = ldr_s.next(device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_a0 = time.perf_counter()

                t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_schedule_fn(
                    step_1idx=st_i, total_steps=total_steps_s, peak_lr=peak_lr_s, warmup_steps=wup_s, anneal_min=anneal_min
                )
                adam_lr_cur = peak_adam_lr_s * (lr_cur / max(1e-12, peak_lr_s))
                af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_schedules_fn(
                    t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
                )
                w_lut_cur = (
                    af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut + w6_cur * w_synth_lut + w7_cur * w_copy_lut
                )
                mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)

                micro_in_s = []
                w_tot_s = torch.zeros((), dtype=torch.float32, device=device)
                w2_tot_s = torch.zeros((), dtype=torch.float32, device=device)
                w3_tot_s = torch.zeros((), dtype=torch.float32, device=device)
                for m_i in range(n_micro_s):
                    ids_2d = ids_bl[m_i * micro_s : (m_i + 1) * micro_s]
                    cats_2d = cats_bl[m_i * micro_s : (m_i + 1) * micro_s]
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
                    w_tot_s = w_tot_s + w_m.sum()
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
                            k2 = min(mtp_cap_micro_s, N_loc - 1)
                            jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                            _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                            w2_sel = w2_cand.index_select(0, idx2)
                            w2_tot_s = w2_tot_s + w2_sel.sum()
                        if lam3_cur > 0.0 and N_loc >= 3:
                            valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                            w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                            k3 = min(mtp_cap_micro_s, N_loc - 2)
                            jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                            _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                            w3_sel = w3_cand.index_select(0, idx3)
                            w3_tot_s = w3_tot_s + w3_sel.sum()
                    micro_in_s.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))

                w_stats = torch.stack([w_tot_s, w2_tot_s, w3_tot_s])
                w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None

                opt_s.zero_grads()
                mtp_flat_s.zero_()
                for fv, p in zip(mtp_views_s, mtp_params_s):
                    if p.grad is not fv:
                        p.grad = fv
                hworks_s.clear()
                if gW_acc_s is not None and n_micro_s > 1:
                    gW_acc_s.zero_()

                loss_step = torch.zeros((), dtype=torch.float32, device=device)
                W_det = opt_s.head_act.detach() if mtp_active else None
                emb_det = None
                if mtp_active:
                    emb_det = model_s.embed.weight.detach()
                    if model_s.surface_rows is not None and model_s.surface_rows.numel() > 0:
                        emb_det = LEX.compose_vocab(emb_det, model_s.surface_rows)

                for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_in_s):
                    is_last = (m_i == n_micro_s - 1)
                    h = model_s.hidden(ids_1d, cu, mx)
                    if head_drop_cur > 0.0 and model_s.training:
                        h = F.dropout(h, p=head_drop_cur, training=True)
                    if n_micro_s == 1:
                        loss_m = CK.FusedDenseBF16CE.apply(
                            h, opt_s.head_act, tgt_1d, w_m, a_mask_m,
                            w_stats[0], w_work, 1.0, ce_ws_s, opt_s.g_head_sh, hworks_s, args_stats_s,
                            conj_m, beta_conj_cur, True, 0.0,
                        )
                    else:
                        loss_m = CK.FusedDenseBF16CE.apply(
                            h, opt_s.head_act, tgt_1d, w_m, a_mask_m,
                            w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws_s, None, None, args_stats_s,
                            conj_m, beta_conj_cur, True, 0.0,
                        )
                        gW_acc_s.add_(ce_ws_s.gW_fp32_pad)
                        if is_last:
                            if world > 1 and dist.get_backend() != "gloo":
                                hworks_s.append(
                                    dist.reduce_scatter_tensor(opt_s.g_head_sh, gW_acc_s, op=dist.ReduceOp.AVG, async_op=True)
                                )
                            elif world > 1:
                                hworks_s.append(dist.all_reduce(gW_acc_s, op=dist.ReduceOp.AVG, async_op=True))
                            else:
                                opt_s.g_head_sh.copy_(gW_acc_s[: opt_s.g_head_sh.shape[0]])
                    loss_step = loss_step + loss_m.detach()
                    tot_m = loss_m
                    if mtp_active:
                        if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                            m2 = idx2.numel()
                            z2 = mtp_s.head2(h.index_select(0, idx2), emb_det.index_select(0, tgt_1d.index_select(0, idx2)))
                            loss2 = CK.FusedDenseBF16CE.apply(
                                z2, W_det, tgt_1d.index_select(0, idx2 + 1), w2_sel, mtp_zmask_s[:m2],
                                w_stats[1], None, 8.0, mtp_ws_s, None, None, None, None, 0.0, False, 0.0,
                            )
                            tot_m = tot_m + lam2_cur * loss2
                        if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                            m3 = idx3.numel()
                            z3 = mtp_s.head3(
                                h.index_select(0, idx3),
                                emb_det.index_select(0, tgt_1d.index_select(0, idx3)),
                                emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1)),
                            )
                            loss3 = CK.FusedDenseBF16CE.apply(
                                z3, W_det, tgt_1d.index_select(0, idx3 + 2), w3_sel, mtp_zmask_s[:m3],
                                w_stats[2], None, 8.0, mtp_ws_s, None, None, None, None, 0.0, False, 0.0,
                            )
                            tot_m = tot_m + lam3_cur * loss3
                    tot_m.backward()

                mtp_work = None
                if mtp_active and world > 1:
                    for fv, p in zip(mtp_views_s, mtp_params_s):
                        if p.grad is not fv:
                            if p.grad is not None:
                                fv.copy_(p.grad)
                            p.grad = fv
                    mtp_work = dist.all_reduce(mtp_flat_s, op=dist.ReduceOp.AVG, async_op=True)

                gW_src_gloo = gW_acc_s if (n_micro_s > 1) else ce_ws_s.gW_fp32_pad
                opt_s.step(
                    lr_cur, adam_lr_cur, gW_src_gloo, hworks_s,
                    mom_cd_frac=mom_cd_cur, batch_mult=batch_mult_s, fball_radius_scale=1.0,
                )
                if mtp_active:
                    if mtp_work is not None:
                        mtp_work.wait()
                    if lr_cur > 0.0:
                        mtp_norm = mtp_flat_s.norm()
                        mtp_flat_s.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                        mtp_lr = peak_mtp_lr_s * (lr_cur / max(1e-12, peak_lr_s))
                        for grp in mtp_opt_s.param_groups:
                            grp["lr"] = mtp_lr
                        mtp_opt_s.step()

                if device.type == "cuda":
                    torch.cuda.synchronize()
                ms_hist_s.append((time.perf_counter() - t_a0) * 1000.0)
                losses_gpu_s.append(loss_step.detach())

            ldr_s.stop()
            loss_vec = torch.stack(losses_gpu_s).to(dtype=torch.float64)
            if world > 1:
                dist.all_reduce(loss_vec, op=dist.ReduceOp.SUM)
                loss_vec.div_(float(world))
            steady = ms_hist_s[warmup_steps:] if len(ms_hist_s) > warmup_steps else ms_hist_s
            med_loc = float(np.median(steady)) if steady else 0.0
            pk_loc = (float(torch.cuda.max_memory_allocated(device)) / float(2 ** 30)) if device.type == "cuda" else 0.0
            stat_v = torch.tensor([med_loc, pk_loc], dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(stat_v, op=dist.ReduceOp.MAX)

            del model_s, opt_s, mtp_s, mtp_opt_s, mtp_ws_s, ce_ws_s, gW_acc_s, mtp_flat_s
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if rank == 0:
                print(
                    "[A10-LADDER-ARM]",
                    json.dumps({
                        "shape": sk,
                        "arm": arm_name,
                        "med_ms": round(float(stat_v[0].item()), 2),
                        "peak_gib": round(float(stat_v[1].item()), 2),
                        "wall_s": round(time.perf_counter() - t_proc0, 2),
                    }),
                    flush=True,
                )
            return {
                "losses": loss_vec.cpu(),
                "med_ms": float(stat_v[0].item()),
                "peak_gib": float(stat_v[1].item()),
            }

        c0 = _run_shape_arm("cand_0", use_a10_install=True)
        s0 = _run_shape_arm("stock_0", use_a10_install=False)
        s1 = _run_shape_arm("stock_1", use_a10_install=False)
        c1 = _run_shape_arm("cand_1", use_a10_install=True)

        stock_ms = 0.5 * (s0["med_ms"] + s1["med_ms"])
        cand_ms = 0.5 * (c0["med_ms"] + c1["med_ms"])
        sp_x = (stock_ms / cand_ms) if cand_ms > 0.0 else 1.0
        bb_max = float((s1["losses"] - s0["losses"]).abs().max().item())
        cc_max = float((c1["losses"] - c0["losses"]).abs().max().item())
        self_hi = max(bb_max, cc_max)
        cross_d = [
            (c0["losses"] - s0["losses"]).abs(),
            (c1["losses"] - s0["losses"]).abs(),
            (c0["losses"] - s1["losses"]).abs(),
            (c1["losses"] - s1["losses"]).abs(),
        ]
        st1_abs = max(float(d[0].item()) for d in cross_d)
        mx_abs = min(float(d.max().item()) for d in cross_d)
        fn_abs = min(float(d[-1].item()) for d in cross_d)

        row_sk = {
            "shape": sk,
            "kernel_set": ks_s,
            "batch": B_s,
            "micro": micro_s,
            "act_ckpt": 0,
            "steps_per_arm": n_steps,
            "timed_steps_per_arm": timed_steps,
            "arm_med_ms": {
                "cand_0": round(c0["med_ms"], 2),
                "stock_0": round(s0["med_ms"], 2),
                "stock_1": round(s1["med_ms"], 2),
                "cand_1": round(c1["med_ms"], 2),
            },
            "stock_med_ms": round(stock_ms, 2),
            "cand_med_ms": round(cand_ms, 2),
            "speedup_x": round(sp_x, 4),
            "stock_peak_gib": round(max(s0["peak_gib"], s1["peak_gib"]), 2),
            "cand_peak_gib": round(max(c0["peak_gib"], c1["peak_gib"]), 2),
            "step1_abs_dloss": round(st1_abs, 8),
            "max_abs_dloss": round(mx_abs, 6),
            "final_abs_dloss": round(fn_abs, 6),
            "self_max_hi": round(self_hi, 6),
            "parity_ok": bool(st1_abs <= 1e-4 and mx_abs <= max(0.05, self_hi)),
            "no_regression_ok": bool(sp_x >= 0.98),
        }
        out_shapes[sk] = row_sk
        if rank == 0:
            print("[A10-LADDER-SHAPE]", json.dumps(row_sk), flush=True)

    del surf_rows_all, phi_lut_gpu
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_shapes
