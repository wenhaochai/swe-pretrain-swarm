"""Post-checkpoint full-8-GPU DDP end-to-end training step ABBA benchmark across 300M, 520M, and 1.2B (Rule 12).

Runs ONLY in Job 2 (`A8_PARITY200_MODE = True`), strictly AFTER `save_submission_checkpoint(...)` has finished
writing `model.pt` and `config.json` for `130M`. Measures exact `max_over_ranks` median `ms/step` (`gd_g1` / `gd_g1h128`
stock vs `+ sr26_optim_elem`) on full 32,768-token training steps with `ShardedInklingMuonH` + `ToolCallMTPAdapter` +
`FusedDenseBF16CE`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr26_optim_elem as SR26


# Rule 12 shapes: (name, layers, hidden, inter, heads, kv_heads, head_dim, batch_seqs, micro, act_ckpt, n_rounds)
LADDER_E2E_SHAPES = (
    ("300M", 12, 768, 2688, 12, 4, 64, 16, 2, 0, 5),
    ("520M", 24, 1024, 3328, 16, 4, 64, 32, 1, 0, 5),
    ("1.2B", 18, 2048, 5696, 16, 4, 128, 32, 1, 1, 5),
)


def run_ladder_e2e_bench(
    *,
    stream,
    ctok,
    surf_rows_all: torch.Tensor,
    phi_lut_gpu: torch.Tensor,
    has_conj_vocab: bool,
    build_model_config_fn,
    mtp_adapter_cls,
    step_wsd_fn,
    aux_sched_fn,
    device: torch.device,
    rank: int,
    world: int,
    out_dir: str,
    T: int = 32768,
    ce_chunk: int = 16384,
    mtp_cap: int = 3072,
) -> dict[str, dict]:
    for _dk in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit", "accumulated_recompile_limit"):
        if hasattr(torch._dynamo.config, _dk):
            setattr(torch._dynamo.config, _dk, 256)

    SR26.install_into_optim_zero1(OZ)

    eos_id = int(ctok.eos_id)
    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)

    results: dict[str, dict] = {}

    for shape_name, L, D, I, H, KV, hd, B_nom, micro_nom, ckpt, n_rounds in LADDER_E2E_SHAPES:
        torch._dynamo.reset()
        M.compile_blocks()
        OZ.compile_optim_helpers()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t_shape0 = time.perf_counter()

        B = max(world, int(B_nom))
        if B % world != 0:
            B = ((B + world - 1) // world) * world
        bl = B // world
        micro = min(bl, max(1, int(micro_nom)))
        while bl % micro != 0 and micro > 1:
            micro -= 1
        n_micro = bl // micro
        N_micro = micro * T

        # Auto-select static_sconv bwd kernel for this shape's (D, KV*hd, N_micro)
        if hasattr(inkling_static_sconv, "select_bwd_impl"):
            cs_list = sorted({int(D), int(KV) * int(hd)})
            obj = [{}, None]
            if rank == 0:
                try:
                    ch, _ = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=12)
                    obj = [ch, None]
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    obj[1] = repr(exc)
            if world > 1:
                dist.broadcast_object_list(obj, src=0)
            if obj[1] is not None:
                raise RuntimeError(f"select_bwd_impl ({shape_name}) rank-0 failure: {obj[1]}")
            inkling_static_sconv.BWD_IMPL.clear()
            inkling_static_sconv.BWD_IMPL.update(obj[0])

        ns = argparse.Namespace(
            layers=L,
            hidden=D,
            inter=I,
            heads=H,
            kv_heads=KV,
            head_dim=hd,
            qk_l2_clip=16.0,
            seq_len=T,
            act_ckpt=int(ckpt),
        )
        mcfg = build_model_config_fn(ns, ctok)
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(0)
        model.surface_rows = surf_rows_all
        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        model.head_surface_rows = surf_rows_all
        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
        model.train()

        batch_mult = float(B) / 16.0
        sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
        base_scale = ((512.0 / float(D)) ** 0.5) * 0.90 * sde_mult
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        total_steps = max(200, stream.n // B)
        warmup_steps = min(200, max(1, total_steps // 100))

        mtp_cap_micro = max(16, min(int(mtp_cap) // n_micro, N_micro))
        mtp_mod = mtp_adapter_cls(D, eps=mcfg["eps"]).to(device)
        mtp_mod.init_weights(0)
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

        def _make_opts(do_warmup: bool = False):
            o = OZ.ShardedInklingMuonH(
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
            if do_warmup:
                o.warmup_compiled_helpers()
                h_tmp = o.head_sh.clone()
                gh_tmp = torch.zeros_like(o.g_head_sh)
                hm_tmp = torch.zeros_like(o.h_mu_sh)
                hn_tmp = torch.zeros_like(o.h_nu_sh)
                one = torch.ones((), dtype=torch.float32, device=device)
                zero = torch.zeros((), dtype=torch.float32, device=device)
                omb2 = torch.tensor(1.0 - o.b2, dtype=torch.float32, device=device)
                u_t, sc_t = OZ._adamh_sh1_c(
                    h_tmp, gh_tmp, hm_tmp, hn_tmp, one, o.b1, omb2, one, one, o.eps,
                    o.head_row_eq_scale, o.head_r0_priv, o.head_priv_dim, o.head_valid_mask,
                )
                OZ._adamh_sh2_c(h_tmp, u_t, sc_t, zero, o.act_dtype)
                del h_tmp, gh_tmp, hm_tmp, hn_tmp, u_t, sc_t
            m_opt = torch.optim.AdamW(
                mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=True
            )
            m_eng = SR26.make_mtp_adam_engine(m_opt, mtp_params, mtp_flat_buf, max_grad_norm=1.0)
            return o, m_opt, m_eng

        init_model_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
        opt, mtp_opt, mtp_eng = _make_opts(do_warmup=True)
        mtp_ws = CK.DenseBF16CEWorkspace(
            chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=D, device=device, world=1, alloc_wgrad=False
        )
        mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)

        ce_chunk_eff = min(int(ce_chunk), N_micro)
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

        # Pre-load 4 distinct real batch pairs onto GPU so we measure pure training step without host queue jitter
        n_batches = 4
        gpu_batches = []
        for bi in range(n_batches):
            base_w = (bi * B + rank * bl) % max(1, stream.n)
            pairs = [stream.window((base_w + j) % max(1, stream.n)) for j in range(bl)]
            ids_b = torch.from_numpy(np.stack([p[0] for p in pairs])).to(device)
            cats_b = torch.from_numpy(np.stack([p[1] for p in pairs])).to(device)
            gpu_batches.append((ids_b, cats_b))

        def _timed_full_step(
            batch_idx: int, step_1idx: int, use_sr26: bool, zero_lr: bool = False, return_loss: bool = False
        ):
            ids_bl, cats_bl = gpu_batches[batch_idx % n_batches]
            opt._sr26_active = use_sr26
            if world > 1:
                dist.barrier()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_fn(
                step_1idx=step_1idx,
                total_steps=total_steps,
                peak_lr=peak_lr,
                warmup_steps=warmup_steps,
                anneal_min=0.15,
            )
            if zero_lr:
                lr_cur = 0.0
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = aux_sched_fn(
                t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=0.15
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

            W_det = opt.head_act.detach() if mtp_active else None
            emb_det = None
            if mtp_active:
                emb_det = model.embed.weight.detach()
                if model.surface_rows is not None and model.surface_rows.numel() > 0:
                    emb_det = LEX.compose_vocab(emb_det, model.surface_rows)

            loss_acc = torch.zeros((), dtype=torch.float32, device=device) if return_loss else None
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

                if loss_acc is not None:
                    loss_acc = loss_acc + loss_m.detach().float()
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

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    if use_sr26 and mtp_eng is not None:
                        mtp_eng.step_and_clip(
                            lr_0=mtp_lr, wd_0=0.01, lr_1=mtp_lr, wd_1=0.01,
                            b1=0.9, b2=0.98, eps=1e-8, adam_opt=mtp_opt,
                        )
                    else:
                        if mtp_eng is not None:
                            mtp_eng.mark_external_step()
                        mtp_norm = mtp_flat_buf.norm()
                        mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                        for grp in mtp_opt.param_groups:
                            grp["lr"] = mtp_lr
                        mtp_opt.step()

            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if world > 1:
                dt_t = torch.tensor([dt_ms], dtype=torch.float64, device=device)
                dist.all_reduce(dt_t, op=dist.ReduceOp.MAX)
                dt_ms = float(dt_t.item())
            if loss_acc is not None:
                if world > 1:
                    dist.all_reduce(loss_acc, op=dist.ReduceOp.AVG)
                return dt_ms, float(loss_acc.item())
            return dt_ms

        # 1. Exact full-32K 8xH100 `step-1 |dLoss|` check (`Rule 12(b)`) from identical `seed=0` initial weights + RNG
        def _run_2step_losses(flag: bool) -> list[float]:
            nonlocal opt, mtp_opt, mtp_eng
            model.load_state_dict(init_model_sd)
            mtp_mod.load_state_dict(init_mtp_sd)
            del opt, mtp_eng, mtp_opt
            opt, mtp_opt, mtp_eng = _make_opts(do_warmup=False)
            torch.manual_seed(777 + rank)
            torch.cuda.manual_seed_all(777 + rank)
            _, l0 = _timed_full_step(0, step_1idx=1, use_sr26=flag, zero_lr=False, return_loss=True)
            _, l1 = _timed_full_step(1, step_1idx=2, use_sr26=flag, zero_lr=False, return_loss=True)
            return [l0, l1]

        ref_2s = _run_2step_losses(False)
        cand_2s = _run_2step_losses(True)
        step0_dloss = abs(cand_2s[0] - ref_2s[0])
        step1_dloss = abs(cand_2s[1] - ref_2s[1])

        # Restore fresh weights + opts before warmup & timing
        model.load_state_dict(init_model_sd)
        mtp_mod.load_state_dict(init_mtp_sd)
        del opt, mtp_eng, mtp_opt
        opt, mtp_opt, mtp_eng = _make_opts(do_warmup=False)
        del init_model_sd, init_mtp_sd

        # 2. Rule 12(c): >= 20 warmup steps (`10 + 10` zero-LR + `1 + 1` non-zero-LR = 22 warmup steps total)
        for flag in (False, True):
            for wi in range(10):
                _timed_full_step(wi, step_1idx=10, use_sr26=flag, zero_lr=True)
        # Also 1 real non-zero-LR step per mode so `mtp_opt` / `mtp_eng` lazy Adam state is initialized & bound!
        _timed_full_step(0, step_1idx=10, use_sr26=False, zero_lr=False)
        _timed_full_step(1, step_1idx=11, use_sr26=True, zero_lr=False)

        dts: dict[bool, list[float]] = {False: [], True: []}
        step_ctr = 22
        for r_i in range(n_rounds):
            for flag in (False, True, True, False):
                for s_i in range(2):
                    step_ctr += 1
                    # Use tiny `lr` (`step_1idx=1` -> `1/200` of peak) so full non-zero-LR codepath & MTP AdamW run!
                    dts[flag].append(_timed_full_step(r_i * 2 + s_i, step_1idx=1, use_sr26=flag, zero_lr=False))

        base_med = round(statistics.median(dts[False]), 2)
        cand_med = round(statistics.median(dts[True]), 2)
        sp_x = round(base_med / max(1e-6, cand_med), 4)
        saved_ms = round(base_med - cand_med, 2)
        mem_gb = round(torch.cuda.max_memory_allocated(device) / (2 ** 30), 2)
        rec = {
            "base_median_ms": base_med,
            "sr26_elem_median_ms": cand_med,
            "saved_ms": saved_ms,
            "speedup_x": sp_x,
            "warmup_steps_total": 22,
            "n_steps_per_mode": len(dts[False]),
            "step0_ref_loss": round(ref_2s[0], 6),
            "step0_cand_loss": round(cand_2s[0], 6),
            "step0_abs_dloss": round(step0_dloss, 8),
            "step1_ref_loss": round(ref_2s[1], 6),
            "step1_cand_loss": round(cand_2s[1], 6),
            "step1_abs_dloss": round(step1_dloss, 8),
            "peak_mem_gb": mem_gb,
            "elapsed_s": round(time.perf_counter() - t_shape0, 2),
        }
        results[shape_name] = rec
        if rank == 0:
            print(f"A8_LADDER_E2E {shape_name} {json.dumps(rec)}", flush=True)
            try:
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, "a8_ladder_e2e.json"), "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2)
            except Exception:
                import traceback
                traceback.print_exc()

        del gpu_batches, gW_acc, ce_ws, mtp_ws, mtp_zero_amask, mtp_eng, mtp_opt, mtp_flat_buf, mtp_params, mtp_mod, opt, model
        gc.collect()
        torch.cuda.empty_cache()

    if world > 1:
        dist.barrier()
    return results
