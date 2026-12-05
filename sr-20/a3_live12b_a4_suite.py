"""Live 1.2B (`gd_a2 + sac_full + A4`, step 35,983 -> 41,980) ABBA & Block-Visit Suite for Area A3 v3.1.

Directly answers `@nanotb-host` `#aad67c1 #37/#38` & `#dbc99fe #25` switch criteria:
  1. Measures `A3 v3.1` (`Part A + Part B v3 + Part C v3.1`) directly on `gd_a2 + sac_full + A4` (`scan_r32_u1_w1`
     deterministic Part B bwd pinned, `store_y=False` Part A `sconv_res4`/`sconv_scale3` epilogues, Part C `sr35` KV).
  2. Reports 1.2B median `ms/step` with and without `A3 v3.1` (`steps 11..40` on 40-step warm ABBA + `steps 21..200`
     on 200-step cold ABBA), parity of both rerun pairs (`A-D` and `B-C`) and all 4 cross pairs (`A-B, A-C, D-B, D-C`),
     `per_rank_reserved_gb` across all 8 ranks, and per-block visit `ms` (`full_attn` `L3,L9,L15` vs `sliding`).
"""
from __future__ import annotations

import gc
import json
import math
import statistics
import time
import types

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import a3_parity_200 as P200
import cuda_kernels as CK
import inkling_attn_fused as F_attn
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr20_full_attn_bwd as _SR20
import sr35_static_sconv_kv
import sr43_sac_ckpt


class _VisitRec:
    __slots__ = ("is_sliding", "f0", "f1", "b0", "b1", "has_bwd")

    def __init__(self, is_sliding: bool) -> None:
        self.is_sliding = is_sliding
        self.f0 = torch.cuda.Event(enable_timing=True)
        self.f1 = torch.cuda.Event(enable_timing=True)
        self.b0 = torch.cuda.Event(enable_timing=True)
        self.b1 = torch.cuda.Event(enable_timing=True)
        self.has_bwd = False


class _VisitStart(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, rec: _VisitRec) -> torch.Tensor:
        ctx.rec = rec
        rec.f0.record()
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ctx.rec.b1.record()
        ctx.rec.has_bwd = True
        return grad_out, None


class _VisitEnd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, rec: _VisitRec) -> torch.Tensor:
        ctx.rec = rec
        rec.f1.record()
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ctx.rec.b0.record()
        return grad_out, None


def pin_deterministic_a4() -> None:
    """Pin fixed deterministic launch configs across all 3 Area A4 parts (`#dbc99fe #25` Review Note 4)."""
    inkling_sconv.FWD_IMPL.clear()
    inkling_sconv.BWD_IMPL.clear()
    inkling_sconv.PACKED_KV_PROJ.clear()
    inkling_sconv.BWD_IMPL[("kv", 32768, 4, 128)] = "scan_r32_u1_w1"
    inkling_sconv.BWD_IMPL[("kv", 4, 128)] = "scan_r32_u1_w1"
    inkling_sconv.BWD_IMPL[(32768, 4, 128)] = "scan_r32_u1_w1"
    inkling_sconv.BWD_IMPL[(4, 128)] = "scan_r32_u1_w1"
    inkling_static_sconv.BWD_IMPL.clear()
    inkling_static_sconv.RES_BWD_IMPL.clear()
    inkling_static_sconv.RES3_BWD_IMPL.clear()
    sr35_static_sconv_kv.FWD_KV_BY_C.clear()
    sr35_static_sconv_kv.BWD_KV_BY_C.clear()


def restore_130m_clock_stack() -> None:
    """Restore standard 130M `gd_joint_opt + legacy_split` + Unified A3 v3.1 before clocked 130M training."""
    pin_deterministic_a4()
    M.configure_kernel_set("gd_joint_opt", size="130m")
    M.set_a4_enabled(False)
    F_attn.set_kernel_set("gd_joint_opt")
    inkling_ckpt.set_kernel_set("gd_joint_opt", legacy_sets={"v2_base", "gd_joint_opt", "gd_g1h128"})
    inkling_ckpt.set_mode("legacy_split")
    P200.set_a3_mode(far_inplace=True, partb_fused=True, enable_sr20=True, use_v2=True, use_v3=True)
    sr43_sac_ckpt.reset_sac_compiled_helpers()
    torch._dynamo.reset()


def run_trial_a4(
    *,
    mode_name: str,
    a3_on: bool,
    start_step: int,
    steps: int,
    warmup: int,
    warm_ckpt_in: dict | None = None,
    capture_warm_out: list | None = None,
    measure_visits: bool = False,
    warmup_opt: bool = False,
    base_args,
    ctok,
    stream,
    phi_arr: np.ndarray,
    canon_lut: np.ndarray,
    rank: int,
    world: int,
    device: torch.device,
    build_model_config_fn,
    loader_cls,
    mtp_cls,
    step_wsd_fn,
    aux_sched_fn,
) -> tuple[list[float], dict]:
    t_trial0 = time.perf_counter()
    spec = P200.LADDER_SPECS["1_2b"]

    pin_deterministic_a4()
    F_attn.set_kernel_set("gd_a2")
    inkling_ckpt.set_kernel_set("gd_a2_a10", legacy_sets={"v2_base", "gd_joint_opt", "gd_g1h128"})
    inkling_ckpt.set_mode("sac_full")
    M.set_a4_enabled(True)
    P200.set_a3_mode(far_inplace=a3_on, partb_fused=a3_on, enable_sr20=a3_on, use_v2=a3_on, use_v3=a3_on)

    T = int(base_args.seq_len)
    B = max(world, int(spec["batch"]))
    if B % world != 0:
        B = ((B + world - 1) // world) * world
    bl = B // world
    micro = min(bl, max(1, int(spec["micro"])))
    while bl % micro != 0 and micro > 1:
        micro -= 1
    n_micro = bl // micro
    N_micro = micro * T

    t_args = types.SimpleNamespace(
        layers=spec["layers"],
        hidden=spec["hidden"],
        inter=spec["inter"],
        heads=spec["heads"],
        kv_heads=spec["kv_heads"],
        head_dim=spec["head_dim"],
        qk_l2_clip=16.0,
        seq_len=T,
        act_ckpt=spec["act_ckpt"],
    )
    total_steps = max(1, stream.n // B)
    mcfg = build_model_config_fn(t_args, ctok)
    seed = int(base_args.seed)
    eos_id = int(ctok.eos_id)

    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(seed)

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

    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(base_args.lr_mult) * sde_mult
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
    if warmup_opt and base_args.compile and device.type == "cuda":
        opt.warmup_compiled_helpers()

    mtp_cap_micro = max(16, min(int(base_args.mtp_cap) // n_micro, N_micro))
    mtp_mod = mtp_cls(mcfg["hidden"], eps=mcfg["eps"]).to(device)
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
            mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=(device.type == "cuda")
        )

    mtp_opt = _make_mtp_opt()
    mtp_ws = CK.DenseBF16CEWorkspace(
        chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
    )
    mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)

    ce_chunk_eff = min(int(base_args.ce_chunk), N_micro)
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

    active_visit_recs: list[_VisitRec] | None = None

    def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
        t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_fn(
            step_1idx=step_1idx,
            total_steps=total_steps,
            peak_lr=peak_lr,
            warmup_steps=warmup_steps,
            anneal_min=anneal_min,
        )
        if zero_lr:
            lr_cur = 0.0
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = aux_sched_fn(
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
    pin_flag = device.type == "cuda"
    if base_args.compile and device.type == "cuda":
        init_sd = None if warm_ckpt_in is not None else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = (
            None if warm_ckpt_in is not None else {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
        )
        warm_loader = loader_cls(stream, B, rank, world, 42 + seed, start_step=start_step, pin=pin_flag)
        b_ids, b_cats = warm_loader.next(device)
        warm_loader.stop()
        run_step(b_ids, b_cats, step_1idx=start_step + 1, zero_lr=True)
        torch.cuda.synchronize()
        del b_ids, b_cats
        if warm_ckpt_in is None:
            assert init_sd is not None and init_mtp_sd is not None
            model.load_state_dict(init_sd)
            mtp_mod.load_state_dict(init_mtp_sd)
            del init_sd, init_mtp_sd
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()

    sd_l1_match = True
    if warm_ckpt_in is not None:
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        sd_diff = P200._restore_warm_ckpt(model, opt, mtp_mod, mtp_opt, warm_ckpt_in)
        sd_l1_match = bool(sd_diff == 0.0)
        opt.zero_grads()

    rng_seed = 133700 + seed * 100 + rank + (start_step * 10007 if start_step > 0 else 0)
    torch.manual_seed(rng_seed)
    np.random.seed(rng_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(rng_seed)
        torch.cuda.reset_peak_memory_stats(device)
    if world > 1:
        dist.barrier()

    orig_grad_ckpt = M.grad_ckpt
    if measure_visits and device.type == "cuda":
        def _timed_grad_ckpt(blk, hidden_states, normed_blocks, messages, meta, **kw):
            if active_visit_recs is None or not torch.is_grad_enabled():
                return orig_grad_ckpt(blk, hidden_states, normed_blocks, messages, meta, **kw)
            rec = _VisitRec(bool(blk.is_sliding))
            active_visit_recs.append(rec)
            hs = _VisitStart.apply(hidden_states, rec)
            out, nb = orig_grad_ckpt(blk, hs, normed_blocks, messages, meta, **kw)
            out = _VisitEnd.apply(out, rec)
            return out, nb

        M.grad_ckpt = _timed_grad_ckpt

    loader = loader_cls(stream, B, rank, world, 42 + seed, start_step=start_step, pin=pin_flag)
    losses_gpu: list[torch.Tensor] = []
    step_ms_local: list[float] = []
    full_fwd_steps: list[float] = []
    full_bwd_steps: list[float] = []
    full_tot_steps: list[float] = []
    slide_tot_steps: list[float] = []
    try:
        for s_idx in range(steps):
            ids_bl, cats_bl = loader.next(device)
            if measure_visits and device.type == "cuda":
                active_visit_recs = []
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            loss_t = run_step(ids_bl, cats_bl, step_1idx=start_step + s_idx + 1, zero_lr=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            step_ms_local.append((time.perf_counter() - t0) * 1000.0)
            losses_gpu.append(loss_t.detach())
            if active_visit_recs:
                f_fwds = [r.f0.elapsed_time(r.f1) for r in active_visit_recs if (not r.is_sliding) and r.has_bwd]
                f_bwds = [r.b0.elapsed_time(r.b1) for r in active_visit_recs if (not r.is_sliding) and r.has_bwd]
                s_tots = [
                    r.f0.elapsed_time(r.f1) + r.b0.elapsed_time(r.b1)
                    for r in active_visit_recs
                    if r.is_sliding and r.has_bwd
                ]
                if f_fwds and f_bwds:
                    full_fwd_steps.append(statistics.fmean(f_fwds))
                    full_bwd_steps.append(statistics.fmean(f_bwds))
                    full_tot_steps.append(statistics.fmean(a + b for a, b in zip(f_fwds, f_bwds)))
                if s_tots:
                    slide_tot_steps.append(statistics.fmean(s_tots))
                active_visit_recs = None
    finally:
        M.grad_ckpt = orig_grad_ckpt
        loader.stop()

    if capture_warm_out is not None:
        capture_warm_out.append(P200._capture_warm_ckpt(model, opt, mtp_mod, mtp_opt))

    losses_vec = torch.stack(losses_gpu).float()
    if world > 1:
        dist.all_reduce(losses_vec, op=dist.ReduceOp.AVG)
    losses_avg = [float(x) for x in losses_vec.cpu().tolist()]
    if any(not math.isfinite(x) for x in losses_avg):
        raise RuntimeError(f"Non-finite loss in 1_2b/{mode_name}")

    ms_vec = torch.tensor(step_ms_local, dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(ms_vec, op=dist.ReduceOp.MAX)
    step_ms_max = [float(x) for x in ms_vec.cpu().tolist()]

    if device.type == "cuda":
        alloc_gb_local = torch.cuda.max_memory_allocated(device) / (2 ** 30)
        res_gb_local = torch.cuda.max_memory_reserved(device) / (2 ** 30)
    else:
        alloc_gb_local = 0.0
        res_gb_local = 0.0
    mem_vec = torch.tensor([alloc_gb_local, res_gb_local], dtype=torch.float64, device=device)
    rank_res_t = torch.tensor([res_gb_local], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(mem_vec, op=dist.ReduceOp.MAX)
        gathered_res = [torch.zeros(1, dtype=torch.float64, device=device) for _ in range(world)]
        dist.all_gather(gathered_res, rank_res_t)
        per_rank_reserved_gb = [round(float(t.item()), 2) for t in gathered_res]
    else:
        per_rank_reserved_gb = [round(res_gb_local, 2)]

    summary = P200.summarize_steps(losses_avg, step_ms_max, warmup=warmup)
    summary.update({
        "size": "1_2b",
        "mode": mode_name,
        "a3_on": bool(a3_on),
        "a4_on": True,
        "attn_ks": "gd_a2",
        "ckpt_mode": "sac_full",
        "a4_partb_bwd": inkling_sconv.BWD_IMPL.get(("kv", 32768, 4, 128), "scan_r32_u1_w1"),
        "start_step": int(start_step),
        "sd_l1_match": bool(sd_l1_match),
        "scratch_entries": int(len(_SR20._BWD_SCRATCH)),
        "peak_mem_gb": round(float(mem_vec[0].item()), 2),
        "peak_reserved_gb": round(float(mem_vec[1].item()), 2),
        "per_rank_reserved_gb": per_rank_reserved_gb,
        "wall_s": round(time.perf_counter() - t_trial0, 2),
    })

    if measure_visits and full_tot_steps:
        v_mat = torch.tensor(
            [full_fwd_steps, full_bwd_steps, full_tot_steps, slide_tot_steps],
            dtype=torch.float64,
            device=device,
        )
        if world > 1:
            dist.all_reduce(v_mat, op=dist.ReduceOp.MAX)
        ff, fb, ft, st_l = [v_mat[i].cpu().tolist() for i in range(4)]
        sl = slice(warmup, None) if len(ft) > warmup else slice(None)
        summary["visit_ms"] = {
            "full_fwd_ms": round(statistics.median(ff[sl]), 3),
            "full_bwd_ms": round(statistics.median(fb[sl]), 3),
            "full_visit_ms": round(statistics.median(ft[sl]), 3),
            "slide_visit_ms": round(statistics.median(st_l[sl]), 3),
        }

    del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc, mtp_flat_buf, surf_rows_all, phi_lut_gpu
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    if world > 1:
        dist.barrier()
    return losses_avg, summary


def summarize_abba_4arm(suite_tag: str, res: dict[str, tuple[list[float], dict]]) -> dict:
    a_l, a_s = res["A_off"]
    b_l, b_s = res["B_on"]
    c_l, c_s = res["C_on"]
    d_l, d_s = res["D_off"]
    rerun_ad = P200.compare_against_base(a_l, a_s, d_l, d_s)
    rerun_bc = P200.compare_against_base(b_l, b_s, c_l, c_s)
    cross = {
        "AB": P200.compare_against_base(a_l, a_s, b_l, b_s),
        "AC": P200.compare_against_base(a_l, a_s, c_l, c_s),
        "DB": P200.compare_against_base(d_l, d_s, b_l, b_s),
        "DC": P200.compare_against_base(d_l, d_s, c_l, c_s),
    }
    base_ms = round(0.5 * (float(a_s["med_ms"]) + float(d_s["med_ms"])), 3)
    cand_ms = round(0.5 * (float(b_s["med_ms"]) + float(c_s["med_ms"])), 3)
    delta_ms = round(base_ms - cand_ms, 3)
    speedup_x = round(base_ms / max(cand_ms, 1e-6), 4)
    base_ranks = [max(x, y) for x, y in zip(a_s["per_rank_reserved_gb"], d_s["per_rank_reserved_gb"])]
    cand_ranks = [max(x, y) for x, y in zip(b_s["per_rank_reserved_gb"], c_s["per_rank_reserved_gb"])]
    return {
        "tag": suite_tag,
        "A_off_ms": a_s["med_ms"],
        "B_on_ms": b_s["med_ms"],
        "C_on_ms": c_s["med_ms"],
        "D_off_ms": d_s["med_ms"],
        "abba_off_ms": base_ms,
        "abba_on_ms": cand_ms,
        "delta_ms": delta_ms,
        "speedup_x": speedup_x,
        "step1_max_dL": max(v["dloss_step1"] for v in cross.values()),
        "cross_max_dL": max(v["dloss_max"] for v in cross.values()),
        "cross_rms_dL": max(v["dloss_rms"] for v in cross.values()),
        "cross_final_max_dL": max(v["dloss_final"] for v in cross.values()),
        "rerun_AD_max_dL": rerun_ad["dloss_max"],
        "rerun_AD_rms_dL": rerun_ad["dloss_rms"],
        "rerun_BC_max_dL": rerun_bc["dloss_max"],
        "rerun_BC_rms_dL": rerun_bc["dloss_rms"],
        "rerun_AD_final_dL": rerun_ad["dloss_final"],
        "rerun_BC_final_dL": rerun_bc["dloss_final"],
        "pairs": {
            k: {
                "step1": v["dloss_step1"],
                "max": v["dloss_max"],
                "rms": v["dloss_rms"],
                "final": v["dloss_final"],
            }
            for k, v in [("AD", rerun_ad), ("BC", rerun_bc), *cross.items()]
        },
        "off_rank_reserved_gb": base_ranks,
        "on_rank_reserved_gb": cand_ranks,
        "off_peak_reserved_gb": max(base_ranks),
        "on_peak_reserved_gb": max(cand_ranks),
        "sd_l1_match": bool(a_s["sd_l1_match"] and b_s["sd_l1_match"] and c_s["sd_l1_match"] and d_s["sd_l1_match"]),
        "scratch_entries": max(int(s["scratch_entries"]) for _, s in res.values()),
    }


def _should_stop_wall(rank: int, world: int, device: torch.device, t_proc0: float, max_wall_s: float) -> bool:
    w_flag = torch.tensor(
        [1 if (rank == 0 and (time.perf_counter() - t_proc0) >= max_wall_s) else 0],
        dtype=torch.int32,
        device=device,
    )
    if world > 1:
        dist.broadcast(w_flag, src=0)
    return bool(w_flag.item())


def run_live12b_a4_suite(
    *,
    is_smoke: bool,
    cold_steps: int,
    t_proc0: float,
    max_wall_s: float,
    base_args,
    ctok,
    stream,
    phi_arr: np.ndarray,
    canon_lut: np.ndarray,
    rank: int,
    world: int,
    device: torch.device,
    build_model_config_fn,
    loader_cls,
    mtp_cls,
    step_wsd_fn,
    aux_sched_fn,
) -> list[tuple[str, dict]]:
    out_lines: list[tuple[str, dict]] = []
    pin_deterministic_a4()
    F_attn.set_kernel_set("gd_a2")
    inkling_ckpt.set_kernel_set("gd_a2_a10", legacy_sets={"v2_base", "gd_joint_opt", "gd_g1h128"})
    inkling_ckpt.set_mode("sac_full")
    M.set_a4_enabled(True)
    torch._dynamo.reset()
    sr43_sac_ckpt.reset_sac_compiled_helpers()
    sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=(bool(base_args.compile) and device.type == "cuda"))
    if base_args.compile and device.type == "cuda":
        M.compile_blocks()
        OZ.compile_optim_helpers()

    common_kw = dict(
        base_args=base_args,
        ctok=ctok,
        stream=stream,
        phi_arr=phi_arr,
        canon_lut=canon_lut,
        rank=rank,
        world=world,
        device=device,
        build_model_config_fn=build_model_config_fn,
        loader_cls=loader_cls,
        mtp_cls=mtp_cls,
        step_wsd_fn=step_wsd_fn,
        aux_sched_fn=aux_sched_fn,
    )

    arms = [
        ("A_off", False),
        ("B_on", True),
        ("C_on", True),
        ("D_off", False),
    ]

    if is_smoke:
        s_steps = max(4, min(12, int(cold_steps)))
        s_warm = min(2, max(1, s_steps // 4))
        warm_holder: list[dict] = []
        s_res: dict[str, tuple[list[float], dict]] = {}
        for arm_name, a3_on in arms:
            if _should_stop_wall(rank, world, device, t_proc0, max_wall_s):
                break
            cap = warm_holder if arm_name == "D_off" else None
            l_avg, summ = run_trial_a4(
                mode_name=f"smoke_{arm_name}",
                a3_on=a3_on,
                start_step=0,
                steps=s_steps,
                warmup=s_warm,
                capture_warm_out=cap,
                warmup_opt=(arm_name == "A_off"),
                **common_kw,
            )
            s_res[arm_name] = (l_avg, summ)
            if rank == 0:
                print("A3_SMOKE_ARM_A4 " + json.dumps(summ, separators=(",", ":")), flush=True)

        if len(s_res) == 4:
            agg = summarize_abba_4arm(f"smoke{s_steps}_cold_a4", s_res)
            out_lines.append(("A3_SMOKE_ABBA_A4", agg))
            if rank == 0:
                print("A3_SMOKE_ABBA_A4 " + json.dumps(agg, separators=(",", ":")), flush=True)

        if warm_holder and not _should_stop_wall(rank, world, device, t_proc0, max_wall_s):
            w_ckpt = warm_holder[0]
            v_steps = 3 if s_steps >= 10 else 2
            v_pair: dict[str, dict] = {}
            for v_tag, a3_on in (("off", False), ("on", True)):
                if _should_stop_wall(rank, world, device, t_proc0, max_wall_s):
                    break
                _, v_summ = run_trial_a4(
                    mode_name=f"smoke_visit_{v_tag}",
                    a3_on=a3_on,
                    start_step=s_steps,
                    steps=v_steps,
                    warmup=1,
                    warm_ckpt_in=w_ckpt,
                    measure_visits=True,
                    **common_kw,
                )
                v_pair[v_tag] = {
                    "sd_l1_match": v_summ["sd_l1_match"],
                    "visit_ms": v_summ.get("visit_ms", {}),
                }
            if (
                "off" in v_pair
                and "on" in v_pair
                and v_pair["off"].get("visit_ms")
                and v_pair["on"].get("visit_ms")
            ):
                v_pair["delta_full_visit_ms"] = round(
                    float(v_pair["off"]["visit_ms"]["full_visit_ms"])
                    - float(v_pair["on"]["visit_ms"]["full_visit_ms"]),
                    3,
                )
                v_pair["delta_12visits_per_step_ms"] = round(12.0 * v_pair["delta_full_visit_ms"], 3)
            if v_pair:
                out_lines.append(("A3_SMOKE_VISIT_A4", v_pair))
                if rank == 0:
                    print("A3_SMOKE_VISIT_A4 " + json.dumps(v_pair, separators=(",", ":")), flush=True)
        warm_holder.clear()
        gc.collect()
        restore_130m_clock_stack()
        return out_lines

    # Full suite: Part I (200-step cold ABBA on 1.2B gd_a2 + sac_full + A4)
    c_steps = max(4, int(cold_steps))
    c_warm = min(20, max(1, c_steps // 10))
    warm_holder = []
    cold_res: dict[str, tuple[list[float], dict]] = {}
    for arm_name, a3_on in arms:
        if _should_stop_wall(rank, world, device, t_proc0, max_wall_s):
            break
        cap = warm_holder if arm_name == "D_off" else None
        l_avg, summ = run_trial_a4(
            mode_name=f"cold200_{arm_name}",
            a3_on=a3_on,
            start_step=0,
            steps=c_steps,
            warmup=c_warm,
            capture_warm_out=cap,
            warmup_opt=(arm_name == "A_off"),
            **common_kw,
        )
        cold_res[arm_name] = (l_avg, summ)
        out_lines.append(("A3_12B_COLD_ARM_A4", {
            "arm": arm_name,
            "med_ms": summ["med_ms"],
            "loss_step1": summ["loss_step1"],
            "loss_final": summ["loss_final"],
            "peak_reserved_gb": summ["peak_reserved_gb"],
            "wall_s": summ["wall_s"],
        }))
        if rank == 0:
            print("A3_12B_COLD200_ARM_A4 " + json.dumps(summ, separators=(",", ":")), flush=True)

    if len(cold_res) == 4:
        cold_agg = summarize_abba_4arm(f"cold{c_steps}_gda2_sac_a4", cold_res)
        out_lines.append(("A3_12B_COLD200_ABBA_A4", cold_agg))
        if rank == 0:
            print("A3_12B_COLD200_ABBA_A4 " + json.dumps(cold_agg, separators=(",", ":")), flush=True)

    # Part II (40-step warm ABBA on post-step-200 1.2B gd_a2 + sac_full + A4 checkpoint, warmup=10 -> steps 11..40)
    if warm_holder and not _should_stop_wall(rank, world, device, t_proc0, max_wall_s):
        w_ckpt = warm_holder[0]
        w_steps = min(40, max(4, c_steps // 5))
        w_warm = min(10, max(1, w_steps // 4))
        warm_res: dict[str, tuple[list[float], dict]] = {}
        for arm_name, a3_on in arms:
            if _should_stop_wall(rank, world, device, t_proc0, max_wall_s):
                break
            l_avg, summ = run_trial_a4(
                mode_name=f"warm40_{arm_name}",
                a3_on=a3_on,
                start_step=c_steps,
                steps=w_steps,
                warmup=w_warm,
                warm_ckpt_in=w_ckpt,
                **common_kw,
            )
            warm_res[arm_name] = (l_avg, summ)
            if rank == 0:
                print("A3_12B_WARM40_ARM_A4 " + json.dumps(summ, separators=(",", ":")), flush=True)

        if len(warm_res) == 4:
            warm_agg = summarize_abba_4arm(f"warm{w_steps}_gda2_sac_a4", warm_res)
            out_lines.append(("A3_12B_WARM40_ABBA_A4", warm_agg))
            if rank == 0:
                print("A3_12B_WARM40_ABBA_A4 " + json.dumps(warm_agg, separators=(",", ":")), flush=True)

        # Part III (10-step per-block visit breakdown on warm checkpoint: full-attn L3/L9/L15 vs sliding)
        if not _should_stop_wall(rank, world, device, t_proc0, max_wall_s):
            v_steps = min(10, max(3, w_steps // 4))
            v_warm = min(3, max(1, v_steps // 3))
            v_pair = {}
            for v_tag, a3_on in (("off", False), ("on", True)):
                if _should_stop_wall(rank, world, device, t_proc0, max_wall_s):
                    break
                _, v_summ = run_trial_a4(
                    mode_name=f"visit10_{v_tag}",
                    a3_on=a3_on,
                    start_step=c_steps,
                    steps=v_steps,
                    warmup=v_warm,
                    warm_ckpt_in=w_ckpt,
                    measure_visits=True,
                    **common_kw,
                )
                v_pair[v_tag] = v_summ.get("visit_ms", {})
            if "off" in v_pair and "on" in v_pair and v_pair["off"] and v_pair["on"]:
                v_pair["delta_full_visit_ms"] = round(
                    float(v_pair["off"]["full_visit_ms"]) - float(v_pair["on"]["full_visit_ms"]), 3
                )
                v_pair["delta_12visits_per_step_ms"] = round(12.0 * v_pair["delta_full_visit_ms"], 3)
            if v_pair:
                out_lines.append(("A3_12B_BLOCK_VISIT_A4", v_pair))
                if rank == 0:
                    print("A3_12B_BLOCK_VISIT_A4 " + json.dumps(v_pair, separators=(",", ":")), flush=True)

        del w_ckpt
    warm_holder.clear()
    gc.collect()
    restore_130m_clock_stack()
    return out_lines


def lines(records: list[tuple[str, dict]]) -> list[str]:
    return [f"{tag} " + json.dumps(payload, separators=(",", ":")) for tag, payload in records]
