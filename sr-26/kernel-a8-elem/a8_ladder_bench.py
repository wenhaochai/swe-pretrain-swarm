"""Area A8 4-Shape Exact-Math Benchmark & Parity Harness (`300M`, `520M`, `1.2B` + `130M` 200-step merge).

Measures `STOCK` (`v1_130m + gd_g1h128`, `NANOTB_DISABLE_A8_OVERLAP=1`) vs `A8` (`gd_g1h128 + a8_bwd_overlap`)
on the exact same 8xH100 node from identical `seed = 0` weights, RNG, and data stream (`20` warmup + `20` timed
steps per arm on `300M / 520M / 1.2B`, paired with `200` full steps on `130M` in `train.py`).

Uses non-blocking `torch.cuda.Event(enable_timing=True)` markers on the compute stream (`ev_bwd_end -> ev_step_end`)
synchronized only after each step finishes so backward-to-optimizer multi-stream overlap runs 100% undisturbed while
recording both whole-step `ms/step` (`max over ranks`) and exposed post-backward optimizer+NCCL tail `ms`.
"""
from __future__ import annotations

import gc
import json
import math
import os
import time
import traceback
import types

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ

LADDER_SPECS: dict[str, dict] = {
    "130m": dict(
        label="130M",
        layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64,
        qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0, host_ref_ms=199.0,
    ),
    "300m": dict(
        label="300M",
        layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64,
        qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0, host_ref_ms=335.0,
    ),
    "520m": dict(
        label="520M",
        layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64,
        qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=0, host_ref_ms=1839.0,
    ),
    "1_2b": dict(
        label="1.2B",
        layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128,
        qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=1, host_ref_ms=3647.0,
    ),
}


def _run_one_shape(
    shape_key: str,
    *,
    stream,
    ctok,
    surf_rows_all: torch.Tensor,
    phi_lut_gpu: torch.Tensor,
    has_conj_vocab: bool,
    device: torch.device,
    rank: int,
    world: int,
    seed: int,
    lr_mult: float,
    seq_len: int,
    ce_chunk: int,
    mtp_cap: int,
    kernel_set: str,
    warmup_steps: int,
    measure_steps: int,
    build_model_config_fn,
    loader_cls,
    mtp_adapter_cls,
    step_wsd_fn,
    aux_sched_fn,
) -> dict:
    spec = LADDER_SPECS[shape_key]
    B = int(spec["batch"]) if world == 8 else max(world * int(spec["micro"]), world * max(1, int(spec["batch"]) // 8))
    micro = int(spec["micro"])
    B_local = B // world
    n_micro = B_local // micro
    T = int(seq_len)
    N_micro = micro * T
    eos_id = int(ctok.eos_id)

    if device.type == "cuda" and kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
        cs_list = sorted({int(spec["hidden"]), int(spec["kv_heads"]) * int(spec["head_dim"])})
        obj = [{}, None]
        if rank == 0:
            try:
                ch, _ = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                obj = [ch, None]
            except BaseException as exc:
                tb_s = traceback.format_exc()
                traceback.print_exc()
                obj = [{}, f"{exc!r}\n{tb_s}"]
        if world > 1:
            dist.broadcast_object_list(obj, src=0)
        if obj[1] is not None:
            raise RuntimeError(f"rank 0 select_bwd_impl failed on {shape_key}: {obj[1]}")
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(obj[0])
        torch.cuda.empty_cache()

    _iaf = getattr(M, "inkling_attn_fused", None) or getattr(M, "_FA", None)
    if _iaf is not None:
        if hasattr(_iaf, "_GL_STATE"):
            _iaf._GL_STATE.clear()
        if hasattr(_iaf, "_BOUNDS_CACHE"):
            _iaf._BOUNDS_CACHE.clear()
        if hasattr(_iaf, "_BOUNDS_OWNER"):
            _iaf._BOUNDS_OWNER = (None, None, -1, -1)

    shape_ns = types.SimpleNamespace(
        layers=spec["layers"],
        hidden=spec["hidden"],
        inter=spec["inter"],
        heads=spec["heads"],
        kv_heads=spec["kv_heads"],
        head_dim=spec["head_dim"],
        qk_l2_clip=spec["qk_l2_clip"],
        seq_len=T,
        act_ckpt=spec["act_ckpt"],
    )
    mcfg = build_model_config_fn(shape_ns, ctok)
    total_steps = max(1, stream.n // B)
    n_run = int(warmup_steps) + int(measure_steps)

    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(seed)
    model.surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
    model.head_surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

    mtp_cap_micro = max(16, min(int(mtp_cap) // n_micro, N_micro))
    mtp_mod = mtp_adapter_cls(mcfg["hidden"], eps=mcfg["eps"]).to(device)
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

    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}

    mtp_ws = CK.DenseBF16CEWorkspace(
        chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
    )
    mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)
    ce_chunk_eff = min(int(ce_chunk), N_micro)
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

    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(lr_mult) * sde_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    sched_warm = min(200, max(1, total_steps // 100))

    anneal_min = 0.15
    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)

    ev_bwd_end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
    ev_step_end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None

    def _sync_dev():
        if device.type == "cuda":
            torch.cuda.synchronize()

    def _empty_dev():
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def _reset_peak():
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    try:
        import sr52_muon_ns as SR52
    except ImportError:
        SR52 = None  # type: ignore[assignment]
    try:
        import sr26_optim_elem as SR26
    except ImportError:
        SR26 = None  # type: ignore[assignment]

    ns_impl_choice_shape: dict = {}
    if device.type == "cuda" and SR52 is not None and hasattr(SR52, "select_ns_impl") and hasattr(SR52, "bucket_shapes_for_model"):
        obj_ns = [{}, [], None]
        if rank == 0:
            try:
                _ns_shapes = SR52.bucket_shapes_for_model(model, world)
                ch_ns, ln_ns = SR52.select_ns_impl(device, _ns_shapes, iters=20)
                obj_ns = [ch_ns, ln_ns, None]
            except BaseException as exc:
                tb_ns = traceback.format_exc()
                traceback.print_exc()
                obj_ns = [{}, [], f"{exc!r}\n{tb_ns}"]
        if world > 1:
            dist.broadcast_object_list(obj_ns, src=0)
        if obj_ns[2] is not None:
            raise RuntimeError(f"rank 0 select_ns_impl failed on {shape_key}: {obj_ns[2]}")
        ns_impl_choice_shape = obj_ns[0]
        SR52.NS_IMPL.update(ns_impl_choice_shape)
        if rank == 0:
            for line in obj_ns[1]:
                print(line, flush=True)
        if hasattr(SR52, "clear_workspaces"):
            SR52.clear_workspaces()
        torch.cuda.empty_cache()

    def _run_arm(disable_a8: bool, arm_name: str = 'arm') -> dict:
        model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
        mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
        mtp_flat_buf.zero_()
        for fv, p in zip(mtp_flat_views, mtp_params):
            p.grad = fv

        if SR52 is not None and hasattr(SR52, "set_sr52_enabled"):
            SR52.set_sr52_enabled(OZ, not disable_a8)
        if disable_a8 and SR52 is not None and hasattr(SR52, "clear_workspaces"):
            SR52.clear_workspaces()
            _empty_dev()

        prev_env = os.environ.get("NANOTB_DISABLE_A8_OVERLAP")
        prev_sr26 = os.environ.get("NANOTB_DISABLE_SR26")
        os.environ["NANOTB_DISABLE_A8_OVERLAP"] = "1" if disable_a8 else "0"
        os.environ["NANOTB_DISABLE_SR26"] = "1" if disable_a8 else "0"
        try:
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
        finally:
            if prev_env is None:
                os.environ.pop("NANOTB_DISABLE_A8_OVERLAP", None)
            else:
                os.environ["NANOTB_DISABLE_A8_OVERLAP"] = prev_env
            if prev_sr26 is None:
                os.environ.pop("NANOTB_DISABLE_SR26", None)
            else:
                os.environ["NANOTB_DISABLE_SR26"] = prev_sr26

        if not disable_a8 and SR52 is not None and hasattr(SR52, "ensure_ns_tuned") and device.type == "cuda":
            SR52.ensure_ns_tuned(
                device,
                [tuple(int(x) for x in v.shape) for v in opt.P_sh.values()],
                rank=rank,
                world=world,
                iters=20,
            )

        if getattr(opt, "_a8_overlap", None) is not None and opt._a8_overlap.enabled:
            opt._a8_overlap.bind_mtp_module(mtp_params, mtp_flat_views, mtp_flat_buf)
        if device.type == "cuda":
            opt.warmup_compiled_helpers()

        def _make_mtp_opt():
            use_sr26_mtp = (not disable_a8) and (SR26 is not None)
            m_opt = torch.optim.AdamW(
                mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                fused=(device.type == "cuda" and not use_sr26_mtp),
            )
            if use_sr26_mtp:
                m_opt._sr26_mtp_engine = SR26.make_mtp_adam_engine(
                    m_opt, mtp_params, mtp_flat_buf, max_grad_norm=1.0
                )
            return m_opt

        mtp_opt = _make_mtp_opt()

        def _step_once(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
            t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_fn(
                step_1idx=step_1idx, total_steps=total_steps, peak_lr=peak_lr,
                warmup_steps=sched_warm, anneal_min=anneal_min,
            )
            if zero_lr:
                lr_cur = 0.0
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = aux_sched_fn(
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
                mtp_used_last: list[torch.nn.Parameter] = []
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
                        if is_last:
                            mtp_used_last.extend(mtp_mod.head2.parameters())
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
                        if is_last:
                            mtp_used_last.extend(mtp_mod.head3.parameters())

                a8_overlapped = False
                if is_last:
                    mtp_lr_cur = (peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))) if (mtp_active and lr_cur > 0.0) else 0.0
                    gW_src = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
                    a8_overlapped = getattr(opt, 'begin_backward_overlap', lambda **kw: False)(
                        lr=lr_cur,
                        adam_lr=adam_lr_cur,
                        gW_full_or_pad=gW_src,
                        head_works_list=head_works,
                        mom_cd_frac=mom_cd_cur,
                        batch_mult=batch_mult,
                        fball_radius_scale=1.0,
                        mtp_active=mtp_active,
                        mtp_used_params=mtp_used_last,
                        mtp_opt=mtp_opt,
                        mtp_lr=mtp_lr_cur,
                    )
                tot_m.backward()

            t_bwd_cpu = time.perf_counter()
            if ev_bwd_end is not None:
                ev_bwd_end.record()

            mtp_work = None
            if mtp_active and not a8_overlapped and world > 1:
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        if p.grad is not None:
                            fv.copy_(p.grad)
                        p.grad = fv
                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

            gW_src = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
            opt.step(
                lr_cur, adam_lr_cur, gW_src, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
            )

            if mtp_active and not a8_overlapped:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    mtp_eng = getattr(mtp_opt, "_sr26_mtp_engine", None)
                    if mtp_eng is not None and mtp_eng.use_triton:
                        pg0 = mtp_opt.param_groups[0]
                        b1_m, b2_m = pg0.get("betas", (0.9, 0.98))
                        mtp_eng.step_and_clip(
                            lr_0=mtp_lr, wd_0=float(pg0.get("weight_decay", 0.01)),
                            lr_1=mtp_lr, wd_1=float(pg0.get("weight_decay", 0.01)),
                            b1=float(b1_m), b2=float(b2_m), eps=float(pg0.get("eps", 1e-8)),
                            adam_opt=mtp_opt,
                        )
                    else:
                        mtp_norm = mtp_flat_buf.norm()
                        mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                        for grp in mtp_opt.param_groups:
                            grp["lr"] = mtp_lr
                        mtp_opt.step()

            if ev_step_end is not None:
                ev_step_end.record()
            return loss_step, (time.perf_counter() - t_bwd_cpu) * 1000.0

        # Untimed zero-LR compile step + exact state restoration
        w_ld = loader_cls(stream, B, rank, world, 42 + seed, start_step=0, pin=(device.type == "cuda"))
        wb_ids, wb_cats = w_ld.next(device)
        w_ld.stop()
        model.train()
        _step_once(wb_ids, wb_cats, step_1idx=1, zero_lr=True)
        _sync_dev()
        del wb_ids, wb_cats

        model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
        mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()
        gc.collect()
        _empty_dev()
        _reset_peak()

        torch.manual_seed(133700 + seed * 100 + rank)
        np.random.seed(133700 + seed * 100 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(133700 + seed * 100 + rank)
        ld = loader_cls(stream, B, rank, world, 42 + seed, start_step=0, pin=(device.type == "cuda"))
        model.train()

        ms_loc: list[float] = []
        opt_ms_loc: list[float] = []
        ls_gpu: list[torch.Tensor] = []
        for s_i in range(n_run):
            ids_b, cats_b = ld.next(device)
            _sync_dev()
            t0 = time.perf_counter()
            ls_v, opt_cpu_ms = _step_once(ids_b, cats_b, step_1idx=s_i + 1, zero_lr=False)
            _sync_dev()
            ms_loc.append((time.perf_counter() - t0) * 1000.0)
            opt_ms_loc.append(float(ev_bwd_end.elapsed_time(ev_step_end)) if ev_bwd_end is not None else opt_cpu_ms)
            ls_gpu.append(ls_v.detach())
            if rank == 0 and ((s_i + 1) == 1 or (s_i + 1) % 25 == 0 or (s_i + 1) == n_run):
                try:
                    print(
                        "A8_ARM_HEARTBEAT "
                        + json.dumps({
                            "shape": spec["label"],
                            "arm": arm_name,
                            "step": s_i + 1,
                            "n_run": n_run,
                            "ms_r0": round(ms_loc[-1], 2),
                            "opt_ms_r0": round(opt_ms_loc[-1], 2),
                            "loss_r0": round(float(ls_gpu[-1].item()), 6),
                        }),
                        flush=True,
                    )
                except Exception:
                    traceback.print_exc()
        ld.stop()

        peak_gb_loc = float(torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
        t_ms = torch.tensor(ms_loc, dtype=torch.float64, device=device)
        t_opt_ms = torch.tensor(opt_ms_loc, dtype=torch.float64, device=device)
        t_peak = torch.tensor([peak_gb_loc], dtype=torch.float64, device=device)
        t_ls_r0 = torch.stack(ls_gpu).to(torch.float64)
        t_ls_mean = t_ls_r0.clone()
        if world > 1:
            dist.all_reduce(t_ms, op=dist.ReduceOp.MAX)
            dist.all_reduce(t_opt_ms, op=dist.ReduceOp.MAX)
            dist.all_reduce(t_peak, op=dist.ReduceOp.MAX)
            dist.all_reduce(t_ls_mean, op=dist.ReduceOp.AVG)

        out = {
            "ms_max": t_ms.cpu().tolist(),
            "opt_ms_max": t_opt_ms.cpu().tolist(),
            "peak_gb": float(t_peak.item()),
            "ls_mean": t_ls_mean.cpu().tolist(),
            "ls_r0": t_ls_r0.cpu().tolist(),
        }
        if getattr(opt, "_a8_overlap", None) is not None:
            opt._a8_overlap.destroy_comm_groups()
        if SR52 is not None and hasattr(SR52, "clear_workspaces"):
            SR52.clear_workspaces()
        if rank == 0:
            try:
                _w_hb = min(int(warmup_steps), max(0, len(out["ms_max"]) - 1))
                print(
                    "A8_ARM_DONE "
                    + json.dumps({
                        "shape": spec["label"],
                        "arm": arm_name,
                        "median_ms_after_warm_max_rank": round(float(np.median(out["ms_max"][_w_hb:])), 3),
                        "opt_ms_after_warm_max_rank": round(float(np.median(out["opt_ms_max"][_w_hb:])), 3),
                        "step1_loss_mean": round(float(out["ls_mean"][0]), 6),
                        "final_loss_mean": round(float(out["ls_mean"][-1]), 6),
                        "peak_gb": round(float(out["peak_gb"]), 2),
                    }),
                    flush=True,
                )
            except Exception:
                traceback.print_exc()
        del mtp_opt, opt
        gc.collect()
        _empty_dev()
        return out

    is_4arm_baab = True
    ref2 = None
    cand2 = None
    try:
        ref = _run_arm(disable_a8=True, arm_name="ref1")
        cand = _run_arm(disable_a8=False, arm_name="cand1")
        if is_4arm_baab:
            cand2 = _run_arm(disable_a8=False, arm_name="cand2")
            ref2 = _run_arm(disable_a8=True, arm_name="ref2")
    finally:
        if SR52 is not None and hasattr(SR52, "set_sr52_enabled"):
            SR52.set_sr52_enabled(OZ, True)
        if SR52 is not None and hasattr(SR52, "clear_workspaces"):
            SR52.clear_workspaces()
        del init_sd, init_mtp_sd, gW_acc, ce_ws, mtp_ws, mtp_zero_amask, mtp_mod, model
        if _iaf is not None:
            if hasattr(_iaf, "_GL_STATE"):
                _iaf._GL_STATE.clear()
            if hasattr(_iaf, "_BOUNDS_CACHE"):
                _iaf._BOUNDS_CACHE.clear()
            if hasattr(_iaf, "_BOUNDS_OWNER"):
                _iaf._BOUNDS_OWNER = (None, None, -1, -1)
        if device.type == "cuda" and hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
            torch._dynamo.reset()
            torch._dynamo.config.cache_size_limit = max(
                256, int(getattr(torch._dynamo.config, "cache_size_limit", 8))
            )
            if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
                torch._dynamo.config.accumulated_cache_size_limit = max(
                    1024, int(torch._dynamo.config.accumulated_cache_size_limit)
                )
            OZ._sr52_stock_compiled = None
            M.compile_blocks()
            OZ.compile_optim_helpers()
        gc.collect()
        _empty_dev()

    w0 = int(warmup_steps)
    ref1_med = float(np.median(ref["ms_max"][w0:]))
    cand1_med = float(np.median(cand["ms_max"][w0:]))
    ref1_opt_med = float(np.median(ref["opt_ms_max"][w0:]))
    cand1_opt_med = float(np.median(cand["opt_ms_max"][w0:]))
    if ref2 is not None and cand2 is not None:
        ref2_med = float(np.median(ref2["ms_max"][w0:]))
        cand2_med = float(np.median(cand2["ms_max"][w0:]))
        ref2_opt_med = float(np.median(ref2["opt_ms_max"][w0:]))
        cand2_opt_med = float(np.median(cand2["opt_ms_max"][w0:]))
        ref_med = 0.5 * (ref1_med + ref2_med)
        cand_med = 0.5 * (cand1_med + cand2_med)
        ref_opt_med = 0.5 * (ref1_opt_med + ref2_opt_med)
        cand_opt_med = 0.5 * (cand1_opt_med + cand2_opt_med)
        ref_peak = max(ref["peak_gb"], ref2["peak_gb"])
        cand_peak = max(cand["peak_gb"], cand2["peak_gb"])
    else:
        ref_med, cand_med = ref1_med, cand1_med
        ref_opt_med, cand_opt_med = ref1_opt_med, cand1_opt_med
        ref_peak, cand_peak = ref["peak_gb"], cand["peak_gb"]

    d_mean = [abs(cand["ls_mean"][i] - ref["ls_mean"][i]) for i in range(n_run)]
    d_r0 = [abs(cand["ls_r0"][i] - ref["ls_r0"][i]) for i in range(n_run)]

    res_dict = {
        "shape": spec["label"],
        "shape_key": shape_key,
        "dims": f"({spec['layers']}, {spec['hidden']}, {spec['inter']}, {spec['heads']}/{spec['kv_heads']}, {spec['head_dim']}; B={B}, micro={micro}, ckpt={'split' if spec['act_ckpt'] else 'none'})",
        "arm_order": "BAAB_4arm" if is_4arm_baab else "BA_2arm",
        "warmup_steps": w0,
        "measured_steps": int(measure_steps),
        "host_ref_ms": spec["host_ref_ms"],
        "ref_median_ms_after20_max_rank": round(ref_med, 3),
        "cand_median_ms_after20_max_rank": round(cand_med, 3),
        "speedup_ratio": round(ref_med / max(1e-6, cand_med), 5),
        "delta_ms_per_step": round(cand_med - ref_med, 3),
        "ref_opt_exposed_ms_after20_max_rank": round(ref_opt_med, 3),
        "cand_opt_exposed_ms_after20_max_rank": round(cand_opt_med, 3),
        "opt_exposed_saved_ms": round(ref_opt_med - cand_opt_med, 3),
        "step1_abs_dloss_mean": round(d_mean[0], 8),
        "max_abs_dloss_mean": round(max(d_mean), 6),
        "final_abs_dloss_mean": round(d_mean[-1], 6),
        "step1_abs_dloss_r0": round(d_r0[0], 8),
        "max_abs_dloss_r0": round(max(d_r0), 6),
        "ref_peak_mem_gb": round(ref_peak, 2),
        "cand_peak_mem_gb": round(cand_peak, 2),
        "delta_peak_mem_gb": round(cand_peak - ref_peak, 2),
        "ns_impl_choice": {str(k): v for k, v in ns_impl_choice_shape.items()},
    }
    if ref2 is not None and cand2 is not None:
        d_base_self = [abs(ref2["ls_mean"][i] - ref["ls_mean"][i]) for i in range(n_run)]
        d_cand_self = [abs(cand2["ls_mean"][i] - cand["ls_mean"][i]) for i in range(n_run)]
        d_cross2 = [abs(cand2["ls_mean"][i] - ref2["ls_mean"][i]) for i in range(n_run)]
        d_cross12 = [abs(cand["ls_mean"][i] - ref2["ls_mean"][i]) for i in range(n_run)]
        d_cross21 = [abs(cand2["ls_mean"][i] - ref["ls_mean"][i]) for i in range(n_run)]
        self_max_band = max(max(d_base_self), max(d_cand_self))
        self_fin_band = max(d_base_self[-1], d_cand_self[-1])
        res_dict.update({
            "cross12_max_abs_dloss": round(max(d_cross12), 6),
            "cross12_final_abs_dloss": round(d_cross12[-1], 6),
            "cross21_max_abs_dloss": round(max(d_cross21), 6),
            "cross21_final_abs_dloss": round(d_cross21[-1], 6),
            "ref1_median_ms": round(ref1_med, 3),
            "cand1_median_ms": round(cand1_med, 3),
            "cand2_median_ms": round(cand2_med, 3),
            "ref2_median_ms": round(ref2_med, 3),
            "base_self_step1_abs_dloss": round(d_base_self[0], 8),
            "base_self_max_abs_dloss": round(max(d_base_self), 6),
            "base_self_final_abs_dloss": round(d_base_self[-1], 6),
            "cand_self_step1_abs_dloss": round(d_cand_self[0], 8),
            "cand_self_max_abs_dloss": round(max(d_cand_self), 6),
            "cand_self_final_abs_dloss": round(d_cand_self[-1], 6),
            "cross2_max_abs_dloss": round(max(d_cross2), 6),
            "cross2_final_abs_dloss": round(d_cross2[-1], 6),
            "self_band_max_abs_dloss": round(self_max_band, 6),
            "self_band_final_abs_dloss": round(self_fin_band, 6),
        })
    return res_dict


def run_ladder_benchmark(
    *,
    stream,
    ctok,
    canon_lut: np.ndarray,
    phi_arr: np.ndarray,
    device: torch.device,
    rank: int,
    world: int,
    seed: int,
    lr_mult: float,
    seq_len: int,
    ce_chunk: int,
    mtp_cap: int,
    kernel_set: str,
    saved_sconv_bwd_choice: dict,
    warmup_steps: int,
    measure_steps: int,
    out_dir: str,
    build_model_config_fn,
    loader_cls,
    mtp_adapter_cls,
    step_wsd_fn,
    aux_sched_fn,
    shapes: tuple[str, ...] = ("300m", "520m", "1_2b"),
) -> dict[str, dict]:
    """Runs same-node `STOCK` vs `A8` across `300M / 520M / 1.2B` before `clock.init()` and restores state."""
    try:
        import sr52_muon_ns as _SR52_MOD
        saved_ns_impl = dict(_SR52_MOD.NS_IMPL)
    except ImportError:
        _SR52_MOD = None  # type: ignore[assignment]
        saved_ns_impl = {}

    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        ctok.bos_id,
        ctok.eos_id,
    )
    surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

    results: dict[str, dict] = {}
    t_all0 = time.perf_counter()
    for sk in shapes:
        t_s0 = time.perf_counter()
        res = _run_one_shape(
            sk,
            stream=stream,
            ctok=ctok,
            surf_rows_all=surf_rows_all,
            phi_lut_gpu=phi_lut_gpu,
            has_conj_vocab=has_conj_vocab,
            device=device,
            rank=rank,
            world=world,
            seed=seed,
            lr_mult=lr_mult,
            seq_len=seq_len,
            ce_chunk=ce_chunk,
            mtp_cap=mtp_cap,
            kernel_set=kernel_set,
            warmup_steps=warmup_steps,
            measure_steps=measure_steps,
            build_model_config_fn=build_model_config_fn,
            loader_cls=loader_cls,
            mtp_adapter_cls=mtp_adapter_cls,
            step_wsd_fn=step_wsd_fn,
            aux_sched_fn=aux_sched_fn,
        )
        res["bench_wall_s"] = round(time.perf_counter() - t_s0, 2)
        results[res["shape"]] = res
        if rank == 0:
            try:
                print(f"A8_SHAPE_RESULT {res['shape']} " + json.dumps(res), flush=True)
            except Exception:
                traceback.print_exc()
        if world > 1:
            dist.barrier()

    del surf_rows_all, phi_lut_gpu
    inkling_static_sconv.BWD_IMPL.clear()
    inkling_static_sconv.BWD_IMPL.update(saved_sconv_bwd_choice)
    if _SR52_MOD is not None:
        _SR52_MOD.NS_IMPL.clear()
        _SR52_MOD.NS_IMPL.update(saved_ns_impl)
        if hasattr(_SR52_MOD, "clear_workspaces"):
            _SR52_MOD.clear_workspaces()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    if rank == 0:
        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "a8_ladder_300m_520m_1_2b.json"), "w", encoding="utf-8") as f:
                json.dump({"wall_s": round(time.perf_counter() - t_all0, 2), "shapes": results}, f, indent=2)
        except Exception:
            traceback.print_exc()
    return results
