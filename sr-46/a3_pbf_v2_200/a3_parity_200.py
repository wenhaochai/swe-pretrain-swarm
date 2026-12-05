"""200-step seed=0 8xH100 DDP parity & steady-state ms/step harness for A3 Part B (@sr-69 Part A + @sr-46 Part B).

Verifies Rule 12(b) & 12(c) across all four main-line ladder shapes on the exact same 8xH100 node:
  - `130m`: layers=12 [10+2], hidden=512,  inter=576,  heads=8,  kv_heads=2, head_dim=64,  batch=16, micro=2, act_ckpt=0
  - `300m`: layers=12 [10+2], hidden=768,  inter=2688, heads=12, kv_heads=4, head_dim=64,  batch=16, micro=2, act_ckpt=0
  - `520m`: layers=24 [20+4], hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64,  batch=32, micro=1, act_ckpt=0
  - `1_2b`: layers=18 [15+3], hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, batch=32, micro=1, act_ckpt=1

For each shape, compares from identical `seed=0` weights, data stream, WSD schedule, Inductor binaries, and per-rank RNG:
  1. `g1_base` : `FAR_INPLACE=False, A3_PARTB_FUSED=False` (`gd_g1` / `gd_g1h128` baseline)
  2. `part_a`  : `FAR_INPLACE=True,  A3_PARTB_FUSED=False` (`@sr-69` Part A `FAR_INPLACE` alone)
  3. `part_ab` : `FAR_INPLACE=True,  A3_PARTB_FUSED=True`  (`@sr-69` Part A + `@sr-46` Part B fusions)
"""
from __future__ import annotations

import gc
import json
import math
import statistics
import time
import traceback
import types

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_attn_fused as F_attn
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr20_full_attn_bwd as _SR20
import sr46_a3_inplace_fusions as _PBF

LADDER_SPECS = {
    "130m": dict(layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64, batch=16, micro=2, act_ckpt=0),
    "300m": dict(layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64, batch=16, micro=2, act_ckpt=0),
    "520m": dict(layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64, batch=32, micro=1, act_ckpt=0),
    "1_2b": dict(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, batch=32, micro=1, act_ckpt=1),
}

_SCONV_CACHE: dict[tuple[int, tuple[int, ...]], dict] = {}


SUITE_MODES = [
    # (mode_name, far_inplace, partb_fused, partc_on, v2_on, static_plan, reset_compile)
    ("g1_base", False, False, False, False, False, True),
    ("part_abc_v1", True, True, True, False, False, True),
    ("part_abc_v2", True, True, True, True, False, True),
    ("part_abc_v2_static", True, True, True, True, True, True),
]


def set_a3_mode(
    far_inplace: bool,
    partb_fused: bool,
    partc_on: bool = True,
    v2_on: bool = True,
    static_plan: bool = False,
) -> None:
    A = F_attn.InklingAttnFused
    A.FAR_INPLACE = bool(far_inplace)
    A.A3_PARTB_FUSED = bool(partb_fused)
    A.A3_PARTC_BWD = bool(partc_on)
    A.A3_BWD_EMPTY = True
    A.FAR_PACK_GQA = None
    _PBF.USE_V2 = bool(v2_on)
    _SR20.ENABLE_SR20_A3 = bool(partc_on)
    _SR20.ENABLE_FULL_QSR_FUSE = False
    _SR20.STATIC_HOPPER_PLAN = bool(static_plan)
    F_attn._BOUNDS_CACHE.clear()
    F_attn._BOUNDS_OWNER = (None, None, -1, -1)
    _SR20._FWD_PLAN_CACHE.clear()
    _SR20._BWD_PLAN_CACHE.clear()
    _SR20._BWD_SCRATCH.clear()


def ensure_sconv_impl(hidden: int, kv_heads: int, head_dim: int, N_micro: int, rank: int, world: int, device: torch.device) -> dict:
    if device.type != "cuda":
        inkling_static_sconv.BWD_IMPL.clear()
        return {}
    cs_list = tuple(sorted({int(hidden), int(kv_heads) * int(head_dim)}))
    key = (int(N_micro), cs_list)
    if key not in _SCONV_CACHE:
        obj = [{}]
        if rank == 0:
            try:
                ch, _ = inkling_static_sconv.select_bwd_impl(device, list(cs_list), N=N_micro, iters=20)
                obj = [ch]
            except Exception:
                traceback.print_exc()
                obj = [{}]
        if world > 1:
            dist.broadcast_object_list(obj, src=0)
        _SCONV_CACHE[key] = obj[0] or {}
        torch.cuda.empty_cache()
    inkling_static_sconv.BWD_IMPL.clear()
    inkling_static_sconv.BWD_IMPL.update(_SCONV_CACHE[key])
    return _SCONV_CACHE[key]


def summarize_steps(losses_avg: list[float], step_ms_max: list[float], warmup: int = 20) -> dict:
    steady = step_ms_max[warmup:] if len(step_ms_max) > warmup else step_ms_max
    steady_sorted = sorted(steady)
    n_st = len(steady_sorted)
    p10 = steady_sorted[max(0, int(0.10 * (n_st - 1)))] if n_st else 0.0
    p90 = steady_sorted[min(n_st - 1, int(0.90 * (n_st - 1)))] if n_st else 0.0
    return {
        "steps": len(step_ms_max),
        "warmup_steps_skipped": warmup,
        "med_ms": round(statistics.median(steady), 3) if steady else 0.0,
        "mean_ms": round(statistics.fmean(steady), 3) if steady else 0.0,
        "p10_ms": round(p10, 3),
        "p90_ms": round(p90, 3),
        "loss_step1": round(losses_avg[0], 6) if losses_avg else 0.0,
        "loss_step50": round(losses_avg[min(49, len(losses_avg) - 1)], 6) if losses_avg else 0.0,
        "loss_step100": round(losses_avg[min(99, len(losses_avg) - 1)], 6) if losses_avg else 0.0,
        "loss_final": round(losses_avg[-1], 6) if losses_avg else 0.0,
    }


def compare_against_ref(ref_losses: list[float], ref_summary: dict, cand_losses: list[float], cand_summary: dict) -> dict:
    n = min(len(ref_losses), len(cand_losses))
    diffs = [abs(cand_losses[i] - ref_losses[i]) for i in range(n)]
    d1 = diffs[0] if diffs else 0.0
    dmax = max(diffs) if diffs else 0.0
    dmax_step = (diffs.index(dmax) + 1) if diffs else 0
    dfinal = diffs[-1] if diffs else 0.0
    b_ms = float(ref_summary["med_ms"])
    c_ms = float(cand_summary["med_ms"])
    return {
        "dloss_step1": float(f"{d1:.6g}"),
        "dloss_max": float(f"{dmax:.6g}"),
        "dloss_max_step": int(dmax_step),
        "dloss_final": float(f"{dfinal:.6g}"),
        "parity_pass": bool(d1 <= 1e-4 and dmax <= 0.14 and dfinal <= 0.01),
        "delta_med_ms": round(b_ms - c_ms, 3),
        "speedup_x": round(b_ms / max(1e-6, c_ms), 4),
        "speedup_pct": round(100.0 * (b_ms - c_ms) / max(1e-6, b_ms), 3),
    }


def run_trial(
    *,
    size_name: str,
    spec: dict,
    mode_name: str,
    far_inplace: bool,
    partb_fused: bool,
    partc_on: bool = False,
    v2_on: bool = True,
    static_plan: bool = False,
    reset_compile: bool,
    steps: int,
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
) -> tuple[list[float], list[float], dict]:
    t_trial0 = time.perf_counter()
    set_a3_mode(far_inplace=far_inplace, partb_fused=partb_fused, partc_on=partc_on, v2_on=v2_on, static_plan=static_plan)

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

    ensure_sconv_impl(spec["hidden"], spec["kv_heads"], spec["head_dim"], N_micro, rank, world, device)
    if reset_compile:
        torch._dynamo.reset()
        if base_args.compile:
            M.compile_blocks()
            OZ.compile_optim_helpers()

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
    if base_args.compile and reset_compile:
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
            mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
            fused=(device.type == "cuda"),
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

    is_cuda = (device.type == "cuda")
    model.train()
    if base_args.compile and is_cuda:
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
        warm_loader = loader_cls(stream, B, rank, world, 42 + seed, start_step=0, pin=True)
        b_ids, b_cats = warm_loader.next(device)
        warm_loader.stop()
        run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
        torch.cuda.synchronize()
        model.load_state_dict(init_sd)
        mtp_mod.load_state_dict(init_mtp_sd)
        del init_sd, init_mtp_sd, b_ids, b_cats
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()

    torch.manual_seed(133700 + seed * 100 + rank)
    np.random.seed(133700 + seed * 100 + rank)
    if is_cuda:
        torch.cuda.manual_seed(133700 + seed * 100 + rank)
        torch.cuda.reset_peak_memory_stats(device)
    if world > 1:
        dist.barrier()

    loader = loader_cls(stream, B, rank, world, 42 + seed, start_step=0, pin=is_cuda)
    losses_gpu: list[torch.Tensor] = []
    step_ms_local: list[float] = []
    try:
        for s_idx in range(steps):
            ids_bl, cats_bl = loader.next(device)
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            loss_t = run_step(ids_bl, cats_bl, step_1idx=s_idx + 1, zero_lr=False)
            if is_cuda:
                torch.cuda.synchronize()
            step_ms_local.append((time.perf_counter() - t0) * 1000.0)
            losses_gpu.append(loss_t.detach())
    finally:
        loader.stop()

    losses_vec = torch.stack(losses_gpu).float()
    if world > 1:
        dist.all_reduce(losses_vec, op=dist.ReduceOp.AVG)
    losses_avg = [float(x) for x in losses_vec.cpu().tolist()]
    if any(not math.isfinite(x) for x in losses_avg):
        raise RuntimeError(f"Non-finite loss in {size_name}/{mode_name}")

    ms_vec = torch.tensor(step_ms_local, dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(ms_vec, op=dist.ReduceOp.MAX)
    step_ms_max = [float(x) for x in ms_vec.cpu().tolist()]

    mem_gb_local = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if is_cuda else 0.0
    mem_vec = torch.tensor([mem_gb_local], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(mem_vec, op=dist.ReduceOp.MAX)
    peak_mem_gb = round(float(mem_vec.item()), 2)

    h_cur, hd_cur = int(spec["heads"]), int(spec["head_dim"])
    fwd_plans_cur = (
        {
            f"s{int(k[6])}m{k[8]}": [int(v[0]), int(v[1]), str(v[2])]
            for k, v in sorted(
                (kv for kv in _SR20._FWD_PLAN_CACHE.items() if len(kv[0]) >= 9 and int(kv[0][2]) == h_cur and int(kv[0][4]) == hd_cur),
                key=lambda kv: (int(kv[0][6]), int(kv[0][8])),
                reverse=True,
            )[:4]
        }
        if partc_on
        else {}
    )
    bwd_plans_cur = (
        {
            f"s{int(k[6])}m{k[7]}": [int(v[0]), int(v[1]), str(v[2])]
            for k, v in sorted(
                (kv for kv in _SR20._BWD_PLAN_CACHE.items() if len(kv[0]) >= 8 and int(kv[0][2]) == h_cur and int(kv[0][4]) == hd_cur),
                key=lambda kv: (int(kv[0][6]), int(kv[0][7])),
                reverse=True,
            )[:4]
        }
        if partc_on
        else {}
    )
    summary = summarize_steps(losses_avg, step_ms_max, warmup=20)
    summary.update({
        "size": size_name,
        "mode": mode_name,
        "far_inplace": bool(far_inplace),
        "a3_partb": bool(partb_fused),
        "a3_partc": bool(partc_on),
        "a3_partb_v2": bool(v2_on),
        "a3_static_plan": bool(static_plan),
        "peak_mem_gb": peak_mem_gb,
        "wall_s": round(time.perf_counter() - t_trial0, 2),
        "fwd_plans": fwd_plans_cur,
        "bwd_plans": bwd_plans_cur,
    })

    del losses_gpu, losses_vec, ms_vec, mem_vec
    del ce_ws, mtp_ws, gW_acc, mtp_opt, mtp_mod, mtp_params, mtp_flat_buf, mtp_flat_views
    del opt, model, surf_rows_all, phi_lut_gpu
    _SR20._BWD_SCRATCH.clear()
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
    if world > 1:
        dist.barrier()
    return losses_avg, step_ms_max, summary


def run_preclock_suite(
    *,
    steps: int,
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
) -> list[dict]:
    """Runs 200-step trials (`g1_base`, `part_a`, `part_ab`) across all 4 ladder shapes (`130m`, `300m`, `520m`, `1_2b`)."""
    records: list[dict] = []
    for size_name in ("130m", "300m", "520m", "1_2b"):
        w_flag = torch.tensor(
            [1 if (rank == 0 and (time.perf_counter() - t_proc0) >= max_wall_s) else 0],
            dtype=torch.int32,
            device=device,
        )
        if world > 1:
            dist.broadcast(w_flag, src=0)
        if bool(w_flag.item()):
            break

        spec = LADDER_SPECS[size_name]
        modes = list(SUITE_MODES)
        modes.append(("g1_base_2", False, False, False, False, False, True))
        base_losses: list[float] | None = None
        base_summary: dict | None = None
        v1_losses: list[float] | None = None
        v1_summary: dict | None = None
        v2_losses: list[float] | None = None
        v2_summary: dict | None = None
        cand_trials: list[tuple[str, list[float], dict]] = []

        for mode_name, far_ip, pb_on, pc_on, v2_on, st_on, reset_c in modes:
            w_flag = torch.tensor(
                [1 if (rank == 0 and (time.perf_counter() - t_proc0) >= max_wall_s) else 0],
                dtype=torch.int32,
                device=device,
            )
            if world > 1:
                dist.broadcast(w_flag, src=0)
            if bool(w_flag.item()):
                break
            losses_avg, _ms_max, summ = run_trial(
                size_name=size_name,
                spec=spec,
                mode_name=mode_name,
                far_inplace=far_ip,
                partb_fused=pb_on,
                partc_on=pc_on,
                v2_on=v2_on,
                static_plan=st_on,
                reset_compile=reset_c,
                steps=steps,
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
            if mode_name == "g1_base":
                base_losses, base_summary = losses_avg, summ
            elif mode_name == "g1_base_2":
                assert base_losses is not None and base_summary is not None
                self_cmp = compare_against_ref(base_losses, base_summary, losses_avg, summ)
                summ["vs_g1_base"] = self_cmp
                abba_losses = [0.5 * (a + b) for a, b in zip(base_losses, losses_avg)]
                abba_summary = {
                    "med_ms": round(0.5 * (float(base_summary["med_ms"]) + float(summ["med_ms"])), 3)
                }
                self_band = max(0.14, float(self_cmp["dloss_max"]))
                for _c_name, c_losses, c_summ in cand_trials:
                    c_vs_abba = compare_against_ref(abba_losses, abba_summary, c_losses, c_summ)
                    c_vs_b2 = compare_against_ref(losses_avg, summ, c_losses, c_summ)
                    c_vs_abba["within_self_rerun_band"] = bool(
                        c_vs_abba["dloss_step1"] <= 1e-4 and c_vs_abba["dloss_max"] <= self_band
                    )
                    c_summ["vs_g1_base_2"] = c_vs_b2
                    c_summ["vs_abba_mean"] = c_vs_abba
                summ["abba_summary"] = {
                    "abba_base_med_ms": abba_summary["med_ms"],
                    "base_self_spread": self_cmp,
                }
            else:
                assert base_losses is not None and base_summary is not None
                summ["vs_g1_base"] = compare_against_ref(base_losses, base_summary, losses_avg, summ)
                cand_trials.append((mode_name, losses_avg, summ))
                if mode_name == "part_abc_v1":
                    v1_losses, v1_summary = losses_avg, summ
                else:
                    if v1_losses is not None and v1_summary is not None:
                        summ["vs_part_abc_v1"] = compare_against_ref(v1_losses, v1_summary, losses_avg, summ)
                    if mode_name == "part_abc_v2":
                        v2_losses, v2_summary = losses_avg, summ
                    elif v2_losses is not None and v2_summary is not None:
                        summ["vs_part_abc_v2"] = compare_against_ref(v2_losses, v2_summary, losses_avg, summ)

            records.append(summ)
            if rank == 0:
                try:
                    print("A3_200STEP " + json.dumps(summ, separators=(",", ":")), flush=True)
                except Exception:
                    traceback.print_exc()

    set_a3_mode(far_inplace=True, partb_fused=True, partc_on=True, v2_on=True, static_plan=True)
    torch._dynamo.reset()
    return records


def _compact_cmp(c: dict | None) -> dict | None:
    if not isinstance(c, dict):
        return c
    out = {
        "d1": c.get("dloss_step1"),
        "dm": c.get("dloss_max"),
        "s": c.get("dloss_max_step"),
        "df": c.get("dloss_final"),
        "ok": c.get("parity_pass"),
        "dms": c.get("delta_med_ms"),
        "x": c.get("speedup_x"),
    }
    if "within_self_rerun_band" in c:
        out["band"] = c["within_self_rerun_band"]
    return out


def _compact_rec(r: dict) -> dict:
    out: dict = {
        "sz": r.get("size"),
        "m": r.get("mode"),
        "med": r.get("med_ms"),
        "mean": r.get("mean_ms"),
        "wall": r.get("wall_s"),
        "mem": r.get("peak_mem_gb"),
        "l1": r.get("loss_step1"),
        "lf": r.get("loss_final"),
    }
    for k_src, k_dst in (
        ("vs_g1_base", "vs_g1"),
        ("vs_part_abc_v1", "vs_v1"),
        ("vs_part_abc_v2", "vs_v2"),
        ("vs_abba_mean", "vs_abba"),
    ):
        if k_src in r:
            out[k_dst] = _compact_cmp(r[k_src])
    if "abba_summary" in r and isinstance(r["abba_summary"], dict):
        out["abba_ms"] = r["abba_summary"].get("abba_base_med_ms")
    return out


def lines(records: list[dict]) -> list[str]:
    out = ["A3_200STEP " + json.dumps(_compact_rec(r), separators=(",", ":")) for r in records]
    by_sz: dict[str, dict[str, dict]] = {}
    for r in records:
        by_sz.setdefault(str(r.get("size", "")), {})[str(r.get("mode", ""))] = r
    for sz in ("130m", "300m", "520m", "1_2b"):
        m = by_sz.get(sz)
        if not m:
            continue
        row: dict = {"sz": sz}
        for mn in ("g1_base", "part_abc_v1", "part_abc_v2", "part_abc_v2_static", "g1_base_2"):
            if mn in m:
                row[mn] = [m[mn].get("med_ms"), m[mn].get("mean_ms"), m[mn].get("wall_s"), m[mn].get("peak_mem_gb")]
        if "part_abc_v2" in m:
            if m["part_abc_v2"].get("fwd_plans"):
                row["fp"] = {k: v[2] if not v[0] else v for k, v in m["part_abc_v2"]["fwd_plans"].items()}
            if m["part_abc_v2"].get("bwd_plans"):
                row["bp"] = {k: v[2] if not v[0] else v for k, v in m["part_abc_v2"]["bwd_plans"].items()}
            if "vs_abba_mean" in m["part_abc_v2"]:
                row["v2_abba"] = _compact_cmp(m["part_abc_v2"]["vs_abba_mean"])
        if "part_abc_v2_static" in m and "vs_abba_mean" in m["part_abc_v2_static"]:
            row["st_abba"] = _compact_cmp(m["part_abc_v2_static"]["vs_abba_mean"])
        if "g1_base_2" in m and "vs_g1_base" in m["g1_base_2"]:
            row["self"] = _compact_cmp(m["g1_base_2"]["vs_g1_base"])
        out.append("A3_SUMMARY " + json.dumps(row, separators=(",", ":")))
    return out
