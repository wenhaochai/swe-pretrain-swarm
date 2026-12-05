"""Area A3 v4 live-stack 8xH100 DDP parity, steady-state ms/step & 1.2B 40-step warm ABBA harness (`sr-46` + `sr-20`).

Benchmarks Area A3 (`gd_a2_a4_a3` vs `gd_a2_a4`) directly on the live `w7880` stack:
  `gd_a2 + host sac_full + A4 [inkling_sconv paired hd=128 pinned to scan_r32_u1_w1, 0 atomics]`
per `#aad67c1 #37/#38` and `#dbc99fe #25`.

Execution order (1.2B FIRST):
  1. `1_2b` (`18L [15+3], D=2048, I=5696, H=16/4, hd=128, B=32, micro=1, sac_full`):
     - `live_off_200` (`gd_a2_a4`, A3 off, 200 steps cold from `seed=0`; saves exact step-200 warm checkpoint)
     - 6-arm 40-step warm `ABBA` (`steps 201..240`, `warmup_skip=10` -> steady `steps 11..40`):
       * `warm40_off_A`   : `gd_a2_a4` (`A3 off`)
       * `warm40_a3_B`    : `gd_a2_a4_a3` (`A3 on`, `FA3_DETERMINISTIC=False`)
       * `warm40_a3_C`    : `gd_a2_a4_a3` (`A3 on`, `FA3_DETERMINISTIC=False` rerun)
       * `warm40_off_D`   : `gd_a2_a4` (`A3 off` rerun)
       * `warm40_a3det_E` : `gd_a2_a4_a3` (`A3 on`, `FA3_DETERMINISTIC=True`)
       * `warm40_a3det_F` : `gd_a2_a4_a3` (`A3 on`, `FA3_DETERMINISTIC=True` rerun)
       Reports `med_ms` (`MAX` over 8 ranks), per-rank `peak_alloc_gb` & `peak_reserved_gb` (`MAX` over 8 ranks),
       `sd_l1_match`, rerun pairs (`A-D`, `B-C`, `E-F`), and all cross pairs (`A-B, A-C, D-B, D-C` & `A-E, A-F, D-E, D-F`).
     - `live_a3_200` (`gd_a2_a4_a3`, A3 on, 200 steps cold from `seed=0`)
     - `live_off_200_2` (`gd_a2_a4`, A3 off, 200 steps cold repeat -> 200-step cold `ABA`)
  2. `520m`, `300m`, `130m`: 200-step `ABA` (`gd_a2_a4` -> `gd_a2_a4_a3` -> `gd_a2_a4`) on `gd_a2 + A4`.
"""
from __future__ import annotations

import copy
import gc
import json
import math
import os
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
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr20_full_attn_bwd as _SR20
import sr35_static_sconv_kv
import sr43_sac_ckpt

LADDER_SPECS = {
    "1_2b": dict(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, batch=32, micro=1, act_ckpt=1),
    "520m": dict(layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64, batch=32, micro=1, act_ckpt=0),
    "300m": dict(layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64, batch=16, micro=2, act_ckpt=0),
    "130m": dict(layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64, batch=16, micro=2, act_ckpt=0),
}

_A4_SCONV_CACHE: dict[tuple[int, int, int, int], dict] = {}
_SHARED_SD_KEYS = ("w_act_tot", "head_act_pad", "adam_state", "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam")


def ensure_a4_sconv_impl(
    hidden: int, kv_heads: int, head_dim: int, N_micro: int, rank: int, world: int, device: torch.device
) -> dict:
    """Configure A4 static/KV/dynamic short-conv kernels with accuracy-checked selectors (no silent fallback)."""
    if device.type != "cuda":
        inkling_static_sconv.BWD_IMPL.clear()
        return {}
    hid_c = int(hidden)
    kv_c = int(kv_heads) * int(head_dim)
    key = (int(N_micro), hid_c, int(kv_heads), int(head_dim))
    if key not in _A4_SCONV_CACHE:
        payload = [None, ""]
        if rank == 0:
            try:
                cs_list = sorted({hid_c, kv_c})
                bwd_ch, _ = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                res_ch, _ = inkling_static_sconv.select_res_bwd_impl(device, [hid_c], N=N_micro, iters=20)
                res3_ch, _ = inkling_static_sconv.select_res3_bwd_impl(device, [hid_c], N=N_micro, iters=20)
                g2_lv = 2 if res3_ch else (1 if res_ch else 0)
                if g2_lv >= 2 and hasattr(inkling_static_sconv, "check_res4_bwd"):
                    ok4, _ = inkling_static_sconv.check_res4_bwd(device, [hid_c], N=N_micro)
                    if hid_c in (ok4 or []):
                        g2_lv = 3
                if g2_lv >= 3 and hasattr(inkling_static_sconv, "check_scale3"):
                    ok5, _ = inkling_static_sconv.check_scale3(device, [hid_c], N=N_micro)
                    if hid_c in (ok5 or []):
                        g2_lv = 4
                fk, bk, _ = sr35_static_sconv_kv.select_kv_impl(int(N_micro), kv_c, device=device, warmup=6, iters=25)
                payload = [
                    {
                        "bwd": bwd_ch,
                        "res": res_ch,
                        "res3": res3_ch,
                        "g2_lv": int(g2_lv),
                        "fk": fk,
                        "bk": bk,
                    },
                    "",
                ]
            except Exception as exc:
                traceback.print_exc()
                payload = [None, repr(exc)]
        if world > 1:
            dist.broadcast_object_list(payload, src=0)
        if payload[0] is None:
            raise RuntimeError(f"A4 selector check failed on key={key}: {payload[1]}")
        _A4_SCONV_CACHE[key] = payload[0]
        torch.cuda.empty_cache()

    cfg = _A4_SCONV_CACHE[key]
    inkling_static_sconv.BWD_IMPL.clear()
    inkling_static_sconv.BWD_IMPL.update(cfg["bwd"])
    inkling_static_sconv.RES_BWD_IMPL.clear()
    inkling_static_sconv.RES_BWD_IMPL.update(cfg["res"])
    inkling_static_sconv.RES3_BWD_IMPL.clear()
    inkling_static_sconv.RES3_BWD_IMPL.update(cfg["res3"])
    g2_lv = int(cfg["g2_lv"])
    M.G2_EPILOGUE = True
    M.G2_KERNEL = True
    M.G2_BWD2 = min(g2_lv, 3)
    M.G2_BOUNDARY = (g2_lv >= 4)
    sr35_static_sconv_kv.FWD_KV_IMPL = cfg["fk"]
    sr35_static_sconv_kv.BWD_KV_IMPL = cfg["bk"]
    sr35_static_sconv_kv.FWD_KV_BY_C[kv_c] = cfg["fk"]
    sr35_static_sconv_kv.BWD_KV_BY_C[kv_c] = cfg["bk"]
    M.set_kv_sconv_mode(True)
    # Keep FWD_IMPL / BWD_IMPL empty so _default_bwd_cfg uses deterministic 0-atomic `scan_r32_u1_w1` on hd=128 paired (#dbc99fe #25 note 4).
    inkling_sconv.FWD_IMPL.clear()
    inkling_sconv.BWD_IMPL.clear()
    inkling_sconv.set_mode(1)
    return cfg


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
        "loss_step20": round(losses_avg[min(19, len(losses_avg) - 1)], 6) if losses_avg else 0.0,
        "loss_step40": round(losses_avg[min(39, len(losses_avg) - 1)], 6) if losses_avg else 0.0,
        "loss_final": round(losses_avg[-1], 6) if losses_avg else 0.0,
    }


def compare_against_ref(ref_losses: list[float], ref_summary: dict, cand_losses: list[float], cand_summary: dict) -> dict:
    n = min(len(ref_losses), len(cand_losses))
    diffs = [abs(cand_losses[i] - ref_losses[i]) for i in range(n)]
    d1 = diffs[0] if diffs else 0.0
    dmax = max(diffs) if diffs else 0.0
    dmax_step = (diffs.index(dmax) + 1) if diffs else 0
    dfinal = diffs[-1] if diffs else 0.0
    drms = math.sqrt(sum(d * d for d in diffs) / max(1, len(diffs))) if diffs else 0.0
    b_ms = float(ref_summary["med_ms"])
    c_ms = float(cand_summary["med_ms"])
    return {
        "dloss_step1": float(f"{d1:.6g}"),
        "dloss_max": float(f"{dmax:.6g}"),
        "dloss_max_step": int(dmax_step),
        "dloss_rms": float(f"{drms:.6g}"),
        "dloss_final": float(f"{dfinal:.6g}"),
        "delta_med_ms": round(b_ms - c_ms, 3),
        "speedup_x": round(b_ms / max(1e-6, c_ms), 4),
        "speedup_pct": round(100.0 * (b_ms - c_ms) / max(1e-6, b_ms), 3),
    }


def _cpu_clone_state(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _cpu_clone_state(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_clone_state(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_clone_state(v) for v in obj)
    return copy.deepcopy(obj)


def _model_l1_checksum(model: torch.nn.Module) -> float:
    tot = 0.0
    for v in model.state_dict().values():
        tot += float(v.detach().float().abs().sum().item())
    return tot


def run_trial(
    *,
    size_name: str,
    spec: dict,
    mode_name: str,
    a3_on: bool,
    fa3_det: bool = False,
    reset_compile: bool,
    steps: int,
    start_step: int = 0,
    warmup_skip: int = 20,
    save_warm_to: dict | None = None,
    warm_state: dict | None = None,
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
    kset = "gd_a2_a4_a3" if a3_on else "gd_a2_a4"
    M.configure_kernel_set(kset, size=size_name)
    _SR20.FA3_DETERMINISTIC = bool(fa3_det)
    inkling_ckpt.set_kernel_set(kset)
    inkling_ckpt.set_mode("sac_full")
    sr43_sac_ckpt._SAC_PLAN_CACHE.clear()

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

    a4_cfg = ensure_a4_sconv_impl(spec["hidden"], spec["kv_heads"], spec["head_dim"], N_micro, rank, world, device)
    if reset_compile:
        torch._dynamo.reset()
        if base_args.compile:
            M.compile_blocks()
            OZ.compile_optim_helpers()
            if device.type == "cuda":
                sr43_sac_ckpt.compile_sac_helpers()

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

    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = True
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
    sd_l1_match: bool | None = None
    if base_args.compile and is_cuda:
        init_sd = None if warm_state is not None else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = None if warm_state is not None else {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
        warm_loader = loader_cls(stream, B, rank, world, 42 + seed, start_step=start_step, pin=True)
        b_ids, b_cats = warm_loader.next(device)
        warm_loader.stop()
        run_step(b_ids, b_cats, step_1idx=start_step + 1, zero_lr=True)
        torch.cuda.synchronize()
        del b_ids, b_cats
        if warm_state is None:
            assert init_sd is not None and init_mtp_sd is not None
            model.load_state_dict(init_sd)
            mtp_mod.load_state_dict(init_mtp_sd)
            del init_sd, init_mtp_sd
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()

    if warm_state is not None:
        if world > 1:
            dist.barrier()
        shared_blob = torch.load(warm_state["shared_path"], map_location="cpu", weights_only=False)
        model.load_state_dict(shared_blob["model_sd"])
        sd_l1_cur = _model_l1_checksum(model)
        sd_l1_match = bool(sd_l1_cur == float(warm_state["sd_l1"]))
        mtp_mod.load_state_dict(shared_blob["mtp_sd"])
        mtp_opt = _make_mtp_opt()
        mtp_opt.load_state_dict(shared_blob["mtp_opt_sd"])
        for st_val in mtp_opt.state.values():
            for k, v in list(st_val.items()):
                if torch.is_tensor(v):
                    st_val[k] = v.to(device)
        mtp_flat_buf.zero_()
        opt.load_rank_state_dict(warm_state["rank_sd"], shared_blob["shared_sd"])
        opt.zero_grads()
        del shared_blob
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

    sr43_sac_ckpt.SAC_STATS["sac_full_visits"] = 0
    rng_seed = 133700 + seed * 100 + rank + start_step * 1000
    torch.manual_seed(rng_seed)
    np.random.seed(rng_seed % (2 ** 31 - 1))
    if is_cuda:
        torch.cuda.manual_seed(rng_seed)
        torch.cuda.reset_peak_memory_stats(device)
    if world > 1:
        dist.barrier()

    loader = loader_cls(stream, B, rank, world, 42 + seed, start_step=start_step, pin=is_cuda)
    losses_gpu: list[torch.Tensor] = []
    step_ms_local: list[float] = []
    try:
        for s_idx in range(steps):
            ids_bl, cats_bl = loader.next(device)
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            loss_t = run_step(ids_bl, cats_bl, step_1idx=start_step + s_idx + 1, zero_lr=False)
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

    mem_alloc_local = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if is_cuda else 0.0
    mem_resv_local = (torch.cuda.max_memory_reserved(device) / (2 ** 30)) if is_cuda else 0.0
    mem_vec = torch.tensor([mem_alloc_local, mem_resv_local], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(mem_vec, op=dist.ReduceOp.MAX)
    peak_alloc_gb = round(float(mem_vec[0].item()), 2)
    peak_reserved_gb = round(float(mem_vec[1].item()), 2)

    if save_warm_to is not None:
        rsd = opt.rank_state_dict()
        shared_path = os.path.join(
            os.environ.get("TMPDIR", "/tmp"),
            f"a3_v4_warm_{size_name}_s{start_step + steps}_{os.getuid()}.pt",
        )
        sd_l1_val = _model_l1_checksum(model)
        save_ok = 1
        if rank == 0:
            try:
                shared_sd = {k: rsd.pop(k) for k in _SHARED_SD_KEYS if k in rsd}
                shared_blob = {
                    "model_sd": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "mtp_sd": {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()},
                    "mtp_opt_sd": _cpu_clone_state(mtp_opt.state_dict()),
                    "shared_sd": _cpu_clone_state(shared_sd),
                }
                torch.save(shared_blob, shared_path)
                del shared_blob
            except Exception:
                traceback.print_exc()
                save_ok = 0
        if world > 1:
            ok_t = torch.tensor([save_ok], dtype=torch.int32, device=device)
            dist.broadcast(ok_t, src=0)
            save_ok = int(ok_t.item())
        if not save_ok:
            raise RuntimeError("Failed to save warm checkpoint on rank 0")
        save_warm_to["shared_path"] = shared_path
        save_warm_to["rank_sd"] = rsd
        save_warm_to["sd_l1"] = sd_l1_val
        save_warm_to["start_step"] = start_step + steps

    scratch_entries = int(len(_SR20._BWD_SCRATCH))
    summary = summarize_steps(losses_avg, step_ms_max, warmup=warmup_skip)
    summary.update({
        "size": size_name,
        "mode": mode_name,
        "kernel_set": kset,
        "start_step": int(start_step),
        "a3_on": bool(a3_on),
        "fa3_det": bool(fa3_det),
        "sac_mode": inkling_ckpt.MODE if spec["act_ckpt"] else "none",
        "sac_full_visits": int(sr43_sac_ckpt.SAC_STATS["sac_full_visits"]),
        "g2_bwd2": int(M.G2_BWD2),
        "sconv_bwd_128": list(inkling_sconv._default_bwd_cfg(N_micro, int(spec["kv_heads"]), int(spec["head_dim"]), paired=True)),
        "peak_alloc_gb": peak_alloc_gb,
        "peak_reserved_gb": peak_reserved_gb,
        "scratch_entries": scratch_entries,
        "wall_s": round(time.perf_counter() - t_trial0, 2),
        "a4_g2_lv": int(a4_cfg.get("g2_lv", 0)),
    })
    if sd_l1_match is not None:
        summary["sd_l1_match"] = bool(sd_l1_match)

    _SR20.FA3_DETERMINISTIC = False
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


def _flush_records(out_dir: str, records: list[dict], rank: int) -> None:
    if rank == 0:
        try:
            os.makedirs(out_dir, exist_ok=True)
            tmp_p = os.path.join(out_dir, "a3_parity_200.json.tmp")
            with open(tmp_p, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2)
            os.replace(tmp_p, os.path.join(out_dir, "a3_parity_200.json"))
        except Exception:
            traceback.print_exc()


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
    records: list[dict] = []
    warm_1_2b_ckpt: dict = {}

    def _wall_exceeded() -> bool:
        w_flag = torch.tensor(
            [1 if (rank == 0 and (time.perf_counter() - t_proc0) >= max_wall_s) else 0],
            dtype=torch.int32,
            device=device,
        )
        if world > 1:
            dist.broadcast(w_flag, src=0)
        return bool(w_flag.item())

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

    try:
        # ======================================================================
        # PHASE I: 1.2B (`gd_a2 + host sac_full + A4 [scan_r32_u1_w1]`) FIRST!
        # ======================================================================
        spec_12b = LADDER_SPECS["1_2b"]
        off1_losses, _, off1_sum = run_trial(
            size_name="1_2b",
            spec=spec_12b,
            mode_name="live_off_200",
            a3_on=False,
            fa3_det=False,
            reset_compile=True,
            steps=steps,
            start_step=0,
            warmup_skip=20,
            save_warm_to=warm_1_2b_ckpt,
            **common_kw,
        )
        records.append(off1_sum)
        if rank == 0:
            try:
                print(f"[A3_V4_TRIAL] {json.dumps(off1_sum, sort_keys=True)}", flush=True)
            except Exception:
                traceback.print_exc()
        _flush_records(base_args.out, records, rank)

        # 6-arm 40-step warm ABBA + deterministic FA3 probe from step-200 checkpoint
        if warm_1_2b_ckpt.get("shared_path") and not _wall_exceeded():
            ws_step = int(warm_1_2b_ckpt["start_step"])
            warm_arms = [
                ("warm40_off_A", False, False),
                ("warm40_a3_B", True, False),
                ("warm40_a3_C", True, False),
                ("warm40_off_D", False, False),
                ("warm40_a3det_E", True, True),
                ("warm40_a3det_F", True, True),
            ]
            w_out: dict[str, tuple[list[float], dict]] = {}
            for w_name, w_a3, w_det in warm_arms:
                if _wall_exceeded():
                    break
                wl, _, ws = run_trial(
                    size_name="1_2b_warm40",
                    spec=spec_12b,
                    mode_name=w_name,
                    a3_on=w_a3,
                    fa3_det=w_det,
                    reset_compile=False,
                    steps=40,
                    start_step=ws_step,
                    warmup_skip=10,
                    warm_state=warm_1_2b_ckpt,
                    **common_kw,
                )
                w_out[w_name] = (wl, ws)
                records.append(ws)
                if rank == 0:
                    try:
                        print(f"[A3_V4_TRIAL] {json.dumps(ws, sort_keys=True)}", flush=True)
                    except Exception:
                        traceback.print_exc()
                _flush_records(base_args.out, records, rank)

            if all(k in w_out for k in ("warm40_off_A", "warm40_a3_B", "warm40_a3_C", "warm40_off_D")):
                la, sa = w_out["warm40_off_A"]
                lb, sb = w_out["warm40_a3_B"]
                lc, sc = w_out["warm40_a3_C"]
                ld, sd = w_out["warm40_off_D"]
                rerun_off = compare_against_ref(la, sa, ld, sd)
                rerun_a3 = compare_against_ref(lb, sb, lc, sc)
                cross_a3 = {
                    "A_vs_B": compare_against_ref(la, sa, lb, sb),
                    "A_vs_C": compare_against_ref(la, sa, lc, sc),
                    "D_vs_B": compare_against_ref(ld, sd, lb, sb),
                    "D_vs_C": compare_against_ref(ld, sd, lc, sc),
                }
                off_mean_ms = round(0.5 * (float(sa["med_ms"]) + float(sd["med_ms"])), 3)
                a3_mean_ms = round(0.5 * (float(sb["med_ms"]) + float(sc["med_ms"])), 3)
                report_w40: dict = {
                    "kind": "1_2b_warm40_live_stack_report",
                    "stack": "gd_a2 + host sac_full + A4 [scan_r32_u1_w1]",
                    "off_abba_med_ms": off_mean_ms,
                    "a3_abba_med_ms": a3_mean_ms,
                    "a3_delta_ms": round(off_mean_ms - a3_mean_ms, 3),
                    "a3_speedup_pct": round(100.0 * (off_mean_ms - a3_mean_ms) / max(1e-6, off_mean_ms), 3),
                    "off_peak_reserved_gb": max(float(sa["peak_reserved_gb"]), float(sd["peak_reserved_gb"])),
                    "a3_peak_reserved_gb": max(float(sb["peak_reserved_gb"]), float(sc["peak_reserved_gb"])),
                    "off_peak_alloc_gb": max(float(sa["peak_alloc_gb"]), float(sd["peak_alloc_gb"])),
                    "a3_peak_alloc_gb": max(float(sb["peak_alloc_gb"]), float(sc["peak_alloc_gb"])),
                    "sd_l1_all_match": all(
                        bool(x.get("sd_l1_match")) for _, x in w_out.values()
                    ),
                    "rerun_off_AD": rerun_off,
                    "rerun_a3_BC": rerun_a3,
                    "a3_within_live_1p94e4": bool(float(rerun_a3["dloss_max"]) <= 1.94e-4),
                    "cross_a3": cross_a3,
                }
                if "warm40_a3det_E" in w_out and "warm40_a3det_F" in w_out:
                    le, se = w_out["warm40_a3det_E"]
                    lf, sf = w_out["warm40_a3det_F"]
                    det_mean_ms = round(0.5 * (float(se["med_ms"]) + float(sf["med_ms"])), 3)
                    rerun_det = compare_against_ref(le, se, lf, sf)
                    report_w40.update({
                        "a3det_abba_med_ms": det_mean_ms,
                        "a3det_delta_ms": round(off_mean_ms - det_mean_ms, 3),
                        "a3det_speedup_pct": round(100.0 * (off_mean_ms - det_mean_ms) / max(1e-6, off_mean_ms), 3),
                        "a3det_peak_reserved_gb": max(float(se["peak_reserved_gb"]), float(sf["peak_reserved_gb"])),
                        "rerun_a3det_EF": rerun_det,
                        "cross_a3det": {
                            "A_vs_E": compare_against_ref(la, sa, le, se),
                            "A_vs_F": compare_against_ref(la, sa, lf, sf),
                            "D_vs_E": compare_against_ref(ld, sd, le, se),
                            "D_vs_F": compare_against_ref(ld, sd, lf, sf),
                        },
                    })
                records.append(report_w40)
                if rank == 0:
                    try:
                        print(f"[A3_V4_WARM40_REPORT] {json.dumps(report_w40, sort_keys=True)}", flush=True)
                    except Exception:
                        traceback.print_exc()
                _flush_records(base_args.out, records, rank)

        # Complete 200-step cold ABA on 1.2B (`live_a3_200` + `live_off_200_2`)
        if not _wall_exceeded():
            a3_12b_losses, _, a3_12b_sum = run_trial(
                size_name="1_2b",
                spec=spec_12b,
                mode_name="live_a3_200",
                a3_on=True,
                fa3_det=False,
                reset_compile=False,
                steps=steps,
                start_step=0,
                warmup_skip=20,
                **common_kw,
            )
            a3_12b_sum["vs_live_off_1"] = compare_against_ref(off1_losses, off1_sum, a3_12b_losses, a3_12b_sum)
            records.append(a3_12b_sum)
            if rank == 0:
                try:
                    print(f"[A3_V4_TRIAL] {json.dumps(a3_12b_sum, sort_keys=True)}", flush=True)
                except Exception:
                    traceback.print_exc()
            _flush_records(base_args.out, records, rank)

            if not _wall_exceeded():
                off2_losses, _, off2_sum = run_trial(
                    size_name="1_2b",
                    spec=spec_12b,
                    mode_name="live_off_200_2",
                    a3_on=False,
                    fa3_det=False,
                    reset_compile=False,
                    steps=steps,
                    start_step=0,
                    warmup_skip=20,
                    **common_kw,
                )
                off2_sum["rerun_vs_off_1"] = compare_against_ref(off1_losses, off1_sum, off2_losses, off2_sum)
                off_12b_mean_ms = round(0.5 * (float(off1_sum["med_ms"]) + float(off2_sum["med_ms"])), 3)
                off2_sum["aba_1_2b_summary"] = {
                    "off_aba_med_ms": off_12b_mean_ms,
                    "a3_med_ms": float(a3_12b_sum["med_ms"]),
                    "delta_ms": round(off_12b_mean_ms - float(a3_12b_sum["med_ms"]), 3),
                    "speedup_pct": round(
                        100.0 * (off_12b_mean_ms - float(a3_12b_sum["med_ms"])) / max(1e-6, off_12b_mean_ms), 3
                    ),
                    "a3_vs_off_2": compare_against_ref(off2_losses, off2_sum, a3_12b_losses, a3_12b_sum),
                }
                records.append(off2_sum)
                if rank == 0:
                    try:
                        print(f"[A3_V4_TRIAL] {json.dumps(off2_sum, sort_keys=True)}", flush=True)
                    except Exception:
                        traceback.print_exc()
                _flush_records(base_args.out, records, rank)

        # ======================================================================
        # PHASE II: Remaining 3 ladder shapes (`520m`, `300m`, `130m`) 200-step ABA
        # ======================================================================
        for size_name in ("520m", "300m", "130m"):
            if _wall_exceeded():
                break
            spec = LADDER_SPECS[size_name]
            l_a1, _, s_a1 = run_trial(
                size_name=size_name,
                spec=spec,
                mode_name="live_off_200",
                a3_on=False,
                fa3_det=False,
                reset_compile=True,
                steps=steps,
                start_step=0,
                warmup_skip=20,
                **common_kw,
            )
            records.append(s_a1)
            if rank == 0:
                try:
                    print(f"[A3_V4_TRIAL] {json.dumps(s_a1, sort_keys=True)}", flush=True)
                except Exception:
                    traceback.print_exc()
            _flush_records(base_args.out, records, rank)
            if _wall_exceeded():
                break

            l_b, _, s_b = run_trial(
                size_name=size_name,
                spec=spec,
                mode_name="live_a3_200",
                a3_on=True,
                fa3_det=False,
                reset_compile=False,
                steps=steps,
                start_step=0,
                warmup_skip=20,
                **common_kw,
            )
            s_b["vs_live_off_1"] = compare_against_ref(l_a1, s_a1, l_b, s_b)
            records.append(s_b)
            if rank == 0:
                try:
                    print(f"[A3_V4_TRIAL] {json.dumps(s_b, sort_keys=True)}", flush=True)
                except Exception:
                    traceback.print_exc()
            _flush_records(base_args.out, records, rank)
            if _wall_exceeded():
                break

            l_a2, _, s_a2 = run_trial(
                size_name=size_name,
                spec=spec,
                mode_name="live_off_200_2",
                a3_on=False,
                fa3_det=False,
                reset_compile=False,
                steps=steps,
                start_step=0,
                warmup_skip=20,
                **common_kw,
            )
            s_a2["rerun_vs_off_1"] = compare_against_ref(l_a1, s_a1, l_a2, s_a2)
            off_mean = round(0.5 * (float(s_a1["med_ms"]) + float(s_a2["med_ms"])), 3)
            s_a2[f"aba_{size_name}_summary"] = {
                "off_aba_med_ms": off_mean,
                "a3_med_ms": float(s_b["med_ms"]),
                "delta_ms": round(off_mean - float(s_b["med_ms"]), 3),
                "speedup_pct": round(100.0 * (off_mean - float(s_b["med_ms"])) / max(1e-6, off_mean), 3),
                "a3_vs_off_2": compare_against_ref(l_a2, s_a2, l_b, s_b),
            }
            records.append(s_a2)
            if rank == 0:
                try:
                    print(f"[A3_V4_TRIAL] {json.dumps(s_a2, sort_keys=True)}", flush=True)
                except Exception:
                    traceback.print_exc()
            _flush_records(base_args.out, records, rank)
    finally:
        sh_p = warm_1_2b_ckpt.get("shared_path")
        if rank == 0 and sh_p and os.path.isfile(sh_p):
            try:
                os.remove(sh_p)
            except OSError:
                pass
        warm_1_2b_ckpt.clear()
        _SR20.FA3_DETERMINISTIC = False
        M.configure_kernel_set("gd_a2_a4_a3", size="130m")
        torch._dynamo.reset()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
    return records


def lines(records: list[dict]) -> list[str]:
    return [f"[A3_V4_SUMMARY] {json.dumps(r, sort_keys=True)}" for r in records]

