"""Live `1.2B` (`step 35,983 -> 41,980`) Host-Check ABBA Suite on `gd_a2 + sac_full + A4` (`sr-64`, `#aad67c1 #37/#38`).

Measures Area A11 on the exact live `1.2B` (`w7880`) stack (`gd_a2 + sac_full + A4`, with `scan_r32_u1_w1`
deterministic Part B backward pinned per `#dbc99fe #25` Note 4 & `#aad67c1 #38`):
  1. `abba_ac_ckpt_cg0`: 4-arm `ABBA` (`40` steps/arm, median of steps `11..40`) comparing
     `gd_a2 + sac_full + A4` (`off`) vs `gd_a2 + sac_full + A4 + Area A11 (Part A + Part C, ckpt_cg=0)`
     (`+0.00 GiB` graph-pool HBM overhead) + `step 20 -> 25` disk checkpoint hot-swap parity.
  2. `abba_abc_ckpt_cg1`: 4-arm `ABBA` (`40` steps/arm, median of steps `11..40`) comparing
     `gd_a2 + sac_full + A4` (`off`) vs `gd_a2 + sac_full + A4 + Area A11 Unified (Part A + Part B + Part C, ckpt_cg=1)`
     (`GraphedTrunkEngine` 4-Super-Segment `CUDAGraph` `fwd`+`bwd`, OOM-safe across all 8 ranks) + `step 20 -> 25`
     disk checkpoint hot-swap parity.

Reports for every arm and pair (`#aad67c1 #37` item 3 & `#38`):
  - `median_ms_11_40` (and `median_ms_21_40`, `p10_ms`, `p90_ms`, `wall_mean_ms`)
  - `per_rank_reserved_gb` across all 8 ranks + `peak_reserved_gb` (`<= 72.0 GiB` gate) + `peak_alloc_gb`
  - `step1_dloss`, rerun pair spreads (`A-D`, `B-C`), all 4 cross pairs (`A-B`, `A-C`, `D-B`, `D-C`),
    and 5-step segment-boundary disk checkpoint hot-swap `max_dloss`.
"""
from __future__ import annotations

import copy
import gc
import json
import os
import sys
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_attn_fused as IA
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr35_static_sconv_kv
import sr43_sac_ckpt
import sr62_a11_pipeline as A11
import sr63_cuda_graphs as CG
import sr64_startup_compile as SC


def _seed_all(seed: int, rank: int, device: torch.device) -> None:
    s = 1337 + int(seed) * 1000 + int(rank)
    torch.manual_seed(s)
    np.random.seed(s % (2 ** 31 - 1))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(s)


def _clear_ia_bounds() -> None:
    try:
        IA._BOUNDS_CACHE.clear()
        IA._BOUNDS_OWNER = (None, None, -1, -1)
        IA._BOUNDS_DOC = None
    except Exception:
        pass


def _gather_rank_mem_gb(device: torch.device, world: int) -> dict:
    if device.type == "cuda":
        alloc_gb = float(torch.cuda.max_memory_allocated(device)) / float(2 ** 30)
        res_gb = float(torch.cuda.max_memory_reserved(device)) / float(2 ** 30)
    else:
        alloc_gb = 0.0
        res_gb = 0.0
    local_t = torch.tensor([alloc_gb, res_gb], dtype=torch.float64, device=device)
    if world > 1:
        if device.type == "cuda":
            gathered = torch.empty((world, 2), dtype=torch.float64, device=device)
            dist.all_gather_into_tensor(gathered, local_t)
            arr = gathered.cpu().numpy()
        else:
            obj_list = [None for _ in range(world)]
            dist.all_gather_object(obj_list, [alloc_gb, res_gb])
            arr = np.asarray(obj_list, dtype=np.float64)
    else:
        arr = local_t.unsqueeze(0).cpu().numpy()
    per_rank_alloc = [round(float(x), 3) for x in arr[:, 0].tolist()]
    per_rank_res = [round(float(x), 3) for x in arr[:, 1].tolist()]
    return {
        "per_rank_alloc_gb": per_rank_alloc,
        "per_rank_reserved_gb": per_rank_res,
        "peak_alloc_gb": round(float(max(per_rank_alloc)), 3),
        "peak_reserved_gb": round(float(max(per_rank_res)), 3),
    }


def _summarize_abba(
    suite_name: str,
    arm_a: dict,
    arm_b: dict,
    arm_c: dict,
    arm_d: dict,
    resume_info: dict | None = None,
) -> dict:
    la = np.asarray(arm_a["loss_avg"], dtype=np.float64)
    lb = np.asarray(arm_b["loss_avg"], dtype=np.float64)
    lc = np.asarray(arm_c["loss_avg"], dtype=np.float64)
    ld = np.asarray(arm_d["loss_avg"], dtype=np.float64)
    n = int(min(len(la), len(lb), len(lc), len(ld)))
    la, lb, lc, ld = la[:n], lb[:n], lc[:n], ld[:n]

    rerun_ad = float(np.max(np.abs(la - ld))) if n > 0 else 0.0
    rerun_bc = float(np.max(np.abs(lb - lc))) if n > 0 else 0.0
    cross_ab = float(np.max(np.abs(la - lb))) if n > 0 else 0.0
    cross_ac = float(np.max(np.abs(la - lc))) if n > 0 else 0.0
    cross_db = float(np.max(np.abs(ld - lb))) if n > 0 else 0.0
    cross_dc = float(np.max(np.abs(ld - lc))) if n > 0 else 0.0
    step1_ab = float(abs(la[0] - lb[0])) if n > 0 else 0.0
    step1_dc = float(abs(ld[0] - lc[0])) if n > 0 else 0.0

    off_med = 0.5 * (float(arm_a["median_ms_11_40"]) + float(arm_d["median_ms_11_40"]))
    on_med = 0.5 * (float(arm_b["median_ms_11_40"]) + float(arm_c["median_ms_11_40"]))
    off_p90 = 0.5 * (float(arm_a["p90_ms_11_40"]) + float(arm_d["p90_ms_11_40"]))
    on_p90 = 0.5 * (float(arm_b["p90_ms_11_40"]) + float(arm_c["p90_ms_11_40"]))
    delta_ms = on_med - off_med
    speedup = off_med / max(1e-9, on_med)
    max_res_off = max(float(arm_a["peak_reserved_gb"]), float(arm_d["peak_reserved_gb"]))
    max_res_on = max(float(arm_b["peak_reserved_gb"]), float(arm_c["peak_reserved_gb"]))

    def _strip_arm(d: dict) -> dict:
        out = {k: v for k, v in d.items() if k not in ("loss_avg", "loss_r0", "folded_keys", "rank_state_keys")}
        out["n_folded_keys"] = len(d.get("folded_keys", ()))
        out["n_rank_state_keys"] = len(d.get("rank_state_keys", ()))
        out["loss_step1"] = round(float(d["loss_avg"][0]), 6) if len(d["loss_avg"]) > 0 else None
        out["loss_final"] = round(float(d["loss_avg"][-1]), 6) if len(d["loss_avg"]) > 0 else None
        return out

    return {
        "suite": suite_name,
        "status": "ok",
        "steps_per_arm": n,
        "off_mean_of_medians_ms_11_40": round(off_med, 3),
        "on_mean_of_medians_ms_11_40": round(on_med, 3),
        "delta_ms_11_40": round(delta_ms, 3),
        "speedup_x": round(speedup, 5),
        "off_mean_p90_ms_11_40": round(off_p90, 3),
        "on_mean_p90_ms_11_40": round(on_p90, 3),
        "off_peak_reserved_gb": round(max_res_off, 3),
        "on_peak_reserved_gb": round(max_res_on, 3),
        "fits_72gb_cap": bool(max_res_on <= 72.0),
        "step1_abs_dloss_AB": float(f"{step1_ab:.6e}"),
        "step1_abs_dloss_DC": float(f"{step1_dc:.6e}"),
        "rerun_max_abs_dloss_AD": float(f"{rerun_ad:.6e}"),
        "rerun_max_abs_dloss_BC": float(f"{rerun_bc:.6e}"),
        "cross_max_abs_dloss": {
            "A_vs_B": float(f"{cross_ab:.6e}"),
            "A_vs_C": float(f"{cross_ac:.6e}"),
            "D_vs_B": float(f"{cross_db:.6e}"),
            "D_vs_C": float(f"{cross_dc:.6e}"),
            "max_all4": float(f"{max(cross_ab, cross_ac, cross_db, cross_dc):.6e}"),
        },
        "folded_keys_identical": bool(
            arm_a["folded_keys"] == arm_b["folded_keys"] == arm_c["folded_keys"] == arm_d["folded_keys"]
        ),
        "rank_state_keys_identical": bool(
            arm_a["rank_state_keys"]
            == arm_b["rank_state_keys"]
            == arm_c["rank_state_keys"]
            == arm_d["rank_state_keys"]
        ),
        "resume_hotswap_20_to_25": resume_info,
        "arms": {
            "A_off_0": _strip_arm(arm_a),
            "B_on_0": _strip_arm(arm_b),
            "C_on_1": _strip_arm(arm_c),
            "D_off_1": _strip_arm(arm_d),
        },
    }


def run_live_12b_abba_suite(
    train_hooks,
    base_args,
    ctok,
    stream,
    phi_arr: np.ndarray,
    canon_lut: np.ndarray,
    device: torch.device,
    rank: int,
    world: int,
    n_steps: int = 40,
    warmup_timed: int = 10,
    run_cg_ckpt_abba: bool = True,
    shape_name: str = "1_2b",
    t_proc0: float = 0.0,
    wall_stop_s: float = 8400.0,
) -> dict:
    """Run the host-required `1.2B` `gd_a2 + sac_full + A4` 4-arm ABBA checks for Area A11."""
    t_suite0 = time.perf_counter()
    is_cuda = (device.type == "cuda")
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

    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    torch._dynamo.reset()
    sr43_sac_ckpt.reset_sac_compiled_helpers()
    IA._GL_STATE.clear()
    _clear_ia_bounds()

    # 1. Exact live `1.2B` (`step 35,983`) stack configuration: `gd_a2 + sac_full + A4` (`scan_r32_u1_w1` pinned)
    A11.ENABLED = False
    A11.install_into_model(M)
    kernel_set = M.configure_kernel_set("gd_joint_opt", size="1_2b")
    IA.set_a2_attn_mode("a2")
    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = True

    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)
    sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=bool(args.compile and is_cuda))
    sr43_sac_ckpt.install_a11_sr63_bridge(CG)
    inkling_ckpt.set_kernel_set("gd_a2_a10", legacy_sets={"v2_base", "gd_g1", "gd_g1h128"})
    inkling_ckpt.set_mode("sac_full")

    M.set_a4_enabled(bool(is_cuda))
    M.G2_BWD2 = 3

    t_comp0 = time.perf_counter()
    sconv_bwd_choice = SC.configure_sconv_rank0(
        M,
        inkling_static_sconv,
        inkling_sconv,
        kernel_set="gd_joint_opt",
        hidden=int(args.hidden),
        kv_heads=int(args.kv_heads),
        head_dim=int(args.head_dim),
        N_micro=N_micro,
        device=device,
        rank=rank,
        world=world,
    )
    # Pin deterministic zero-atomic Part B backward (`scan_r32_u1_w1`) per `@nanotb-host` `#dbc99fe #25` Note 4 & `#aad67c1 #38`
    kv_h = int(args.kv_heads)
    hd_cfg = int(args.head_dim)
    for _bwd_k in (("kv", N_micro, kv_h, hd_cfg), ("kv", kv_h, hd_cfg), (N_micro, kv_h, hd_cfg), (kv_h, hd_cfg)):
        inkling_sconv.BWD_IMPL[_bwd_k] = "scan_r32_u1_w1"

    if args.compile and is_cuda:
        M.compile_blocks(dynamic=False)
        OZ.compile_optim_helpers()
        sr43_sac_ckpt.compile_sac_helpers(dynamic=False)

    total_steps = max(1, stream.n // B)
    mcfg = train_hooks.build_model_config(args, ctok)
    _seed_all(args.seed, rank, device)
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

    if is_cuda:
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
            mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=is_cuda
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
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = (
            train_hooks.compute_aux_schedules(
                t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
            )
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
        if use_a11 and is_cuda:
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
        return train_hooks.InklingLoader(
            stream, B, rank, world, 42 + int(args.seed), start_step=start_step, pin=is_cuda
        )

    # 2. Rank-0 A2 Gluon/TMA selector broadcast + untimed eager & Part-A JIT warmup before timed ABBA arms
    warm_ld = _make_arm_loader(use_a11=False, start_step=0)
    b_ids_warm, b_cats_warm = warm_ld.next(device)
    warm_ld.stop()
    sample_ids_2d = b_ids_warm[:micro].detach().clone()
    sample_ids_1d = sample_ids_2d.reshape(-1)

    gl_picks_summary: dict[str, str] = {}
    if args.compile and is_cuda:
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
                    traceback.print_exc()
                    gl_payload = [{}, {}, "", f"live12b Stage-1 preselect error: {exc!r}"]
            else:
                opt.warmup_compiled_helpers()
                gl_payload = [None, None, "", None]
            dist.broadcast_object_list(gl_payload, src=0)
            gl_rx, aux_rx, r0_tc, r0_err = gl_payload
            if r0_err:
                raise RuntimeError(r0_err)
            if isinstance(gl_rx, dict):
                gl_picks_summary = {str(k): str(v) for k, v in gl_rx.items()}
            if rank != 0:
                if isinstance(gl_rx, dict):
                    SC.import_gl_state_names(IA, gl_rx)
                if isinstance(aux_rx, dict) and aux_rx:
                    SC.import_aux_selector_state(IA, aux_rx, device)
                my_tc = os.environ.get("TRITON_CACHE_DIR", "")
                if r0_tc and my_tc:
                    SC._hardlink_seed_tree(r0_tc, my_tc)
        else:
            gl_names = SC.preselect_gl_state_rank0(IA, model, M, sample_ids_2d.contiguous(), mcfg, device)
            gl_picks_summary = {str(k): str(v) for k, v in gl_names.items()}
            opt.warmup_compiled_helpers()

        # Warm eager path (`A11.ENABLED = False`) and Part-A path (`A11.ENABLED = True`) at `zero_lr=True`
        A11.ENABLED = False
        _clear_ia_bounds()
        run_step(b_ids_warm, b_cats_warm, step_1idx=1, zero_lr=True)
        torch.cuda.synchronize()

        A11.ENABLED = True
        _clear_ia_bounds()
        warm_ld_a11 = _make_arm_loader(use_a11=True, start_step=0)
        b_ids_w2, b_cats_w2 = warm_ld_a11.next(device)
        warm_ld_a11.stop()
        run_step(b_ids_w2, b_cats_w2, step_1idx=1, zero_lr=True)
        torch.cuda.synchronize()
        del b_ids_w2, b_cats_w2

    del b_ids_warm, b_cats_warm
    A11.ENABLED = False
    _clear_ia_bounds()
    live12b_compile_s = round(time.perf_counter() - t_comp0, 3)

    stack_verification = {
        "kernel_set": str(kernel_set),
        "a2_gl_picks": gl_picks_summary,
        "ckpt_mode": str(inkling_ckpt.MODE),
        "sac_full_visits_after_warm": int(sr43_sac_ckpt.SAC_STATS.get("sac_full_visits", 0)),
        "a4_g2_epilogue": bool(M.G2_EPILOGUE),
        "a4_g2_kernel": bool(M.G2_KERNEL),
        "a4_g2_bwd2": int(M.G2_BWD2),
        "a4_g2_boundary": bool(M.G2_BOUNDARY),
        "a4_dyn_sconv_mode": int(inkling_sconv.MODE),
        "a4_paired_kv": bool(inkling_sconv.USE_PAIRED_KV),
        "a4_packed_kv_proj": bool(inkling_sconv.USE_PACKED_KV_PROJ),
        "a4_dyn_sconv_bwd_pinned": str(inkling_sconv.BWD_IMPL.get(("kv", N_micro, 4, 128))),
        "a4_use_kv_sconv": bool(M.USE_KV_SCONV),
        "a4_static_sconv_bwd_impl": {str(k): str(v) for k, v in inkling_static_sconv.BWD_IMPL.items()},
        "a4_kv_fwd_impl": str(sr35_static_sconv_kv.FWD_KV_IMPL),
        "a4_kv_bwd_impl": str(sr35_static_sconv_kv.BWD_KV_IMPL),
        "a4_kv_fwd_by_c": {str(k): str(v) for k, v in sr35_static_sconv_kv.FWD_KV_BY_C.items()},
        "a4_kv_bwd_by_c": {str(k): str(v) for k, v in sr35_static_sconv_kv.BWD_KV_BY_C.items()},
        "live12b_compile_s": live12b_compile_s,
    }
    if rank == 0:
        print("SR64_LIVE12B_STACK_CONFIG " + json.dumps(stack_verification), flush=True)

    cpu_pg = getattr(train_hooks, "cpu_pg", None)
    w_flag_cpu = getattr(train_hooks, "w_flag_cpu", None)

    def _reset_to_init() -> None:
        nonlocal mtp_opt
        CG.uninstall_graphed_trunk(model, opt)
        M.USE_CUDA_GRAPHS = False
        A11.ENABLED = False
        _clear_ia_bounds()
        inkling_ckpt._reset_caches()
        sr43_sac_ckpt.reset_sac_stats()
        model.load_state_dict(init_sd)
        mtp_mod.load_state_dict(init_mtp_sd)
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()
        model.train()
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        if world > 1:
            dist.barrier()

    def _run_arm(arm_label: str, use_a11: bool, use_cg: bool) -> dict:
        _reset_to_init()
        eff_a11 = bool(use_a11 and is_cuda)
        eff_cg = bool(use_cg and is_cuda)
        A11.ENABLED = eff_a11
        M.USE_CUDA_GRAPHS = eff_cg

        capture_s_max = 0.0
        n_segments = 0
        if eff_cg:
            cap_oom_local = 0
            cap_err_msg = ""
            t_cap0 = time.perf_counter()
            try:
                sample_pre_cu, _ = A11.build_preseed_cu_gpu(
                    sample_ids_2d, eos_id=eos_id, window=mcfg["sliding_window_size"], rel_ext=mcfg["rel_extent"]
                )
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
                opt.zero_grads()
                del sample_pre_cu
            except torch.cuda.OutOfMemoryError as exc:
                cap_oom_local = 1
                cap_err_msg = repr(exc)[:240]
            cap_oom_t = torch.tensor([cap_oom_local], dtype=torch.int32, device=device)
            if world > 1:
                dist.all_reduce(cap_oom_t, op=dist.ReduceOp.MAX)
            if int(cap_oom_t.item()) != 0:
                mem_abort = _gather_rank_mem_gb(device, world)
                CG.uninstall_graphed_trunk(model, opt)
                M.USE_CUDA_GRAPHS = False
                A11.ENABLED = False
                _clear_ia_bounds()
                gc.collect()
                torch.cuda.empty_cache()
                return {
                    "arm": arm_label,
                    "status": "oom_during_capture",
                    "error": cap_err_msg,
                    **mem_abort,
                }
            cap_t = torch.tensor([time.perf_counter() - t_cap0], dtype=torch.float32, device=device)
            if world > 1:
                dist.all_reduce(cap_t, op=dist.ReduceOp.MAX)
            capture_s_max = round(float(cap_t.item()), 3)
            torch.cuda.reset_peak_memory_stats(device)
            if world > 1:
                dist.barrier()

        _seed_all(args.seed, rank, device)
        ld = _make_arm_loader(use_a11=eff_a11, start_step=0)
        evs = [torch.cuda.Event(enable_timing=True) for _ in range(n_steps + 1)] if is_cuda else None
        cur_stream = torch.cuda.current_stream(device) if is_cuda else None
        cpu_ts = [0.0] * (n_steps + 1)
        losses_t = []
        win_losses = []
        steps_ran = 0
        t_after_warm = time.perf_counter()
        step_oom_err = ""

        try:
            with SC.StepTimingAndGcGuard(enabled=eff_a11):
                if is_cuda:
                    torch.cuda.synchronize()
                if world > 1:
                    dist.barrier()
                if evs is not None:
                    evs[0].record(cur_stream)
                else:
                    cpu_ts[0] = time.perf_counter()
                for s in range(n_steps):
                    if s == warmup_timed:
                        if is_cuda:
                            torch.cuda.synchronize()
                        if world > 1:
                            dist.barrier()
                        t_after_warm = time.perf_counter()
                        if evs is not None:
                            evs[s].record(cur_stream)
                        else:
                            cpu_ts[s] = t_after_warm

                    ids_bl, cats_bl = ld.next(device)
                    if eff_cg and s == 0:
                        oom_s0 = 0
                        try:
                            loss_s, args_nll_s, _ = run_step(ids_bl, cats_bl, step_1idx=s + 1, zero_lr=False)
                            torch.cuda.synchronize()
                        except torch.cuda.OutOfMemoryError as exc:
                            oom_s0 = 1
                            step_oom_err = repr(exc)[:240]
                        oom_s0_t = torch.tensor([oom_s0], dtype=torch.int32, device=device)
                        if world > 1:
                            dist.all_reduce(oom_s0_t, op=dist.ReduceOp.MAX)
                        if int(oom_s0_t.item()) != 0:
                            mem_abort = _gather_rank_mem_gb(device, world)
                            return {
                                "arm": arm_label,
                                "status": "oom_on_step1",
                                "error": step_oom_err,
                                **mem_abort,
                            }
                    else:
                        loss_s, args_nll_s, _ = run_step(ids_bl, cats_bl, step_1idx=s + 1, zero_lr=False)

                    losses_t.append(loss_s)
                    win_losses.append(loss_s)
                    steps_ran = s + 1

                    if steps_ran % int(args.log_every) == 0 or steps_ran <= 3 or steps_ran == n_steps:
                        _ = torch.stack(win_losses).float().mean().item()
                        if isinstance(args_nll_s, torch.Tensor):
                            _ = float(args_nll_s.item())
                        win_losses = []

                    if steps_ran % 10 == 0:
                        over = 1 if (rank == 0 and (time.perf_counter() - t_proc0) >= wall_stop_s) else 0
                        if eff_a11 and cpu_pg is not None and w_flag_cpu is not None:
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
                            if evs is not None:
                                evs[steps_ran].record(cur_stream)
                            else:
                                cpu_ts[steps_ran] = time.perf_counter()
                            break

                    if evs is not None:
                        evs[steps_ran].record(cur_stream)
                    else:
                        cpu_ts[steps_ran] = time.perf_counter()

                if is_cuda:
                    torch.cuda.synchronize()
                if world > 1:
                    dist.barrier()
                t_end = time.perf_counter()

            mem_info = _gather_rank_mem_gb(device, world)
            sac_visits = int(sr43_sac_ckpt.SAC_STATS.get("sac_full_visits", 0))

            sd_folded = opt.export_folded_eval_state_dict(use_ema_slow=False)
            folded_keys = list(sd_folded.keys()) if (rank == 0 and sd_folded is not None) else []
            del sd_folded
            rank_state_keys = list(opt.rank_state_dict().keys())
        finally:
            ld.stop()
            if eff_cg:
                CG.uninstall_graphed_trunk(model, opt)
            M.USE_CUDA_GRAPHS = False
            A11.ENABLED = False
            _clear_ia_bounds()

        loss_vec_r0 = torch.stack(losses_t).float()
        loss_vec_avg = loss_vec_r0.clone()
        if world > 1:
            dist.all_reduce(loss_vec_avg, op=dist.ReduceOp.AVG)

        n_timed = max(1, steps_ran - warmup_timed)
        if evs is not None:
            raw_ms = [evs[warmup_timed + i].elapsed_time(evs[warmup_timed + i + 1]) for i in range(n_timed)]
        else:
            raw_ms = [(cpu_ts[warmup_timed + i + 1] - cpu_ts[warmup_timed + i]) * 1000.0 for i in range(n_timed)]
        step_ms_local = torch.tensor(raw_ms, dtype=torch.float32, device=device)
        step_ms_max = step_ms_local.clone()
        if world > 1:
            dist.all_reduce(step_ms_max, op=dist.ReduceOp.MAX)
        ms_np = step_ms_max.cpu().numpy()
        ms_21_40 = ms_np[10:] if len(ms_np) > 10 else ms_np

        wall_dt = torch.tensor([(t_end - t_after_warm) * 1000.0 / float(n_timed)], dtype=torch.float32, device=device)
        if world > 1:
            dist.all_reduce(wall_dt, op=dist.ReduceOp.MAX)

        loss_r0_np = loss_vec_r0.cpu().numpy()
        loss_avg_np = loss_vec_avg.cpu().numpy()
        wall_mean_val = float(wall_dt.item())
        del losses_t, win_losses, loss_vec_r0, loss_vec_avg, evs, step_ms_local, step_ms_max, wall_dt
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

        rec_arm = {
            "arm": arm_label,
            "status": "ok",
            "use_a11": bool(use_a11),
            "use_cg": bool(use_cg),
            "steps_ran": steps_ran,
            "n_timed_11_40": n_timed,
            "median_ms_11_40": round(float(np.median(ms_np)), 3),
            "median_ms_21_40": round(float(np.median(ms_21_40)), 3),
            "mean_ms_11_40": round(float(np.mean(ms_np)), 3),
            "p10_ms_11_40": round(float(np.percentile(ms_np, 10)), 3),
            "p90_ms_11_40": round(float(np.percentile(ms_np, 90)), 3),
            "wall_mean_ms_11_40": round(wall_mean_val, 3),
            "capture_s": capture_s_max,
            "n_segments": n_segments,
            "sac_full_visits": sac_visits,
            **mem_info,
            "loss_r0": loss_r0_np,
            "loss_avg": loss_avg_np,
            "folded_keys": folded_keys,
            "rank_state_keys": rank_state_keys,
        }
        if rank == 0:
            print(
                "SR64_LIVE12B_ARM "
                + json.dumps(
                    {
                        k: v
                        for k, v in rec_arm.items()
                        if k not in ("loss_r0", "loss_avg", "folded_keys", "rank_state_keys")
                    }
                ),
                flush=True,
            )
        return rec_arm

    def _verify_hotswap_20_to_25(use_cg: bool, tag: str) -> dict:
        nonlocal mtp_opt
        _reset_to_init()
        # Step 20 run on eager `off` stack (`gd_a2 + sac_full + A4`), save full checkpoint to disk, then continue 21..25
        # under both `off` (`gd_a2 + sac_full + A4`) and `on` (`+ Area A11`).
        _seed_all(args.seed, rank, device)
        ld_pre = _make_arm_loader(use_a11=False, start_step=19)
        try:
            ids_20, cats_20 = ld_pre.next(device)
            _ = run_step(ids_20, cats_20, step_1idx=20, zero_lr=False)
            if is_cuda:
                torch.cuda.synchronize()
        finally:
            ld_pre.stop()
        del ids_20, cats_20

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
        tmp_shared_pt = os.path.join(args.out, f"_sr64_live12b_resume_{tag}.pt")
        save_err = 0
        if rank == 0:
            try:
                torch.save({k: saved_rank_sd.get(k) for k in shared_keys}, tmp_shared_pt)
            except Exception:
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

        branch_losses = {}
        for branch_name, br_a11, br_cg in (("off", False, False), ("on", True, bool(use_cg))):
            eff_br_a11 = bool(br_a11 and is_cuda)
            eff_br_cg = bool(br_cg and is_cuda)
            CG.uninstall_graphed_trunk(model, opt)
            M.USE_CUDA_GRAPHS = eff_br_cg
            A11.ENABLED = eff_br_a11
            _clear_ia_bounds()
            inkling_ckpt._reset_caches()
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
            if is_cuda:
                torch.cuda.empty_cache()

            if eff_br_cg:
                sample_pre_cu, _ = A11.build_preseed_cu_gpu(
                    sample_ids_2d, eos_id=eos_id, window=mcfg["sliding_window_size"], rel_ext=mcfg["rel_extent"]
                )
                CG.install_graphed_trunk(
                    M, model, opt, N_micro=N_micro, eos_id=eos_id, sample_ids_1d=sample_ids_1d, sample_cu=sample_pre_cu
                )
                opt.zero_grads()
                del sample_pre_cu

            ld_br = _make_arm_loader(use_a11=eff_br_a11, start_step=20)
            l_steps = []
            try:
                with SC.StepTimingAndGcGuard(enabled=eff_br_a11):
                    for st_idx in range(21, 26):
                        ids_s, cats_s = ld_br.next(device)
                        _seed_all(int(args.seed) + st_idx * 17, rank, device)
                        ls, _, _ = run_step(ids_s, cats_s, step_1idx=st_idx, zero_lr=False)
                        l_steps.append(ls)
                    if is_cuda:
                        torch.cuda.synchronize()
            finally:
                ld_br.stop()
                if eff_br_cg:
                    CG.uninstall_graphed_trunk(model, opt)
                M.USE_CUDA_GRAPHS = False
                A11.ENABLED = False
                _clear_ia_bounds()

            lv = torch.stack(l_steps).float()
            if world > 1:
                dist.all_reduce(lv, op=dist.ReduceOp.AVG)
            branch_losses[branch_name] = lv.cpu().numpy()

        diffs = np.abs(branch_losses["off"] - branch_losses["on"])
        return {
            "steps_checked": [21, 22, 23, 24, 25],
            "step21_abs_dloss": float(f"{float(diffs[0]):.6e}"),
            "max_abs_dloss_21_25": float(f"{float(np.max(diffs)):.6e}"),
            "per_step_abs_dloss": [float(f"{float(x):.6e}") for x in diffs.tolist()],
        }

    # 3. Suite 1: `gd_a2 + sac_full + A4` vs `+ Area A11 (Part A + Part C, ckpt_cg=0)` (`+0.00 GiB` HBM)
    arm_a1 = _run_arm("A_off_0", use_a11=False, use_cg=False)
    arm_b1 = _run_arm("B_a11_ac_0", use_a11=True, use_cg=False)
    arm_c1 = _run_arm("C_a11_ac_1", use_a11=True, use_cg=False)
    arm_d1 = _run_arm("D_off_1", use_a11=False, use_cg=False)
    res_ac = _verify_hotswap_20_to_25(use_cg=False, tag="ac_cg0")
    suite_ac = _summarize_abba("a11_partA_partC_ckpt_cg0", arm_a1, arm_b1, arm_c1, arm_d1, resume_info=res_ac)
    if rank == 0:
        print("SR64_LIVE12B_ABBA_AC " + json.dumps(suite_ac), flush=True)

    # 4. Suite 2: `gd_a2 + sac_full + A4` vs `+ Area A11 Unified (Part A + Part B + Part C, ckpt_cg=1)` (OOM-guarded)
    suite_abc: dict
    go_cg = torch.tensor(
        [1 if (run_cg_ckpt_abba and rank == 0 and (time.perf_counter() - t_proc0) < (wall_stop_s - 900.0)) else 0],
        dtype=torch.int32,
        device=device,
    )
    if world > 1:
        dist.broadcast(go_cg, src=0)
    if int(go_cg.item()) == 1:
        arm_a2 = _run_arm("A_off_cg_0", use_a11=False, use_cg=False)
        arm_b2 = _run_arm("B_a11_abc_0", use_a11=True, use_cg=True)
        if arm_b2.get("status") == "ok":
            arm_c2 = _run_arm("C_a11_abc_1", use_a11=True, use_cg=True)
            if arm_c2.get("status") == "ok":
                arm_d2 = _run_arm("D_off_cg_1", use_a11=False, use_cg=False)
                res_abc = _verify_hotswap_20_to_25(use_cg=True, tag="abc_cg1")
                suite_abc = _summarize_abba(
                    "a11_unified_ABC_ckpt_cg1", arm_a2, arm_b2, arm_c2, arm_d2, resume_info=res_abc
                )
            else:
                suite_abc = {"suite": "a11_unified_ABC_ckpt_cg1", **arm_c2}
        else:
            suite_abc = {"suite": "a11_unified_ABC_ckpt_cg1", **arm_b2}
        if rank == 0:
            print("SR64_LIVE12B_ABBA_ABC " + json.dumps(suite_abc), flush=True)
    else:
        suite_abc = {"suite": "a11_unified_ABC_ckpt_cg1", "status": "skipped"}

    # Clean teardown before restoring 130M clocked run
    CG.uninstall_graphed_trunk(model, opt)
    M.USE_CUDA_GRAPHS = False
    A11.ENABLED = False
    _clear_ia_bounds()
    inkling_ckpt._reset_caches()
    del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc, mtp_flat_buf, init_sd, init_mtp_sd, sample_ids_2d, sample_ids_1d
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    full_report = {
        "shape": shape_name,
        "stack": "gd_a2 + sac_full + A4 (scan_r32_u1_w1 pinned)",
        "suite_wall_s": round(time.perf_counter() - t_suite0, 2),
        "stack_verification": stack_verification,
        "abba_ac_ckpt_cg0": suite_ac,
        "abba_abc_ckpt_cg1": suite_abc,
    }
    if rank == 0:
        print("SR64_LIVE12B_FINAL " + json.dumps(full_report), flush=True)
    return full_report
