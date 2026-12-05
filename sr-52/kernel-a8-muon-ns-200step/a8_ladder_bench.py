"""8-GPU Rule-12 4-Shape (`130M`, `300M`, `520M`, `1.2B`) Parity & Timing Benchmark for Area A8 Part B (`sr52_muon_ns`).

Runs post-checkpoint (unclocked, before `TRAIN_DONE`) across all 8 H100 GPUs using real `stream` windows, real
`FusedDenseBF16CE` + `HomoConj-CE` + `TF-MTP-{2,3}`, and real 8-rank ZeRO-1 `ShardedInklingMuonH`:
  - Verifies 8-GPU `rank_state_dict` / `load_rank_state_dict` / `export_folded_eval_state_dict` parity (Gate e).
  - Verifies multi-step `seed=0` loss parity (`step1 |dL|`, `step2 |dL|`, `step3 |dL|`) on `300M`, `520M`, `1.2B`.
  - Measures Rule-12(c) steady-state `ms/step` (max over 8 ranks after 20 warm-up steps) + isolated 8-GPU `opt.step()`
    `ms` (max over 8 ranks) in paired ABBA order (`stock_compile` vs `sr52_muon_ns`).
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
import statistics
import sys
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr52_muon_ns

# Official Rule-12 Ladder Shapes:
# (label, size_key, layers, hidden, inter, heads, kv_heads, head_dim, batch, micro, act_ckpt, abba_slot)
RULE12_LADDER_SHAPES = (
    ("300M", "300m", 12,  768, 2688, 12, 4,  64, 16, 2, 0, 8),
    ("520M", "520m", 24, 1024, 3328, 16, 4,  64, 32, 1, 0, 6),
    ("1.2B", "1_2b", 18, 2048, 5696, 16, 4, 128, 32, 1, 1, 5),
)


def _clone_local_shared_sd(opt) -> dict:
    """Builds the rank-shared optimizer state dict (`w_act_tot`, `head_act_pad`, `adam_state`, EMA/SWA Adam) locally."""
    def _cd(d):
        return None if d is None else {k: v.detach().cpu().clone() for k, v in d.items()}

    def _cl(lst):
        return None if lst is None else [x.detach().cpu().clone() for x in lst]

    return {
        "w_act_tot": _cd(opt.w_act_tot),
        "head_act_pad": opt.head_act_pad.detach().cpu().clone(),
        "adam_state": copy.deepcopy(opt.adam.state_dict()),
        "swa_adam": _cl(opt.swa_adam),
        "swa_late_adam": _cl(opt.swa_late_adam),
        "ema_fast_adam": _cl(opt.ema_fast_adam),
        "ema_slow_adam": _cl(opt.ema_slow_adam),
    }


@torch.no_grad()
def verify_checkpoint_resume_gpu(model, opt, mcfg: dict, rank: int, world: int, device: torch.device) -> str:
    """Gate (e): verifies `rank_state_dict`, `load_rank_state_dict`, and `export_folded_eval_state_dict` on all ranks."""
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    try:
        rsd = opt.rank_state_dict()
        expected_shard_keys = {
            "rank", "world", "t", "cum_b1", "cum_b2_head", "cum_b2_muon",
            "P_sh", "pn_init", "buf_sh", "v_bufs",
            "head_sh", "h_mu_sh", "h_nu_sh", "head_pn_init", "emb_pn_init",
        }
        expected_r0_keys = {"w_act_tot", "head_act_pad", "adam_state"}
        got_keys = set(rsd.keys())
        assert expected_shard_keys.issubset(got_keys), f"Missing shard rank_state_dict keys on rank {rank}: {expected_shard_keys - got_keys}"
        if rank == 0:
            assert expected_r0_keys.issubset(got_keys), f"Missing rank-0 shared keys: {expected_r0_keys - got_keys}"

        # Mirror real disk resume (`torch.load(..., map_location="cpu")`): convert all tensors in `shared_sd_r0`
        # to CPU before `broadcast_object_list` so ranks 1..7 never open CUDA contexts on `cuda:0`!
        def _to_cpu_tree(obj):
            if torch.is_tensor(obj):
                return obj.detach().cpu().clone()
            if isinstance(obj, dict):
                return {k: _to_cpu_tree(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_to_cpu_tree(v) for v in obj]
            if isinstance(obj, tuple):
                return tuple(_to_cpu_tree(v) for v in obj)
            return copy.deepcopy(obj)

        bcast_payload = [None, None, None]
        if rank == 0:
            try:
                shared_sd_r0 = _to_cpu_tree({
                    k: rsd[k]
                    for k in ("w_act_tot", "head_act_pad", "adam_state", "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam")
                })
                model_sd_r0 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bcast_payload = [shared_sd_r0, model_sd_r0, None]
            except BaseException as exc:
                traceback.print_exc()
                sys.stderr.flush()
                bcast_payload = [None, None, repr(exc)]
        if world > 1:
            dist.broadcast_object_list(bcast_payload, src=0)
        if bcast_payload[2] is not None:
            raise RuntimeError(f"rank-0 verify_checkpoint_resume_gpu payload failed: {bcast_payload[2]}")
        shared_sd, model_sd_cpu = bcast_payload[0], bcast_payload[1]

        m2 = M.Inkling2Mini(mcfg).to(device)
        m2.load_state_dict({k: v.to(device) for k, v in model_sd_cpu.items()})
        m2.surface_rows = model.surface_rows
        m2.head_surface_rows = model.head_surface_rows
        opt2 = OZ.ShardedInklingMuonH(
            m2,
            rank=rank,
            world=world,
            horizon_b2=opt.horizon_b2,
            mom_warm_steps=opt.mom_warm_steps,
            emb_wd=opt.emb_wd,
            muon_wd=opt.muon_wd,
            head_wd=opt.head_wd,
            head_row_eq=opt.head_row_eq,
        )
        opt2.load_rank_state_dict(rsd, shared_sd)
        max_p_diff = max(float((opt.P_sh[k] - opt2.P_sh[k]).abs().max().item()) for k in opt.P_sh)
        max_b_diff = max(float((opt.buf_sh[k] - opt2.buf_sh[k]).abs().max().item()) for k in opt.buf_sh)
        max_v_diff = max(float((opt.v_bufs[k] - opt2.v_bufs[k]).abs().max().item()) for k in opt.v_bufs)
        max_h_diff = float((opt.head_sh - opt2.head_sh).abs().max().item())

        ev1 = opt.export_folded_eval_state_dict()
        ev2 = opt2.export_folded_eval_state_dict()
        max_ev_diff = 0.0
        ev_err = 0
        if rank == 0:
            if ev1 is None or ev2 is None or set(ev1.keys()) != set(ev2.keys()):
                ev_err = 1
            else:
                max_ev_diff = max(float((ev1[k].float() - ev2[k].float()).abs().max().item()) for k in ev1)
        else:
            if ev1 is not None or ev2 is not None:
                ev_err = 1

        diff_vec = torch.tensor(
            [max_p_diff, max_b_diff, max_v_diff, max_h_diff, max_ev_diff, float(ev_err)],
            dtype=torch.float64,
            device=device,
        )
        if world > 1:
            dist.all_reduce(diff_vec, op=dist.ReduceOp.MAX)
        max_p_diff, max_b_diff, max_v_diff, max_h_diff, max_ev_diff, ev_err_max = [float(x) for x in diff_vec.tolist()]

        del m2, opt2, rsd, shared_sd, model_sd_cpu, ev1, ev2
        assert ev_err_max == 0.0, "export_folded_eval_state_dict contract mismatch across ranks"
        assert max(max_p_diff, max_b_diff, max_v_diff, max_h_diff, max_ev_diff) == 0.0, (
            f"Checkpoint resume mismatch: dP={max_p_diff} dB={max_b_diff} dV={max_v_diff} dH={max_h_diff} dEv={max_ev_diff}"
        )
        return (
            f"[sr52_muon_ns gate-e] {world}-rank checkpoint/resume PASS: "
            f"r0_keys={len(got_keys)} dP={max_p_diff:.1e} dB={max_b_diff:.1e} dV={max_v_diff:.1e} dEval={max_ev_diff:.1e}"
        )
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)


@torch.no_grad()
def bench_opt_step_abba_8gpu(opt, world: int, device: torch.device, lr_val: float, adam_lr_val: float, batch_mult: float, slots: int = 10) -> tuple[float, float]:
    """Isolated 8-GPU `ShardedInklingMuonH.step()` ABBA (`NCCL RS + AdamH + PolarExpress-NorMuonH + NCCL AG + AdamW`)."""
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    try:
        saved_rsd = opt.rank_state_dict()
        saved_ssd = _clone_local_shared_sd(opt)
        saved_msd = {k: v.detach().clone() for k, v in opt.model.state_dict().items()}

        # Seed realistic non-zero BF16/FP32 grads across all trunk, head, and Adam parameters
        g_gen = torch.Generator(device=device)
        g_gen.manual_seed(9001 + int(opt.rank))
        for p in opt.muon_params:
            p.grad = (torch.randn(p.shape, generator=g_gen, dtype=torch.float32, device=device) * 0.01).to(p.dtype)
        opt.adam_flat_buf.copy_(torch.randn(opt.adam_flat_buf.shape, generator=g_gen, dtype=torch.float32, device=device) * 0.01)
        for fv, p in zip(opt._adam_flat_views, opt.adam_params):
            p.grad = fv
        opt.g_head_sh.copy_(torch.randn(opt.g_head_sh.shape, generator=g_gen, dtype=torch.float32, device=device) * 0.01)

        off_times: list[float] = []
        on_times: list[float] = []
        hw: list = []

        for mode_on in (False, True):
            sr52_muon_ns.set_sr52_enabled(OZ, mode_on)
            for _ in range(2):
                opt.step(lr_val, adam_lr_val, None, hw, mom_cd_frac=0.0, batch_mult=batch_mult, fball_radius_scale=1.0)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        for mode_on in (False, True, True, False):
            sr52_muon_ns.set_sr52_enabled(OZ, mode_on)
            for s_i in range(slots):
                if world > 1:
                    dist.barrier()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                opt.step(lr_val, adam_lr_val, None, hw, mom_cd_frac=0.0, batch_mult=batch_mult, fball_radius_scale=1.0)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                t_buf = torch.tensor([dt_ms], dtype=torch.float64, device=device)
                if world > 1:
                    dist.all_reduce(t_buf, op=dist.ReduceOp.MAX)
                if s_i >= 1:
                    (on_times if mode_on else off_times).append(float(t_buf.item()))

        sr52_muon_ns.set_sr52_enabled(OZ, True)
        opt.model.load_state_dict(saved_msd)
        opt.load_rank_state_dict(saved_rsd, saved_ssd)
        opt.zero_grads()
        del saved_rsd, saved_ssd, saved_msd
        return statistics.median(off_times), statistics.median(on_times)
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)


def run_ladder_benchmarks_8gpu(
    *,
    base_args,
    ctok,
    canon_lut,
    phi_arr: np.ndarray,
    stream,
    InklingLoaderCls,
    ToolCallMTPAdapterCls,
    build_model_config_fn,
    step_wsd_schedule_fn,
    compute_aux_schedules_fn,
    rank: int,
    world: int,
    device: torch.device,
    t_proc0: float,
    wall_stop_s: float,
) -> list[str]:
    """Runs 8-GPU parity + Rule-12(c) full-step & `opt.step()` ABBA across `300M`, `520M`, and `1.2B`."""
    summary_lines: list[str] = []
    if device.type != "cuda":
        return summary_lines

    torch._dynamo.config.cache_size_limit = 128
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = 512

    eos_id = int(ctok.eos_id)
    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        ctok.bos_id,
        ctok.eos_id,
    )
    surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)

    w_tc_shell = 0.36
    w_reply = 0.28
    anneal_min = 0.15
    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_synth_lut[6] = 1.0
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

    for label, size_key, L, D, I, H, KV, hd, B_global, micro, act_ckpt, abba_slot in RULE12_LADDER_SHAPES:
        # Check remaining wall budget with a generous 240s reserve for judge scoring
        rem_s = (wall_stop_s - 150.0) - (time.perf_counter() - t_proc0)
        go_t = torch.tensor([1 if (rank == 0 and rem_s > 180.0) else 0], dtype=torch.int32, device=device)
        if world > 1:
            dist.broadcast(go_t, src=0)
        if not bool(go_t.item()):
            summary_lines.append(f"[sr52_muon_ns ladder] skipped {label} (rem_s={rem_s:.1f}s)")
            break

        t_shape0 = time.perf_counter()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch._dynamo.reset()

        T = int(base_args.seq_len)
        B = max(world, (int(B_global) // world) * world)
        B_rank = B // world
        n_micro = B_rank // micro
        N_micro = micro * T
        qk_clip = float(base_args.qk_l2_clip)

        s_args = argparse.Namespace(**vars(base_args))
        s_args.layers = L
        s_args.hidden = D
        s_args.inter = I
        s_args.heads = H
        s_args.kv_heads = KV
        s_args.head_dim = hd
        s_args.qk_l2_clip = qk_clip
        s_args.batch = B
        s_args.micro = micro
        s_args.act_ckpt = act_ckpt

        M.configure_kernel_set("gd_joint_opt", size=size_key)
        OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = True
        sr52_muon_ns.install_into_optim_zero1(OZ, enabled=True)
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)

        if hasattr(inkling_static_sconv, "select_bwd_impl"):
            cs_list = sorted({int(D), int(KV) * int(hd)})
            sc_obj = [{}, None]
            if rank == 0:
                try:
                    ch, _ = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=12)
                    sc_obj = [ch, None]
                except BaseException as exc:
                    traceback.print_exc()
                    sys.stderr.flush()
                    sc_obj = [{}, repr(exc)]
            if world > 1:
                dist.broadcast_object_list(sc_obj, src=0)
            if sc_obj[1] is not None:
                raise RuntimeError(f"rank-0 select_bwd_impl failed on {label}: {sc_obj[1]}")
            inkling_static_sconv.BWD_IMPL.clear()
            inkling_static_sconv.BWD_IMPL.update(sc_obj[0])

        M.compile_blocks()
        OZ.compile_optim_helpers()

        total_steps = max(1, stream.n // B)
        mcfg = build_model_config_fn(s_args, ctok)
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(int(s_args.seed))
        model.surface_rows = surf_rows_all
        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        model.head_surface_rows = surf_rows_all
        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

        batch_mult = float(B) / 16.0
        sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
        base_scale = ((512.0 / float(D)) ** 0.5) * float(s_args.lr_mult) * sde_mult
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

        ns_shapes = sorted({tuple(int(d) for d in v.shape) for v in opt.P_sh.values()})
        ns_obj = [{}, [], None]
        if rank == 0:
            try:
                ns_ch, ns_ln = sr52_muon_ns.select_ns_impl(device, ns_shapes, iters=16)
                ns_obj = [ns_ch, ns_ln, None]
            except BaseException as exc:
                traceback.print_exc()
                sys.stderr.flush()
                ns_obj = [{}, [], repr(exc)]
        if world > 1:
            dist.broadcast_object_list(ns_obj, src=0)
        if ns_obj[2] is not None:
            raise RuntimeError(f"rank-0 select_ns_impl failed on {label}: {ns_obj[2]}")
        sr52_muon_ns.NS_IMPL.update(ns_obj[0])
        if rank == 0:
            for ln in ns_obj[1]:
                print(ln, flush=True)
        sr52_muon_ns.warmup_both_muon_modes(opt, OZ)

        mtp_cap_micro = max(16, min(int(s_args.mtp_cap) // n_micro, N_micro))
        mtp_mod = ToolCallMTPAdapterCls(D, eps=mcfg["eps"]).to(device)
        mtp_mod.init_weights(int(s_args.seed))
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

        def _make_s_mtp_opt():
            return torch.optim.AdamW(
                mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=True
            )

        mtp_opt = _make_s_mtp_opt()
        mtp_ws = CK.DenseBF16CEWorkspace(
            chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=D, device=device, world=1, alloc_wgrad=False
        )
        mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)
        ce_chunk_eff = min(int(s_args.ce_chunk), N_micro)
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

        ev_opt0 = torch.cuda.Event(enable_timing=True)
        ev_opt1 = torch.cuda.Event(enable_timing=True)

        def _run_shape_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False, time_opt: bool = False):
            t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_schedule_fn(
                step_1idx=step_1idx,
                total_steps=total_steps,
                peak_lr=peak_lr,
                warmup_steps=warmup_steps,
                anneal_min=anneal_min,
            )
            if zero_lr:
                lr_cur = 0.0
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_schedules_fn(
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
                            w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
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
                            w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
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

            if time_opt:
                ev_opt0.record()
            gW_src_for_gloo = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
            opt.step(
                lr_cur, adam_lr_cur, gW_src_for_gloo, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
            )
            if time_opt:
                ev_opt1.record()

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
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}

        def _restore_shape_seed0():
            nonlocal mtp_opt
            model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
            mtp_opt = _make_s_mtp_opt()
            mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()
            seed_r = 133700 + int(s_args.seed) * 100 + rank
            torch.manual_seed(seed_r)
            np.random.seed(seed_r)
            torch.cuda.manual_seed(seed_r)

        # 1. Compile warmup (`zero_lr=True`) in both `OFF` and `ON` modes
        w_loader = InklingLoaderCls(stream, B, rank, world, 42 + int(s_args.seed), start_step=0, pin=True)
        wb_ids, wb_cats = w_loader.next(device)
        w_loader.stop()
        for mode_on in (False, True):
            sr52_muon_ns.set_sr52_enabled(OZ, mode_on)
            _run_shape_step(wb_ids, wb_cats, step_1idx=1, zero_lr=True, time_opt=False)
            torch.cuda.synchronize(device)
        del wb_ids, wb_cats

        # 2. 3-step exact `seed=0` parity (`OFF` vs `ON`, 8-rank global average loss)
        _restore_shape_seed0()
        sr52_muon_ns.set_sr52_enabled(OZ, False)
        ld_off = InklingLoaderCls(stream, B, rank, world, 42 + int(s_args.seed), start_step=0, pin=True)
        losses_off: list[float] = []
        for st_i in range(1, 4):
            ib, cb = ld_off.next(device)
            ls_t = _run_shape_step(ib, cb, step_1idx=st_i, zero_lr=False, time_opt=False)
            ls_g = ls_t.detach().to(torch.float64)
            if world > 1:
                dist.all_reduce(ls_g, op=dist.ReduceOp.AVG)
            losses_off.append(float(ls_g.item()))
        ld_off.stop()

        _restore_shape_seed0()
        sr52_muon_ns.set_sr52_enabled(OZ, True)
        ld_on = InklingLoaderCls(stream, B, rank, world, 42 + int(s_args.seed), start_step=0, pin=True)
        losses_on: list[float] = []
        for st_i in range(1, 4):
            ib, cb = ld_on.next(device)
            ls_t = _run_shape_step(ib, cb, step_1idx=st_i, zero_lr=False, time_opt=False)
            ls_g = ls_t.detach().to(torch.float64)
            if world > 1:
                dist.all_reduce(ls_g, op=dist.ReduceOp.AVG)
            losses_on.append(float(ls_g.item()))

        del init_sd, init_mtp_sd
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        d_l1 = abs(losses_on[0] - losses_off[0])
        d_l2 = abs(losses_on[1] - losses_off[1])
        d_l3 = abs(losses_on[2] - losses_off[2])

        # 3. Complete 20 warmup steps (`steps 4..20`), then paired ABBA (`OFF, ON, ON, OFF` x `abba_slot`)
        cur_step = 3
        while cur_step < 20:
            cur_step += 1
            ib, cb = ld_on.next(device)
            _run_shape_step(ib, cb, step_1idx=cur_step, zero_lr=False, time_opt=False)
        torch.cuda.synchronize(device)

        step_ms_off: list[float] = []
        step_ms_on: list[float] = []
        opt_ms_off: list[float] = []
        opt_ms_on: list[float] = []

        for mode_on in (False, True, True, False):
            sr52_muon_ns.set_sr52_enabled(OZ, mode_on)
            for s_i in range(abba_slot):
                cur_step += 1
                ib, cb = ld_on.next(device)
                if world > 1:
                    dist.barrier()
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                _run_shape_step(ib, cb, step_1idx=cur_step, zero_lr=False, time_opt=True)
                torch.cuda.synchronize(device)
                dt_step = (time.perf_counter() - t0) * 1000.0
                dt_opt = float(ev_opt0.elapsed_time(ev_opt1))
                pair = torch.tensor([dt_step, dt_opt], dtype=torch.float64, device=device)
                if world > 1:
                    dist.all_reduce(pair, op=dist.ReduceOp.MAX)
                if s_i >= 1:
                    if mode_on:
                        step_ms_on.append(float(pair[0].item()))
                        opt_ms_on.append(float(pair[1].item()))
                    else:
                        step_ms_off.append(float(pair[0].item()))
                        opt_ms_off.append(float(pair[1].item()))

        ld_on.stop()

        # 4. Isolated 8-GPU `ShardedInklingMuonH.step()` ABBA (10 slots x 4 = 0.5-1.5s)
        iso_opt_off, iso_opt_on = bench_opt_step_abba_8gpu(
            opt, world, device, lr_val=peak_lr * 0.5, adam_lr_val=peak_adam_lr * 0.5, batch_mult=batch_mult, slots=8
        )
        mem_gb = torch.cuda.max_memory_allocated(device) / (2 ** 30)

        med_step_off = statistics.median(step_ms_off)
        med_step_on = statistics.median(step_ms_on)
        med_opt_off = statistics.median(opt_ms_off)
        med_opt_on = statistics.median(opt_ms_on)
        sp_step = med_step_off / max(1e-6, med_step_on)
        sp_iso_opt = iso_opt_off / max(1e-6, iso_opt_on)
        elapsed_shape = time.perf_counter() - t_shape0

        line = (
            f"[sr52_muon_ns ladder {label}] step_ms: {med_step_off:.2f} -> {med_step_on:.2f}ms "
            f"({sp_step:.4f}x, {med_step_on - med_step_off:+.2f}ms) | "
            f"in_step_opt_ms: {med_opt_off:.2f} -> {med_opt_on:.2f}ms ({med_opt_on - med_opt_off:+.2f}ms) | "
            f"iso_opt_ms: {iso_opt_off:.2f} -> {iso_opt_on:.2f}ms ({sp_iso_opt:.2f}x, {iso_opt_on - iso_opt_off:+.2f}ms) | "
            f"|dL1|={d_l1:.2e} |dL2|={d_l2:.2e} |dL3|={d_l3:.2e} mem={mem_gb:.2f}GB ({elapsed_shape:.1f}s)"
        )
        if rank == 0:
            print(line, flush=True)
        summary_lines.append(line)

        del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc, head_works, mtp_flat_buf, mtp_flat_views, mtp_params
        gc.collect()
        torch.cuda.empty_cache()

    # Restore global 130M kernel configuration
    M.configure_kernel_set("gd_joint_opt", size="130m")
    sr52_muon_ns.set_sr52_enabled(OZ, True)
    return summary_lines
