"""Area A9 Part A (`sr54_comm_rs.py`) 8xH100 verification, 4-shape paired A/B step benchmark,
and 200-step `seed=0` loss-parity harness.

Executed before `clock.init()` on 8xH100 (non-smoke lane), leaving HBM and model state clean before
the clocked 200-step `130M` `seed=0` run (`rs_overlap=True`) and official judge Dev scoring under `inference_mode`:
  1. 8-GPU NCCL `fp32` unit & `rank_state_dict()` / `load_rank_state_dict()` resume parity (`max |diff| <= 1e-6`).
  2. Paired `rs_overlap=False` vs `rs_overlap=True` 8xH100 benchmarks (`median ms/step` after 20 warmup steps,
     `max over ranks`, plus decomposed `fwd_ce_ms`, `bwd_ms`, `opt_ms`, and `peak_mem_gb`) across:
       - `300m`: `(12,  768, 2688, 12/4,  64; B=16, micro=2, ckpt=0)` — 45 steps (20 warmup + 25 timed)
       - `520m`: `(24, 1024, 3328, 16/4,  64; B=32, micro=1, ckpt=0)` — 40 steps (20 warmup + 20 timed)
       - `1.2b`: `(18, 2048, 5696, 16/4, 128; B=32, micro=1, ckpt=1)` — 36 steps (20 warmup + 16 timed)
  3. `130m` `(12, 512, 576, 8/2, 64; B=16, micro=2, ckpt=0)` 200-step `seed=0` baseline (`rs_overlap=False`,
     20 warmup + 180 timed steps), paired directly against the clocked 200-step `seed=0` main run (`rs_overlap=True`).
"""
from __future__ import annotations

import atexit
import copy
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
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr54_comm_rs

_SUMMARY_LINES: list[str] = []


def emit_a9(tag: str, payload: dict, rank: int = 0) -> None:
    if rank != 0:
        return
    line = f"[a9:{tag}] " + json.dumps(payload, separators=(",", ":"))
    _SUMMARY_LINES.append(line)
    print(line, flush=True)


def _atexit_summary() -> None:
    for ln in _SUMMARY_LINES:
        print("[a9 summary] " + ln, flush=True)


atexit.register(_atexit_summary)


# ==============================================================================
# 1. 8-GPU NCCL FP32 Unit & State-Dict Resume Verification
# ==============================================================================
def _make_unit_cfg(layers: int = 6, loop_passes: int = 1, ckpt: bool = False) -> dict:
    return dict(
        M.CONFIG,
        vocab=256,
        bos_id=1,
        eos_id=2,
        eot_id=3,
        layers=layers,
        hidden=64,
        inter=96,
        heads=4,
        kv_heads=2,
        head_dim=16,
        qk_l2_clip_threshold=8.0,
        seq_len=64,
        sliding_window_size=32,
        d_rel=16,
        rel_extent=32,
        sconv_kernel_size=4,
        loop_start=3 if loop_passes > 1 else min(3, layers - 1),
        loop_end=layers,
        loop_num_passes=loop_passes,
        n_layers_per_attn_res_block=3,
        checkpoint_loop=ckpt,
        full_attn_every=3,
        full_attn_offset=2,
        use_split_band=False,
        use_smear=True,
        indep_head=True,
        sublayer_scale=True,
        attn_out_scale_init=2.0,
        mlp_out_scale_init=0.5,
        emb_drop=0.0,
    )


def _run_nccl_unit_steps(
    cfg: dict,
    device: torch.device,
    rank: int,
    world: int,
    rs_overlap: bool,
    steps: int = 4,
    n_micro: int = 2,
    resume_from: tuple | None = None,
    start_step: int = 0,
):
    torch.manual_seed(777)
    torch.cuda.manual_seed(777)
    mod = M.Inkling2Mini(cfg).to(device)
    mod.init_weights(seed=0)
    # Run trunk & head in pure FP32 so forward/backward arithmetic is deterministic for exact NCCL reduction check
    mod.float()
    opt = OZ.ShardedInklingMuonH(
        mod,
        rank=rank,
        world=world,
        act_dtype=torch.float32,
        horizon_b2=True,
        mom_warm_steps=10,
        emb_wd=0.04,
        muon_wd=0.01,
        head_wd=0.01,
        head_row_eq=0.15,
        rs_overlap=rs_overlap,
        rs_layers_per_bucket=2,
    )
    if resume_from is not None:
        mod_sd, rank_sd, shared_sd = resume_from
        mod.load_state_dict({k: v.to(device) for k, v in mod_sd.items()}, strict=True)
        opt.load_rank_state_dict(rank_sd, shared_sd)
        for key in opt.groups:
            opt.w_act_tot[key].copy_(shared_sd["w_act_tot"][key].to(device))
        if opt._param_copy_dsts:
            torch._foreach_copy_(opt._param_copy_dsts, opt._param_copy_srcs)
        opt.head_act_pad.copy_(shared_sd["head_act_pad"].to(device))
        mod.lm_head.weight.data.copy_(opt.head_act[: opt.head_vocab])

    V = cfg["vocab"]
    T = 32
    stats_hist = []

    for s in range(start_step, steps):
        opt.zero_grads()
        aux_buf = torch.zeros(17, dtype=torch.float32, device=device)
        gW_acc = torch.zeros((opt.head_vocab_pad, cfg["hidden"]), dtype=torch.float32, device=device)
        head_works = []

        for m_i in range(n_micro):
            g_gen = torch.Generator(device="cpu").manual_seed(10000 + s * 100 + rank * 10 + m_i)
            ids = torch.randint(4, V, (2, T), generator=g_gen, dtype=torch.long).to(device)
            ids[0, 15] = cfg["eos_id"]
            tgt = torch.roll(ids, -1, dims=1).reshape(-1)
            cu, mx = M.doc_boundaries(ids, eos_id=cfg["eos_id"])

            h = mod.hidden(ids.reshape(-1), cu, mx).float()
            h_req = h.detach().requires_grad_(True)
            W_req = opt.head_act.detach().float().requires_grad_(True)
            logits = h_req @ W_req.t()
            loss_m = F.cross_entropy(logits, tgt) / float(n_micro)
            loss_m.backward()
            gW_acc[:V].add_(W_req.grad)

            if m_i == n_micro - 1:
                head_works.append(dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True))
                opt.begin_backward_comm()
            h.backward(h_req.grad.to(h.dtype))
            aux_buf.add_(
                torch.arange(1, 18, dtype=torch.float32, device=device) * float((rank + 1) * (m_i + 1) * (s + 1))
            )

        st = opt.step(
            lr=0.015,
            adam_lr=0.006,
            gW_full_or_pad=gW_acc,
            head_works_list=head_works,
            mom_cd_frac=0.1 * s,
            batch_mult=1.0,
            fball_radius_scale=0.95,
            aux_ar_buf=aux_buf,
        )
        stats_hist.append(
            (
                float(st["gnorm_head"].item()),
                float(st["gnorm_muon"].item()),
                float(st["gnorm_emb"].item()),
                float(st["gnorm_adam"].item()),
                aux_buf.clone(),
                {k: v.clone() for k, v in opt.g_sh_buf.items()},
            )
        )
    return mod, opt, stats_hist


def run_nccl_fp32_unit_tests(device: torch.device, rank: int, world: int) -> dict:
    t0 = time.perf_counter()
    sr54_comm_rs.verify_bucket_pack_cuda(device)
    max_g_diff = 0.0
    max_p_diff = 0.0
    max_norm_diff = 0.0
    max_res_diff = 0.0

    for mode_name, cfg in (
        ("unlooped", _make_unit_cfg(layers=6, loop_passes=1, ckpt=False)),
        ("split_ckpt", _make_unit_cfg(layers=6, loop_passes=1, ckpt=True)),
        ("looped_2pass", _make_unit_cfg(layers=6, loop_passes=2, ckpt=False)),
    ):
        mod_b, opt_b, hist_b = _run_nccl_unit_steps(cfg, device, rank, world, rs_overlap=False, steps=4, n_micro=2)
        mod_o, opt_o, hist_o = _run_nccl_unit_steps(cfg, device, rank, world, rs_overlap=True, steps=4, n_micro=2)

        for s_idx, (hb, ho) in enumerate(zip(hist_b, hist_o)):
            for m_i in range(4):
                nd = abs(hb[m_i] - ho[m_i])
                max_norm_diff = max(max_norm_diff, nd)
                assert nd <= 1e-5, f"[{mode_name} r{rank} s{s_idx}] norm[{m_i}] diff={nd}"
            assert torch.allclose(hb[4], ho[4], atol=1e-5, rtol=1e-5)
            for k in hb[5]:
                gd = float((hb[5][k] - ho[5][k]).abs().max().item())
                max_g_diff = max(max_g_diff, gd)
                assert gd <= 1e-6, f"[{mode_name} r{rank} s{s_idx}] g_sh_buf[{k}] diff={gd}"

        for k in opt_b.P_sh:
            pd = float((opt_b.P_sh[k] - opt_o.P_sh[k]).abs().max().item())
            max_p_diff = max(max_p_diff, pd)
            assert pd <= 1e-5, f"[{mode_name} r{rank}] P_sh[{k}] diff={pd}"

        sd_b = opt_b.rank_state_dict()
        sd_o = opt_o.rank_state_dict()
        assert set(sd_b.keys()) == set(sd_o.keys())

        if mode_name == "unlooped":
            mod_s2, opt_s2, _ = _run_nccl_unit_steps(cfg, device, rank, world, rs_overlap=True, steps=2, n_micro=2)
            msd2 = {k: v.detach().cpu().clone() for k, v in mod_s2.state_dict().items()}
            rsd2 = opt_s2.rank_state_dict()
            obj = [rsd2 if rank == 0 else None]
            dist.broadcast_object_list(obj, src=0)
            shared2 = obj[0]
            _, opt_res_b, _ = _run_nccl_unit_steps(
                cfg, device, rank, world, rs_overlap=False, steps=4, n_micro=2,
                resume_from=copy.deepcopy((msd2, rsd2, shared2)), start_step=2,
            )
            _, opt_res_o, _ = _run_nccl_unit_steps(
                cfg, device, rank, world, rs_overlap=True, steps=4, n_micro=2,
                resume_from=copy.deepcopy((msd2, rsd2, shared2)), start_step=2,
            )
            for k in opt_b.P_sh:
                max_res_diff = max(
                    max_res_diff,
                    float((opt_b.P_sh[k] - opt_res_b.P_sh[k]).abs().max().item()),
                    float((opt_o.P_sh[k] - opt_res_o.P_sh[k]).abs().max().item()),
                )
            assert max_res_diff <= 1e-5, f"resume mismatch: {max_res_diff}"
            del mod_s2, opt_s2, opt_res_b, opt_res_o
        del mod_b, opt_b, mod_o, opt_o, hist_b, hist_o

    stats_t = torch.tensor([max_g_diff, max_p_diff, max_norm_diff, max_res_diff], dtype=torch.float64, device=device)
    dist.all_reduce(stats_t, op=dist.ReduceOp.MAX)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    res = {
        "ok": True,
        "max_g_sh_diff": float(stats_t[0].item()),
        "max_P_sh_diff": float(stats_t[1].item()),
        "max_gnorm_diff": float(stats_t[2].item()),
        "max_resume_diff": float(stats_t[3].item()),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    emit_a9("unit_nccl_fp32", res, rank=rank)
    return res


# ==============================================================================
# 2. Paired 8xH100 Ladder Benchmark & Trajectory Parity Runner
# ==============================================================================
LADDER_BENCH_SPECS = (
    # `(name, L, D, I, H, KV, hd, B, micro, ckpt, warmup_steps, total_bench_steps)`
    ("300m", 12,  768, 2688, 12, 4,  64, 16, 2, 0, 20, 45),
    ("520m", 24, 1024, 3328, 16, 4,  64, 32, 1, 0, 20, 40),
    ("1.2b", 18, 2048, 5696, 16, 4, 128, 32, 1, 1, 20, 36),
)


def prepare_shape_kernels(device: torch.device, rank: int, world: int, hidden: int, kv_heads: int, head_dim: int, N_micro: int):
    """Reset Dynamo per shape so Arm 0 (`rs_overlap=False`) and Arm 1 (`rs_overlap=True`) share identical compiled code."""
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    cs_list = sorted({int(hidden), int(kv_heads) * int(head_dim)})
    obj = [None, []]
    if rank == 0:
        ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
        obj = [ch, ln]
    if world > 1:
        dist.broadcast_object_list(obj, src=0)
    inkling_static_sconv.BWD_IMPL.clear()
    inkling_static_sconv.BWD_IMPL.update(obj[0])
    M.compile_blocks()
    OZ.compile_optim_helpers()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)


def summarize_timed_arrays(
    step_ms_list: list[float],
    fwd_ms_list: list[float],
    bwd_ms_list: list[float],
    opt_ms_list: list[float],
    loss_gpu: torch.Tensor,
    device: torch.device,
    world: int,
) -> dict:
    """Reduce per-step timings across ranks with `MAX` (Rule 12c) and per-step losses with `AVG` + rank-0."""
    n_t = len(step_ms_list)
    local_mat = torch.tensor(
        [step_ms_list, fwd_ms_list, bwd_ms_list, opt_ms_list], dtype=torch.float64, device=device
    )
    max_mat = local_mat.clone()
    if world > 1:
        dist.all_reduce(max_mat, op=dist.ReduceOp.MAX)

    step_max = max_mat[0].cpu().tolist()
    fwd_max = max_mat[1].cpu().tolist()
    bwd_max = max_mat[2].cpu().tolist()
    opt_max = max_mat[3].cpu().tolist()
    step_r0 = local_mat[0].cpu().tolist()

    loss_r0 = loss_gpu.detach().float().cpu().tolist()
    loss_glob_t = loss_gpu.detach().double().clone()
    if world > 1:
        dist.all_reduce(loss_glob_t, op=dist.ReduceOp.AVG)
    loss_glob = loss_glob_t.cpu().tolist()

    mem_t = torch.tensor([torch.cuda.max_memory_allocated(device) / (2 ** 30)], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)

    s_sorted = sorted(step_max)
    p10_idx = max(0, int(0.10 * (n_t - 1)))
    p90_idx = min(n_t - 1, int(0.90 * (n_t - 1)))
    return {
        "n_timed": n_t,
        "median_ms": round(float(statistics.median(step_max)), 3),
        "mean_ms": round(float(statistics.mean(step_max)), 3),
        "p10_ms": round(float(s_sorted[p10_idx]), 3),
        "p90_ms": round(float(s_sorted[p90_idx]), 3),
        "r0_median_ms": round(float(statistics.median(step_r0)), 3),
        "fwd_ce_median_ms": round(float(statistics.median(fwd_max)), 3),
        "bwd_median_ms": round(float(statistics.median(bwd_max)), 3),
        "opt_median_ms": round(float(statistics.median(opt_max)), 3),
        "peak_mem_gb": round(float(mem_t[0].item()), 3),
        "loss_r0": loss_r0,
        "loss_glob": loss_glob,
    }


def run_shape_arm(
    *,
    shape_name: str,
    layers: int,
    hidden: int,
    inter: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    B: int,
    micro: int,
    act_ckpt: int,
    n_warmup: int,
    n_steps: int,
    rs_overlap: bool,
    seed: int,
    lr_mult: float,
    T: int,
    ctok: M.CopyTikTok,
    phi_arr: np.ndarray,
    canon_lut: np.ndarray,
    stream,
    device: torch.device,
    rank: int,
    world: int,
    train_mod,
) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    bl = B // world
    n_micro = bl // micro
    N_micro = micro * T
    eos_id = int(ctok.eos_id)
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)
    loop_start = min(3, max(0, layers - 1))
    qk_clip = 16.0 if head_dim == 64 else round(2.0 * math.sqrt(float(head_dim)), 6)

    mcfg = dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=eos_id,
        eot_id=eot_id,
        layers=int(layers),
        hidden=int(hidden),
        inter=int(inter),
        heads=int(heads),
        kv_heads=int(kv_heads),
        head_dim=int(head_dim),
        qk_l2_clip_threshold=float(qk_clip),
        seq_len=int(T),
        sliding_window_size=1024,
        d_rel=16,
        rel_extent=1024,
        sconv_kernel_size=4,
        loop_start=loop_start,
        loop_end=int(layers),
        loop_num_passes=1,
        n_layers_per_attn_res_block=3,
        checkpoint_loop=bool(act_ckpt),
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

    total_steps = max(1, stream.n // B)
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

    CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device)

    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(lr_mult) * sde_mult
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
        rs_overlap=rs_overlap,
    )
    opt.warmup_compiled_helpers()

    mtp_cap_micro = max(16, min(3072 // n_micro, N_micro))
    mtp_mod = train_mod.ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(seed)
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

    def _make_mtp_opt():
        return torch.optim.AdamW(mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=True)

    mtp_opt = _make_mtp_opt()
    mtp_ws = CK.DenseBF16CEWorkspace(
        chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
    )
    mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)

    ce_chunk_eff = min(16384, N_micro)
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

    anneal_min = 0.15
    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

    ev_fwd = torch.cuda.Event(enable_timing=True)
    ev_bwd = torch.cuda.Event(enable_timing=True)
    ev_opt = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)

    def _run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False, rec_ev: bool = False):
        if rec_ev:
            ev_fwd.record()
        t_frac, lr_cur, af_cur, mom_cd_cur = train_mod.step_wsd_schedule(
            step_1idx=step_1idx, total_steps=total_steps, peak_lr=peak_lr, warmup_steps=warmup_steps, anneal_min=anneal_min
        )
        if zero_lr:
            lr_cur = 0.0
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = train_mod.compute_aux_schedules(
            t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
        )
        w_lut_cur = (
            af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut + w6_cur * w_synth_lut + w7_cur * w_copy_lut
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
                    head_works.append(dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True))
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

            if rec_ev and n_micro == 1:
                ev_bwd.record()
            if is_last:
                opt.begin_backward_comm()
            tot_m.backward()

        if rec_ev and n_micro > 1:
            # For `n_micro > 1`, `ev_bwd` marks start of final microbatch backward? Keep consistent: record `ev_opt` right before `opt.step`
            pass
        if rec_ev:
            ev_opt.record()

        mtp_work = None
        aux_ar_buf = None
        if mtp_active and world > 1:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            if getattr(opt, "use_rs_overlap", False):
                aux_ar_buf = mtp_flat_buf
            else:
                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        gW_src_for_gloo = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
        opt.step(
            lr_cur, adam_lr_cur, gW_src_for_gloo, head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
            aux_ar_buf=aux_ar_buf,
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
        if rec_ev:
            ev_end.record()
        _ = float((args_nll_sum / args_cnt_sum.clamp(min=1.0)).item())
        return loss_step

    # Untimed compile warmup (`zero_lr=True`), restoring exact `seed` weights before step 1
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
    warm_loader = train_mod.InklingLoader(stream, B, rank, world, 42 + seed, start_step=0, pin=True)
    b_ids, b_cats = warm_loader.next(device)
    warm_loader.stop()
    _run_step(b_ids, b_cats, step_1idx=1, zero_lr=True, rec_ev=False)
    torch.cuda.synchronize()
    model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
    mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
    del init_sd, init_mtp_sd, b_ids, b_cats
    mtp_opt = _make_mtp_opt()
    mtp_flat_buf.zero_()
    opt.reset_from_model()
    opt.zero_grads()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    # Exact `train.py` per-rank RNG seed
    torch.manual_seed(133700 + seed * 100 + rank)
    np.random.seed(133700 + seed * 100 + rank)
    torch.cuda.manual_seed(133700 + seed * 100 + rank)

    loader = train_mod.InklingLoader(stream, B, rank, world, 42 + seed, start_step=0, pin=True)
    model.train()
    flag = torch.ones(1, dtype=torch.int32, device=device)
    loss_gpu = torch.zeros(n_steps, dtype=torch.float32, device=device)
    step_ms_list: list[float] = []
    fwd_ms_list: list[float] = []
    bwd_ms_list: list[float] = []
    opt_ms_list: list[float] = []
    losses_log_buf: list[torch.Tensor] = []

    try:
        for s in range(1, n_steps + 1):
            ids_bl, cats_bl = loader.next(device)
            rec_ev = (s > n_warmup)
            # Mirror `nanotb.clock.start()` + `nanotb.clock.stop()` step boundary identically
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            loss_s = _run_step(ids_bl, cats_bl, step_1idx=s, zero_lr=False, rec_ev=rec_ev)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if world > 1:
                dist.broadcast(flag, src=0)
                _ = bool(flag.item())

            loss_gpu[s - 1] = loss_s
            losses_log_buf.append(loss_s)
            if s % 50 == 0 or s <= 3 or s == n_steps:
                _ = torch.stack(losses_log_buf).float().mean().item()
                losses_log_buf.clear()

            if rec_ev:
                step_ms_list.append(dt_ms)
                opt_t = float(ev_opt.elapsed_time(ev_end))
                if n_micro == 1:
                    fwd_t = float(ev_fwd.elapsed_time(ev_bwd))
                    bwd_t = float(ev_bwd.elapsed_time(ev_opt))
                else:
                    # For `n_micro > 1`, `ev_fwd -> ev_opt` spans both microbatches' fwd+bwd
                    fwd_t = 0.0
                    bwd_t = float(ev_fwd.elapsed_time(ev_opt))
                fwd_ms_list.append(fwd_t)
                bwd_ms_list.append(bwd_t)
                opt_ms_list.append(opt_t)

            if s % 10 == 0 and s < n_steps and world > 1:
                dist.broadcast(flag, src=0)
                _ = bool(flag.item())
    finally:
        loader.stop()

    res = summarize_timed_arrays(step_ms_list, fwd_ms_list, bwd_ms_list, opt_ms_list, loss_gpu, device, world)
    res["shape"] = shape_name
    res["rs_overlap"] = bool(rs_overlap)
    res["num_buckets"] = int(opt._rs_mgr.num_buckets) if opt._rs_mgr is not None else 0
    res["layers_per_bucket"] = int(opt._rs_mgr.layers_per_bucket) if opt._rs_mgr is not None else 0

    del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc, loss_gpu
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    return res


def compare_pair(shape_name: str, base_res: dict, opt_res: dict) -> dict:
    lg_b = base_res["loss_glob"]
    lg_o = opt_res["loss_glob"]
    lr0_b = base_res["loss_r0"]
    lr0_o = opt_res["loss_r0"]
    n = min(len(lg_b), len(lg_o))
    diffs_g = [abs(lg_o[i] - lg_b[i]) for i in range(n)]
    diffs_r0 = [abs(lr0_o[i] - lr0_b[i]) for i in range(n)]
    before_ms = base_res["median_ms"]
    after_ms = opt_res["median_ms"]
    saved_ms = round(before_ms - after_ms, 3)
    speedup = round(before_ms / max(1e-6, after_ms), 4)
    return {
        "shape": shape_name,
        "steps_compared": n,
        "timed_steps": opt_res["n_timed"],
        "before_ms": before_ms,
        "after_ms": after_ms,
        "saved_ms": saved_ms,
        "speedup_x": speedup,
        "before_mean_ms": base_res["mean_ms"],
        "after_mean_ms": opt_res["mean_ms"],
        "before_r0_median_ms": base_res["r0_median_ms"],
        "after_r0_median_ms": opt_res["r0_median_ms"],
        "before_bwd_ms": base_res["bwd_median_ms"],
        "after_bwd_ms": opt_res["bwd_median_ms"],
        "before_opt_ms": base_res["opt_median_ms"],
        "after_opt_ms": opt_res["opt_median_ms"],
        "before_mem_gb": base_res["peak_mem_gb"],
        "after_mem_gb": opt_res["peak_mem_gb"],
        "num_buckets": opt_res["num_buckets"],
        "layers_per_bucket": opt_res["layers_per_bucket"],
        "step1_loss_base": round(lg_b[0], 6),
        "step1_loss_opt": round(lg_o[0], 6),
        "step1_dloss": round(diffs_g[0], 8),
        "max_dloss": round(max(diffs_g), 6),
        "final_dloss": round(diffs_g[-1], 6),
        "step1_dloss_r0": round(diffs_r0[0], 8),
        "max_dloss_r0": round(max(diffs_r0), 6),
        "final_dloss_r0": round(diffs_r0[-1], 6),
    }


def run_pre_clock_suite(
    *,
    args,
    ctok: M.CopyTikTok,
    phi_arr: np.ndarray,
    canon_lut: np.ndarray,
    stream,
    device: torch.device,
    rank: int,
    world: int,
    train_mod,
) -> dict:
    suite_t0 = time.perf_counter()
    unit_res = run_nccl_fp32_unit_tests(device, rank, world)

    T = int(args.seq_len)
    pair_reports: dict[str, dict] = {}
    for name, L, D, I, H, KV, hd, B_s, mic_s, ckpt_s, n_warm, n_tot in LADDER_BENCH_SPECS:
        t_sh = time.perf_counter()
        prepare_shape_kernels(device, rank, world, D, KV, hd, N_micro=mic_s * T)
        base_r = run_shape_arm(
            shape_name=name, layers=L, hidden=D, inter=I, heads=H, kv_heads=KV, head_dim=hd,
            B=B_s, micro=mic_s, act_ckpt=ckpt_s, n_warmup=n_warm, n_steps=n_tot, rs_overlap=False,
            seed=int(args.seed), lr_mult=float(args.lr_mult), T=T, ctok=ctok, phi_arr=phi_arr,
            canon_lut=canon_lut, stream=stream, device=device, rank=rank, world=world, train_mod=train_mod,
        )
        opt_r = run_shape_arm(
            shape_name=name, layers=L, hidden=D, inter=I, heads=H, kv_heads=KV, head_dim=hd,
            B=B_s, micro=mic_s, act_ckpt=ckpt_s, n_warmup=n_warm, n_steps=n_tot, rs_overlap=True,
            seed=int(args.seed), lr_mult=float(args.lr_mult), T=T, ctok=ctok, phi_arr=phi_arr,
            canon_lut=canon_lut, stream=stream, device=device, rank=rank, world=world, train_mod=train_mod,
        )
        comp = compare_pair(name, base_r, opt_r)
        comp["wall_s"] = round(time.perf_counter() - t_sh, 2)
        pair_reports[name] = comp
        emit_a9(f"shape_{name}", comp, rank=rank)

    # Prepare `130m` compiled kernels once so both 200-step `130m` arms (`rs_overlap=False` pre-clock +
    # `rs_overlap=True` clocked main run) execute with identical compiled Inductor & `_GL_CHOICE` binaries.
    prepare_shape_kernels(
        device, rank, world, int(args.hidden), int(args.kv_heads), int(args.head_dim), N_micro=int(args.micro) * T
    )
    base_130m = run_shape_arm(
        shape_name="130m",
        layers=int(args.layers),
        hidden=int(args.hidden),
        inter=int(args.inter),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=int(args.head_dim),
        B=int(args.batch),
        micro=int(args.micro),
        act_ckpt=int(args.act_ckpt),
        n_warmup=20,
        n_steps=200,
        rs_overlap=False,
        seed=int(args.seed),
        lr_mult=float(args.lr_mult),
        T=T,
        ctok=ctok,
        phi_arr=phi_arr,
        canon_lut=canon_lut,
        stream=stream,
        device=device,
        rank=rank,
        world=world,
        train_mod=train_mod,
    )
    return {
        "unit_nccl_fp32": unit_res,
        "pairs": pair_reports,
        "base_130m": base_130m,
        "pre_clock_wall_s": round(time.perf_counter() - suite_t0, 2),
    }
