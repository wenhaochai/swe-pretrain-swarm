"""Area A4 Part C (`sr35_static_sconv_kv.py`) 8xH100 verification, 4-shape 200-step ABBA DDP benchmark,
and `seed=0` loss-parity harness (`sr-35`).

Executed before `clock.init()` on 8xH100 (non-smoke lane), leaving HBM and model state clean before
the clocked 200-step `130M` `seed=0` run (`USE_KV_SCONV=True`) and official judge Dev scoring under `inference_mode`:
  1. Rank-0 FP32 + BF16 + `torch.inference_mode()` op & `_sliding_attn_pre` unit tests + compiled microbench,
     plus 8-GPU DDP `state_dict` / `rank_state_dict` / `export_folded_eval_state_dict` checkpoint & resume parity.
  2. Single-instantiation 4-arm `ABBA` (`base0, cand0, cand1, base1`) x 200-step `seed=0` 8xH100 DDP full-step
     benchmarks (`median ms/step` after 20 warmup steps, `max over all 8 ranks`, drift-cancelled + self-rerun band
     per `#8ed854e #13`) across:
       - `300M`: `(12,  768, 2688, 12/4,  64; B=16, micro=2, ckpt=0)` — 4 x 200 steps (20 warmup + 180 timed/arm)
       - `520M`: `(24, 1024, 3328, 16/4,  64; B=32, micro=1, ckpt=0)` — 4 x 200 steps (20 warmup + 180 timed/arm)
       - `1.2B`: `(18, 2048, 5696, 16/4, 128; B=32, micro=1, ckpt=1)` — 4 x 200 steps (20 warmup + 180 timed/arm)
  3. `130M` `(12, 512, 576, 8/2, 64; B=16, micro=2, ckpt=0)` 3-arm pre-clock `(base0, cand0, base1)` x 200-step `seed=0`
     runs + clocked 200-step `seed=0` main run (`cand1`, `USE_KV_SCONV=True`), completing 4-arm `ABBA` across all 4 shapes.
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
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_attn_fused as IAF
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr35_sconv_kv_verify
import sr35_static_sconv_kv

_SUMMARY_LINES: list[str] = []


def emit_a4_kv(tag: str, payload, rank: int = 0) -> None:
    if rank != 0:
        return
    body = payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))
    line = f"[a4_kv:{tag}] {body}"
    _SUMMARY_LINES.append(line)
    print(line, flush=True)


def _atexit_summary() -> None:
    for ln in _SUMMARY_LINES:
        print("[a4_kv summary] " + ln, flush=True)


atexit.register(_atexit_summary)


# ==============================================================================
# 1. 8-GPU DDP Checkpoint Keys & Mid-Run Resume Parity (`Rule 12e`)
# ==============================================================================
def _make_unit_cfg(layers: int = 6, loop_passes: int = 1, ckpt: bool = False) -> dict:
    return dict(
        M.CONFIG,
        vocab=256,
        bos_id=1,
        eos_id=2,
        eot_id=3,
        layers=layers,
        hidden=128,
        inter=192,
        heads=4,
        kv_heads=2,
        head_dim=64,
        qk_l2_clip_threshold=16.0,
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


def _run_ddp_unit_steps(
    cfg: dict,
    device: torch.device,
    rank: int,
    world: int,
    kv_sconv: bool,
    steps: int = 4,
    n_micro: int = 2,
    resume_from: tuple | None = None,
    start_step: int = 0,
):
    prev_mode = M.USE_KV_SCONV
    prev_slide = M._SLIDE_PRE
    try:
        M.USE_KV_SCONV = bool(kv_sconv)
        M._SLIDE_PRE = M._sliding_attn_pre_kv if kv_sconv else M._sliding_attn_pre_stock

        torch.manual_seed(777)
        if device.type == "cuda":
            torch.cuda.manual_seed(777)
        mod = M.Inkling2Mini(cfg).to(device)
        mod.init_weights(seed=0)
        opt = OZ.ShardedInklingMuonH(
            mod,
            rank=rank,
            world=world,
            horizon_b2=True,
            mom_warm_steps=10,
            emb_wd=0.04,
            muon_wd=0.01,
            head_wd=0.01,
            head_row_eq=0.15,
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
            gW_acc = torch.zeros((opt.head_vocab_pad, cfg["hidden"]), dtype=torch.float32, device=device)
            head_works = []
            loss_tot = 0.0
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
                loss_tot += float(loss_m.detach().item())
                loss_m.backward()
                gW_acc[:V].add_(W_req.grad)
                if m_i == n_micro - 1 and world > 1 and dist.get_backend() != "gloo":
                    head_works.append(dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True))
                elif m_i == n_micro - 1 and world > 1:
                    head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))
                elif m_i == n_micro - 1:
                    opt.g_head_sh.copy_(gW_acc[: opt.g_head_sh.shape[0]])
                h.backward(h_req.grad.to(h.dtype))

            st = opt.step(
                lr=0.0015 * float(s + 1),
                adam_lr=0.0006 * float(s + 1),
                gW_full_or_pad=gW_acc,
                head_works_list=head_works,
                mom_cd_frac=0.1 * s,
                batch_mult=1.0,
                fball_radius_scale=0.95,
            )
            stats_hist.append(
                (
                    float(st["gnorm_head"].item()),
                    float(st["gnorm_muon"].item()),
                    float(st["gnorm_emb"].item()),
                    float(st["gnorm_adam"].item()),
                    {k: v.clone() for k, v in opt.g_sh_buf.items()},
                    loss_tot,
                )
            )
        return mod, opt, stats_hist
    finally:
        M.USE_KV_SCONV = prev_mode
        M._SLIDE_PRE = prev_slide


def run_ddp_ckpt_resume_check(device: torch.device, rank: int, world: int) -> dict:
    t0 = time.perf_counter()
    max_g_diff = 0.0
    max_p_diff = 0.0
    max_norm_diff = 0.0
    max_res_diff = 0.0
    max_step0_loss_diff = 0.0
    max_cross_eval_ulp = 0

    prev_bwd_map = dict(inkling_static_sconv.BWD_IMPL)
    try:
        if device.type == "cuda":
            ch_obj = [{}, None]
            if rank == 0:
                try:
                    ch_u, _ = inkling_static_sconv.select_bwd_impl(device, [128], N=1024, iters=10)
                    ch_obj = [ch_u, None]
                except Exception as exc:
                    traceback.print_exc()
                    ch_obj[1] = repr(exc)
            if world > 1:
                dist.broadcast_object_list(ch_obj, src=0)
            if ch_obj[1] is not None:
                raise RuntimeError(f"ddp_ckpt select_bwd_impl failed: {ch_obj[1]}")
            inkling_static_sconv.BWD_IMPL.update(ch_obj[0])

        is_bf16_cuda = (device.type == "cuda")
        # Note: ShardedInklingMuonH runs BF16 Newton-Schulz quintic (`G.to(torch.bfloat16)`) on both CPU and CUDA.
        tol_step0 = 2.5e-2 if is_bf16_cuda else 1e-4
        tol_4step = 1e-1 if is_bf16_cuda else 5e-2
        tol_s0_loss = 2e-3 if is_bf16_cuda else 1e-4
        tol_res = 1e-3 if is_bf16_cuda else 1e-5

        for mode_name, cfg in (
            ("unlooped", _make_unit_cfg(layers=6, loop_passes=1, ckpt=False)),
            ("split_ckpt", _make_unit_cfg(layers=6, loop_passes=1, ckpt=True)),
        ):
            mod_b, opt_b, hist_b = _run_ddp_unit_steps(cfg, device, rank, world, kv_sconv=False, steps=4, n_micro=2)
            mod_o, opt_o, hist_o = _run_ddp_unit_steps(cfg, device, rank, world, kv_sconv=True, steps=4, n_micro=2)

            assert list(mod_b.state_dict().keys()) == list(mod_o.state_dict().keys())
            for k_sd, v_sd in mod_b.state_dict().items():
                vo_sd = mod_o.state_dict()[k_sd]
                assert v_sd.shape == vo_sd.shape and v_sd.dtype == vo_sd.dtype
            sd_b = opt_b.rank_state_dict()
            sd_o = opt_o.rank_state_dict()
            assert list(sd_b.keys()) == list(sd_o.keys())
            fsd_b = opt_b.export_folded_eval_state_dict(use_ema_slow=False)
            fsd_o = opt_o.export_folded_eval_state_dict(use_ema_slow=False)
            if rank == 0:
                assert fsd_b is not None and fsd_o is not None
                assert list(fsd_b.keys()) == list(fsd_o.keys())
                for k_sd, v_sd in fsd_b.items():
                    vo_sd = fsd_o[k_sd]
                    assert v_sd.shape == vo_sd.shape and v_sd.dtype == vo_sd.dtype

            # Cross-checkpoint forward 0-ULP verification under no_grad and inference_mode
            eval_bcast = [{k: v.cpu() for k, v in fsd_o.items()} if rank == 0 else None]
            if world > 1:
                dist.broadcast_object_list(eval_bcast, src=0)
            fsd_eval = {k: v.to(device) for k, v in eval_bcast[0].items()}
            mod_eval = M.Inkling2Mini(cfg).to(device)
            mod_eval.load_state_dict(fsd_eval, strict=True)
            mod_eval.eval()
            g_ev = torch.Generator(device="cpu").manual_seed(9991 + rank)
            ids_ev = torch.randint(4, cfg["vocab"], (2, 32), generator=g_ev, dtype=torch.long).to(device)
            ids_ev[0, 15] = cfg["eos_id"]
            cu_ev, mx_ev = M.doc_boundaries(ids_ev, eos_id=cfg["eos_id"])
            prev_m, prev_sl = M.USE_KV_SCONV, M._SLIDE_PRE
            try:
                with torch.inference_mode():
                    M.USE_KV_SCONV, M._SLIDE_PRE = False, M._sliding_attn_pre_stock
                    h_ev_st = mod_eval.hidden(ids_ev.reshape(-1), cu_ev, mx_ev)
                    M.USE_KV_SCONV, M._SLIDE_PRE = True, M._sliding_attn_pre_kv
                    h_ev_kv = mod_eval.hidden(ids_ev.reshape(-1), cu_ev, mx_ev)
                with torch.no_grad():
                    M.USE_KV_SCONV, M._SLIDE_PRE = True, M._sliding_attn_pre_kv
                    h_ev_kv_ng = mod_eval.hidden(ids_ev.reshape(-1), cu_ev, mx_ev)
                assert torch.equal(h_ev_kv, h_ev_kv_ng), f"[{mode_name} r{rank}] inference_mode vs no_grad mismatch"
                ev_rel = (
                    (h_ev_kv.float() - h_ev_st.float()).norm().item()
                    / max(h_ev_st.float().norm().item(), 1e-12)
                )
                if is_bf16_cuda:
                    ulp_ev = sr35_static_sconv_kv.bf16_ulp_max(h_ev_kv, h_ev_st)
                    max_cross_eval_ulp = max(max_cross_eval_ulp, ulp_ev)
                    assert ev_rel <= 1e-2, f"[{mode_name} r{rank}] cross-ckpt eval rel_err={ev_rel} (ULP={ulp_ev})"
                else:
                    assert float((h_ev_kv - h_ev_st).abs().max().item()) <= 1e-5
            finally:
                M.USE_KV_SCONV, M._SLIDE_PRE = prev_m, prev_sl
            del mod_eval, fsd_eval, ids_ev, h_ev_st, h_ev_kv, h_ev_kv_ng

            s0_ld = abs(hist_b[0][5] - hist_o[0][5])
            max_step0_loss_diff = max(max_step0_loss_diff, s0_ld)
            assert s0_ld <= tol_s0_loss, f"[{mode_name} r{rank}] step0 loss diff={s0_ld}"

            for s_idx, (hb, ho) in enumerate(zip(hist_b, hist_o)):
                ld_cur = abs(hb[5] - ho[5])
                assert ld_cur <= (tol_s0_loss if s_idx == 0 else 5e-2), (
                    f"[{mode_name} r{rank} s{s_idx}] loss diff={ld_cur}"
                )
                if s_idx == 0:
                    for m_i in range(4):
                        nd = abs(hb[m_i] - ho[m_i])
                        max_norm_diff = max(max_norm_diff, nd)
                        assert nd <= tol_step0 * max(1.0, abs(hb[m_i])), (
                            f"[{mode_name} r{rank} s0] norm[{m_i}] diff={nd} base={hb[m_i]}"
                        )
                    for k in hb[4]:
                        gd = float((hb[4][k] - ho[4][k]).abs().max().item())
                        g_scale = max(1.0, float(hb[4][k].abs().max().item()))
                        max_g_diff = max(max_g_diff, gd)
                        assert gd <= tol_step0 * g_scale, (
                            f"[{mode_name} r{rank} s0] g_sh_buf[{k}] diff={gd} scale={g_scale}"
                        )
                elif not is_bf16_cuda:
                    for m_i in range(4):
                        nd = abs(hb[m_i] - ho[m_i])
                        max_norm_diff = max(max_norm_diff, nd)
                        assert nd <= tol_4step * max(1.0, abs(hb[m_i])), (
                            f"[{mode_name} r{rank} s{s_idx}] norm[{m_i}] diff={nd}"
                        )
                    for k in hb[4]:
                        gd = float((hb[4][k] - ho[4][k]).abs().max().item())
                        g_scale = max(1.0, float(hb[4][k].abs().max().item()))
                        max_g_diff = max(max_g_diff, gd)
                        assert gd <= tol_4step * g_scale, (
                            f"[{mode_name} r{rank} s{s_idx}] g_sh_buf[{k}] diff={gd} scale={g_scale}"
                        )

            for k in opt_b.P_sh:
                pd = float((opt_b.P_sh[k] - opt_o.P_sh[k]).abs().max().item())
                max_p_diff = max(max_p_diff, pd)
                assert pd <= tol_4step, f"[{mode_name} r{rank}] P_sh[{k}] diff={pd}"

            if mode_name == "unlooped":
                def _tree_to_cpu(obj_in):
                    if torch.is_tensor(obj_in):
                        return obj_in.detach().cpu().clone()
                    if isinstance(obj_in, dict):
                        return {k: _tree_to_cpu(v) for k, v in obj_in.items()}
                    if isinstance(obj_in, list):
                        return [_tree_to_cpu(v) for v in obj_in]
                    if isinstance(obj_in, tuple):
                        return tuple(_tree_to_cpu(v) for v in obj_in)
                    return obj_in

                shared_keys = (
                    "w_act_tot", "head_act_pad", "adam_state", "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam"
                )

                # Same-mode resume from step 2 -> step 4 for kv_sconv=False and kv_sconv=True
                mod_b2, opt_b2, _ = _run_ddp_unit_steps(cfg, device, rank, world, kv_sconv=False, steps=2, n_micro=2)
                msd_b2 = {k: v.detach().cpu().clone() for k, v in mod_b2.state_dict().items()}
                rsd_b2 = _tree_to_cpu(opt_b2.rank_state_dict())
                obj_b = [{k: rsd_b2[k] for k in shared_keys} if rank == 0 else None]
                if world > 1:
                    dist.broadcast_object_list(obj_b, src=0)
                shared_b2 = obj_b[0]

                mod_s2, opt_s2, _ = _run_ddp_unit_steps(cfg, device, rank, world, kv_sconv=True, steps=2, n_micro=2)
                msd2 = {k: v.detach().cpu().clone() for k, v in mod_s2.state_dict().items()}
                rsd2 = _tree_to_cpu(opt_s2.rank_state_dict())
                obj = [{k: rsd2[k] for k in shared_keys} if rank == 0 else None]
                if world > 1:
                    dist.broadcast_object_list(obj, src=0)
                shared2 = obj[0]

                _, opt_res_b, hist_res_b = _run_ddp_unit_steps(
                    cfg, device, rank, world, kv_sconv=False, steps=4, n_micro=2,
                    resume_from=copy.deepcopy((msd_b2, rsd_b2, shared_b2)), start_step=2,
                )
                _, opt_res_o, _ = _run_ddp_unit_steps(
                    cfg, device, rank, world, kv_sconv=True, steps=4, n_micro=2,
                    resume_from=copy.deepcopy((msd2, rsd2, shared2)), start_step=2,
                )
                # Also cross-resume step-2 stock checkpoint into kv_sconv=True and verify step-2 loss parity
                _, opt_cross_o, hist_cross_o = _run_ddp_unit_steps(
                    cfg, device, rank, world, kv_sconv=True, steps=3, n_micro=2,
                    resume_from=copy.deepcopy((msd_b2, rsd_b2, shared_b2)), start_step=2,
                )
                assert abs(hist_res_b[0][5] - hist_cross_o[0][5]) <= tol_s0_loss, "cross-resume step loss mismatch"
                for k in opt_b.P_sh:
                    max_res_diff = max(
                        max_res_diff,
                        float((opt_b.P_sh[k] - opt_res_b.P_sh[k]).abs().max().item()),
                        float((opt_o.P_sh[k] - opt_res_o.P_sh[k]).abs().max().item()),
                    )
                assert max_res_diff <= tol_res, f"resume mismatch: {max_res_diff}"
                del mod_b2, opt_b2, mod_s2, opt_s2, opt_res_b, opt_res_o, opt_cross_o
            del mod_b, opt_b, mod_o, opt_o, hist_b, hist_o
    finally:
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(prev_bwd_map)

    stats_t = torch.tensor(
        [max_g_diff, max_p_diff, max_norm_diff, max_res_diff, max_step0_loss_diff, float(max_cross_eval_ulp)],
        dtype=torch.float64,
        device=device,
    )
    if world > 1:
        dist.all_reduce(stats_t, op=dist.ReduceOp.MAX)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    res = {
        "ok": True,
        "ckpt_keys_identical": True,
        "cross_ckpt_eval_max_ulp": int(round(float(stats_t[5].item()))),
        "max_step0_loss_diff": float(stats_t[4].item()),
        "max_g_sh_diff": float(stats_t[0].item()),
        "max_P_sh_diff": float(stats_t[1].item()),
        "max_gnorm_diff": float(stats_t[2].item()),
        "max_resume_diff": float(stats_t[3].item()),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    emit_a4_kv("ddp_resume_fp32", res, rank=rank)
    return res


# ==============================================================================
# 2. Paired 8xH100 Rule-12 Ladder Benchmark & 200-Step Parity Runner
# ==============================================================================
LADDER_BENCH_SPECS = (
    # `(name, L, D, I, H, KV, hd, B, micro, ckpt, warmup_steps, total_bench_steps)`
    ("300M", 12,  768, 2688, 12, 4,  64, 16, 2, 0, 20, 200),
    ("520M", 24, 1024, 3328, 16, 4,  64, 32, 1, 0, 20, 200),
    ("1.2B", 18, 2048, 5696, 16, 4, 128, 32, 1, 1, 20, 200),
)


def _sync_gl_choices(world: int) -> None:
    """Ensure all 8 ranks execute identical Gluon attention kernels (`_GL_STATE`) for fair `max over ranks` timing."""
    if world <= 1:
        return
    rank = dist.get_rank()
    obj = [{k: fn.__name__ for k, fn in IAF._GL_STATE.items()} if rank == 0 else None]
    dist.broadcast_object_list(obj, src=0)
    mapping = obj[0] or {}
    for k, fn_name in mapping.items():
        fn = getattr(IAF, fn_name, None)
        if fn is not None:
            IAF._GL_STATE[k] = fn


def prepare_shape_kernels(
    device: torch.device, rank: int, world: int, hidden: int, kv_heads: int, head_dim: int, N_micro: int
) -> dict:
    """Reset Dynamo per shape so Arm 0 (`kv_sconv=False`) and Arm 1 (`kv_sconv=True`) share identical compiled code."""
    torch._dynamo.reset()
    torch._dynamo.config.cache_size_limit = max(256, int(torch._dynamo.config.cache_size_limit))
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = max(
            512, int(torch._dynamo.config.accumulated_cache_size_limit)
        )
    if hasattr(IAF, "_GL_STATE") and isinstance(IAF._GL_STATE, dict):
        IAF._GL_STATE.clear()
    if hasattr(IAF, "_BOUNDS_CACHE") and isinstance(IAF._BOUNDS_CACHE, dict):
        IAF._BOUNDS_CACHE.clear()
    if hasattr(IAF, "_BOUNDS_OWNER"):
        IAF._BOUNDS_OWNER = (None, None, -1, -1)
    gc.collect()
    torch.cuda.empty_cache()

    c_kv = int(kv_heads) * int(head_dim)
    d_hid = int(hidden)
    cs_list = sorted({d_hid, c_kv})
    obj = [{}, [], sr35_static_sconv_kv.FWD_KV_IMPL, sr35_static_sconv_kv.BWD_KV_IMPL, True, "", None]
    if rank == 0:
        try:
            ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
            f_kv, b_kv, kv_t = sr35_static_sconv_kv.select_kv_impl(
                N_micro, c_kv, device=device, warmup=6, iters=30, D=d_hid
            )
            f_us = kv_t["fwd"].get(f_kv, float("nan"))
            b_us = kv_t["bwd"].get(b_kv, float("nan"))
            e2e = kv_t.get("e2e", {})
            use_pk = bool(e2e.get("packed", 1.0) > 0.5) if e2e else True
            kv_msg = f"[sconv_kv] N={N_micro} D={d_hid} C_kv={c_kv} fwd={f_kv}({f_us:.1f}us) bwd={b_kv}({b_us:.1f}us)"
            if e2e:
                kv_msg += (
                    f" e2e_unp={e2e['unpacked_us']:.1f}us e2e_pk={e2e['packed_us']:.1f}us"
                    f" pk_rel_f32={e2e['pk_rel_f32']:.2e} packed={'ON' if use_pk else 'OFF'}"
                )
            obj = [ch, ln, f_kv, b_kv, use_pk, kv_msg, None]
        except Exception as exc:
            traceback.print_exc()
            obj[6] = repr(exc)
    if world > 1:
        dist.broadcast_object_list(obj, src=0)
    if obj[6] is not None:
        raise RuntimeError(f"prepare_shape_kernels rank-0 failure: {obj[6]}")

    inkling_static_sconv.BWD_IMPL.clear()
    inkling_static_sconv.BWD_IMPL.update(obj[0])
    sr35_static_sconv_kv.FWD_KV_IMPL = obj[2]
    sr35_static_sconv_kv.BWD_KV_IMPL = obj[3]
    sr35_static_sconv_kv.FWD_KV_BY_C[c_kv] = obj[2]
    sr35_static_sconv_kv.BWD_KV_BY_C[c_kv] = obj[3]
    sr35_static_sconv_kv.FWD_KV_BY_NC[(N_micro, c_kv)] = obj[2]
    sr35_static_sconv_kv.BWD_KV_BY_NC[(N_micro, c_kv)] = obj[3]
    sr35_static_sconv_kv.PACKED_KV_BY_CD[(c_kv, d_hid)] = bool(obj[4])
    sr35_static_sconv_kv.PACKED_KV_BY_C[c_kv] = bool(obj[4])
    if rank == 0 and obj[5]:
        print(obj[5], flush=True)

    torch._dynamo.config.cache_size_limit = max(int(getattr(torch._dynamo.config, "cache_size_limit", 8)), 64)
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = max(
            int(getattr(torch._dynamo.config, "accumulated_cache_size_limit", 64)), 256
        )
    M.compile_blocks()
    OZ.compile_optim_helpers()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    return {
        "stock_bwd_impl": {str(k): v for k, v in obj[0].items()},
        "kv_fwd_impl": obj[2],
        "kv_bwd_impl": obj[3],
        "kv_packed": bool(obj[4]),
    }


def summarize_timed_arrays(
    step_ms_list: list[float],
    fwd_ms_list: list[float],
    bwd_ms_list: list[float],
    opt_ms_list: list[float],
    loss_gpu: torch.Tensor,
    device: torch.device,
    world: int,
    gpu_ev_ms_list: list[float] | None = None,
) -> dict:
    """Reduce per-step timings across ranks with `MAX` (Rule 12c) and per-step losses with `AVG` + rank-0."""
    n_t = len(step_ms_list)
    ev_list = gpu_ev_ms_list if (gpu_ev_ms_list is not None and len(gpu_ev_ms_list) == n_t) else step_ms_list
    local_mat = torch.tensor(
        [step_ms_list, fwd_ms_list, bwd_ms_list, opt_ms_list, ev_list], dtype=torch.float64, device=device
    )
    max_mat = local_mat.clone()
    if world > 1:
        dist.all_reduce(max_mat, op=dist.ReduceOp.MAX)

    step_max = max_mat[0].cpu().tolist()
    fwd_max = max_mat[1].cpu().tolist()
    bwd_max = max_mat[2].cpu().tolist()
    opt_max = max_mat[3].cpu().tolist()
    ev_max = max_mat[4].cpu().tolist()
    step_r0 = local_mat[0].cpu().tolist()

    local_med_t = torch.tensor(
        [float(statistics.median(step_ms_list)), float(statistics.median(ev_list))],
        dtype=torch.float64,
        device=device,
    )
    if world > 1:
        dist.all_reduce(local_med_t, op=dist.ReduceOp.MAX)

    loss_r0 = loss_gpu.detach().float().cpu().tolist()
    loss_glob_t = loss_gpu.detach().double().clone()
    if world > 1:
        dist.all_reduce(loss_glob_t, op=dist.ReduceOp.AVG)
    loss_glob = loss_glob_t.cpu().tolist()

    if device.type == "cuda":
        alloc_gb = torch.cuda.max_memory_allocated(device) / (2 ** 30)
        resv_gb = torch.cuda.max_memory_reserved(device) / (2 ** 30)
    else:
        alloc_gb, resv_gb = 0.0, 0.0
    mem_t = torch.tensor([alloc_gb, resv_gb], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)

    s_sorted = sorted(step_max)
    p10_idx = max(0, int(0.10 * (n_t - 1)))
    p90_idx = min(n_t - 1, int(0.90 * (n_t - 1)))
    return {
        "n_timed": n_t,
        "median_ms": round(float(statistics.median(step_max)), 3),
        "max_rank_median_ms": round(float(local_med_t[0].item()), 3),
        "gpu_ev_median_ms": round(float(statistics.median(ev_max)), 3),
        "gpu_ev_max_rank_median_ms": round(float(local_med_t[1].item()), 3),
        "mean_ms": round(float(statistics.mean(step_max)), 3),
        "p10_ms": round(float(s_sorted[p10_idx]), 3),
        "p90_ms": round(float(s_sorted[p90_idx]), 3),
        "r0_median_ms": round(float(statistics.median(step_r0)), 3),
        "fwd_ce_median_ms": round(float(statistics.median(fwd_max)), 3),
        "bwd_median_ms": round(float(statistics.median(bwd_max)), 3),
        "opt_median_ms": round(float(statistics.median(opt_max)), 3),
        "peak_mem_gb": round(float(mem_t[0].item()), 3),
        "peak_reserved_gb": round(float(mem_t[1].item()), 3),
        "loss_r0": loss_r0,
        "loss_glob": loss_glob,
    }


def run_shape_abba(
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
    arms_spec: tuple[tuple[bool, str], ...],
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
    t_proc0: float = 0.0,
    wall_stop_s: float = 9600.0,
) -> dict:
    M.set_kv_sconv_mode(False)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    bl = B // world
    n_micro = bl // micro
    N_micro = micro * T
    eos_id = int(ctok.eos_id)
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)
    loop_start = min(3, max(0, layers - 1))
    qk_clip = 16.0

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
                    if world > 1 and dist.get_backend() != "gloo":
                        head_works.append(dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True))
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
            tot_m.backward()

        if rec_ev:
            ev_opt.record()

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
        if rec_ev:
            ev_end.record()
        _ = float((args_nll_sum / args_cnt_sum.clamp(min=1.0)).item())
        return loss_step

    def _reset_state() -> None:
        nonlocal mtp_opt
        model.init_weights(seed)
        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
        mtp_mod.init_weights(seed)
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        for fv, p in zip(mtp_flat_views, mtp_params):
            p.grad = fv
        if gW_acc is not None:
            gW_acc.zero_()
        opt.reset_from_model()
        opt.zero_grads()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

    # Untimed compile warmup (`zero_lr=True`) for BOTH `_SLIDE_PRE_STOCK_COMP` and `_SLIDE_PRE_KV_COMP`
    warm_loader = train_mod.InklingLoader(stream, B, rank, world, 42 + seed, start_step=0, pin=True)
    b_ids, b_cats = warm_loader.next(device)
    warm_loader.stop()

    M.set_kv_sconv_mode(False)
    _run_step(b_ids, b_cats, step_1idx=1, zero_lr=True, rec_ev=False)
    torch.cuda.synchronize()
    _reset_state()
    M.set_kv_sconv_mode(True)
    _run_step(b_ids, b_cats, step_1idx=1, zero_lr=True, rec_ev=False)
    torch.cuda.synchronize()
    _sync_gl_choices(world)
    _reset_state()

    # Full-trunk `model.hidden` bit-exactness check across all layers (`no_grad` + `inference_mode`)
    ids_chk = b_ids[:micro]
    cu_chk, mx_chk = M.doc_boundaries(ids_chk, eos_id=eos_id)
    ids_1d_chk = ids_chk.reshape(-1)
    model.eval()
    with torch.no_grad():
        M.set_kv_sconv_mode(False)
        h_ref_ng = model.hidden(ids_1d_chk, cu_chk, mx_chk)
        M.set_kv_sconv_mode(True)
        h_opt_ng = model.hidden(ids_1d_chk, cu_chk, mx_chk)
    with torch.inference_mode():
        M.set_kv_sconv_mode(False)
        h_ref_im = model.hidden(ids_1d_chk, cu_chk, mx_chk)
        M.set_kv_sconv_mode(True)
        h_opt_im = model.hidden(ids_1d_chk, cu_chk, mx_chk)
    ulp_ng = sr35_static_sconv_kv.bf16_ulp_max(h_opt_ng, h_ref_ng)
    ulp_im = sr35_static_sconv_kv.bf16_ulp_max(h_opt_im, h_ref_im)
    abs_ng = float((h_opt_ng.float() - h_ref_ng.float()).abs().max().item())
    abs_im = float((h_opt_im.float() - h_ref_im.float()).abs().max().item())
    rel_ng = float((h_opt_ng.float() - h_ref_ng.float()).norm().item() / max(h_ref_ng.float().norm().item(), 1e-12))
    rel_im = float((h_opt_im.float() - h_ref_im.float()).norm().item() / max(h_ref_im.float().norm().item(), 1e-12))
    h_chk_t = torch.tensor(
        [float(max(ulp_ng, ulp_im)), max(abs_ng, abs_im), max(rel_ng, rel_im)],
        dtype=torch.float64,
        device=device,
    )
    if world > 1:
        dist.all_reduce(h_chk_t, op=dist.ReduceOp.MAX)
    trunk_h_ulp = int(round(float(h_chk_t[0].item())))
    trunk_h_abs = float(h_chk_t[1].item())
    trunk_h_rel = float(h_chk_t[2].item())
    del h_ref_ng, h_opt_ng, h_ref_im, h_opt_im, ids_chk, cu_chk, mx_chk, ids_1d_chk, b_ids, b_cats
    _reset_state()

    def _run_pass(kv_flag: bool, arm_tag: str, max_s: int) -> dict:
        _reset_state()
        M.set_kv_sconv_mode(kv_flag)
        torch.manual_seed(133700 + seed * 100 + rank)
        np.random.seed(133700 + seed * 100 + rank)
        torch.cuda.manual_seed(133700 + seed * 100 + rank)

        loader = train_mod.InklingLoader(stream, B, rank, world, 42 + seed, start_step=0, pin=True)
        model.train()
        flag = torch.ones(1, dtype=torch.int32, device=device)
        loss_gpu = torch.zeros(max_s, dtype=torch.float32, device=device)
        step_ms_list: list[float] = []
        gpu_ev_ms_list: list[float] = []
        fwd_ms_list: list[float] = []
        bwd_ms_list: list[float] = []
        opt_ms_list: list[float] = []
        losses_log_buf: list[torch.Tensor] = []
        t_log = time.perf_counter()
        n_log = 0
        steps_done = 0

        try:
            for s in range(1, max_s + 1):
                ids_bl, cats_bl = loader.next(device)
                rec_ev = (s > n_warmup)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                loss_s = _run_step(ids_bl, cats_bl, step_1idx=s, zero_lr=False, rec_ev=rec_ev)
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if world > 1:
                    dist.broadcast(flag, src=0)
                    _ = bool(flag.item())

                steps_done = s
                loss_gpu[s - 1] = loss_s
                losses_log_buf.append(loss_s)
                n_log += 1

                if rec_ev:
                    step_ms_list.append(dt_ms)
                    gpu_ev_ms_list.append(float(ev_fwd.elapsed_time(ev_end)))
                    opt_t = float(ev_opt.elapsed_time(ev_end))
                    if n_micro == 1:
                        fwd_t = float(ev_fwd.elapsed_time(ev_bwd))
                        bwd_t = float(ev_bwd.elapsed_time(ev_opt))
                    else:
                        fwd_t = 0.0
                        bwd_t = float(ev_fwd.elapsed_time(ev_opt))
                    fwd_ms_list.append(fwd_t)
                    bwd_ms_list.append(bwd_t)
                    opt_ms_list.append(opt_t)

                if s % 25 == 0 or s == 1 or s == max_s:
                    ls_mean = torch.stack(losses_log_buf).float().mean().item()
                    dt_win_ms = ((time.perf_counter() - t_log) / max(1, n_log)) * 1000.0
                    if rank == 0:
                        mem_cur = torch.cuda.max_memory_allocated(device) / (2 ** 30)
                        print(
                            json.dumps(
                                {
                                    "a4_arm": arm_tag,
                                    "shape": shape_name,
                                    "kv_sconv": bool(kv_flag),
                                    "step": s,
                                    "loss_r0": round(ls_mean, 6),
                                    "win_ms": round(dt_win_ms, 2),
                                    "mem_gb": round(mem_cur, 2),
                                    "wall_s": round(time.perf_counter() - t_proc0, 1) if t_proc0 > 0 else 0.0,
                                },
                                separators=(",", ":"),
                            ),
                            flush=True,
                        )
                    if not math.isfinite(ls_mean):
                        raise SystemExit(f"non-finite loss in {shape_name}:{arm_tag} at step {s}")
                    losses_log_buf.clear()
                    t_log = time.perf_counter()
                    n_log = 0

                if s % 10 == 0 and s < max_s:
                    w_stop = torch.tensor(
                        [1 if (rank == 0 and t_proc0 > 0 and (time.perf_counter() - t_proc0) >= (wall_stop_s - 600.0)) else 0],
                        dtype=torch.int32,
                        device=device,
                    )
                    if world > 1:
                        dist.broadcast(w_stop, src=0)
                    if bool(w_stop.item()):
                        break
        finally:
            loader.stop()

        res = summarize_timed_arrays(
            step_ms_list, fwd_ms_list, bwd_ms_list, opt_ms_list, loss_gpu[:steps_done], device, world,
            gpu_ev_ms_list=gpu_ev_ms_list,
        )
        res["shape"] = shape_name
        res["arm"] = arm_tag
        res["kv_sconv"] = bool(kv_flag)
        res["steps_done"] = steps_done
        del loss_gpu
        return res

    arms_out: dict[str, dict] = {}
    first_two = arms_spec[:2]
    mirror_arms = arms_spec[2:]
    eff_steps = n_steps
    for kv_f, a_tag in first_two:
        r_arm = _run_pass(kv_f, a_tag, eff_steps)
        arms_out[a_tag] = r_arm
        eff_steps = min(eff_steps, int(r_arm["steps_done"]))

    if mirror_arms:
        run_mirror = 0
        if rank == 0:
            try:
                b0 = arms_out[first_two[0][1]]["loss_glob"]
                c0 = arms_out[first_two[1][1]]["loss_glob"]
                nc = min(len(b0), len(c0))
                d0 = [abs(c0[i] - b0[i]) for i in range(nc)] if nc > 0 else [0.0]
                need_rerun_band = (max(d0) > 0.14) or (d0[-1] > 0.01)
                elapsed_now = (time.perf_counter() - t_proc0) if t_proc0 > 0 else 0.0
                reserve_needed = 900.0 if need_rerun_band else 1800.0
                if t_proc0 <= 0 or elapsed_now < (wall_stop_s - reserve_needed):
                    run_mirror = 1
            except Exception:
                traceback.print_exc()
                run_mirror = 0
        mirror_flag = torch.tensor([run_mirror], dtype=torch.int32, device=device)
        if world > 1:
            dist.broadcast(mirror_flag, src=0)
        if bool(mirror_flag.item()):
            for kv_f, a_tag in mirror_arms:
                r_arm = _run_pass(kv_f, a_tag, eff_steps)
                arms_out[a_tag] = r_arm

    del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc
    if hasattr(IAF, "_BOUNDS_CACHE") and isinstance(IAF._BOUNDS_CACHE, dict):
        IAF._BOUNDS_CACHE.clear()
    if hasattr(IAF, "_BOUNDS_OWNER"):
        IAF._BOUNDS_OWNER = (None, None, -1, -1)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    return {
        "shape": shape_name,
        "trunk_h_max_ulp_diff": trunk_h_ulp,
        "trunk_h_max_abs_diff": round(trunk_h_abs, 8),
        "trunk_h_max_rel_diff": round(trunk_h_rel, 8),
        "arms": arms_out,
    }


def compare_abba(
    shape_name: str,
    base0: dict,
    cand0: dict,
    cand1: dict | None = None,
    base1: dict | None = None,
    *,
    trunk_h_max_ulp_diff: int = 0,
    trunk_h_max_abs_diff: float = 0.0,
    trunk_h_max_rel_diff: float = 0.0,
    kcfg: dict | None = None,
) -> dict:
    lg_b0 = base0["loss_glob"]
    lg_c0 = cand0["loss_glob"]
    lr0_b0 = base0["loss_r0"]
    lr0_c0 = cand0["loss_r0"]
    n = min(len(lg_b0), len(lg_c0))
    diffs_g = [abs(lg_c0[i] - lg_b0[i]) for i in range(n)]
    diffs_r0 = [abs(lr0_c0[i] - lr0_b0[i]) for i in range(n)]
    max_dl = max(diffs_g)
    max_dl_step = int(diffs_g.index(max_dl) + 1)
    tail_k = min(10, n)
    tail10_dl = abs(sum(lg_c0[n - tail_k : n]) / tail_k - sum(lg_b0[n - tail_k : n]) / tail_k)

    has_4arm = (
        cand1 is not None
        and base1 is not None
        and len(cand1["loss_glob"]) >= n
        and len(base1["loss_glob"]) >= n
    )
    has_base_pair = base1 is not None and len(base1["loss_glob"]) >= n

    if has_4arm:
        before_ms = round(0.5 * (base0["median_ms"] + base1["median_ms"]), 3)
        after_ms = round(0.5 * (cand0["median_ms"] + cand1["median_ms"]), 3)
        before_rmed_ms = round(0.5 * (base0["max_rank_median_ms"] + base1["max_rank_median_ms"]), 3)
        after_rmed_ms = round(0.5 * (cand0["max_rank_median_ms"] + cand1["max_rank_median_ms"]), 3)
        before_ev_ms = round(0.5 * (base0["gpu_ev_median_ms"] + base1["gpu_ev_median_ms"]), 3)
        after_ev_ms = round(0.5 * (cand0["gpu_ev_median_ms"] + cand1["gpu_ev_median_ms"]), 3)
    elif has_base_pair:
        before_ms = round(0.5 * (base0["median_ms"] + base1["median_ms"]), 3)
        after_ms = cand0["median_ms"]
        before_rmed_ms = round(0.5 * (base0["max_rank_median_ms"] + base1["max_rank_median_ms"]), 3)
        after_rmed_ms = cand0["max_rank_median_ms"]
        before_ev_ms = round(0.5 * (base0["gpu_ev_median_ms"] + base1["gpu_ev_median_ms"]), 3)
        after_ev_ms = cand0["gpu_ev_median_ms"]
    else:
        before_ms = base0["median_ms"]
        after_ms = cand0["median_ms"]
        before_rmed_ms = base0["max_rank_median_ms"]
        after_rmed_ms = cand0["max_rank_median_ms"]
        before_ev_ms = base0["gpu_ev_median_ms"]
        after_ev_ms = cand0["gpu_ev_median_ms"]

    saved_ms = round(before_ms - after_ms, 3)
    speedup = round(before_ms / max(1e-6, after_ms), 4)

    self_info: dict = {"abba_4arm": bool(has_4arm)}
    if has_base_pair:
        lg_b1 = base1["loss_glob"]
        sb_diffs = [abs(lg_b1[i] - lg_b0[i]) for i in range(n)]
        self_info["base0_ms"] = base0["median_ms"]
        self_info["base1_ms"] = base1["median_ms"]
        self_info["self_base_max_dloss"] = round(max(sb_diffs), 6)
        self_info["self_base_final_dloss"] = round(sb_diffs[-1], 6)
    else:
        self_info["base0_ms"] = base0["median_ms"]
    self_info["cand0_ms"] = cand0["median_ms"]

    if cand1 is not None and len(cand1["loss_glob"]) >= n:
        lg_c1 = cand1["loss_glob"]
        sc_diffs = [abs(lg_c1[i] - lg_c0[i]) for i in range(n)]
        self_info["cand1_ms"] = cand1["median_ms"]
        self_info["self_cand_max_dloss"] = round(max(sc_diffs), 6)
        self_info["self_cand_final_dloss"] = round(sc_diffs[-1], 6)

    literal_b_ok = (diffs_g[0] <= 1e-4) and (max_dl <= 0.14) and (diffs_g[-1] <= 0.01)
    rerun_band_ok = False
    if "self_base_max_dloss" in self_info and "self_cand_max_dloss" in self_info:
        band_max = max(0.14, self_info["self_base_max_dloss"], self_info["self_cand_max_dloss"])
        band_fin = max(0.01, self_info["self_base_final_dloss"], self_info["self_cand_final_dloss"])
        rerun_band_ok = (diffs_g[0] <= 1e-4) and (max_dl <= band_max) and (diffs_g[-1] <= band_fin)

    out = {
        "shape": shape_name,
        "steps_compared": n,
        "timed_steps_per_arm": cand0["n_timed"],
        "before_ms": before_ms,
        "after_ms": after_ms,
        "saved_ms": saved_ms,
        "speedup_x": speedup,
        "before_max_rank_med_ms": before_rmed_ms,
        "after_max_rank_med_ms": after_rmed_ms,
        "before_gpu_ev_ms": before_ev_ms,
        "after_gpu_ev_ms": after_ev_ms,
        "rule12_line": (
            f"sr35_static_sconv_kv: {speedup:.2f} times faster at {shape_name} "
            f"({before_ms:.2f} -> {after_ms:.2f} ms/step, saved {saved_ms:+.2f} ms; {speedup:.4f}x)"
        ),
        "before_mean_ms": base0["mean_ms"],
        "after_mean_ms": cand0["mean_ms"],
        "before_p10_ms": base0["p10_ms"],
        "after_p10_ms": cand0["p10_ms"],
        "before_p90_ms": base0["p90_ms"],
        "after_p90_ms": cand0["p90_ms"],
        "before_r0_median_ms": base0["r0_median_ms"],
        "after_r0_median_ms": cand0["r0_median_ms"],
        "before_fwd_ce_ms": base0["fwd_ce_median_ms"],
        "after_fwd_ce_ms": cand0["fwd_ce_median_ms"],
        "before_bwd_ms": base0["bwd_median_ms"],
        "after_bwd_ms": cand0["bwd_median_ms"],
        "before_opt_ms": base0["opt_median_ms"],
        "after_opt_ms": cand0["opt_median_ms"],
        "before_mem_gb": base0["peak_mem_gb"],
        "after_mem_gb": cand0["peak_mem_gb"],
        "before_reserved_gb": base0.get("peak_reserved_gb", base0["peak_mem_gb"]),
        "after_reserved_gb": cand0.get("peak_reserved_gb", cand0["peak_mem_gb"]),
        "trunk_h_max_ulp_diff": int(trunk_h_max_ulp_diff),
        "trunk_h_max_abs_diff": trunk_h_max_abs_diff,
        "trunk_h_max_rel_diff": trunk_h_max_rel_diff,
        "step1_loss_base": round(lg_b0[0], 6),
        "step1_loss_opt": round(lg_c0[0], 6),
        "final_loss_base": round(lg_b0[n - 1], 6),
        "final_loss_opt": round(lg_c0[n - 1], 6),
        "step1_dloss": round(diffs_g[0], 8),
        "max_dloss": round(max_dl, 6),
        "max_dloss_step": max_dl_step,
        "final_dloss": round(diffs_g[-1], 6),
        "tail10_dloss": round(tail10_dl, 6),
        "step1_dloss_r0": round(diffs_r0[0], 8),
        "max_dloss_r0": round(max(diffs_r0), 6),
        "final_dloss_r0": round(diffs_r0[-1], 6),
        "pass_gate_b_literal": bool(literal_b_ok),
        "pass_gate_b_with_rerun_band": bool(literal_b_ok or rerun_band_ok),
        "pass_gate_c_faster": bool(after_ms < before_ms),
        **self_info,
    }
    if kcfg:
        out.update(kcfg)
    return out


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
    t_proc0: float = 0.0,
    wall_stop_s: float = 9600.0,
) -> dict:
    suite_t0 = time.perf_counter()

    # 1a. Rank-0 FP32 + BF16 + inference_mode unit tests & 4-shape op + compiled `_sliding_attn_pre` microbench
    op_verify = None
    op_msg = [None, None]
    if rank == 0:
        try:
            op_verify = sr35_sconv_kv_verify.run_smoke_checks(device, args.out, compile_pre=True, emit_atexit=False)
            emit_a4_kv("unit_tests", op_verify["unit_tests"], rank=0)
            emit_a4_kv("op_microbench", op_verify["bench"], rank=0)
            op_msg[1] = op_verify["unit_tests"]
        except Exception as exc:
            traceback.print_exc()
            op_msg[0] = repr(exc)
    if world > 1:
        dist.broadcast_object_list(op_msg, src=0)
    if op_msg[0] is not None:
        raise RuntimeError(f"run_smoke_checks rank-0 failure: {op_msg[0]}")
    if op_verify is None and op_msg[1] is not None:
        op_verify = {"unit_tests": op_msg[1]}

    # 1b. 8-GPU DDP FP32 checkpoint keys & mid-run resume check (`Rule 12e`)
    ddp_res = run_ddp_ckpt_resume_check(device, rank, world)

    # 2. Single-instantiation 4-arm `ABBA` (`base0, cand0, cand1, base1`) x 200-step DDP benchmarks on `300M`, `520M`, `1.2B`
    T = int(args.seq_len)
    pair_reports: dict[str, dict] = {}
    abba_4_spec = ((False, "base0"), (True, "cand0"), (True, "cand1"), (False, "base1"))
    for name, L, D, I, H, KV, hd, B_s, mic_s, ckpt_s, n_warm, n_tot in LADDER_BENCH_SPECS:
        t_sh = time.perf_counter()
        kcfg = prepare_shape_kernels(device, rank, world, D, KV, hd, N_micro=mic_s * T)
        abba_r = run_shape_abba(
            shape_name=name, layers=L, hidden=D, inter=I, heads=H, kv_heads=KV, head_dim=hd,
            B=B_s, micro=mic_s, act_ckpt=ckpt_s, n_warmup=n_warm, n_steps=n_tot, arms_spec=abba_4_spec,
            seed=int(args.seed), lr_mult=float(args.lr_mult), T=T, ctok=ctok, phi_arr=phi_arr,
            canon_lut=canon_lut, stream=stream, device=device, rank=rank, world=world, train_mod=train_mod,
            t_proc0=t_proc0, wall_stop_s=wall_stop_s,
        )
        arms_d = abba_r["arms"]
        comp = compare_abba(
            name,
            arms_d["base0"],
            arms_d["cand0"],
            arms_d.get("cand1"),
            arms_d.get("base1"),
            trunk_h_max_ulp_diff=abba_r["trunk_h_max_ulp_diff"],
            trunk_h_max_abs_diff=abba_r["trunk_h_max_abs_diff"],
            trunk_h_max_rel_diff=abba_r["trunk_h_max_rel_diff"],
            kcfg=kcfg,
        )
        comp["wall_s"] = round(time.perf_counter() - t_sh, 2)
        pair_reports[name] = comp
        emit_a4_kv(f"shape_{name}", comp, rank=rank)

    # 3. Prepare `130M` compiled kernels once and run pre-clock `(base0, cand0, base1)` x 200 steps (`~120 s`);
    # the clocked 200-step `train.py` main run (`USE_KV_SCONV=True`) provides `cand1` + official Dev checkpoint!
    kcfg_130m = prepare_shape_kernels(
        device, rank, world, int(args.hidden), int(args.kv_heads), int(args.head_dim), N_micro=int(args.micro) * T
    )
    pre_130m = run_shape_abba(
        shape_name="130M",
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
        arms_spec=((False, "base0"), (True, "cand0"), (False, "base1")),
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
        t_proc0=t_proc0,
        wall_stop_s=wall_stop_s,
    )
    # Switch back to candidate `USE_KV_SCONV=True` for the clocked 200-step main run (`cand1`) in `train.py`
    M.set_kv_sconv_mode(True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    return {
        "op_verify": op_verify,
        "ddp_resume_fp32": ddp_res,
        "pairs": pair_reports,
        "pre_130m": pre_130m,
        "kcfg_130m": kcfg_130m,
        "pre_clock_wall_s": round(time.perf_counter() - suite_t0, 2),
    }


def _cpu_gloo_worker(rank: int, world: int, init_file: str) -> None:
    import inkling_ckpt
    import inkling_sconv

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    M.configure_kernel_set("gd_joint_opt", size="130m")
    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)
    res = run_ddp_ckpt_resume_check(torch.device("cpu"), rank, world)
    assert res["ok"] and res["max_resume_diff"] <= 1e-4
    dist.destroy_process_group()


if __name__ == "__main__":
    import tempfile
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as td:
        mp.spawn(_cpu_gloo_worker, args=(8, os.path.join(td, "init")), nprocs=8, join=True)
    print("sr35_a4_kv_bench_parity CPU 8-rank gloo check PASSED", flush=True)
