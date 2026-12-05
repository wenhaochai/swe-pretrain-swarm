"""Area A11 Part C (`sr-64` v3): Self-Contained 4-Shape 4-Arm ABBA Cold-Compile, 200-Step Timing/Parity,
and Rule-12(e) Checkpoint Save/Resume Verification Suite.

Benchmarks stock 8-rank GPFS `/tmp` + `compile_threads=min(32, avail)` + stock GC (`Part C = False`)
vs `Part C v3` (`/dev/shm` RAM `tmpfs` per-rank JIT + right-sized `compile_threads` + overlapped Rank-0
`_GL_STATE` pre-selection & `<1 ms` cubin hardlinking + HBM `GpuStateSnapshot` + `StepTimingAndGcGuard`)
across all four Rule-12 main-line ladder shapes (`130m`, `300m`, `520m`, `1_2b`) using a 4-arm ABBA
interleaved schedule (`stock_1`, `partc_1`, `partc_2`, `stock_2`) on the exact same 8xH100 node:
  1. True cold `stock_compile_s` vs `partc_compile_s` (`max` over 8 ranks, ABBA-averaged), resetting
     Dynamo, `PyCodeCache`, `CompiledTritonKernels`, `AsyncCompile` `SubprocPool`, Triton/Gluon
     `device_caches`, `_GL_STATE`, and isolated cache directories before every arm.
  2. 200-step `seed=0` `clock.py`-equivalent synchronized `ms/step` (`max` over 8 ranks, median &
     p10/p90 over steps `21..200` after 20 warm-up steps), ABBA-averaged, plus same-job rerun noise
     (`base_self_max_dloss = max|stock_1 - stock_2|`, `cand_self_max_dloss = max|partc_1 - partc_2|`).
  3. Rule-12(e) checkpoint verification (`export_folded_eval_state_dict` exact key equality +
     `rank_state_dict` / `load_rank_state_dict` step-201 bit-exact resume check).
"""
from __future__ import annotations

import copy
import gc
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_attn_fused as IAF
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr64_startup_compile as SC

_JIT_MODULES = (
    "inkling_attn_fused",
    "sr72_attn_gl",
    "sr72_attn_gl2",
    "sr72_attn_gl2h",
    "sr53_attn_gl128",
    "inkling_attnres_v2",
    "inkling_static_sconv",
)


def _seed_rank(seed: int, rank: int, device: torch.device) -> None:
    s = 133700 + int(seed) * 100 + int(rank)
    torch.manual_seed(s)
    np.random.seed(s)
    if device.type == "cuda":
        torch.cuda.manual_seed(s)


def _shutdown_inductor_pools() -> None:
    try:
        import torch._inductor.async_compile as acomp

        for p in list(getattr(acomp, "_pool_set", ())):
            try:
                p.shutdown()
            except Exception:
                pass
        getattr(acomp, "_pool_set", set()).clear()
        acomp.AsyncCompile.process_pool.cache_clear()
        acomp.AsyncCompile._ready_future = None
    except Exception:
        pass


def _clear_triton_inmem_caches() -> None:
    if hasattr(IAF, "_GL_STATE") and isinstance(IAF._GL_STATE, dict):
        IAF._GL_STATE.clear()
    if hasattr(IAF, "_BOUNDS_CACHE") and isinstance(IAF._BOUNDS_CACHE, dict):
        IAF._BOUNDS_CACHE.clear()
    if hasattr(IAF, "_BOUNDS_OWNER"):
        IAF._BOUNDS_OWNER = (None, None, -1, -1)
    if hasattr(IAF, "_BOUNDS_DOC"):
        IAF._BOUNDS_DOC = None
    if hasattr(inkling_static_sconv, "BWD_IMPL") and isinstance(inkling_static_sconv, object):
        if isinstance(getattr(inkling_static_sconv, "BWD_IMPL", None), dict):
            inkling_static_sconv.BWD_IMPL.clear()
    for mname in _JIT_MODULES:
        mod = sys.modules.get(mname)
        if mod is None:
            continue
        for obj in vars(mod).values():
            dc = getattr(obj, "device_caches", None)
            if hasattr(dc, "clear"):
                try:
                    dc.clear()
                except Exception:
                    pass
            if hasattr(obj, "kernel") and getattr(obj, "device_caches", None) is not None:
                try:
                    obj.kernel = None
                except Exception:
                    pass
            ac = getattr(obj, "cache", None)
            if isinstance(ac, dict):
                ac.clear()


def _reset_cold_jit_state(jit_root: str, compile_threads: int, world: int) -> None:
    import torch._inductor.async_compile as acomp
    import torch._inductor.codecache as cc
    import torch._inductor.config as icfg

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()
    if world > 1 and dist.is_initialized():
        dist.barrier()

    _shutdown_inductor_pools()
    torch._dynamo.reset()
    torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
    cc.PyCodeCache.cache_clear()
    acomp.CompiledTritonKernels.cache_clear()
    _clear_triton_inmem_caches()

    shutil.rmtree(jit_root, ignore_errors=True)
    t_dir = os.path.join(jit_root, "triton")
    i_dir = os.path.join(jit_root, "inductor")
    e_dir = os.path.join(jit_root, "torch_ext")
    for d in (jit_root, t_dir, i_dir, e_dir):
        os.makedirs(d, mode=0o755, exist_ok=True)
        try:
            os.chmod(d, 0o755)
        except OSError:
            pass
    os.environ["TRITON_CACHE_DIR"] = t_dir
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = i_dir
    os.environ["TORCH_EXTENSIONS_DIR"] = e_dir
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = str(max(1, int(compile_threads)))
    if hasattr(icfg, "cpp_cache_precompile_headers"):
        icfg.cpp_cache_precompile_headers = False
    icfg.compile_threads = max(1, int(compile_threads))

    if world > 1 and dist.is_initialized():
        dist.barrier()


def _verify_rule12e_ckpt_resume(
    *,
    model,
    opt: OZ.ShardedInklingMuonH,
    mtp_mod,
    mtp_opt,
    run_step_fn,
    ld,
    step_next_1idx: int,
    device: torch.device,
    rank: int,
    world: int,
) -> dict:
    """Verify Rule 12(e): `export_folded_eval_state_dict` exact key set + bit-exact `rank_state_dict` resume."""
    folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)
    keys_ok_local = 1
    if rank == 0:
        expected_keys = set(model.state_dict().keys())
        got_keys = set(folded_sd.keys()) if isinstance(folded_sd, dict) else set()
        keys_ok_local = 1 if (expected_keys == got_keys and len(got_keys) > 0) else 0
    del folded_sd

    rank_sd = opt.rank_state_dict()
    shared_keys = (
        "w_act_tot",
        "head_act_pad",
        "adam_state",
        "swa_adam",
        "swa_late_adam",
        "ema_fast_adam",
        "ema_slow_adam",
    )
    ckpt_tmp_dir = f"{SC._pick_fast_exec_tmp_root()}/sr64_ckpt_verify_{os.getuid()}"
    shared_path = os.path.join(ckpt_tmp_dir, "shared_r0.pt")
    if rank == 0:
        os.makedirs(ckpt_tmp_dir, mode=0o755, exist_ok=True)
        shared_payload = {k: rank_sd.get(k) for k in shared_keys}
        torch.save(shared_payload, shared_path)
    if world > 1 and dist.is_initialized():
        dist.barrier()
    shared_sd = torch.load(shared_path, map_location="cpu", weights_only=False)
    if world > 1 and dist.is_initialized():
        dist.barrier()
    if rank == 0:
        shutil.rmtree(ckpt_tmp_dir, ignore_errors=True)

    mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
    mtp_opt_sd = copy.deepcopy(mtp_opt.state_dict())
    model_non_muon_bak = [
        (b, b.detach().clone()) for b in model.buffers()
    ]
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None

    ids_next, cats_next = ld.next(device)
    ids_saved = ids_next.clone()
    cats_saved = cats_next.clone()

    loss_live, _, _, _ = run_step_fn(ids_next, cats_next, step_1idx=step_next_1idx, zero_lr=False)
    torch.cuda.synchronize()
    l_live = loss_live.detach().float().clone()
    if world > 1 and dist.is_initialized():
        dist.all_reduce(l_live, op=dist.ReduceOp.AVG)

    opt.load_rank_state_dict(rank_sd, shared_sd)
    with torch.no_grad():
        for b, bak in model_non_muon_bak:
            b.data.copy_(bak)
    mtp_mod.load_state_dict({k: v.to(device) for k, v in mtp_sd.items()})
    mtp_opt.load_state_dict(mtp_opt_sd)
    model._ws_dirty = True
    torch.set_rng_state(cpu_rng)
    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng, device)

    loss_resumed, _, _, _ = run_step_fn(ids_saved, cats_saved, step_1idx=step_next_1idx, zero_lr=False)
    torch.cuda.synchronize()
    l_res = loss_resumed.detach().float().clone()
    if world > 1 and dist.is_initialized():
        dist.all_reduce(l_res, op=dist.ReduceOp.AVG)

    keys_t = torch.tensor([keys_ok_local], dtype=torch.int32, device=device)
    if world > 1 and dist.is_initialized():
        dist.broadcast(keys_t, src=0)
    d_resume = abs(float(l_res.item()) - float(l_live.item()))
    del rank_sd, shared_sd, mtp_sd, mtp_opt_sd, model_non_muon_bak, ids_next, cats_next, ids_saved, cats_saved
    return {
        "folded_eval_keys_match": bool(keys_t.item() == 1),
        "resume_step_1idx": int(step_next_1idx),
        "loss_live": round(float(l_live.item()), 6),
        "loss_resumed": round(float(l_res.item()), 6),
        "resume_abs_dloss": round(float(d_resume), 8),
        "ckpt_resume_pass": bool(keys_t.item() == 1 and d_resume <= 1e-5),
    }


def _run_one_arm(
    *,
    use_partc: bool,
    arm_label: str,
    shape_name: str,
    base_args,
    train_mod,
    ctok,
    stream,
    phi_arr: np.ndarray,
    canon_lut: np.ndarray,
    surf_rows_all: torch.Tensor,
    device: torch.device,
    rank: int,
    local_rank: int,
    world: int,
    n_steps: int,
    warmup_steps_timed: int,
    verify_ckpt: bool = False,
) -> dict:
    avail = SC._avail_cpu_count()
    if use_partc:
        base_tmp = SC._pick_fast_exec_tmp_root()
        threads = SC._optimal_compile_threads(world)
    else:
        # Stock `v1_130m` / harness `jobtmp`: GPFS `/tmp` + TorchInductor default `min(32, avail)`
        base_tmp = "/tmp"
        threads = min(32, avail)
    jit_root = f"{base_tmp}/sr64_bench_{arm_label}_{shape_name}_{os.getuid()}_r{local_rank}"

    _reset_cold_jit_state(jit_root, compile_threads=threads, world=world)
    try:
        args = copy.copy(base_args)
        args.shape = shape_name
        SC.apply_shape_preset(args, ["--shape", shape_name])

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
        total_steps = max(1, stream.n // B)

        kernel_set = M.configure_kernel_set(args.kernel_set, size=shape_name)
        OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set == "gd_joint_opt")
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)

        mcfg = train_mod.build_model_config(args, ctok)
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(args.seed)
        model.surface_rows = surf_rows_all
        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        model.head_surface_rows = surf_rows_all
        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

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
        mtp_mod = train_mod.ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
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
                mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=True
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
            t_frac, lr_cur, af_cur, mom_cd_cur = train_mod.step_wsd_schedule(
                step_1idx=step_1idx, total_steps=total_steps, peak_lr=peak_lr, warmup_steps=warmup_steps, anneal_min=anneal_min
            )
            if zero_lr:
                lr_cur = 0.0
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = train_mod.compute_aux_schedules(
                t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
            )
            w_lut_cur = af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut + w6_cur * w_synth_lut + w7_cur * w_copy_lut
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

            args_nll = float((args_nll_sum / args_cnt_sum.clamp(min=1.0)).item())
            lr_fac = lr_cur / max(1e-12, peak_lr)
            return loss_step, args_nll, lr_fac, st

        # --- Measure full cold compile + warmup + state restore ---
        torch.cuda.synchronize()
        if world > 1:
            dist.barrier()
        t_comp0 = time.perf_counter()

        if kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
            cs_list = sorted({int(args.hidden), int(args.kv_heads) * int(args.head_dim)})
            obj = [None, [], None]
            if rank == 0:
                try:
                    ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                    obj = [ch, ln, None]
                except BaseException as exc:  # noqa: BLE001
                    import traceback

                    traceback.print_exc()
                    obj = [{}, [], f"select_bwd_impl error on rank 0: {exc!r}"]
            if world > 1:
                dist.broadcast_object_list(obj, src=0)
            if obj[2]:
                raise RuntimeError(obj[2])
            inkling_static_sconv.BWD_IMPL.clear()
            inkling_static_sconv.BWD_IMPL.update(obj[0])
        else:
            inkling_static_sconv.BWD_IMPL.clear()

        M.compile_blocks()
        OZ.compile_optim_helpers()

        compile_stats = {}
        if use_partc:
            mtp_opt, compile_stats = SC.run_two_phase_compile_warmup(
                model=model,
                mtp_mod=mtp_mod,
                mtp_flat_buf=mtp_flat_buf,
                make_mtp_opt_fn=_make_mtp_opt,
                opt=opt,
                stream=stream,
                loader_cls=train_mod.InklingLoader,
                run_step_fn=run_step,
                mcfg=mcfg,
                B=B,
                micro=micro,
                rank=rank,
                world=world,
                seed=args.seed,
                device=device,
                jit_root=jit_root,
                model_mod=M,
            )
        else:
            # Exact stock `v1_130m` 8-rank simultaneous helper warmup + CPU state_dict clone/restore
            opt.warmup_compiled_helpers()
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
            w_ld = train_mod.InklingLoader(stream, B, rank, world, 42 + int(args.seed), start_step=0, pin=True)
            b_ids, b_cats = w_ld.next(device)
            w_ld.stop()
            run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
            torch.cuda.synchronize()
            del b_ids, b_cats
            model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
            del init_sd, init_mtp_sd
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()
            if model.lm_head.weight.grad is not None:
                model.lm_head.weight.grad = None
            torch.cuda.synchronize()

        if world > 1:
            dist.barrier()
        compile_dt = torch.tensor([time.perf_counter() - t_comp0], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(compile_dt, op=dist.ReduceOp.MAX)
        full_compile_s = float(compile_dt.item())

        # --- Measure 200-step `seed=0` `clock.py`-equivalent synchronized `ms/step` & losses ---
        _seed_rank(args.seed, rank, device)
        ld = train_mod.InklingLoader(stream, B, rank, world, 42 + int(args.seed), start_step=0, pin=True)
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        losses_r0: list[torch.Tensor] = []
        win_losses: list[torch.Tensor] = []
        ckpt_check = None
        try:
            with SC.StepTimingAndGcGuard(enabled=use_partc) as guard:
                for s_i in range(n_steps):
                    ids_bl, cats_bl = ld.next(device)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    loss_s, _, _, _ = run_step(ids_bl, cats_bl, step_1idx=s_i + 1, zero_lr=False)
                    torch.cuda.synchronize()
                    if world > 1:
                        go_flag = torch.ones(1, dtype=torch.int32, device=device)
                        dist.broadcast(go_flag, src=0)
                        _ = int(go_flag.item())
                    guard.record_step_ms(time.perf_counter() - t0, loss_s)
                    losses_r0.append(loss_s.detach().float())
                    win_losses.append(loss_s)
                    step_1 = s_i + 1
                    if step_1 % int(args.log_every) == 0 or step_1 <= 3 or step_1 == n_steps:
                        _ = float(torch.stack(win_losses).float().mean().item())
                        win_losses.clear()
                    if step_1 % 10 == 0:
                        wf = torch.zeros(1, dtype=torch.int32, device=device)
                        if world > 1:
                            dist.broadcast(wf, src=0)
                        _ = int(wf.item())
            step_summary = guard.summarize_max_rank(device, world, warmup_steps=warmup_steps_timed)
            if verify_ckpt:
                ckpt_check = _verify_rule12e_ckpt_resume(
                    model=model,
                    opt=opt,
                    mtp_mod=mtp_mod,
                    mtp_opt=mtp_opt,
                    run_step_fn=run_step,
                    ld=ld,
                    step_next_1idx=n_steps + 1,
                    device=device,
                    rank=rank,
                    world=world,
                )
        finally:
            ld.stop()

        peak_gb = torch.tensor([torch.cuda.max_memory_allocated(device) / (2 ** 30)], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(peak_gb, op=dist.ReduceOp.MAX)

        loss_vec_r0 = torch.stack(losses_r0).float()
        loss_vec_avg = loss_vec_r0.clone()
        if world > 1:
            dist.all_reduce(loss_vec_avg, op=dist.ReduceOp.AVG)

        res = {
            "full_compile_s": round(full_compile_s, 2),
            "compile_stats": compile_stats,
            "step_summary": {k: v for k, v in step_summary.items() if k != "losses_200"},
            "peak_mem_gb": round(float(peak_gb.item()), 2),
            "loss_r0": loss_vec_r0.cpu().numpy(),
            "loss_avg": loss_vec_avg.cpu().numpy(),
            "ckpt_check": ckpt_check,
        }
        del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc, losses_r0, win_losses
        if world > 1 and dist.is_initialized():
            dist.barrier()
        return res
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        shutil.rmtree(jit_root, ignore_errors=True)


def run_all4_shapes_bench(
    *,
    train_mod,
    base_args,
    ctok,
    stream,
    phi_arr: np.ndarray,
    canon_lut: np.ndarray,
    device: torch.device,
    rank: int,
    local_rank: int,
    world: int,
    orig_jit_root: str,
    t_proc0: float,
    shapes: tuple[str, ...] = ("130m", "300m", "520m", "1_2b"),
    n_steps: int = 200,
    warmup_steps_timed: int = 20,
    max_bench_wall_s: float = 8200.0,
) -> list[dict]:
    """Run 4-arm ABBA (`stock_1, partc_1, partc_2, stock_2`) cold-compile + 200-step timing & parity across all 4 shapes."""
    import torch._inductor.config as icfg

    saved_triton_dir = os.environ.get("TRITON_CACHE_DIR", f"{orig_jit_root}/triton")
    saved_inductor_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR", f"{orig_jit_root}/inductor")
    saved_ext_dir = os.environ.get("TORCH_EXTENSIONS_DIR", f"{orig_jit_root}/torch_ext")
    saved_threads = int(icfg.compile_threads)

    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        ctok.bos_id,
        ctok.eos_id,
    )
    surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)

    records: list[dict] = []
    try:
        for shape_idx, shape_name in enumerate(shapes):
            go = torch.tensor(
                [1 if (rank == 0 and (time.perf_counter() - t_proc0) < max_bench_wall_s) else 0],
                dtype=torch.int32,
                device=device,
            )
            if world > 1:
                dist.broadcast(go, src=0)
            if not bool(go.item()):
                if rank == 0:
                    print(f"[sr64_bench] wall guard reached before {shape_name}; skipping remaining shapes", flush=True)
                break

            t_sh = time.perf_counter()
            common_kw = dict(
                shape_name=shape_name,
                base_args=base_args,
                train_mod=train_mod,
                ctok=ctok,
                stream=stream,
                phi_arr=phi_arr,
                canon_lut=canon_lut,
                surf_rows_all=surf_rows_all,
                device=device,
                rank=rank,
                local_rank=local_rank,
                world=world,
                n_steps=n_steps,
                warmup_steps_timed=warmup_steps_timed,
            )
            # 4-arm ABBA schedule cancels any GPU thermal / clock drift AND measures same-job bf16 rerun band!
            stock_1 = _run_one_arm(use_partc=False, arm_label="stock1", verify_ckpt=False, **common_kw)
            partc_1 = _run_one_arm(use_partc=True, arm_label="partc1", verify_ckpt=(shape_idx == 0), **common_kw)
            partc_2 = _run_one_arm(use_partc=True, arm_label="partc2", verify_ckpt=False, **common_kw)
            stock_2 = _run_one_arm(use_partc=False, arm_label="stock2", verify_ckpt=False, **common_kw)

            s_comp = round(0.5 * (float(stock_1["full_compile_s"]) + float(stock_2["full_compile_s"])), 2)
            c_comp = round(0.5 * (float(partc_1["full_compile_s"]) + float(partc_2["full_compile_s"])), 2)
            s_med = round(
                0.5 * (
                    float(stock_1["step_summary"]["median_step_ms_max_rank"])
                    + float(stock_2["step_summary"]["median_step_ms_max_rank"])
                ),
                2,
            )
            c_med = round(
                0.5 * (
                    float(partc_1["step_summary"]["median_step_ms_max_rank"])
                    + float(partc_2["step_summary"]["median_step_ms_max_rank"])
                ),
                2,
            )
            s_p90 = round(
                0.5 * (
                    float(stock_1["step_summary"]["p90_step_ms_max_rank"])
                    + float(stock_2["step_summary"]["p90_step_ms_max_rank"])
                ),
                2,
            )
            c_p90 = round(
                0.5 * (
                    float(partc_1["step_summary"]["p90_step_ms_max_rank"])
                    + float(partc_2["step_summary"]["p90_step_ms_max_rank"])
                ),
                2,
            )

            base_self_diff = np.abs(stock_1["loss_avg"] - stock_2["loss_avg"])
            cand_self_diff = np.abs(partc_1["loss_avg"] - partc_2["loss_avg"])
            stock_mean_loss = 0.5 * (stock_1["loss_avg"] + stock_2["loss_avg"])
            partc_mean_loss = 0.5 * (partc_1["loss_avg"] + partc_2["loss_avg"])
            diff_avg = np.abs(partc_mean_loss - stock_mean_loss)
            diff_11 = np.abs(partc_1["loss_avg"] - stock_1["loss_avg"])

            base_self_max = float(base_self_diff.max())
            cand_self_max = float(cand_self_diff.max())
            base_self_final = float(base_self_diff[-1])
            cand_self_final = float(cand_self_diff[-1])
            noise_band_max = max(0.14, max(base_self_max, cand_self_max) * 1.25)
            noise_band_final = max(0.01, max(base_self_final, cand_self_final) * 1.50)

            rec = {
                "shape": shape_name,
                "protocol": "ABBA_4arm",
                "steps": int(n_steps),
                "warmup_excluded": int(warmup_steps_timed),
                "stock_compile_s": s_comp,
                "partc_compile_s": c_comp,
                "stock_compile_arms_s": [stock_1["full_compile_s"], stock_2["full_compile_s"]],
                "partc_compile_arms_s": [partc_1["full_compile_s"], partc_2["full_compile_s"]],
                "compile_speedup_x": round(s_comp / max(1e-6, c_comp), 3),
                "compile_saved_s": round(s_comp - c_comp, 2),
                "partc_compile_stats": partc_1["compile_stats"],
                "stock_median_ms": s_med,
                "partc_median_ms": c_med,
                "stock_median_arms_ms": [
                    stock_1["step_summary"]["median_step_ms_max_rank"],
                    stock_2["step_summary"]["median_step_ms_max_rank"],
                ],
                "partc_median_arms_ms": [
                    partc_1["step_summary"]["median_step_ms_max_rank"],
                    partc_2["step_summary"]["median_step_ms_max_rank"],
                ],
                "step_speedup_x": round(s_med / max(1e-6, c_med), 4),
                "step_saved_ms": round(s_med - c_med, 2),
                "stock_p90_ms": s_p90,
                "partc_p90_ms": c_p90,
                "p90_saved_ms": round(s_p90 - c_p90, 2),
                "stock_peak_mem_gb": max(stock_1["peak_mem_gb"], stock_2["peak_mem_gb"]),
                "partc_peak_mem_gb": max(partc_1["peak_mem_gb"], partc_2["peak_mem_gb"]),
                "dL_step1_avg": round(float(diff_avg[0]), 8),
                "dL_max_avg": round(float(diff_avg.max()), 6),
                "dL_final_avg": round(float(diff_avg[-1]), 6),
                "dL_max_pair1": round(float(diff_11.max()), 6),
                "dL_final_pair1": round(float(diff_11[-1]), 6),
                "base_self_max_dloss": round(base_self_max, 6),
                "cand_self_max_dloss": round(cand_self_max, 6),
                "base_self_final_dloss": round(base_self_final, 6),
                "cand_self_final_dloss": round(cand_self_final, 6),
                "parity_pass": bool(
                    diff_avg[0] <= 1e-4
                    and diff_avg.max() <= noise_band_max
                    and diff_avg[-1] <= noise_band_final
                ),
                "ckpt_check": partc_1["ckpt_check"],
                "shape_wall_s": round(time.perf_counter() - t_sh, 1),
            }
            records.append(rec)
            if rank == 0:
                print("A11_PARTC_SHAPE " + json.dumps(rec), flush=True)
    finally:
        del surf_rows_all
        _shutdown_inductor_pools()
        torch._dynamo.reset()
        import torch._inductor.async_compile as acomp
        import torch._inductor.codecache as cc

        cc.PyCodeCache.cache_clear()
        acomp.CompiledTritonKernels.cache_clear()
        _clear_triton_inmem_caches()
        os.environ["TRITON_CACHE_DIR"] = saved_triton_dir
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = saved_inductor_dir
        os.environ["TORCH_EXTENSIONS_DIR"] = saved_ext_dir
        os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = str(saved_threads)
        if hasattr(icfg, "cpp_cache_precompile_headers"):
            icfg.cpp_cache_precompile_headers = False
        icfg.compile_threads = saved_threads
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    if world > 1 and dist.is_initialized():
        dist.barrier()
    return records
