"""4-Ladder (`130M, 300M, 520M, 1.2B`) Exact-Math Group D 8xH100 DDP Benchmark & Parity Matrix (`sr-53`).

Measures compiled 8-GPU DDP `ms/step` (median/mean/p10/p90), steady-state peak HBM `mem_gb`, and step-1 loss parity
against `gd_joint_opt` across all four Inkling 2 Mini ladder shapes (`130M, 300M, 520M, 1.2B`) for:
  - `gd_joint_opt` (stock v2 kernel baseline: sr-72 v3 tile attn + sr-71 2-pass static_sconv bwd + tail-only zero)
  - `G1`           (Gluon SM90 wgmma band attn for hd=64 + w8 reg-tiled hd=128 band attn, #5e97c0e45)
  - `G1+G2`        (static_sconv residual epilogue + G2_EPILOGUE, #50f2bd4)
  - `G1+G2b`       (lexical CSR fold/embed/gather_mtp, #d9a8d49)
  - `G1+G4`        (fused Triton dynamic_sconv fwd+bwd, #78c22bd)
  - `G1+G5`        (BlockAttnRes v2 + FUSED_PRE_AR in split ckpt, #4da91f2)
  - `G1+G6`        (packed slab ZeRO-1 NorMuonH + Triton pack/unpack, #8ed9bfb)
  - `G1+G7`        (zero-sync cu_seqlens + fused StepPrep + embed smear + compiled MTP, #5d144c0)
  - `G1+G2+G5+G8`  (sr-71 in-kernel AttnRes block grad accumulation when uncheckpointed, #4da91f2)
  - `d_joint`      (`G1+G2+G2b+G4+G5+G6+G7+G8` all active together)
  - `d_joint_ckpt0` (when a ladder shape uses `act_ckpt=1` for `gd_joint_opt` and `act_ckpt=0` fits safely in HBM)
"""
from __future__ import annotations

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

# Arm tuple: (g1, g2, g2b, g4, g5, g6, g7, g8)
PHASE1_STOCK_OPT_ARMS: tuple[tuple[str, tuple[bool, bool, bool, bool, bool, bool, bool, bool]], ...] = (
    ("gd_joint_opt", (False, False, False, False, False, False, False, False)),
    ("G1",           (True,  False, False, False, False, False, False, False)),
    ("G1+G2",        (True,  True,  False, False, False, False, False, False)),
    ("G1+G2b",       (True,  False, True,  False, False, False, False, False)),
    ("G1+G4",        (True,  False, False, True,  False, False, False, False)),
    ("G1+G5",        (True,  False, False, False, True,  False, False, False)),
    ("G1+G7",        (True,  False, False, False, False, False, True,  False)),
    ("G1+G2+G5+G8",  (True,  True,  False, False, True,  False, False, True)),
)

PHASE2_G6_OPT_ARMS: tuple[tuple[str, tuple[bool, bool, bool, bool, bool, bool, bool, bool]], ...] = (
    ("G1+G6",        (True,  False, False, False, False, True,  False, False)),
    ("d_joint",      (True,  True,  True,  True,  True,  True,  True,  True)),
)

ALL_ARM_SPECS = dict(PHASE1_STOCK_OPT_ARMS + PHASE2_G6_OPT_ARMS)
ALL_ARM_SPECS["_prewarm_all_non_g6"] = (True, True, True, True, True, False, True, True)
ALL_ARM_SPECS["d_joint_ckpt0"] = (True, True, True, True, True, True, True, True)

LADDER_SHAPES: tuple[tuple[str, dict], ...] = (
    (
        "130M",
        dict(
            layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64,
            qk_l2_clip=16.0, batch=16, micro=2, default_ckpt=0, host_ref_ms=319.2,
            n_timed=5, probe_ckpt=False,
        ),
    ),
    (
        "300M",
        dict(
            layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64,
            qk_l2_clip=16.0, batch=16, micro=2, default_ckpt=0, host_ref_ms=519.0,
            n_timed=5, probe_ckpt=False,
        ),
    ),
    (
        "520M",
        dict(
            layers=24, hidden=1024, inter=3072, heads=16, kv_heads=4, head_dim=64,
            qk_l2_clip=16.0, batch=32, micro=1, default_ckpt=1, host_ref_ms=2786.0,
            n_timed=3, probe_ckpt=True,
        ),
    ),
    (
        "1.2B",
        dict(
            layers=18, hidden=2048, inter=5632, heads=16, kv_heads=4, head_dim=128,
            qk_l2_clip=2.0 * math.sqrt(128.0), batch=32, micro=1, default_ckpt=1, host_ref_ms=4418.0,
            n_timed=3, probe_ckpt=True,
        ),
    ),
)


def _clear_attn_bounds_caches(IAF_G1, IAF_STOCK) -> None:
    for mod in (IAF_G1, IAF_STOCK):
        if hasattr(mod, "_BOUNDS_CACHE"):
            mod._BOUNDS_CACHE.clear()
        if hasattr(mod, "_BOUNDS_OWNER"):
            mod._BOUNDS_OWNER = (None, None, -1, -1)
        if hasattr(mod, "_FAR_CACHE"):
            mod._FAR_CACHE.clear()
        if hasattr(mod, "_FAR_OWNER"):
            mod._FAR_OWNER = (None, None, -1)


def _sync_wall_exceeded(t_proc0: float, max_wall_s: float, rank: int, world: int, device: torch.device) -> bool:
    flag = torch.tensor(
        [1 if (rank == 0 and (time.perf_counter() - t_proc0) >= max_wall_s) else 0],
        dtype=torch.int32,
        device=device,
    )
    if world > 1:
        dist.broadcast(flag, src=0)
    return bool(flag.item())


def _safe_local_ckpt0_check(
    model,
    ids_1d: torch.Tensor,
    cu: torch.Tensor,
    mx: int,
    device: torch.device,
    world: int,
    mem_cap_gb: float = 68.0,
) -> tuple[bool, float]:
    """Rank-local (collectives-free) forward+backward dry-run to test whether `checkpoint_loop=False` fits safely."""
    prev_ckpt = bool(model.c.get("checkpoint_loop", True))
    model.c["checkpoint_loop"] = False
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    local_ok = 1
    local_mem_gb = 999.0
    try:
        for p in model.parameters():
            p.grad = None
        h = model.hidden(ids_1d, cu, mx)
        loss_dummy = h.float().sum() * 0.0
        loss_dummy.backward()
        torch.cuda.synchronize(device)
        local_mem_gb = float(torch.cuda.max_memory_allocated(device) / (2 ** 30))
        del h, loss_dummy
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            local_ok = 0
        else:
            raise
    finally:
        for p in model.parameters():
            p.grad = None
        model.c["checkpoint_loop"] = prev_ckpt
        gc.collect()
        torch.cuda.empty_cache()

    ok_t = torch.tensor([local_ok], dtype=torch.int32, device=device)
    mem_t = torch.tensor([local_mem_gb], dtype=torch.float32, device=device)
    if world > 1:
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
    max_mem = float(mem_t.item())
    fits = bool(ok_t.item() == 1 and max_mem <= mem_cap_gb)
    return fits, round(max_mem, 2)


def run_4ladder_matrix(
    *,
    args,
    ctok,
    stream,
    eos_id: int,
    phi_arr: np.ndarray,
    surf_rows_all: torch.Tensor,
    prep_info: dict,
    device: torch.device,
    rank: int,
    world: int,
    t_proc0: float,
    max_wall_s: float,
    M,
    CK,
    ISF,
    inkling_ckpt,
    inkling_static_sconv,
    IAF_G1,
    IAF_STOCK,
    IAR2_G5,
    IAR2_STOCK,
    SCONV_G4,
    SCONV_STOCK,
    LEX_G2B,
    LEX_STOCK,
    OZ_G6,
    OZ_STOCK,
    build_model_config,
    InklingLoader,
    ToolCallMTPAdapter,
    step_wsd_schedule,
    compute_aux_schedules,
    orig_build_doc_meta,
    full_pre_stock,
    full_pre_g4,
    set_compiled_mtp,
    summary_sink: list[str],
) -> dict:
    """Runs the full 4-ladder (`130M, 300M, 520M, 1.2B`) x 10-arm compiled DDP benchmark & step-1 parity matrix."""
    t_mat0 = time.perf_counter()
    T = int(args.seq_len)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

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

    prep_line = (
        f"[ladder4:prep_G3] prep_total_s={prep_info.get('prep_total_s')} "
        f"fit_tok_s={prep_info.get('fit_tok_s')} slowest_src_s={prep_info.get('slowest_source_s')} "
        f"sessions={prep_info.get('selected_sessions')} tokens={prep_info.get('selected_tokens')} "
        f"windows={prep_info.get('windows')}"
    )
    if rank == 0:
        summary_sink.append(prep_line)
        print(prep_line, flush=True)

    matrix_out: dict = {
        "prep_G3": {k: v for k, v in prep_info.items() if k != "tmp_dir"},
        "shapes": {},
    }

    wall_aborted = False
    for shape_name, scfg in LADDER_SHAPES:
        if _sync_wall_exceeded(t_proc0, max_wall_s, rank, world, device):
            wall_aborted = True
            break

        t_shape0 = time.perf_counter()
        _clear_attn_bounds_caches(IAF_G1, IAF_STOCK)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        s_args = copy.copy(args)
        s_args.layers = int(scfg["layers"])
        s_args.hidden = int(scfg["hidden"])
        s_args.inter = int(scfg["inter"])
        s_args.heads = int(scfg["heads"])
        s_args.kv_heads = int(scfg["kv_heads"])
        s_args.head_dim = int(scfg["head_dim"])
        s_args.qk_l2_clip = float(scfg["qk_l2_clip"])
        s_args.batch = int(scfg["batch"])
        s_args.micro = int(scfg["micro"])
        s_args.act_ckpt = int(scfg["default_ckpt"])

        B = max(world, int(s_args.batch))
        if B % world != 0:
            B = ((B + world - 1) // world) * world
        bl = B // world
        micro = min(bl, max(1, int(s_args.micro)))
        while bl % micro != 0 and micro > 1:
            micro -= 1
        n_micro = bl // micro
        N_micro = micro * T
        total_steps = max(100, stream.n // B)

        # Per-shape static_sconv backward variant selection (gd_joint_opt baseline contract)
        sconv_choice = {}
        if hasattr(inkling_static_sconv, "select_bwd_impl"):
            cs_list = sorted({int(s_args.hidden), int(s_args.kv_heads) * int(s_args.head_dim)})
            obj = [None, []]
            if rank == 0:
                ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=15)
                obj = [ch, ln]
            if world > 1:
                dist.broadcast_object_list(obj, src=0)
            sconv_choice, sconv_lines = obj[0], obj[1]
            inkling_static_sconv.BWD_IMPL.clear()
            inkling_static_sconv.BWD_IMPL.update(sconv_choice)
            if rank == 0:
                for line in sconv_lines:
                    print(f"[{shape_name}] {line}", flush=True)
            torch.cuda.empty_cache()

        mcfg = build_model_config(s_args, ctok)
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(s_args.seed)
        model.surface_rows = surf_rows_all
        LEX_G2B.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        model.head_surface_rows = surf_rows_all
        LEX_G2B.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
        pc = model.param_counts()

        batch_mult = float(B) / 16.0
        sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
        base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(s_args.lr_mult) * sde_mult
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        warmup_steps = min(200, max(1, total_steps // 100))

        opt_kw = dict(
            rank=rank,
            world=world,
            horizon_b2=True,
            mom_warm_steps=min(200, max(2, total_steps // 20)),
            emb_wd=0.04,
            muon_wd=0.0,
            head_wd=0.0,
            head_row_eq=0.15,
        )

        mtp_cap_micro = max(16, min(int(s_args.mtp_cap) // n_micro, N_micro))
        mtp_mod = ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
        mtp_mod.init_weights(s_args.seed)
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

        ce_chunk_eff = min(int(s_args.ce_chunk), N_micro)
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

        step_prep_ws = ISF.StepPrepWorkspace(
            n_micro, micro, T, device,
            w_dead_lut, w_ctx_lut, w_src_lut, w_synth_lut, w_copy_lut,
            mtp_cat_lut, conj_cat_lut, phi_lut_gpu,
        )

        # Preload deterministic step batches onto CPU once per shape so loader jitter is zero across arms
        n_timed = int(scfg["n_timed"])
        n_batches_needed = n_timed + 1
        b_loader = InklingLoader(
            stream, B, rank, world, 42 + s_args.seed, start_step=0, pin=True, micro=micro, eos_id=eos_id
        )
        cached_batches_cpu = []
        for _ in range(n_batches_needed):
            ids_c, cats_c, cu_c = b_loader.q.get()
            cached_batches_cpu.append((ids_c, cats_c, cu_c))
        b_loader.stop()
        del b_loader

        def _batch_to_gpu(idx: int, use_cu: bool):
            ids_c, cats_c, cu_c = cached_batches_cpu[idx]
            ids_g = ids_c.to(device, non_blocking=True)
            cats_g = cats_c.to(device, non_blocking=True)
            cu_g = (
                [(cu_t.to(device, non_blocking=True), mx) for cu_t, mx in cu_c]
                if (use_cu and cu_c is not None)
                else None
            )
            return ids_g, cats_g, cu_g

        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}

        state = {"arm": "gd_joint_opt", "opt": None, "g2b": False, "g7": False}

        def apply_arm(arm_name: str, opt_obj):
            g1, g2, g2b, g4, g5, g6, g7, g8 = ALL_ARM_SPECS[arm_name]
            M.inkling_attn_fused = IAF_G1 if g1 else IAF_STOCK
            M._InklingTritonAttn = M.inkling_attn_fused.ACTIVE_ATTN_CLS
            M.G2_EPILOGUE = bool(g2)
            M.G2_KERNEL = bool(g2)
            M.G8_ACCUM = bool(g8)
            inkling_ckpt.FUSED_PRE_AR = bool(g5)
            lex_mod = LEX_G2B if g2b else LEX_STOCK
            M.LEX = lex_mod
            OZ_STOCK.LEX = lex_mod
            OZ_G6.LEX = lex_mod
            M._FULL_PRE = full_pre_g4 if g4 else full_pre_stock
            M.dynamic_sconv = SCONV_G4.dynamic_sconv if g4 else SCONV_STOCK.dynamic_sconv
            if M._HAS_TRITON:
                M._IAR2 = IAR2_G5 if g5 else IAR2_STOCK
                M._BLOCK_AR = M._IAR2.block_attn_res
            M._ISF = ISF if g7 else None
            M.build_doc_meta = ISF.build_doc_meta_fast if g7 else orig_build_doc_meta
            set_compiled_mtp(bool(g7))
            state["arm"] = arm_name
            state["opt"] = opt_obj
            state["g2b"] = bool(g2b)
            state["g7"] = bool(g7)

        def restore_arm_init(arm_name: str, opt_obj, ckpt_flag: bool):
            nonlocal mtp_opt
            torch.cuda.synchronize(device)
            model.c["checkpoint_loop"] = bool(ckpt_flag)
            apply_arm(arm_name, opt_obj)
            model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            opt_obj.reset_from_model()
            opt_obj.zero_grads()
            torch.manual_seed(133700 + s_args.seed * 100 + rank)
            np.random.seed(133700 + s_args.seed * 100 + rank)
            torch.cuda.manual_seed(133700 + s_args.seed * 100 + rank)
            gc.collect()
            torch.cuda.empty_cache()

        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False, cu_list=None):
            opt_cur = state["opt"]
            g2b_cur = state["g2b"]
            g7_cur = state["g7"]

            t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_schedule(
                step_1idx=step_1idx,
                total_steps=total_steps,
                peak_lr=peak_lr,
                warmup_steps=warmup_steps,
                anneal_min=anneal_min,
            )
            if zero_lr:
                lr_cur = 0.0
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_schedules(
                t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
            )

            mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)
            micro_inputs = []
            w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)

            if g7_cur:
                step_prep_ws.update_w_lut(af_dead, af_cur, af_src, w6_cur, w7_cur)
                for m_i in range(n_micro):
                    ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
                    cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
                    if cu_list is not None:
                        cu, mx = cu_list[m_i]
                    else:
                        cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
                    ids_1d, tgt_1d, w_m, a_mask_m, conj_m, w2_cand, w3_cand = step_prep_ws.prep_micro(
                        m_i, ids_2d, cats_2d, eos_id=eos_id,
                        do_conj=(beta_conj_cur > 0.0),
                        do_mtp2=(mtp_active and lam2_cur > 0.0),
                        do_mtp3=(mtp_active and lam3_cur > 0.0),
                    )
                    w_tot_sum = w_tot_sum + w_m.sum()
                    idx2 = idx3 = w2_sel = w3_sel = None
                    if mtp_active:
                        N_loc = ids_1d.shape[0]
                        if w2_cand is not None:
                            k2 = min(mtp_cap_micro, N_loc - 1)
                            jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                            _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                            w2_sel = w2_cand.index_select(0, idx2)
                            w2_tot_sum = w2_tot_sum + w2_sel.sum()
                        if w3_cand is not None:
                            k3 = min(mtp_cap_micro, N_loc - 2)
                            jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                            _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                            w3_sel = w3_cand.index_select(0, idx3)
                            w3_tot_sum = w3_tot_sum + w3_sel.sum()
                    micro_inputs.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))
            else:
                w_lut_cur = (
                    af_dead * w_dead_lut
                    + af_cur * w_ctx_lut
                    + af_src * w_src_lut
                    + w6_cur * w_synth_lut
                    + w7_cur * w_copy_lut
                )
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

            opt_cur.zero_grads()
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
            head_works.clear()
            if gW_acc is not None:
                gW_acc.zero_()

            loss_step = torch.zeros((), dtype=torch.float32, device=device)
            W_det = opt_cur.head_act.detach() if mtp_active else None
            if g2b_cur:
                emb_det = model.embed.weight.detach() if mtp_active else None
                surf_rows_mtp = model.surface_rows if mtp_active else None
            else:
                surf_rows_mtp = None
                emb_det = None
                if mtp_active:
                    emb_det = model.embed.weight.detach()
                    if model.surface_rows is not None and model.surface_rows.numel() > 0:
                        emb_det = LEX_STOCK.compose_vocab(emb_det, model.surface_rows)

            for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
                is_last = (m_i == n_micro - 1)
                h = model.hidden(ids_1d, cu, mx)
                if head_drop_cur > 0.0 and model.training:
                    h = F.dropout(h, p=head_drop_cur, training=True)

                if n_micro == 1:
                    loss_m = CK.FusedDenseBF16CE.apply(
                        h, opt_cur.head_act, tgt_1d, w_m, a_mask_m,
                        w_stats[0], w_work, 1.0, ce_ws, opt_cur.g_head_sh, head_works, args_stats_out,
                        conj_m, beta_conj_cur, True, 0.0,
                    )
                else:
                    loss_m = CK.FusedDenseBF16CE.apply(
                        h, opt_cur.head_act, tgt_1d, w_m, a_mask_m,
                        w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws, None, None, args_stats_out,
                        conj_m, beta_conj_cur, True, 0.0,
                    )
                    gW_acc.add_(ce_ws.gW_fp32_pad)
                    if is_last:
                        if world > 1 and dist.get_backend() != "gloo":
                            head_works.append(
                                dist.reduce_scatter_tensor(opt_cur.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True)
                            )
                        elif world > 1:
                            head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))
                        else:
                            opt_cur.g_head_sh.copy_(gW_acc[: opt_cur.g_head_sh.shape[0]])

                loss_step = loss_step + loss_m.detach()
                tot_m = loss_m
                if mtp_active:
                    if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        if g2b_cur:
                            e1_2 = LEX_G2B.gather_mtp(tgt_1d, idx2, 0, emb_det, surf_rows_mtp)
                        else:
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
                        if g2b_cur:
                            e1_3 = LEX_G2B.gather_mtp(tgt_1d, idx3, 0, emb_det, surf_rows_mtp)
                            e2_3 = LEX_G2B.gather_mtp(tgt_1d, idx3, 1, emb_det, surf_rows_mtp)
                        else:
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
            opt_cur.step(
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

            return loss_step.detach()

        model.train()
        arm_results: dict[str, dict] = {}
        ref_loss1: float | None = None

        # ---------------- Phase 1: Single-optimizer `opt_stock` (`gd_joint_opt` .. `G1+G2+G5+G8`) ----------------
        opt_stock = OZ_STOCK.ShardedInklingMuonH(model, **opt_kw)
        if s_args.compile:
            opt_stock.warmup_compiled_helpers()

        chosen_ckpt = bool(scfg["default_ckpt"])
        ckpt_probe_info: dict = {"default_ckpt": int(chosen_ckpt)}

        w_ids0, w_cats0, w_cu0 = _batch_to_gpu(0, use_cu=True)
        if bool(scfg["probe_ckpt"]):
            # Probe `gd_joint_opt` at `ckpt=1`, and if `ckpt=0` fits safely (<66 GiB trunk dry-run), compare vs host_ref_ms
            restore_arm_init("gd_joint_opt", opt_stock, ckpt_flag=True)
            run_step(w_ids0, w_cats0, step_1idx=1, zero_lr=True, cu_list=None)
            torch.cuda.synchronize(device)
            p1_dts = []
            for _ in range(2):
                torch.cuda.synchronize(device)
                tp0 = time.perf_counter()
                run_step(w_ids0, w_cats0, step_1idx=1, zero_lr=True, cu_list=None)
                torch.cuda.synchronize(device)
                p1_dts.append((time.perf_counter() - tp0) * 1000.0)
            ms_ckpt1 = round(min(p1_dts), 1)
            ckpt_probe_info["gd_ckpt1_ms"] = ms_ckpt1

            ids_m0 = w_ids0[:micro].reshape(-1)
            cu_m0, mx_m0 = w_cu0[0]
            apply_arm("gd_joint_opt", opt_stock)
            ckpt0_stock_fits, ckpt0_trunk_mem = _safe_local_ckpt0_check(
                model, ids_m0, cu_m0, mx_m0, device, world, mem_cap_gb=66.0
            )
            ckpt_probe_info["ckpt0_stock_trunk_fits"] = ckpt0_stock_fits
            ckpt_probe_info["ckpt0_stock_trunk_mem_gb"] = ckpt0_trunk_mem
            if ckpt0_stock_fits:
                restore_arm_init("gd_joint_opt", opt_stock, ckpt_flag=False)
                run_step(w_ids0, w_cats0, step_1idx=1, zero_lr=True, cu_list=None)
                torch.cuda.synchronize(device)
                p0_dts = []
                for _ in range(2):
                    torch.cuda.synchronize(device)
                    tp0 = time.perf_counter()
                    run_step(w_ids0, w_cats0, step_1idx=1, zero_lr=True, cu_list=None)
                    torch.cuda.synchronize(device)
                    p0_dts.append((time.perf_counter() - tp0) * 1000.0)
                ms_ckpt0 = round(min(p0_dts), 1)
                ckpt_probe_info["gd_ckpt0_ms"] = ms_ckpt0
                host_ref = float(scfg["host_ref_ms"])
                chosen_ckpt = abs(ms_ckpt1 - host_ref) <= abs(ms_ckpt0 - host_ref)
            else:
                chosen_ckpt = True
            ckpt_probe_info["chosen_ckpt"] = int(chosen_ckpt)
            if rank == 0:
                print(f"[{shape_name}] CKPT_PROBE {json.dumps(ckpt_probe_info)}", flush=True)

        # Pre-warm Dynamo & Gluon `_gl_pick` for this shape before timed arms
        if s_args.compile:
            if not bool(scfg["probe_ckpt"]):
                restore_arm_init("gd_joint_opt", opt_stock, ckpt_flag=chosen_ckpt)
                run_step(w_ids0, w_cats0, step_1idx=1, zero_lr=True, cu_list=None)
            restore_arm_init("G1+G5", opt_stock, ckpt_flag=chosen_ckpt)
            run_step(w_ids0, w_cats0, step_1idx=1, zero_lr=True, cu_list=None)
            restore_arm_init("_prewarm_all_non_g6", opt_stock, ckpt_flag=chosen_ckpt)
            run_step(w_ids0, w_cats0, step_1idx=1, zero_lr=True, cu_list=w_cu0)
            torch.cuda.synchronize(device)
        del w_ids0, w_cats0, w_cu0

        def measure_arm(arm_name: str, opt_obj, ckpt_flag: bool):
            nonlocal ref_loss1
            restore_arm_init(arm_name, opt_obj, ckpt_flag=ckpt_flag)
            use_cu = state["g7"]
            dts = []
            loss1_val = 0.0
            for s_i in range(n_timed + 1):
                ids_g, cats_g, cu_g = _batch_to_gpu(s_i, use_cu=use_cu)
                torch.cuda.synchronize(device)
                ts0 = time.perf_counter()
                loss_t = run_step(ids_g, cats_g, step_1idx=s_i + 1, zero_lr=False, cu_list=cu_g)
                torch.cuda.synchronize(device)
                dt_ms = (time.perf_counter() - ts0) * 1000.0
                if s_i == 0:
                    loss_avg = loss_t.detach().float().clone()
                    if world > 1:
                        dist.all_reduce(loss_avg, op=dist.ReduceOp.AVG)
                    loss1_val = float(loss_avg.item())
                    if arm_name == "gd_joint_opt":
                        ref_loss1 = loss1_val
                    # Reset steady-state peak memory stats right after untimed warm/parity step 0
                    torch.cuda.reset_peak_memory_stats(device)
                else:
                    dts.append(dt_ms)
                del ids_g, cats_g, cu_g

            local_mem = float(torch.cuda.max_memory_allocated(device) / (2 ** 30))
            mem_t = torch.tensor([local_mem], dtype=torch.float32, device=device)
            if world > 1:
                dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
            peak_mem_gb = round(float(mem_t.item()), 3)

            dts_s = sorted(dts)
            med_ms = round(statistics.median(dts_s), 2)
            mean_ms = round(statistics.mean(dts_s), 2)
            p10_ms = round(dts_s[int(0.10 * (len(dts_s) - 1))], 2)
            p90_ms = round(dts_s[int(0.90 * (len(dts_s) - 1))], 2)
            gd_ms = arm_results["gd_joint_opt"]["median_ms"] if "gd_joint_opt" in arm_results else med_ms
            d_loss1 = abs(loss1_val - (ref_loss1 if ref_loss1 is not None else loss1_val))
            rec = {
                "shape": shape_name,
                "arm": arm_name,
                "act_ckpt": int(ckpt_flag),
                "g8_live": int((not ckpt_flag) and ALL_ARM_SPECS[arm_name][7]),
                "median_ms": med_ms,
                "mean_ms": mean_ms,
                "p10_ms": p10_ms,
                "p90_ms": p90_ms,
                "delta_ms_vs_gd": round(med_ms - gd_ms, 2),
                "speedup_vs_gd": round(gd_ms / max(1e-6, med_ms), 4),
                "tok_s": round((B * T) / max(1e-6, med_ms / 1000.0), 1),
                "mem_gb": peak_mem_gb,
                "loss_step1": round(loss1_val, 6),
                "dL_step1": round(d_loss1, 8),
                "parity_pass": bool(math.isfinite(loss1_val) and d_loss1 <= 2e-3),
            }
            arm_results[arm_name] = rec
            if rank == 0:
                print("LADDER4_ARM", json.dumps(rec), flush=True)

        for arm_name, _ in PHASE1_STOCK_OPT_ARMS:
            if _sync_wall_exceeded(t_proc0, max_wall_s, rank, world, device):
                wall_aborted = True
                break
            measure_arm(arm_name, opt_stock, ckpt_flag=chosen_ckpt)

        # Free `opt_stock` completely before allocating `opt_g6` so HBM reflects pure single-optimizer training
        state["opt"] = None
        del opt_stock
        gc.collect()
        torch.cuda.empty_cache()

        # ---------------- Phase 2: Single-optimizer `opt_g6` (`G1+G6`, `d_joint`, optional `d_joint_ckpt0`) ----------------
        if not wall_aborted:
            opt_g6 = OZ_G6.ShardedInklingMuonH(model, **opt_kw)
            if s_args.compile:
                opt_g6.warmup_compiled_helpers()
                w_ids0, w_cats0, w_cu0 = _batch_to_gpu(0, use_cu=True)
                restore_arm_init("d_joint", opt_g6, ckpt_flag=chosen_ckpt)
                run_step(w_ids0, w_cats0, step_1idx=1, zero_lr=True, cu_list=w_cu0)
                torch.cuda.synchronize(device)
                del w_ids0, w_cats0, w_cu0

            for arm_name, _ in PHASE2_G6_OPT_ARMS:
                if _sync_wall_exceeded(t_proc0, max_wall_s, rank, world, device):
                    wall_aborted = True
                    break
                measure_arm(arm_name, opt_g6, ckpt_flag=chosen_ckpt)

            # Bonus: if `chosen_ckpt == True`, also test `d_joint_ckpt0` (`act_ckpt=0` + `G8` live under `G6` memory savings!)
            if (not wall_aborted) and chosen_ckpt and (not _sync_wall_exceeded(t_proc0, max_wall_s - 20.0, rank, world, device)):
                w_ids0, _, w_cu0 = _batch_to_gpu(0, use_cu=True)
                ids_m0 = w_ids0[:micro].reshape(-1)
                cu_m0, mx_m0 = w_cu0[0]
                del w_ids0, w_cu0
                apply_arm("d_joint_ckpt0", opt_g6)
                dj_ckpt0_fits, dj_ckpt0_trunk_mem = _safe_local_ckpt0_check(
                    model, ids_m0, cu_m0, mx_m0, device, world, mem_cap_gb=68.0
                )
                del ids_m0, cu_m0
                ckpt_probe_info["d_joint_ckpt0_trunk_fits"] = dj_ckpt0_fits
                ckpt_probe_info["d_joint_ckpt0_trunk_mem_gb"] = dj_ckpt0_trunk_mem
                if dj_ckpt0_fits:
                    measure_arm("d_joint_ckpt0", opt_g6, ckpt_flag=False)

            state["opt"] = None
            del opt_g6

        shape_wall_s = round(time.perf_counter() - t_shape0, 2)
        matrix_out["shapes"][shape_name] = {
            "params_total": pc["total_params"],
            "params_non_emb": pc["non_embed_params"],
            "batch": B,
            "micro": micro,
            "n_micro": n_micro,
            "tokens_per_step": B * T,
            "chosen_act_ckpt": int(chosen_ckpt),
            "host_ref_gd_ms": scfg["host_ref_ms"],
            "sconv_bwd_choice": {str(k): v for k, v in sconv_choice.items()},
            "ckpt_probe": ckpt_probe_info,
            "wall_s": shape_wall_s,
            "arms": arm_results,
        }

        if rank == 0 and "gd_joint_opt" in arm_results:
            gd = arm_results["gd_joint_opt"]["median_ms"]

            def _fmt_ms(k: str) -> str:
                if k not in arm_results:
                    return "NA"
                v = arm_results[k]["median_ms"]
                return f"{v:.1f}"

            dj_str = "NA"
            if "d_joint" in arm_results:
                dj = arm_results["d_joint"]["median_ms"]
                dj_str = f"{dj:.1f}({gd / max(1e-6, dj):.2f}x)"
            dj0_str = ""
            if "d_joint_ckpt0" in arm_results:
                dj0 = arm_results["d_joint_ckpt0"]["median_ms"]
                dj0_str = f" dj_ckpt0={dj0:.1f}({gd / max(1e-6, dj0):.2f}x,{arm_results['d_joint_ckpt0']['mem_gb']:.1f}G)"

            line_ms = (
                f"[ladder4:{shape_name}:ms] ckpt={int(chosen_ckpt)} ref={scfg['host_ref_ms']:.1f} "
                f"gd={gd:.1f} G1={_fmt_ms('G1')} +G2={_fmt_ms('G1+G2')} +G2b={_fmt_ms('G1+G2b')} "
                f"+G4={_fmt_ms('G1+G4')} +G5={_fmt_ms('G1+G5')} +G6={_fmt_ms('G1+G6')} "
                f"+G7={_fmt_ms('G1+G7')} G1258={_fmt_ms('G1+G2+G5+G8')} d_joint={dj_str}{dj0_str}"
            )
            max_dl = max((r["dL_step1"] for r in arm_results.values()), default=0.0)
            n_ok = sum(1 for r in arm_results.values() if r["parity_pass"])
            gd_mem = arm_results["gd_joint_opt"]["mem_gb"]
            g1_mem = arm_results.get("G1", {}).get("mem_gb", -1.0)
            g6_mem = arm_results.get("G1+G6", {}).get("mem_gb", -1.0)
            dj_mem = arm_results.get("d_joint", {}).get("mem_gb", -1.0)
            line_mem = (
                f"[ladder4:{shape_name}:mem_dL] mem_gb(gd={gd_mem:.2f} G1={g1_mem:.2f} "
                f"+G6={g6_mem:.2f} dj={dj_mem:.2f}) max_dL1={max_dl:.2e} pass={n_ok}/{len(arm_results)} wall={shape_wall_s:.1f}s"
            )
            summary_sink.append(line_ms)
            summary_sink.append(line_mem)
            print(line_ms, flush=True)
            print(line_mem, flush=True)

        # Clean up all per-shape GPU/CPU buffers before building the next ladder shape
        del model, mtp_mod, mtp_opt, mtp_params, mtp_flat_buf, mtp_flat_views, mtp_ws, mtp_zero_amask
        del ce_ws, gW_acc, args_stats_out, head_works, step_prep_ws, cached_batches_cpu, init_sd, init_mtp_sd
        _clear_attn_bounds_caches(IAF_G1, IAF_STOCK)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        if world > 1:
            dist.barrier()

    matrix_out["wall_aborted"] = wall_aborted
    matrix_out["matrix_total_wall_s"] = round(time.perf_counter() - t_mat0, 2)
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        out_json = os.path.join(args.out, "ladder4_matrix.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(matrix_out, f, indent=2)
        print("LADDER4_DONE", json.dumps({"wall_s": matrix_out["matrix_total_wall_s"], "aborted": wall_aborted}), flush=True)
    return matrix_out
