"""Per-member H100-verified trainers for exp18_xfamily_v2:
  1. `train_inkling_wide12_member`: Pure-Static `Wide-12L x D=1536` Inkling 2 Mini (`0.137631` 60m architecture:
     Zero-Pad HoloDual + Unbroken BlockAttnRes (`ar_reset_boundary=False`) + `BoundFull [L3, L9]` +
     `DCT32` Fourier mid-band + `SublayerScale(2.0, 0.5)` + `Smear` + Non-Decayed `ArgsOnly-LSE0` `HeadMarginal` +
     `DualSurface` + `TF-MTP-{2,3}` + `ExtraDocStreamBuffer` + Re-Origined Post-Extra `Power-EMA` + `Sphere-SWA`).
  2. `train_mhgau_softcap_member`: Pure-Static `Deep-24L / Wide-16L / Agile-16L` MHGAU Softcap (`0.102574` 6h architecture:
     SM90 `[0, 23]` asymmetric sigmoid logit softcap + `DualSurface` + `Holo-PPM*` + `IsoCTW` + `TF-MTP-{2,3}` +
     `ExtraDocStreamBuffer` + Re-Origined Post-Extra `Power-EMA` + `Sphere-SWA`).

Both members share:
  - 20-category LUT (`0..9` primary `/data/train`, `10..19` `/data/train/extra/*`)
  - Optional Group B Smooth Linear Mid-Doc Prefix Ramp (`w_tot = w_lut[cat] * vf * pw`)
  - Staggered pure-target `/data/train` cooldown (`extra/` -> `0.00` before `wsd_decay = 0.78`, `stage3_double_batch = 0`)
  - N1/N2 crash guards (assert CUDA Triton/FA3 kernels on GPU, never swallow step-0 exceptions, never call `clock.remaining()`)
  - Clean `gc.collect()` + `torch._dynamo.reset()` + `torch.cuda.empty_cache()` teardown between members.
"""
import gc
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels_ink as CK_INK
import cuda_kernels_mhgau as CK_MHG
import data_shared as DS
import dsir_extra as DSIR
from extra_stream import ExtraDocStreamBuffer, extra_mix_prob_schedule
import inkling_model as IM
import inkling_optim as OZ_INK
import lexical as LEX
import mhgau_model as MM
import mhgau_optim as OZ_MHG


def _build_20cat_luts(args, w_reply: float, w_tc_shell: float, device: torch.device):
    """Build 20-category LUTs (`0..9` = /data/train, `10..19` = /data/train/extra/*)."""
    orphan_w = 1.0 if bool(args.prefix_ramp) else (float(args.orphan_scale) if bool(args.orphan_damp) else 1.0)
    eg_ctx = 0.25 if bool(args.extra_role_gate) else 1.0
    eg_style = 0.15 if bool(args.extra_role_gate) else 1.0
    eg_sys = 0.0

    w_dead_lut = torch.tensor(
        [
            args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            eg_ctx * args.w_tool, 0.0, 0.0, eg_style * args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
        dtype=torch.float32, device=device,
    )
    w_ctx_lut = torch.tensor(
        [
            0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0,
            0.0, eg_sys * args.w_sys, eg_ctx * args.w_user, 0.0, eg_style * w_reply, eg_style * w_tc_shell, 0.0, 0.0, 0.0, 0.0,
        ],
        dtype=torch.float32, device=device,
    )
    w_src_lut = torch.tensor(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0,
        ],
        dtype=torch.float32, device=device,
    )
    w_synth_lut = torch.tensor(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        ],
        dtype=torch.float32, device=device,
    )
    w_copy_lut = torch.tensor(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w,
        ],
        dtype=torch.float32, device=device,
    )
    mtp_cat_lut = torch.tensor(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.50 * eg_style, 1.00, 1.00, 0.0, orphan_w,
        ],
        dtype=torch.float32, device=device,
    )
    if bool(args.ctx_only_conj):
        conj_cat_lut = torch.tensor(
            [
                True, False, True, True, False, False, False, False, True, False,
                True, False, True, True, False, False, False, False, True, False,
            ],
            dtype=torch.bool, device=device,
        )
    else:
        conj_cat_lut = torch.tensor(
            [
                True, False, True, True, False, False, True, True, True, True,
                True, False, True, True, False, False, True, True, True, True,
            ],
            dtype=torch.bool, device=device,
        )
    return w_dead_lut, w_ctx_lut, w_src_lut, w_synth_lut, w_copy_lut, mtp_cat_lut, conj_cat_lut


def _compute_aux_schedules(args, t_frac: float, anneal_min: float, has_conj_vocab: bool, use_mtp: bool):
    anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
    anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
    if t_frac <= args.anneal_start:
        af_dead = 1.0
        af_src = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
        af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
        af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

    p_cal = min(1.0, max(0.0, (t_frac - args.stage2_end) / 0.20))
    w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
    w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args

    if t_frac >= args.stage2_end:
        stg12_scale = 0.0
    elif t_frac <= args.stage1_end:
        stg12_scale = 1.0
    else:
        stg12_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)

    conj_end = float(args.conj_end) if bool(args.ctx_only_conj) else float(args.stage2_end)
    if t_frac >= conj_end:
        conj_scale = 0.0
    elif t_frac <= args.stage1_end:
        conj_scale = 1.0
    else:
        conj_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, conj_end - args.stage1_end)

    beta_conj_cur = (args.beta_conj_max * conj_scale) if has_conj_vocab else 0.0
    lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
    lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
    return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur


def _inkling_layer_windows(spec: dict) -> list:
    L = max(1, int(spec["layers"]))
    ls = max(0, min(int(spec["loop_start"]), L))
    le = max(ls, min(int(spec["loop_end"]), L))
    lp = max(1, int(spec["loop_passes"]))
    sw = int(spec["sliding_window"])
    fa_every = max(1, int(spec.get("full_attn_every", 6)))
    fa_off = int(spec.get("full_attn_offset", 3)) % fa_every
    phys = [sw if (i % fa_every != fa_off) else -1 for i in range(L)]
    return phys[:ls] + (phys[ls:le] * lp) + phys[le:]


def _build_inkling_cfg(spec: dict, vocab: int, bos_id: int, eos_id: int, seq_len: int) -> dict:
    L = int(spec["layers"])
    ar_blk = max(1, min(int(spec.get("attn_res_block", 3)), L))
    ls = int(spec.get("loop_start", 3))
    le = int(spec.get("loop_end", 9))
    if ls <= 0 or ls >= L or (ls % ar_blk != 0) or le <= ls or le > L or (le % ar_blk != 0):
        ar_blk = max(1, L // 4)
        ls = ar_blk
        le = min(L, 3 * ar_blk)
    hd = int(spec["head_dim"])
    dr = int(spec.get("d_rel", 16))
    return dict(
        IM.CONFIG,
        vocab=int(vocab),
        bos_id=int(bos_id),
        eos_id=int(eos_id),
        hidden=int(spec["hidden"]),
        inter=int(spec["mlp_dim"]),
        mlp_dim=int(spec["mlp_dim"]),
        layers=L,
        heads=int(spec["heads"]),
        kv_heads=int(spec["kv_heads"]),
        head_dim=hd,
        seq_len=int(seq_len),
        sliding_window_size=int(spec.get("sliding_window", 1024)),
        d_rel=dr,
        rel_extent=int(spec.get("rel_extent", 1024)),
        sconv_kernel_size=int(spec.get("sconv_kernel", 4)),
        loop_num_passes=max(1, int(spec.get("loop_passes", 1))),
        loop_start=ls,
        loop_end=le,
        n_layers_per_attn_res_block=ar_blk,
        full_attn_every=max(1, int(spec.get("full_attn_every", 6))),
        full_attn_offset=int(spec.get("full_attn_offset", 3)),
        ar_reset_boundary=bool(spec.get("ar_reset_boundary", False)),
        fourier_rel_near=int(spec.get("fourier_rel_near", 64)),
        fourier_rel_freqs=int(spec.get("fourier_rel_freqs", 32)),
        loop_gate_rank=max(1, int(spec.get("loop_gate_rank", 32))),
        qk_l2_clip_threshold=2.0 * math.sqrt(hd),
        rel_l2_clip_threshold=2.0 * math.sqrt(dr),
        checkpoint_loop=bool(spec.get("checkpoint_loop", False)),
        emb_sqrtD=bool(spec.get("emb_sqrtD", True)),
        use_smear=bool(spec.get("use_smear", True)),
        use_sublayer_scale=bool(spec.get("use_sublayer_scale", True)),
        attn_scale_init=float(spec.get("attn_scale_init", 2.0)),
        mlp_scale_init=float(spec.get("mlp_scale_init", 0.5)),
        use_pack_gemm=bool(spec.get("use_pack_gemm", True)),
        use_holo_dual=bool(spec.get("use_holo_dual", True)),
        use_msar12=bool(spec.get("use_msar12", False)),
        use_blexmixv=bool(spec.get("use_blexmixv", False)),
        blexmixv_gate_dim=int(spec.get("blexmixv_gate_dim", 32)),
        use_full_xsa=bool(spec.get("use_full_xsa", False)),
        head_bias=bool(spec.get("use_head_bias", True)),
        disp_mode=str(spec.get("disp_mode", "pos_excess")),
    )


def _sync_wall_elapsed(t0_member: float, device: torch.device, use_ddp: bool) -> float:
    el = time.perf_counter() - t0_member
    if use_ddp and dist.is_initialized():
        t = torch.tensor([el], dtype=torch.float64, device=device)
        dist.broadcast(t, src=0)
        return float(t.item())
    return float(el)


def _cleanup_gpu_state(device: torch.device):
    gc.collect()
    if hasattr(torch, "_dynamo"):
        try:
            torch._dynamo.reset()
        except Exception:
            pass
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def train_inkling_wide12_member(
    *,
    member_idx: int,
    spec: dict,
    args,
    ctok: MM.CopyTikTok,
    tagger,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    p_inc: np.ndarray,
    repo_ids: np.ndarray,
    shard_of: np.ndarray,
    eff_shards: int,
    sess_hashes: np.ndarray,
    train_excl_set: set,
    hold_repos_set: set,
    train_res1_repos_set: set,
    oh_sys_block: str,
    val_eval_docs: list,
    seen_eval_docs: list,
    base_stages: list,
    w_reply: float,
    w_tc_shell: float,
    anneal_min: float,
    surf_rows_all: torch.Tensor,
    tag_extra_fn,
    extra_dirs: list,
    extra_disc: dict | None = None,
    n_members: int = 1,
    member_budget_s: float,
    member_max_steps: int,
    out_subdir: str,
    rank: int,
    world: int,
    device: torch.device,
    clock_mod,
) -> tuple[dict, dict]:
    """Train a Pure-Static `Wide-12L x D=1536` Inkling 2 Mini member (H100-verified `0.137631` 60m recipe)."""
    use_ddp = world > 1 and dist.is_initialized()
    smoke_small = int(member_max_steps) > 0 and int(member_max_steps) <= 12
    m_seed = int(spec["seed"])
    T_final = int(args.seq_len)

    # N2 Crash Guard: Verify fused Inkling Triton/FA3 kernels loaded cleanly on CUDA!
    if device.type == "cuda":
        assert IM._HAS_TRITON and IM.inkling_split_band_attn is not None, (
            "N2 Guard: inkling_split_band_attn Triton/FA3 kernel failed to import on CUDA!"
        )
        assert IM._fused_block_attn_res is not None, (
            "N2 Guard: inkling_attnres fused kernel failed to import on CUDA!"
        )
        assert IM.inkling_attn_fourier is not None, (
            "N2 Guard: inkling_attn_fourier kernel failed to import on CUDA!"
        )

    m_layer_windows = _inkling_layer_windows(spec)
    resampler = DS.GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=m_seed + 777)

    def pack_fn(T_stage: int, ep: int):
        cw = min(int(args.ctx_warmup), T_stage // 4)
        return DS.pack_epoch_sharded_bins(
            offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
            one_win_per_sess=bool(args.one_win_per_sess),
            ctx_warmup=cw,
            epoch=ep,
            layer_windows=m_layer_windows,
        )

    stages = list(base_stages)
    epoch_cache = {}
    for (T_s, _, _) in stages:
        if (T_s, 0) not in epoch_cache:
            epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

    m_max_local_toks = max((B_s // max(1, world)) * T_s for (T_s, B_s, _) in stages)
    mcfg = _build_inkling_cfg(spec, ctok.vocab_size, ctok.bos_id, ctok.eos_id, T_final)
    model = IM.Inkling2Mini(mcfg).to(device)
    model.reset_parameters(m_seed)

    if bool(args.use_in_surface) and surf_rows_all is not None:
        model.surface_rows = surf_rows_all.clone()
        LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
    if bool(args.use_surf_head) and surf_rows_all is not None:
        model.head_surface_rows = surf_rows_all.clone()
        LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)

    # Non-Decayed ArgsOnly-LSE0 HeadMarginal + Repo-Dispersion Clamp (`sr-06/exp05` Group B upgrades)
    use_head_bias = bool(spec.get("use_head_bias", True))
    disp_mode = str(spec.get("disp_mode", "pos_excess"))
    if use_head_bias and disp_mode in ("pos_excess", "full_center"):
        g_disp, _ = DSIR.compute_repo_disp_gate(
            toks, offs, repo_ids, train_excl_set, ctok.vocab_size,
            rank=rank, world=world, device=device, use_ddp=use_ddp,
            d0=float(args.disp_d0), kappa=float(args.disp_kappa),
        )
        model.disp_gate = g_disp
        model.disp_mode = disp_mode
    if use_head_bias and bool(spec.get("use_head_marginal", True)):
        hp_f32, _ = DSIR.compute_args_marginal_prior(
            toks, cats_mmap, offs, train_excl_set, ctok.vocab_size,
            rank=rank, world=world, device=device, use_ddp=use_ddp,
            mass_per_tok=float(args.head_marginal_mpt),
            uniform_eps=float(args.head_marginal_eps),
            repo_ids=repo_ids,
            repo_sqrt=False,
        )
        model.head_prior = hp_f32

    if not bool(args.smem_ce) and device.type == "cuda":
        CK_INK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
    smem_ok = CK_INK.verify_dense_bf16_ce(ctok.vocab_size, int(spec["hidden"]), device) if bool(args.smem_ce) else False

    use_compile = bool(args.compile) and (device.type == "cuda")
    if use_compile:
        IM.compile_blocks()
        OZ_INK.compile_optim_helpers()

    opt = OZ_INK.ShardedInklingMuonH(
        model,
        rank=rank,
        world=world,
        horizon_b2=bool(args.horizon_b2),
        mom_warm_steps=200,
        head_row_eq=float(args.head_row_eq),
        head_bias_lr_scale=float(args.head_bias_lr_scale),
        head_bias_wd=float(args.head_bias_wd),
        wd_emb=float(args.wd_emb),
        fast_adam_lr_scale=float(spec.get("fast_adam_lr_scale", 2.0)),
    )
    if use_compile:
        try:
            opt.warmup_compiled_helpers()
        except Exception as comp_e:
            if "Compiler" in repr(comp_e):
                if rank == 0:
                    print(f"[m{member_idx} inkling warn] Inductor unavailable ({comp_e}); eager+Triton fallback", flush=True)
                IM._SLIDE_PRE = IM._sliding_attn_pre
                IM._FULL_PRE = IM._full_attn_pre
                IM._ATTN_POST = IM._attn_out_and_sconv
                IM._MLP_POST = IM._mlp_and_sconv
                IM._MSG_GATE = IM._msg_gate_fn
                OZ_INK._muon_shard_c_row = OZ_INK._muon_shard_step_row
                OZ_INK._muon_shard_c_col = OZ_INK._muon_shard_step_col
                OZ_INK._adamh_sh1_c = OZ_INK._adamh_sharded_part1
                OZ_INK._adamh_sh2_c = OZ_INK._adamh_sharded_part2
            else:
                raise

    # Training-only Detached-Head TF-MTP-{2,3}
    use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
    mtp_cap = min(int(args.mtp_cap), m_max_local_toks)
    if use_mtp:
        mtp_mod = DS.ToolCallMTPAdapter(int(spec["hidden"]), eps=mcfg["eps"]).to(device)
        mtp_mod.init_weights(m_seed)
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
                fused=torch.cuda.is_available(),
            )

        mtp_opt = _make_mtp_opt()
        mtp_ws = CK_INK.DenseBF16CEWorkspace(
            chunk=mtp_cap, vocab=ctok.vocab_size, hidden=int(spec["hidden"]), device=device, world=1, alloc_wgrad=False
        )
        mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
    else:
        mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
        mtp_params = []

    w_dead_lut, w_ctx_lut, w_src_lut, w_synth_lut, w_copy_lut, mtp_cat_lut, conj_cat_lut = _build_20cat_luts(
        args, w_reply, w_tc_shell, device
    )
    phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = (int(np.sum(tagger.phi_arr >= 0)) > 0) and (args.beta_conj_max > 0.0)

    ce_chunk_eff = min(int(args.ce_chunk), m_max_local_toks)
    ce_ws = CK_INK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=int(spec["hidden"]), device=device, world=world,
        surf_rows=(model.head_surface_rows if bool(args.use_surf_head) else None),
    )
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]

    lr_mult = float(spec.get("lr_mult", args.lr_mult))
    base_scale = (512.0 / float(spec["hidden"])) ** 0.5 * lr_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    head_works = []
    head_dropout = float(spec.get("head_dropout", args.head_dropout))
    pema_gamma = float(spec.get("pema_gamma", args.ink_pema_gamma))

    def run_step(
        batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
        t_frac_cur: float = 0.0, batch_mult: float = 1.0,
        do_swa_snap: bool = False, do_pema_snap: bool = False,
    ):
        ids, cu, mx, _pos_ids, _doc_keep, tgt, cat_tgt, valid, pw = batch_tuple
        vf = valid.to(torch.float32)
        cat_idx = cat_tgt.long()
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = _compute_aux_schedules(
            args, t_frac_cur, anneal_min, has_conj_vocab, use_mtp
        )
        w_lut_cur = (
            af_dead * w_dead_lut
            + af_cur * w_ctx_lut
            + af_src * w_src_lut
            + w6_cur * w_synth_lut
            + w7_cur * w_copy_lut
        )
        w_tot = w_lut_cur.index_select(0, cat_idx) * vf * pw
        a_mask = (
            (cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)
            | (cat_tgt == 16) | (cat_tgt == 17) | (cat_tgt == 19)
        ).to(torch.float32) * vf

        if beta_conj_cur > 0.0:
            raw_phi = phi_lut_gpu.index_select(0, tgt)
            use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
            conj_tgt = torch.where(use_conj, raw_phi, -1)
        else:
            conj_tgt = None

        mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)
        idx2 = idx3 = w2_sel = w3_sel = None
        w2_sum = torch.zeros((), dtype=torch.float32, device=device)
        w3_sum = torch.zeros((), dtype=torch.float32, device=device)
        if mtp_active:
            N_loc = valid.shape[0]
            if lam2_cur > 0.0 and N_loc >= 2:
                valid2 = valid[:-1] & valid[1:]
                vf2 = valid2.to(torch.float32)
                w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * vf2 * pw[1:]
                k2 = min(mtp_cap, N_loc - 1)
                if bool(args.unbiased_mtp):
                    idx2 = torch.topk(w2_cand + 1e-4 * torch.rand_like(w2_cand) * vf2, k=k2, largest=True, sorted=False).indices
                    w2_sel = w2_cand.index_select(0, idx2)
                else:
                    w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                w2_sum = w2_sel.sum()
            if lam3_cur > 0.0 and N_loc >= 3:
                valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                vf3 = valid3.to(torch.float32)
                w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * vf3 * pw[2:]
                k3 = min(mtp_cap, N_loc - 2)
                if bool(args.unbiased_mtp):
                    idx3 = torch.topk(w3_cand + 1e-4 * torch.rand_like(w3_cand) * vf3, k=k3, largest=True, sorted=False).indices
                    w3_sel = w3_cand.index_select(0, idx3)
                else:
                    w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                w3_sum = w3_sel.sum()

        w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
        w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

        opt.zero_grads()
        if mtp_flat_buf is not None:
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
        head_works.clear()

        h = model.hidden(ids, cu, mx)
        h_ce = (
            F.dropout(h, p=head_dropout, training=True)
            if (head_dropout > 0.0 and lr_cur > 0.0 and t_frac_cur < 0.90)
            else h
        )
        eff_bias = model.effective_bias()
        loss_main = CK_INK.FusedDenseBF16CE.apply(
            h_ce, opt.head_act, tgt, w_tot, a_mask,
            w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
            conj_tgt, beta_conj_cur, True, eff_bias,
            False, True,
        )
        total_loss = loss_main
        if mtp_active:
            W_det = opt.head_act.detach()
            bias_det = eff_bias.detach() if eff_bias is not None else None
            emb_raw = model.embed.weight.detach()
            emb_det = (
                LEX.compose_vocab(emb_raw, model.surface_rows)
                if (model.surface_rows is not None and model.surface_rows.numel() > 0)
                else emb_raw
            )
            if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                m2 = idx2.numel()
                h2_in = h.index_select(0, idx2)
                e1_2 = emb_det.index_select(0, tgt.index_select(0, idx2))
                z2 = mtp_mod.head2(h2_in, e1_2)
                tgt2 = tgt.index_select(0, idx2 + 1)
                loss2 = CK_INK.FusedDenseBF16CE.apply(
                    z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                    w_stats[1], None, 8.0, mtp_ws, None, None, None,
                    None, 0.0, False, bias_det,
                )
                total_loss = total_loss + lam2_cur * loss2
            if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                m3 = idx3.numel()
                h3_in = h.index_select(0, idx3)
                e1_3 = emb_det.index_select(0, tgt.index_select(0, idx3))
                e2_3 = emb_det.index_select(0, tgt.index_select(0, idx3 + 1))
                z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                tgt3 = tgt.index_select(0, idx3 + 2)
                loss3 = CK_INK.FusedDenseBF16CE.apply(
                    z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                    w_stats[2], None, 8.0, mtp_ws, None, None, None,
                    None, 0.0, False, bias_det,
                )
                total_loss = total_loss + lam3_cur * loss3

        total_loss.backward()

        mtp_work = None
        if mtp_active and use_ddp:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        st = opt.step(
            lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
        )
        if bool(args.swa_enable) and do_swa_snap and lr_cur > 0.0:
            opt.swa_update()
        if bool(args.pema_enable) and do_pema_snap and lr_cur > 0.0:
            p_t0 = float(args.pema_start)
            t_pema = max(1e-3, (t_frac_cur - p_t0) / max(1e-6, 1.0 - p_t0)) if (not smoke_small) else max(1e-3, t_frac_cur)
            opt.pema_update(t_pema, gamma=pema_gamma)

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

        return loss_main.detach(), st

    # Pre-loop warmup step (compile Inductor/Triton graphs cleanly, then reset weights & optimizer)
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None

    extra_base_p = float(spec.get("extra_mix_prob", args.extra_mix_prob))
    extra_r0 = float(spec.get("extra_ramp_start", args.extra_ramp_start))
    extra_r1 = float(spec.get("extra_ramp_end", args.extra_ramp_end))
    t_frac_box = [0.0]

    extra_buf = None
    extra_stopped = False
    if extra_dirs and extra_base_p > 0.0 and (not smoke_small):
        extra_buf = ExtraDocStreamBuffer(
            data_root=DS.resolve_train_dir(args.data),
            rel_dirs=extra_dirs,
            tok=ctok,
            tag_fn=tag_extra_fn,
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            rank=rank,
            world=world,
            hold_repos=hold_repos_set,
            train_res1_repos=train_res1_repos_set,
            oh_sys_block=oh_sys_block,
            py_stride=int(args.extra_py_stride),
            role_gate=bool(args.extra_role_gate),
            max_queue=48,
            seed=m_seed + 31337,
            discovered_info=extra_disc,
            member_idx=member_idx,
            n_members=n_members,
        )

    def extra_prob_fn():
        return extra_mix_prob_schedule(t_frac_box[0], extra_base_p, extra_r0, extra_r1)

    def make_loader(st_idx: int, start_ep: int = 0, start_frac: float = 0.0):
        T_s, B_s, _ = stages[st_idx]
        return DS.StageLoader(
            toks, cats_mmap, T_s, B_s, rank, world, m_seed + 997 * st_idx,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=start_ep, start_frac=start_frac,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            prefix_ramp=bool(args.prefix_ramp), ramp_min=float(args.ramp_min), ctx_warmup=int(args.ctx_warmup),
            extra_buf=extra_buf, extra_prob_fn=extra_prob_fn,
        )

    cur_stage_idx = 0
    cur_T, cur_B, _ = stages[0]
    loader = make_loader(0, 0, 0.0)
    warm_batch = loader.next(device)
    if device.type == "cuda":
        # Warm up Inductor + Triton kernels with lr=0 (never swallows exceptions: N1)
        run_step(warm_batch, 0.0, 0.0, 1.0, 0.0, t_frac_cur=0.0, batch_mult=1.0)
        torch.cuda.synchronize()
        model.load_state_dict(init_sd, strict=True)
        opt.reset_from_model()
        if use_mtp and init_mtp_sd is not None:
            mtp_mod.load_state_dict(init_mtp_sd, strict=True)
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
    del init_sd, init_mtp_sd

    if use_ddp:
        dist.barrier()

    # Reserve tail budget for finalization / SWA / PEMA eval + save
    reserve_s = 0.0 if smoke_small else min(95.0, max(25.0, 0.025 * member_budget_s))
    step_budget_s = max(10.0, float(member_budget_s) - reserve_s)
    pema_start_eff = max(float(args.pema_start), float(extra_r1) + 0.01) if extra_buf is not None else float(args.pema_start)
    swa_start_eff = max(float(args.swa_start), pema_start_eff + 0.04)

    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(
            f"[m{member_idx} inkling_wide12] {mcfg['layers']}LxD{mcfg['hidden']}xM{mcfg['inter']} "
            f"params={n_params/1e6:.2f}M smem_ce={smem_ok} holo={mcfg['use_holo_dual']} "
            f"prefix_ramp={bool(args.prefix_ramp)} extra_dirs={len(extra_dirs)} "
            f"budget={member_budget_s:.1f}s (step_budget={step_budget_s:.1f}s) max_steps={member_max_steps}",
            flush=True,
        )

    t0_member = time.perf_counter()
    step = 0
    stage_steps = 0
    total_tokens = 0
    avg_dt = 0.5
    last_sync_step = 0
    last_sync_tot = 0.0
    milestone_steps = set()
    if str(args.eval_milestones).strip() and (not smoke_small):
        for s_ms in str(args.eval_milestones).split(","):
            s_ms = s_ms.strip()
            if s_ms.isdigit() and int(s_ms) > 0:
                milestone_steps.add(int(s_ms))
    milestone_log = []
    first_batch = warm_batch
    cur_batch_mult = float(cur_B * cur_T) / float(max(1, stages[0][1] * stages[0][0]))
    clock_exhausted = False

    try:
        while True:
            step += 1
            stage_steps += 1
            total_tokens += cur_B * cur_T
            batch_cur = first_batch if step == 1 else loader.next(device)
            if step == 1:
                first_batch = None

            if member_max_steps > 0:
                t_frac_sched = (step - 0.5) / float(max(1, member_max_steps))
                est_tot = _sync_wall_elapsed(t0_member, device, use_ddp)
            else:
                if step == 1 or (step - last_sync_step) >= 10:
                    last_sync_tot = _sync_wall_elapsed(t0_member, device, use_ddp)
                    if step > 1:
                        avg_dt = 0.7 * avg_dt + 0.3 * max(1e-3, (last_sync_tot - 0.0) / float(step - 1))
                    last_sync_step = step - 1
                est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_tot / max(1.0, step_budget_s))

            t_frac_box[0] = t_frac_sched
            if extra_buf is not None and (not extra_stopped) and t_frac_sched >= extra_r1:
                extra_buf.stop()
                extra_stopped = True

            # Stage transition check (strictly synchronized via t_frac_sched)
            next_st = cur_stage_idx
            while (next_st + 1 < len(stages)) and (t_frac_sched >= float(stages[next_st][2])):
                next_st += 1
            if next_st != cur_stage_idx:
                cur_ep, cur_frac = loader.cursor_state(stage_steps)
                loader.stop()
                cur_stage_idx = next_st
                cur_T, cur_B, _ = stages[cur_stage_idx]
                cur_batch_mult = float(cur_B * cur_T) / float(max(1, stages[0][1] * stages[0][0]))
                stage_steps = 1
                loader = make_loader(cur_stage_idx, cur_ep, cur_frac)
                batch_cur = loader.next(device)
                if rank == 0:
                    print(f"[m{member_idx} inkling] stage -> S{cur_stage_idx+1} T={cur_T} B={cur_B} t_frac={t_frac_sched:.3f}", flush=True)

            lr_cur, af_cur, mom_cd_cur = DS.clock_wsd_schedule(
                step=step,
                t_frac=t_frac_sched,
                peak_lr=peak_lr,
                warmup_steps=args.warmup_steps,
                wsd_decay=args.wsd_decay,
                min_lr_frac=args.min_lr_frac,
                anneal_start=args.anneal_start,
                anneal_min=anneal_min,
                mom_cooldown=bool(args.mom_cooldown),
                batch_mult=cur_batch_mult,
                stage_steps=stage_steps,
                crit_batch_exp=args.crit_batch_exp,
                sde_ramp_steps=args.sde_ramp_steps,
            )
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))

            do_swa_snap = bool(args.swa_enable) and (
                (smoke_small and step >= 2)
                or ((not smoke_small) and t_frac_sched >= swa_start_eff and (step % max(1, int(args.ink_swa_every)) == 0))
            )
            do_pema_snap = bool(args.pema_enable) and (
                (smoke_small and step >= 2)
                or ((not smoke_small) and t_frac_sched >= pema_start_eff and (step % max(1, int(args.ink_pema_every)) == 0))
            )

            if clock_mod is not None:
                clock_mod.start()
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult,
                do_swa_snap=do_swa_snap, do_pema_snap=do_pema_snap,
            )
            clock_go = clock_mod.stop() if clock_mod is not None else True
            if not clock_go:
                clock_exhausted = True

            if rank == 0 and (step == 1 or step % max(1, int(args.log_every)) == 0):
                dt_now = time.perf_counter() - t0_member
                a_nll = float(args_stats_out[0].item())
                a_cnt = max(1.0, float(args_stats_out[1].item()))
                print(
                    f"[m{member_idx} ink] step={step} t={dt_now:.1f}s tf={t_frac_sched:.3f} "
                    f"loss={float(loss.item()):.4f} args_nll={a_nll/a_cnt:.4f} lr={lr_cur:.5f} "
                    f"toks={total_tokens/1e6:.1f}M p_ex={extra_prob_fn():.2f}",
                    flush=True,
                )

            should_finalize = (
                (not clock_go)
                or (member_max_steps > 0 and step >= member_max_steps)
                or (member_max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
            )
            if (step in milestone_steps) and (not should_finalize) and (val_eval_docs or seen_eval_docs):
                seen_bpb, seen_b = DS.eval_docs_tool_args_bpb(
                    model, ctok, toks, cats_mmap, offs, seen_eval_docs, rank, world, head_weight=opt.head_act
                )
                unseen_bpb, unseen_b = DS.eval_docs_tool_args_bpb(
                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, head_weight=opt.head_act
                )
                rec = {
                    "member": member_idx, "arch": "inkling_wide12", "step": int(step),
                    "tokens": int(total_tokens),
                    "seen_train_bpb": round(seen_bpb, 6),
                    "unseen_val_bpb": round(unseen_bpb, 6),
                    "mem_gap_bpb": round(unseen_bpb - seen_bpb, 6),
                    "seen_bytes": int(seen_b), "unseen_bytes": int(unseen_b),
                }
                milestone_log.append(rec)
                if rank == 0:
                    print(f"[milestone] {rec}", flush=True)

            if should_finalize:
                break

        # Finalize: sync FP32 live weights + OOS-validated SWA / PEMA chord selection
        model.eval()
        if bool(args.swa_enable) and opt.swa_count == 0 and lr_cur > 0.0:
            opt.swa_update()
        if bool(args.pema_enable) and opt.pema_count == 0 and lr_cur > 0.0:
            opt.pema_update(1.0, gamma=pema_gamma)
        opt.sync_fp32_to_model()

        bpb_live, val_b = DS.eval_docs_tool_args_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
        cand_scores = {"live": round(bpb_live, 6)}
        best_cand = "live"
        best_bpb = bpb_live
        best_mode = None
        best_alpha = 0.0
        live_bak = None

        if val_b > 0 and len(val_eval_docs) > 0:
            alphas = (0.5, 1.0) if smoke_small else (0.5, 0.75, 1.0)
            if bool(args.swa_enable) and opt.swa_count >= 1:
                for a_try in alphas:
                    live_bak = opt.sync_swa_to_model(alpha=a_try, live_adam_backup=live_bak)
                    bpb_a, _ = DS.eval_docs_tool_args_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
                    cand_scores[f"swa_{a_try}"] = round(bpb_a, 6)
                    if bpb_a < best_bpb - 1e-5:
                        best_bpb, best_cand, best_mode, best_alpha = bpb_a, f"swa_{a_try}", "swa", a_try
            if bool(args.pema_enable) and opt.pema_count >= 1:
                for a_try in alphas:
                    live_bak = opt.sync_avg_to_model(mode="pema", alpha=a_try, live_adam_backup=live_bak)
                    bpb_a, _ = DS.eval_docs_tool_args_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
                    cand_scores[f"pema_{a_try}"] = round(bpb_a, 6)
                    if bpb_a < best_bpb - 1e-5:
                        best_bpb, best_cand, best_mode, best_alpha = bpb_a, f"pema_{a_try}", "pema", a_try

            if best_mode == "swa":
                opt.sync_swa_to_model(alpha=best_alpha, live_adam_backup=live_bak)
            elif best_mode == "pema":
                opt.sync_avg_to_model(mode="pema", alpha=best_alpha, live_adam_backup=live_bak)
            elif live_bak is not None:
                opt.restore_live_model(live_bak)

        seen_final_bpb, _ = DS.eval_docs_tool_args_bpb(model, ctok, toks, cats_mmap, offs, seen_eval_docs, rank, world)
        opt.swa_free()

        if rank == 0:
            os.makedirs(out_subdir, exist_ok=True)
            sd_save = {k: v.detach().to(torch.float32).cpu() for k, v in model.state_dict().items()}
            # Fold persistent=False DualSurface + HeadMarginal + Repo-Dispersion Clamp exactly into saved weights
            if getattr(model, "surface_rows", None) is not None and model.surface_rows.numel() > 0:
                sd_save["embed.weight"] = LEX.compose_vocab(
                    model.embed.weight.detach(), model.surface_rows
                ).to(torch.float32).cpu()
            if getattr(model, "head_surface_rows", None) is not None and model.head_surface_rows.numel() > 0:
                sd_save["lm_head.weight"] = LEX.compose_vocab(
                    model.lm_head.weight.detach(), model.head_surface_rows
                ).to(torch.float32).cpu()
            eb_save = model.effective_bias() if hasattr(model, "effective_bias") else None
            if eb_save is not None:
                sd_save["lm_head.bias"] = eb_save.detach().to(torch.float32).cpu()
                mcfg = dict(mcfg)
                mcfg["head_bias"] = True
            torch.save(sd_save, os.path.join(out_subdir, "model.pt"))
            with open(os.path.join(out_subdir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model": mcfg, "arch": "inkling_wide12"}, f, indent=2)
            del sd_save

        wall_s = time.perf_counter() - t0_member
        summary = {
            "member": member_idx,
            "arch": "inkling_wide12",
            "params_m": round(n_params / 1e6, 2),
            "steps": int(step),
            "tokens": int(total_tokens),
            "wall_s": round(wall_s, 2),
            "selected": best_cand,
            "val_bpb": round(best_bpb, 6),
            "seen_bpb": round(seen_final_bpb, 6),
            "mem_gap_bpb": round(best_bpb - seen_final_bpb, 6),
            "candidates": cand_scores,
            "milestones": milestone_log,
            "extra_dirs": list(extra_dirs),
            "prefix_ramp": bool(args.prefix_ramp),
            "clock_exhausted": bool(clock_exhausted),
        }
        if rank == 0:
            print(f"[m{member_idx} inkling DONE] {summary}", flush=True)
        return mcfg, summary
    finally:
        loader.stop()
        if extra_buf is not None and (not extra_stopped):
            extra_buf.stop()
        del opt, model, ce_ws
        if mtp_mod is not None:
            del mtp_mod, mtp_opt, mtp_ws, mtp_flat_buf, mtp_flat_views
        _cleanup_gpu_state(device)


def train_mhgau_softcap_member(
    *,
    member_idx: int,
    spec: dict,
    args,
    ctok: MM.CopyTikTok,
    tagger,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    p_inc: np.ndarray,
    repo_ids: np.ndarray,
    shard_of: np.ndarray,
    eff_shards: int,
    sess_hashes: np.ndarray,
    train_excl_set: set,
    hold_repos_set: set,
    train_res1_repos_set: set,
    oh_sys_block: str,
    val_eval_docs: list,
    seen_eval_docs: list,
    base_stages: list,
    w_reply: float,
    w_tc_shell: float,
    anneal_min: float,
    surf_rows_all: torch.Tensor,
    tag_extra_fn,
    extra_dirs: list,
    extra_disc: dict | None = None,
    n_members: int = 1,
    member_budget_s: float,
    member_max_steps: int,
    out_subdir: str,
    rank: int,
    world: int,
    device: torch.device,
    clock_mod,
) -> tuple[dict, dict]:
    """Train a Pure-Static `MHGAU` Softcap member (`Deep-24L` / `Wide-16L` / `Agile-16L`, `0.102574` 6h recipe)."""
    use_ddp = world > 1 and dist.is_initialized()
    smoke_small = int(member_max_steps) > 0 and int(member_max_steps) <= 12
    m_seed = int(spec["seed"])
    T_final = int(args.seq_len)

    # N2 Crash Guard: Verify SM90 Triton kernels loaded cleanly on CUDA!
    if device.type == "cuda":
        assert MM.TK.USE_TRITON_KERNELS, "N2 Guard: MHGAU Triton kernels unavailable on CUDA!"

    m_layers = int(spec["layers"])
    m_hidden = int(spec["hidden"])
    m_mlp_dim = int(spec["mlp_dim"])
    m_short_window = int(spec.get("short_window", 1024))
    win_str = str(spec.get("window_schedule", "1024,2048,4096,8192,2048,-1"))
    m_win_sched = [int(x.strip()) for x in win_str.split(",") if x.strip()] if win_str else None
    m_layer_windows = []
    for l_i in range(m_layers):
        if m_win_sched:
            w_raw = int(m_win_sched[l_i % len(m_win_sched)])
            m_layer_windows.append(-1 if (w_raw < 0 or l_i == m_layers - 1) else w_raw)
        else:
            pat = str(args.window_pattern).upper()
            is_long = (pat[l_i % len(pat)] == "L") or (l_i == m_layers - 1)
            m_layer_windows.append(-1 if is_long else m_short_window)

    resampler = DS.GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=m_seed + 777)

    def pack_fn(T_stage: int, ep: int):
        cw = min(int(args.ctx_warmup), T_stage // 4)
        return DS.pack_epoch_sharded_bins(
            offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
            one_win_per_sess=bool(args.one_win_per_sess),
            ctx_warmup=cw,
            epoch=ep,
            layer_windows=m_layer_windows,
        )

    stages = list(base_stages)
    epoch_cache = {}
    for (T_s, _, _) in stages:
        if (T_s, 0) not in epoch_cache:
            epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

    m_max_local_toks = max((B_s // max(1, world)) * T_s for (T_s, B_s, _) in stages)
    eot_id_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
    holo_gammas = [float(x.strip()) for x in str(args.holo_gammas).split(",") if x.strip()]
    use_softcap = bool(args.logit_softcap)
    z_loss_w = float(args.z_loss)

    mcfg = dict(
        MM.CONFIG,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        eot_id=eot_id,
        layers=m_layers,
        hidden=m_hidden,
        mlp_dim=m_mlp_dim,
        heads=int(spec.get("heads", args.mhgau_heads)),
        kv_heads=int(spec.get("kv_heads", args.mhgau_kv_heads)),
        gate_groups=int(spec.get("gate_groups", args.mhgau_gate_groups)),
        head_dim=int(spec.get("head_dim", args.mhgau_head_dim)),
        rope_dim=int(spec.get("rope_dim", args.mhgau_rope_dim)),
        seq_len=T_final,
        short_window=m_short_window,
        window_pattern=str(args.window_pattern),
        window_schedule=m_win_sched,
        rope_theta=float(args.rope_theta),
        unet_skips=True,
        global_shift_nope=True,
        diag_beta_low=0.05,
        diag_beta_high=0.80,
        use_ctw_isocopy=True,
        use_holo=True,
        use_lexmix_v=True,
        use_ssmax=False,
        use_attn_sink=False,
        use_recency=True,
        use_lexsym_init=True,
        s_iso_init=0.25,
        ctw0_diag_init=0.5,
        ctw0_bias_init=-2.0,
        holo_gammas=holo_gammas,
        atom_init=0.25,
        logit_softcap=use_softcap,
    )
    model = MM.MHGAU(mcfg).to(device)
    model.reset_parameters(m_seed)
    if bool(args.use_in_surface) and surf_rows_all is not None:
        model.surface_rows = surf_rows_all.clone()
        LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
    if bool(args.use_surf_head) and surf_rows_all is not None:
        model.head_surface_rows = surf_rows_all.clone()
        LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)

    if not bool(args.smem_ce) and device.type == "cuda":
        CK_MHG._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size, 1 if use_softcap else 0)] = None
    smem_ok = (
        CK_MHG.verify_dense_bf16_ce(ctok.vocab_size, m_hidden, device, use_softcap=use_softcap, z_loss_weight=z_loss_w)
        if bool(args.smem_ce)
        else False
    )

    use_compile = bool(args.compile) and (device.type == "cuda")
    if use_compile:
        MM.compile_blocks()
        OZ_MHG.compile_optim_helpers()

    opt = OZ_MHG.ShardedSplitMuonH(
        model,
        rank=rank,
        world=world,
        horizon_b2=bool(args.horizon_b2),
        mom_warm_steps=200,
        head_row_eq=float(args.head_row_eq),
    )
    if use_compile:
        try:
            opt.warmup_compiled_helpers()
        except Exception as comp_e:
            if "Compiler" in repr(comp_e):
                if rank == 0:
                    print(f"[m{member_idx} mhgau warn] Inductor unavailable ({comp_e}); eager+Triton fallback", flush=True)
            else:
                raise

    rope_cos, rope_sin = MM.rope_tables(T_final, int(mcfg["rope_dim"]), float(mcfg["rope_theta"]), device)

    use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
    mtp_cap = min(int(args.mtp_cap), m_max_local_toks)
    if use_mtp:
        mtp_mod = DS.ToolCallMTPAdapter(m_hidden, eps=mcfg["eps"]).to(device)
        mtp_mod.init_weights(m_seed)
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
                fused=torch.cuda.is_available(),
            )

        mtp_opt = _make_mtp_opt()
        mtp_ws = CK_MHG.DenseBF16CEWorkspace(
            chunk=mtp_cap, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=1, alloc_wgrad=False
        )
        mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
    else:
        mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
        mtp_params = []

    w_dead_lut, w_ctx_lut, w_src_lut, w_synth_lut, w_copy_lut, mtp_cat_lut, conj_cat_lut = _build_20cat_luts(
        args, w_reply, w_tc_shell, device
    )
    phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = (int(np.sum(tagger.phi_arr >= 0)) > 0) and (args.beta_conj_max > 0.0)

    ce_chunk_eff = min(int(args.ce_chunk), m_max_local_toks)
    ce_ws = CK_MHG.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=world,
        surf_rows=(model.head_surface_rows if bool(args.use_surf_head) else None),
    )
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]

    lr_mult = float(spec.get("lr_mult", args.lr_mult))
    depth_scale = (12.0 / max(12, m_layers)) ** 0.25
    base_scale = (512.0 / float(m_hidden)) ** 0.5 * depth_scale * lr_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    head_works = []
    use_direct_leaf = (device.type == "cuda") or (MM.TK._TRITON_CPU and MM.TK._HAS_TRITON)

    def run_step(
        batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
        t_frac_cur: float = 0.0, batch_mult: float = 1.0,
        do_swa_snap: bool = False, do_pema_snap: bool = False, pema_t_val: float = 1.0,
    ):
        ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid, pw = batch_tuple
        vf = valid.to(torch.float32)
        cat_idx = cat_tgt.long()
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = _compute_aux_schedules(
            args, t_frac_cur, anneal_min, has_conj_vocab, use_mtp
        )
        w_lut_cur = (
            af_dead * w_dead_lut
            + af_cur * w_ctx_lut
            + af_src * w_src_lut
            + w6_cur * w_synth_lut
            + w7_cur * w_copy_lut
        )
        w_tot = w_lut_cur.index_select(0, cat_idx) * vf * pw
        a_mask = (
            (cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)
            | (cat_tgt == 16) | (cat_tgt == 17) | (cat_tgt == 19)
        ).to(torch.float32) * vf

        if beta_conj_cur > 0.0:
            raw_phi = phi_lut_gpu.index_select(0, tgt)
            use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
            conj_tgt = torch.where(use_conj, raw_phi, -1)
        else:
            conj_tgt = None

        mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)
        idx2 = idx3 = w2_sel = w3_sel = None
        w2_sum = torch.zeros((), dtype=torch.float32, device=device)
        w3_sum = torch.zeros((), dtype=torch.float32, device=device)
        if mtp_active:
            N_loc = valid.shape[0]
            if lam2_cur > 0.0 and N_loc >= 2:
                valid2 = valid[:-1] & valid[1:]
                vf2 = valid2.to(torch.float32)
                w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * vf2 * pw[1:]
                k2 = min(mtp_cap, N_loc - 1)
                if bool(args.unbiased_mtp):
                    idx2 = torch.topk(w2_cand + 1e-4 * torch.rand_like(w2_cand) * vf2, k=k2, largest=True, sorted=False).indices
                    w2_sel = w2_cand.index_select(0, idx2)
                else:
                    w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                w2_sum = w2_sel.sum()
            if lam3_cur > 0.0 and N_loc >= 3:
                valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                vf3 = valid3.to(torch.float32)
                w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * vf3 * pw[2:]
                k3 = min(mtp_cap, N_loc - 2)
                if bool(args.unbiased_mtp):
                    idx3 = torch.topk(w3_cand + 1e-4 * torch.rand_like(w3_cand) * vf3, k=k3, largest=True, sorted=False).indices
                    w3_sel = w3_cand.index_select(0, idx3)
                else:
                    w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                w3_sum = w3_sel.sum()

        w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
        w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

        cos = rope_cos.index_select(0, pos_ids)
        sin = rope_sin.index_select(0, pos_ids)
        log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)

        opt.zero_grads()
        if mtp_flat_buf is not None:
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
        head_works.clear()

        if use_direct_leaf:
            h = model.hidden(
                ids, cos, sin, doc_keep, cu, mx,
                log_pos=log_pos, sink_local=sink_local,
                bf16_layer_views=opt.bf16_layer_views,
                w_ve_all_leaf=opt.w_ve_all_leaf,
            )
        else:
            h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)

        loss_main = CK_MHG.FusedDenseBF16CE.apply(
            h, opt.head_act, tgt, w_tot, a_mask,
            w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
            conj_tgt, beta_conj_cur, True,
            use_softcap, z_loss_w,
        )
        total_loss = loss_main
        if mtp_active:
            W_det = opt.head_act.detach()
            emb_raw = model.embed.weight.detach()
            emb_det = (
                LEX.compose_vocab(emb_raw, model.surface_rows)
                if (model.surface_rows is not None and model.surface_rows.numel() > 0)
                else emb_raw
            )
            if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                m2 = idx2.numel()
                h2_in = h.index_select(0, idx2)
                e1_2 = emb_det.index_select(0, tgt.index_select(0, idx2))
                z2 = mtp_mod.head2(h2_in, e1_2)
                tgt2 = tgt.index_select(0, idx2 + 1)
                loss2 = CK_MHG.FusedDenseBF16CE.apply(
                    z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                    w_stats[1], None, 8.0, mtp_ws, None, None, None,
                    None, 0.0, False, use_softcap, 0.0,
                )
                total_loss = total_loss + lam2_cur * loss2
            if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                m3 = idx3.numel()
                h3_in = h.index_select(0, idx3)
                e1_3 = emb_det.index_select(0, tgt.index_select(0, idx3))
                e2_3 = emb_det.index_select(0, tgt.index_select(0, idx3 + 1))
                z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                tgt3 = tgt.index_select(0, idx3 + 2)
                loss3 = CK_MHG.FusedDenseBF16CE.apply(
                    z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                    w_stats[2], None, 8.0, mtp_ws, None, None, None,
                    None, 0.0, False, use_softcap, 0.0,
                )
                total_loss = total_loss + lam3_cur * loss3

        total_loss.backward()

        mtp_work = None
        if mtp_active and use_ddp:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        st = opt.step(
            lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
        )
        if bool(args.swa_enable) and do_swa_snap and lr_cur > 0.0:
            opt.swa_update()
        if bool(args.pema_enable) and do_pema_snap and lr_cur > 0.0:
            opt.pema_update(pema_t_val)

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

        return loss_main.detach(), st

    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None

    extra_base_p = float(spec.get("extra_mix_prob", args.extra_mix_prob))
    extra_r0 = float(spec.get("extra_ramp_start", args.extra_ramp_start))
    extra_r1 = float(spec.get("extra_ramp_end", args.extra_ramp_end))
    t_frac_box = [0.0]

    extra_buf = None
    extra_stopped = False
    if extra_dirs and extra_base_p > 0.0 and (not smoke_small):
        extra_buf = ExtraDocStreamBuffer(
            data_root=DS.resolve_train_dir(args.data),
            rel_dirs=extra_dirs,
            tok=ctok,
            tag_fn=tag_extra_fn,
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            rank=rank,
            world=world,
            hold_repos=hold_repos_set,
            train_res1_repos=train_res1_repos_set,
            oh_sys_block=oh_sys_block,
            py_stride=int(args.extra_py_stride),
            role_gate=bool(args.extra_role_gate),
            max_queue=48,
            seed=m_seed + 31337,
            discovered_info=extra_disc,
            member_idx=member_idx,
            n_members=n_members,
        )

    def extra_prob_fn():
        return extra_mix_prob_schedule(t_frac_box[0], extra_base_p, extra_r0, extra_r1)

    def make_loader(st_idx: int, start_ep: int = 0, start_frac: float = 0.0):
        T_s, B_s, _ = stages[st_idx]
        return DS.StageLoader(
            toks, cats_mmap, T_s, B_s, rank, world, m_seed + 997 * st_idx,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=start_ep, start_frac=start_frac,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            prefix_ramp=bool(args.prefix_ramp), ramp_min=float(args.ramp_min), ctx_warmup=int(args.ctx_warmup),
            extra_buf=extra_buf, extra_prob_fn=extra_prob_fn,
        )

    cur_stage_idx = 0
    cur_T, cur_B, _ = stages[0]
    loader = make_loader(0, 0, 0.0)
    warm_batch = loader.next(device)
    if device.type == "cuda":
        run_step(warm_batch, 0.0, 0.0, 1.0, 0.0, t_frac_cur=0.0, batch_mult=1.0)
        torch.cuda.synchronize()
        model.load_state_dict(init_sd, strict=True)
        opt.reset_from_model()
        if use_mtp and init_mtp_sd is not None:
            mtp_mod.load_state_dict(init_mtp_sd, strict=True)
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
    del init_sd, init_mtp_sd

    if use_ddp:
        dist.barrier()

    reserve_s = 0.0 if smoke_small else min(95.0, max(25.0, 0.025 * member_budget_s))
    step_budget_s = max(10.0, float(member_budget_s) - reserve_s)
    pema_start_eff = max(float(args.pema_start), float(extra_r1) + 0.01) if extra_buf is not None else float(args.pema_start)
    swa_start_eff = max(float(args.swa_start), pema_start_eff + 0.04)

    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(
            f"[m{member_idx} mhgau_softcap] {m_layers}LxD{m_hidden}xM{m_mlp_dim} "
            f"params={n_params/1e6:.2f}M softcap={use_softcap} smem_ce={smem_ok} "
            f"prefix_ramp={bool(args.prefix_ramp)} extra_dirs={len(extra_dirs)} "
            f"budget={member_budget_s:.1f}s (step_budget={step_budget_s:.1f}s) max_steps={member_max_steps}",
            flush=True,
        )

    t0_member = time.perf_counter()
    step = 0
    stage_steps = 0
    total_tokens = 0
    pema_base_tokens = 0
    avg_dt = 0.5
    last_sync_step = 0
    last_sync_tot = 0.0
    milestone_steps = set()
    if str(args.eval_milestones).strip() and (not smoke_small):
        for s_ms in str(args.eval_milestones).split(","):
            s_ms = s_ms.strip()
            if s_ms.isdigit() and int(s_ms) > 0:
                milestone_steps.add(int(s_ms))
    milestone_log = []
    first_batch = warm_batch
    cur_batch_mult = float(cur_B * cur_T) / float(max(1, stages[0][1] * stages[0][0]))

    try:
        clock_exhausted = False
        while True:
            step += 1
            stage_steps += 1
            total_tokens += cur_B * cur_T
            batch_cur = first_batch if step == 1 else loader.next(device)
            if step == 1:
                first_batch = None

            if member_max_steps > 0:
                t_frac_sched = (step - 0.5) / float(max(1, member_max_steps))
                est_tot = _sync_wall_elapsed(t0_member, device, use_ddp)
            else:
                if step == 1 or (step - last_sync_step) >= 10:
                    last_sync_tot = _sync_wall_elapsed(t0_member, device, use_ddp)
                    if step > 1:
                        avg_dt = 0.7 * avg_dt + 0.3 * max(1e-3, last_sync_tot / float(step - 1))
                    last_sync_step = step - 1
                est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_tot / max(1.0, step_budget_s))

            t_frac_box[0] = t_frac_sched
            if extra_buf is not None and (not extra_stopped) and t_frac_sched >= extra_r1:
                extra_buf.stop()
                extra_stopped = True

            next_st = cur_stage_idx
            while (next_st + 1 < len(stages)) and (t_frac_sched >= float(stages[next_st][2])):
                next_st += 1
            if next_st != cur_stage_idx:
                cur_ep, cur_frac = loader.cursor_state(stage_steps)
                loader.stop()
                cur_stage_idx = next_st
                cur_T, cur_B, _ = stages[cur_stage_idx]
                cur_batch_mult = float(cur_B * cur_T) / float(max(1, stages[0][1] * stages[0][0]))
                stage_steps = 1
                loader = make_loader(cur_stage_idx, cur_ep, cur_frac)
                batch_cur = loader.next(device)
                if rank == 0:
                    print(f"[m{member_idx} mhgau] stage -> S{cur_stage_idx+1} T={cur_T} B={cur_B} t_frac={t_frac_sched:.3f}", flush=True)

            lr_cur, af_cur, mom_cd_cur = DS.clock_wsd_schedule(
                step=step,
                t_frac=t_frac_sched,
                peak_lr=peak_lr,
                warmup_steps=args.warmup_steps,
                wsd_decay=args.wsd_decay,
                min_lr_frac=args.min_lr_frac,
                anneal_start=args.anneal_start,
                anneal_min=anneal_min,
                mom_cooldown=bool(args.mom_cooldown),
                batch_mult=cur_batch_mult,
                stage_steps=stage_steps,
                crit_batch_exp=args.crit_batch_exp,
                sde_ramp_steps=args.sde_ramp_steps,
            )
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))

            if (not smoke_small) and (pema_base_tokens == 0) and (t_frac_sched >= pema_start_eff):
                pema_base_tokens = max(0, total_tokens - cur_B * cur_T)
            pema_t_rel = float(max(1, total_tokens - pema_base_tokens))

            do_swa_snap = bool(args.swa_enable) and (
                (smoke_small and step >= 2)
                or ((not smoke_small) and t_frac_sched >= swa_start_eff and (step % max(1, int(args.mhgau_swa_every)) == 0))
            )
            do_pema_snap = bool(args.pema_enable) and (
                (smoke_small and step >= 2)
                or ((not smoke_small) and t_frac_sched >= pema_start_eff and (step % max(1, int(args.mhgau_pema_every)) == 0))
            )

            if clock_mod is not None:
                clock_mod.start()
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult,
                do_swa_snap=do_swa_snap, do_pema_snap=do_pema_snap, pema_t_val=pema_t_rel,
            )
            clock_go = clock_mod.stop() if clock_mod is not None else True
            if not clock_go:
                clock_exhausted = True

            if rank == 0 and (step == 1 or step % max(1, int(args.log_every)) == 0):
                dt_now = time.perf_counter() - t0_member
                a_nll = float(args_stats_out[0].item())
                a_cnt = max(1.0, float(args_stats_out[1].item()))
                print(
                    f"[m{member_idx} mhg] step={step} t={dt_now:.1f}s tf={t_frac_sched:.3f} "
                    f"loss={float(loss.item()):.4f} args_nll={a_nll/a_cnt:.4f} lr={lr_cur:.5f} "
                    f"toks={total_tokens/1e6:.1f}M p_ex={extra_prob_fn():.2f}",
                    flush=True,
                )

            should_finalize = (
                (not clock_go)
                or (member_max_steps > 0 and step >= member_max_steps)
                or (member_max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
            )
            if (step in milestone_steps) and (not should_finalize) and (val_eval_docs or seen_eval_docs):
                lv_arg = opt.bf16_layer_views if use_direct_leaf else None
                ve_arg = opt.w_ve_all_leaf if use_direct_leaf else None
                seen_bpb, seen_b = DS.eval_docs_tool_args_bpb(
                    model, ctok, toks, cats_mmap, offs, seen_eval_docs, rank, world,
                    bf16_layer_views=lv_arg, w_ve_all_leaf=ve_arg, head_weight=opt.head_act,
                )
                unseen_bpb, unseen_b = DS.eval_docs_tool_args_bpb(
                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world,
                    bf16_layer_views=lv_arg, w_ve_all_leaf=ve_arg, head_weight=opt.head_act,
                )
                rec = {
                    "member": member_idx, "arch": "mhgau_softcap", "step": int(step),
                    "tokens": int(total_tokens),
                    "seen_train_bpb": round(seen_bpb, 6),
                    "unseen_val_bpb": round(unseen_bpb, 6),
                    "mem_gap_bpb": round(unseen_bpb - seen_bpb, 6),
                    "seen_bytes": int(seen_b), "unseen_bytes": int(unseen_b),
                }
                milestone_log.append(rec)
                if rank == 0:
                    print(f"[milestone] {rec}", flush=True)

            if should_finalize:
                break

        model.eval()
        if bool(args.swa_enable) and opt.swa_count == 0 and lr_cur > 0.0:
            opt.swa_update()
        if bool(args.pema_enable) and lr_cur > 0.0 and (smoke_small or t_frac_sched >= pema_start_eff):
            opt.pema_update(pema_t_rel)
        opt.sync_fp32_to_model()

        bpb_live, val_b = DS.eval_docs_tool_args_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
        cand_scores = {"live": round(bpb_live, 6)}
        best_cand = "live"
        best_bpb = bpb_live
        best_kind = None
        best_alpha = 0.0
        live_bak = None

        has_swa = bool(args.swa_enable) and (opt.swa_count >= 1)
        pema_names = [nm for nm in ("pema20", "pema15") if nm in opt._pema] if bool(args.pema_enable) else []
        if (has_swa or pema_names) and len(val_eval_docs) > 0 and val_b > 0:
            alphas = (0.5, 1.0) if smoke_small else (0.5, 0.75, 1.0)
            if has_swa:
                for a_try in alphas:
                    live_bak = opt.sync_swa_to_model(alpha=a_try, live_adam_backup=live_bak)
                    bpb_a, _ = DS.eval_docs_tool_args_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
                    cand_scores[f"swa_{a_try}"] = round(bpb_a, 6)
                    if bpb_a < best_bpb - 1e-5:
                        best_bpb, best_cand, best_kind, best_alpha = bpb_a, f"swa_{a_try}", "swa", a_try
            for nm in pema_names:
                for a_try in alphas:
                    live_bak = opt.sync_pema_to_model(nm, alpha=a_try, live_adam_backup=live_bak)
                    bpb_a, _ = DS.eval_docs_tool_args_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
                    cand_scores[f"{nm}_{a_try}"] = round(bpb_a, 6)
                    if bpb_a < best_bpb - 1e-5:
                        best_bpb, best_cand, best_kind, best_alpha = bpb_a, f"{nm}_{a_try}", nm, a_try

            if best_kind == "swa":
                opt.sync_swa_to_model(alpha=best_alpha, live_adam_backup=live_bak)
            elif best_kind in ("pema20", "pema15"):
                opt.sync_pema_to_model(best_kind, alpha=best_alpha, live_adam_backup=live_bak)
            elif live_bak is not None:
                opt.restore_live_model(live_bak)

        seen_final_bpb, _ = DS.eval_docs_tool_args_bpb(model, ctok, toks, cats_mmap, offs, seen_eval_docs, rank, world)
        opt.swa_free()
        opt.pema_free()

        if rank == 0:
            os.makedirs(out_subdir, exist_ok=True)
            sd_save = {k: v.detach().to(torch.float32).cpu() for k, v in model.state_dict().items()}
            # Fold persistent=False DualSurface maps exactly into saved embed & lm_head weights
            if getattr(model, "surface_rows", None) is not None and model.surface_rows.numel() > 0:
                sd_save["embed.weight"] = LEX.compose_vocab(
                    model.embed.weight.detach(), model.surface_rows
                ).to(torch.float32).cpu()
            if getattr(model, "head_surface_rows", None) is not None and model.head_surface_rows.numel() > 0:
                sd_save["lm_head.weight"] = LEX.compose_vocab(
                    model.lm_head.weight.detach(), model.head_surface_rows
                ).to(torch.float32).cpu()
            torch.save(sd_save, os.path.join(out_subdir, "model.pt"))
            with open(os.path.join(out_subdir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model": mcfg, "arch": "mhgau_softcap"}, f, indent=2)
            del sd_save

        wall_s = time.perf_counter() - t0_member
        summary = {
            "member": member_idx,
            "arch": "mhgau_softcap",
            "params_m": round(n_params / 1e6, 2),
            "steps": int(step),
            "tokens": int(total_tokens),
            "wall_s": round(wall_s, 2),
            "selected": best_cand,
            "val_bpb": round(best_bpb, 6),
            "seen_bpb": round(seen_final_bpb, 6),
            "mem_gap_bpb": round(best_bpb - seen_final_bpb, 6),
            "candidates": cand_scores,
            "milestones": milestone_log,
            "extra_dirs": list(extra_dirs),
            "prefix_ramp": bool(args.prefix_ramp),
            "clock_exhausted": bool(clock_exhausted),
        }
        if rank == 0:
            print(f"[m{member_idx} mhgau DONE] {summary}", flush=True)
        return mcfg, summary
    finally:
        loader.stop()
        if extra_buf is not None and (not extra_stopped):
            extra_buf.stop()
        del opt, model, ce_ws
        if mtp_mod is not None:
            del mtp_mod, mtp_opt, mtp_ws, mtp_flat_buf, mtp_flat_views
        _cleanup_gpu_state(device)
