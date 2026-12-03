"""Unified Cross-Family Member Trainer (`Inkling2Mini-Hydra` + `MHGAU`) for `exp09_k3_crossfam_6h`.

Trains a single member (`arch_family in {"inkling_hydra", "mhgau"}`) inside a shared DDP process group,
sharing Phase-0 retokenized arrays, `CopyTikTok`, `ExtraDSIRPool`, `Args-Bias LSE0` prior, `BurstClamp`
dispersion gate, and `DualSurface` LUT across all `K` members while giving every member an independent
`seed_delta`, independent `GoldenEpochResampler` stream, independent `ShardedInklingMuonH` + `TF-MTP-{2,3}`,
and exact wall-clock WSD + PEMA/SWA finalization.
"""
import copy
import gc
import math
import sys
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanotb import clock
import cuda_kernels as CK
import dsir_extra as DSIR
import lexical as LEX
import model as M
import optim_zero1 as OZ


def build_member_args(base_args, spec: dict):
    """Clone `base_args` and overlay per-member spec keys cleanly."""
    m = copy.deepcopy(base_args)
    for k, v in spec.items():
        if k in ("name", "time_frac", "seed_delta"):
            continue
        if k == "window_schedule" and isinstance(v, (list, tuple)):
            setattr(m, k, tuple(int(x) for x in v))
        else:
            setattr(m, k, v)
    m.arch_family = M.arch_family_of(spec)
    m.seed = int(base_args.seed) + int(spec.get("seed_delta", 0))
    return m


def member_logical_visits(m_args) -> int:
    L = max(1, int(m_args.layers))
    if M.arch_family_of({"arch_family": getattr(m_args, "arch_family", "inkling_hydra")}) == "mhgau":
        return L
    ls = max(0, min(int(m_args.loop_start), L))
    le = max(ls, min(int(m_args.loop_end), L))
    lp = max(1, int(m_args.loop_passes))
    return ls + (le - ls) * lp + (L - le)


def member_layer_windows(m_args) -> list:
    L = max(1, int(m_args.layers))
    if M.arch_family_of({"arch_family": getattr(m_args, "arch_family", "inkling_hydra")}) == "mhgau":
        sched = tuple(getattr(m_args, "window_schedule", (1024, 2048, 4096, -1)))
        return [int(sched[i % len(sched)]) for i in range(L)]
    ls = max(0, min(int(m_args.loop_start), L))
    le = max(ls, min(int(m_args.loop_end), L))
    lp = max(1, int(m_args.loop_passes))
    sw = int(m_args.sliding_window)
    fmod = int(getattr(m_args, "full_attn_mod", -1))
    if fmod < 0:
        fmod = 5
    phys = [sw if (i % 6 != fmod) else -1 for i in range(L)]
    return phys[:ls] + (phys[ls:le] * lp) + phys[le:]


def build_member_cfg(m_args, vocab: int, bos_id: int, eos_id: int, seq_len: int) -> dict:
    fam = M.arch_family_of({"arch_family": getattr(m_args, "arch_family", "inkling_hydra")})
    L = int(m_args.layers)
    use_sc = bool(getattr(m_args, "logit_softcap", False))
    z_lw = float(getattr(m_args, "z_loss_weight", 0.0))
    if fam == "mhgau":
        hd = int(m_args.head_dim)
        r_dim = int(getattr(m_args, "rope_dim", hd // 2))
        w_sched = tuple(int(x) for x in getattr(m_args, "window_schedule", (1024, 2048, 4096, -1)))
        return dict(
            M.GAU_CONFIG,
            arch_family="mhgau",
            vocab=int(vocab),
            bos_id=int(bos_id),
            eos_id=int(eos_id),
            hidden=int(m_args.hidden),
            mlp_dim=int(m_args.mlp_dim),
            layers=L,
            heads=int(m_args.heads),
            kv_heads=int(m_args.kv_heads),
            gate_groups=int(getattr(m_args, "gate_groups", 2)),
            head_dim=hd,
            rope_dim=r_dim,
            window_schedule=w_sched,
            rope_theta=float(getattr(m_args, "rope_theta", 1000000.0)),
            use_head_bias=bool(m_args.use_head_bias),
            disp_mode=str(m_args.disp_mode),
            logit_softcap=use_sc,
            z_loss_weight=z_lw,
            seq_len=int(seq_len),
        )

    ar_blk = max(1, min(int(m_args.attn_res_block), L))
    ls = int(m_args.loop_start)
    le = int(m_args.loop_end)
    if ls <= 0 or ls >= L or (ls % ar_blk != 0) or le <= ls or le > L or (le % ar_blk != 0):
        ar_blk = max(1, L // 4) if (L % 4 == 0) else (6 if (L % 6 == 0) else max(1, L // 2))
        ls = ar_blk
        le = min(L, max(ls + ar_blk, L - ar_blk))
        if le > L or (le % ar_blk != 0):
            le = L
    hd = int(m_args.head_dim)
    dr = int(m_args.d_rel)
    fmod = int(getattr(m_args, "full_attn_mod", -1))
    if fmod < 0:
        fmod = 5
    return dict(
        M.CONFIG,
        arch_family="inkling_hydra",
        vocab=int(vocab),
        bos_id=int(bos_id),
        eos_id=int(eos_id),
        hidden=int(m_args.hidden),
        inter=int(m_args.mlp_dim),
        mlp_dim=int(m_args.mlp_dim),
        layers=L,
        heads=int(m_args.heads),
        kv_heads=int(m_args.kv_heads),
        head_dim=hd,
        seq_len=int(seq_len),
        sliding_window_size=int(m_args.sliding_window),
        d_rel=dr,
        rel_extent=int(m_args.rel_extent),
        sconv_kernel_size=int(m_args.sconv_kernel),
        loop_num_passes=max(1, int(m_args.loop_passes)),
        loop_start=ls,
        loop_end=le,
        n_layers_per_attn_res_block=ar_blk,
        full_attn_mod=fmod,
        ar_reset_boundary=bool(getattr(m_args, "ar_reset_boundary", True)),
        fourier_rel_near=int(getattr(m_args, "fourier_rel_near", 0)),
        fourier_rel_freqs=int(getattr(m_args, "fourier_rel_freqs", 32)),
        loop_gate_rank=max(1, int(m_args.loop_gate_rank)),
        qk_l2_clip_threshold=2.0 * math.sqrt(hd),
        rel_l2_clip_threshold=2.0 * math.sqrt(dr),
        checkpoint_loop=bool(m_args.checkpoint_loop),
        emb_sqrtD=bool(m_args.emb_sqrtD),
        use_smear=bool(m_args.use_smear),
        use_dense_ve=bool(m_args.use_dense_ve),
        use_canon_d=bool(m_args.use_canon_d),
        use_q_canon=bool(m_args.use_q_canon),
        mlp_down_scale=float(m_args.mlp_down_scale),
        use_packed_mlp=bool(m_args.use_packed_mlp),
        use_sublayer_scale=bool(m_args.use_sublayer_scale),
        attn_out_scale_init=float(m_args.attn_out_scale_init),
        mlp_out_scale_init=float(m_args.mlp_out_scale_init),
        use_lexsym=bool(m_args.use_lexsym),
        use_hydra_src=bool(m_args.use_hydra_src),
        use_hydra_canon=bool(getattr(m_args, "use_hydra_canon", False)),
        hydra_primes=[int(x.strip()) for x in str(m_args.hydra_primes).split(",") if x.strip()],
        hydra_dim=int(m_args.hydra_dim),
        head_bias=bool(m_args.use_head_bias),
        disp_mode=str(m_args.disp_mode),
        logit_softcap=use_sc,
        z_loss_weight=z_lw,
    )


def train_one_member(
    m_idx: int,
    m_name: str,
    args,
    member_budget_s: float,
    member_max_steps: int,
    shared: dict,
    helpers: dict,
):
    """Train one pure-static member (`inkling_hydra` or `mhgau`) under the shared `clock`."""
    t_m_wall0 = time.perf_counter()
    rank = shared["rank"]
    world = shared["world"]
    use_ddp = shared["use_ddp"]
    device = shared["device"]
    ctok = shared["ctok"]
    tagger = shared["tagger"]
    toks = shared["toks"]
    cats_mmap = shared["cats_mmap"]
    offs = shared["offs"]
    shard_of = shared["shard_of"]
    eff_shards = shared["eff_shards"]
    sess_hashes = shared["sess_hashes"]
    prompt_hashes = shared["prompt_hashes"]
    w_tc_shell = shared["w_tc_shell"]
    w_reply = shared["w_reply"]
    anneal_min = shared["anneal_min"]
    smoke_small = shared["smoke_small"]
    extra_pool = shared["extra_pool"]
    surf_rows_all = shared["surf_rows_all"]
    bias_np = shared["bias_np"]
    use_disp_clamp = shared["use_disp_clamp"]
    k_members = shared["k_members"]

    GoldenEpochResampler = helpers["GoldenEpochResampler"]
    pack_epoch_sharded_bins = helpers["pack_epoch_sharded_bins"]
    StageLoader = helpers["StageLoader"]
    ToolCallMTPAdapter = helpers["ToolCallMTPAdapter"]
    clock_wsd_schedule = helpers["clock_wsd_schedule"]
    eval_docs_tool_args_bpb = helpers["eval_docs_tool_args_bpb"]
    try_meta_hotswap = helpers["try_meta_hotswap"]

    torch.manual_seed(args.seed)
    fam = M.arch_family_of({"arch_family": args.arch_family})

    T_final = int(args.seq_len)
    B_final = max(world, (int(args.batch) // world) * world)
    n_logical_visits = member_logical_visits(args)
    s3_dbl = bool(args.stage3_double_batch) if int(args.stage3_double_batch) >= 0 else True
    if args.prog_3stage and T_final >= 512 and (member_max_steps == 0 or member_max_steps >= 6):
        if T_final <= 32768:
            T1, B1 = max(128, T_final // 2), B_final * 2
            T2, B2 = T_final, B_final
            T3, B3, ga3 = T_final, B_final, (2 if s3_dbl else 1)
        else:
            T1, B1 = max(128, T_final // 4), B_final * 2
            T2, B2 = max(256, T_final // 2), B_final
            T3, B3, ga3 = T_final, B_final, 1
        if (T3, B3, ga3) == (T2, B2, 1):
            stages = [(T1, B1, 1, float(args.stage1_end)), (T2, B2, 1, 2.0)]
        else:
            stages = [
                (T1, B1, 1, float(args.stage1_end)),
                (T2, B2, 1, float(args.stage2_end)),
                (T3, B3, ga3, 2.0),
            ]
    else:
        stages = [(T_final, B_final, 1, 2.0)]

    max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _, _) in stages)
    layer_windows = member_layer_windows(args)

    resampler_box = [GoldenEpochResampler(shared["p_inc"], shared["repo_ids"], shared["train_excl_set"], seed=args.seed + 777)]

    def pack_fn(T_stage: int, ep: int):
        cw = min(int(args.ctx_warmup), T_stage // 4)
        return pack_epoch_sharded_bins(
            offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
            one_win_per_sess=shared["eff_one_win"],
            ctx_warmup=cw,
            epoch=ep,
            layer_windows=layer_windows,
            arg_blk_cs=shared.get("arg_blk_cs"),
            arg_blk=int(shared.get("arg_blk", 256)),
            prop_alpha=float(getattr(args, "prop_alpha", -1.0)),
        )

    epoch_cache = {}
    for (T_s, _, _, _) in stages:
        if (T_s, 0) not in epoch_cache:
            epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

    # Build member model (`Inkling2Mini` or `MHGAU`) + shared DualSurface + BurstClamp + Args-Bias LSE0
    mcfg = build_member_cfg(args, ctok.vocab_size, ctok.bos_id, ctok.eos_id, T_final)
    model = M.build_member_model(mcfg).to(device)
    model.reset_parameters(args.seed)
    if getattr(model, "hydra", None) is not None and bool(mcfg.get("use_hydra_canon", False)):
        model.set_hydra_canon_lut(torch.as_tensor(tagger.canon_lut, dtype=torch.long, device=device))
    if args.use_in_surface and surf_rows_all is not None:
        model.surface_rows = surf_rows_all.clone()
        LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
    if args.use_surf_head and surf_rows_all is not None:
        model.head_surface_rows = surf_rows_all.clone()
        LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)
    if use_disp_clamp and shared["g_disp"] is not None:
        model.disp_gate = shared["g_disp"]
        model.disp_mode = str(args.disp_mode)
    if bias_np is not None and bool(args.args_bias_init) and bool(args.use_head_bias) and model.lm_head.bias is not None:
        with torch.no_grad():
            model.lm_head.bias.data.copy_(
                torch.from_numpy(bias_np).to(device=device, dtype=model.lm_head.bias.dtype)
            )
    if hasattr(model, "_ws_dirty"):
        model._ws_dirty = True

    use_softcap = bool(mcfg.get("logit_softcap", False))
    z_loss_w = float(mcfg.get("z_loss_weight", 0.0))

    if not args.smem_ce and device.type == "cuda":
        CK.disable_dense_bf16_ce_kernel(ctok.vocab_size, device=device, use_softcap=use_softcap)
    smem_ok = CK.verify_dense_bf16_ce(
        ctok.vocab_size, args.hidden, device, use_softcap=use_softcap, z_loss_weight=z_loss_w
    ) if args.smem_ce else False
    if use_ddp:
        _smem_t = torch.tensor(1 if smem_ok else 0, dtype=torch.int32, device=device)
        dist.all_reduce(_smem_t, op=dist.ReduceOp.MIN)
        smem_ok = bool(int(_smem_t.item()))
    if not smem_ok and device.type == "cuda":
        CK.disable_dense_bf16_ce_kernel(ctok.vocab_size, device=device, use_softcap=use_softcap)

    if fam == "inkling_hydra" and int(mcfg.get("fourier_rel_near", 0)) > 0 and device.type == "cuda":
        fourier_ok, fourier_err = False, float("inf")
        try:
            import inkling_attn_fourier as IAF
            IAF.FourierCfg.NEAR = int(mcfg["fourier_rel_near"])
            IAF.FourierCfg.NFREQ = int(mcfg.get("fourier_rel_freqs", 32))
            fourier_ok, fourier_err = IAF.self_check(
                device,
                N=min(4096, max(1024, int(T_final))),
                H=int(mcfg["heads"]),
                KV=int(mcfg["kv_heads"]),
                HD=int(mcfg["head_dim"]),
                rel_ext=int(mcfg["rel_extent"]),
                sliding_window=int(mcfg["sliding_window_size"]),
            )
        except Exception as _fe:
            fourier_ok, fourier_err = False, float("inf")
            if rank == 0:
                print(f"[{m_name} warn] inkling_attn_fourier self_check exc ({_fe}); falling back to stock Triton", flush=True)
        if use_ddp:
            _ft = torch.tensor(1 if fourier_ok else 0, dtype=torch.int32, device=device)
            dist.all_reduce(_ft, op=dist.ReduceOp.MIN)
            fourier_ok = bool(int(_ft.item()))
        if not fourier_ok:
            if rank == 0:
                print(f"[{m_name} warn] inkling_attn_fourier self_check failed (err={fourier_err:.4f}); falling back to stock Triton", flush=True)
            mcfg["fourier_rel_near"] = 0
            model.c["fourier_rel_near"] = 0
            for blk in model.layers:
                blk.use_fourier_attn = False
                blk.fourier_rel_near = 0
        elif rank == 0:
            print(
                f"[{m_name}] inkling_attn_fourier self_check PASS (near={mcfg['fourier_rel_near']} "
                f"nfreq={mcfg['fourier_rel_freqs']} max_rel_err={fourier_err:.4f})",
                flush=True,
            )

    if args.compile and device.type == "cuda":
        M.compile_blocks()
        OZ.compile_optim_helpers()
    else:
        M.disable_compile()

    opt = OZ.ShardedInklingMuonH(
        model, rank=rank, world=world,
        horizon_b2=bool(args.horizon_b2),
        mom_warm_steps=200,
        head_row_eq=float(args.head_row_eq),
        head_bias_lr_scale=float(args.head_bias_lr_scale),
        head_bias_wd=float(args.head_bias_wd),
        wd_emb=float(args.wd_emb),
        canon_d_lr_scale=float(args.canon_d_lr_scale),
        hydra_table_lr_scale=float(args.hydra_table_lr_scale),
        hydra_proj_lr_scale=float(args.hydra_proj_lr_scale),
        hydra_table_wd=float(args.hydra_table_wd),
    )
    if args.compile and device.type == "cuda":
        try:
            opt.warmup_compiled_helpers()
        except Exception as _comp_e:
            if "Compiler" in repr(_comp_e):
                if rank == 0:
                    print(f"[{m_name} warn] Inductor unavailable ({_comp_e}); falling back to eager+Triton", flush=True)
                M.disable_compile()
                OZ._muon_shard_c_row = OZ._muon_shard_step_row
                OZ._muon_shard_c_col = OZ._muon_shard_step_col
                OZ._adamh_sh1_c = OZ._adamh_sharded_part1
                OZ._adamh_sh2_c = OZ._adamh_sharded_part2
                args.compile = 0
            else:
                raise

    use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
    mtp_cap = min(int(args.mtp_cap), max_local_toks)
    if use_mtp:
        mtp_mod = ToolCallMTPAdapter(args.hidden, eps=mcfg["eps"]).to(device)
        mtp_mod.init_weights(args.seed)
        mtp_params = list(mtp_mod.parameters())
        mtp_flat_numel = sum(p.numel() for p in mtp_params)
        mtp_flat_buf = torch.zeros(mtp_flat_numel, dtype=torch.float32, device=device)
        mtp_flat_views = []
        off_m = 0
        for p in mtp_params:
            nm = p.numel()
            fv = mtp_flat_buf[off_m:off_m + nm].view_as(p)
            mtp_flat_views.append(fv)
            p.grad = fv
            off_m += nm

        def _make_mtp_opt():
            return torch.optim.AdamW(
                mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                fused=torch.cuda.is_available(),
            )

        mtp_opt = _make_mtp_opt()
        mtp_ws = CK.DenseBF16CEWorkspace(
            chunk=mtp_cap, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=1, alloc_wgrad=False
        )
        mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
    else:
        mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
        mtp_params = []

    orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
    w_dead_lut = torch.tensor([args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w], dtype=torch.float32, device=device)
    if args.ctx_only_conj:
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True, False], dtype=torch.bool, device=device)
    else:
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, True], dtype=torch.bool, device=device)
    phi_lut_gpu = shared["phi_lut_gpu"]
    has_conj_vocab = shared["has_conj_vocab"] and (args.beta_conj_max > 0.0)

    ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=world,
        surf_rows=(model.head_surface_rows if args.use_surf_head else None),
    )
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]

    base_scale = (512.0 / args.hidden) ** 0.5 * args.lr_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    head_works = []
    anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
    anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

    def compute_aux_schedules(t_frac: float, af_cur: float):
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
        conj_end = float(args.conj_end) if args.ctx_only_conj else float(args.stage2_end)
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

    def run_step(
        batches, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
        t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None,
        do_swa_snap: bool = False, do_pema_snap: bool = False,
    ):
        if not isinstance(batches, list):
            batches = [batches]
        ga = len(batches)
        do_prof = (prof_tag is not None) and (rank == 0) and (device.type == "cuda")
        if do_prof:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev2 = torch.cuda.Event(enable_timing=True)
            ev3 = torch.cuda.Event(enable_timing=True)
            ev4 = torch.cuda.Event(enable_timing=True)
            ev0.record()

        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur, af_cur)
        w_lut_cur = (
            af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut
            + w6_cur * w_synth_lut + w7_cur * w_copy_lut
        )
        mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)

        prep = []
        w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
        w2_sum = torch.zeros((), dtype=torch.float32, device=device)
        w3_sum = torch.zeros((), dtype=torch.float32, device=device)
        for ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid in batches:
            vf = valid.to(torch.float32)
            cat_idx = cat_tgt.long()
            w_tot = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf
            w_tot_sum = w_tot_sum + w_tot.sum()
            if beta_conj_cur > 0.0:
                raw_phi = phi_lut_gpu.index_select(0, tgt)
                use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                conj_tgt = torch.where(use_conj, raw_phi, -1)
            else:
                conj_tgt = None
            idx2 = idx3 = w2_sel = w3_sel = None
            if mtp_active:
                N_loc = valid.shape[0]
                if lam2_cur > 0.0 and N_loc >= 2:
                    valid2 = valid[:-1] & valid[1:]
                    vf2 = valid2.to(torch.float32)
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * vf2
                    k2 = min(mtp_cap, N_loc - 1)
                    if args.unbiased_mtp:
                        idx2 = torch.topk(w2_cand + 1e-4 * torch.rand_like(w2_cand) * vf2, k=k2, largest=True, sorted=False).indices
                        w2_sel = w2_cand.index_select(0, idx2)
                    else:
                        w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                    w2_sum = w2_sum + w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    vf3 = valid3.to(torch.float32)
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * vf3
                    k3 = min(mtp_cap, N_loc - 2)
                    if args.unbiased_mtp:
                        idx3 = torch.topk(w3_cand + 1e-4 * torch.rand_like(w3_cand) * vf3, k=k3, largest=True, sorted=False).indices
                        w3_sel = w3_cand.index_select(0, idx3)
                    else:
                        w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                    w3_sum = w3_sum + w3_sel.sum()
            prep.append((ids, cu, mx, tgt, w_tot, a_mask, conj_tgt, idx2, w2_sel, idx3, w3_sel))

        w_stats = torch.stack([w_tot_sum, w2_sum, w3_sum])
        w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if (use_ddp and world > 1) else None

        opt.zero_grads()
        if mtp_flat_buf is not None:
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
        head_works.clear()

        loss_main_acc = torch.zeros((), dtype=torch.float32, device=device)
        for mb_i, (ids, cu, mx, tgt, w_tot, a_mask, conj_tgt, idx2, w2_sel, idx3, w3_sel) in enumerate(prep):
            h = model.hidden(ids, cu, mx)
            if do_prof and mb_i == 0:
                ev1.record()
            h_ce = (
                F.dropout(h, p=float(args.head_dropout), training=True)
                if (args.head_dropout > 0.0 and lr_cur > 0.0 and t_frac_cur < 0.90)
                else h
            )
            eff_bias = model.effective_bias()
            loss_main = CK.FusedDenseBF16CE.apply(
                h_ce, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], (w_work if mb_i == 0 else None), 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True, eff_bias, (mb_i > 0), (mb_i == ga - 1),
                use_softcap, z_loss_w,
            )
            loss_main_acc = loss_main_acc + loss_main.detach()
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
                    z2 = mtp_mod.head2(h.index_select(0, idx2), emb_det.index_select(0, tgt.index_select(0, idx2)))
                    tgt2 = tgt.index_select(0, idx2 + 1)
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, bias_det, False, True,
                        use_softcap, 0.0,
                    )
                    total_loss = total_loss + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    z3 = mtp_mod.head3(
                        h.index_select(0, idx3),
                        emb_det.index_select(0, tgt.index_select(0, idx3)),
                        emb_det.index_select(0, tgt.index_select(0, idx3 + 1)),
                    )
                    tgt3 = tgt.index_select(0, idx3 + 2)
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, bias_det, False, True,
                        use_softcap, 0.0,
                    )
                    total_loss = total_loss + lam3_cur * loss3
            if do_prof and mb_i == ga - 1:
                ev2.record()
            total_loss.backward()
        if do_prof:
            ev3.record()

        mtp_work = None
        if mtp_active and use_ddp and world > 1:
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
        if args.swa_enable and do_swa_snap and lr_cur > 0.0 and t_frac_cur >= float(args.swa_start):
            opt.swa_update()
        if args.pema_enable and do_pema_snap and lr_cur > 0.0 and t_frac_cur >= float(args.pema_start):
            opt.pema_update(t_frac_cur, gamma=float(args.pema_gamma))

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

        if do_prof:
            ev4.record()
            ev4.synchronize()
            print(
                f"[{m_name} prof_cuda_events {prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                flush=True,
            )
        return loss_main_acc, st

    # Fast unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
    total_hbm_gb = (torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)) if device.type == "cuda" else 0.0
    s3_oom_dropped = False
    for s_i, (T_s, B_s, ga_s, _) in enumerate(list(stages)):
        if device.type != "cuda" and s_i > 0:
            break
        n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
        warm_tf = 0.05 if s_i < 2 else 0.80
        warm_loader = StageLoader(
            toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
        )
        is_s3_dbl_stage = (s_i == 2 and len(stages) == 3 and (B_s * ga_s) > B_final)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        stage_oom = 0
        try:
            for _ in range(n_warm):
                b_warm = [warm_loader.next(device) for _ in range(ga_s)]
                run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                res_gb = torch.cuda.max_memory_reserved(device) / (1024.0 ** 3)
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                if rank == 0:
                    print(
                        f"[{m_name} warmup S{s_i+1}] T={T_s} B={B_s} ga={ga_s} peak_alloc={peak_gb:.2f}GiB reserved={res_gb:.2f}GiB/{total_hbm_gb:.1f}GiB",
                        flush=True,
                    )
                if is_s3_dbl_stage and res_gb > (total_hbm_gb - 3.0):
                    stage_oom = 1
        except torch.cuda.OutOfMemoryError:
            opt.zero_grads()
            gc.collect()
            torch.cuda.empty_cache()
            if not is_s3_dbl_stage:
                if fam == "inkling_hydra" and not bool(model.c.get("checkpoint_loop", False)):
                    stage_oom = 2
                else:
                    warm_loader.stop()
                    raise
            else:
                traceback.print_exc(file=sys.stderr)
                stage_oom = 1
        except Exception as _w_exc:
            if s_i == 0 and args.compile and "Compiler" in repr(_w_exc):
                if rank == 0:
                    print(f"[{m_name} warn] Inductor failed in warmup ({_w_exc}); falling back to eager+Triton", flush=True)
                M.disable_compile()
                OZ._muon_shard_c_row = OZ._muon_shard_step_row
                OZ._muon_shard_c_col = OZ._muon_shard_step_col
                OZ._adamh_sh1_c = OZ._adamh_sharded_part1
                OZ._adamh_sh2_c = OZ._adamh_sharded_part2
                args.compile = 0
                b_warm = [warm_loader.next(device) for _ in range(ga_s)]
                run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
            else:
                warm_loader.stop()
                raise
        finally:
            warm_loader.stop()
        if not is_s3_dbl_stage and fam == "inkling_hydra":
            if use_ddp:
                oom_t = torch.tensor([stage_oom], dtype=torch.int32, device=device)
                dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                stage_oom = int(oom_t.item())
            if stage_oom == 2:
                opt.zero_grads()
                torch.cuda.empty_cache()
                model.c["checkpoint_loop"] = True
                M.disable_compile()
                if rank == 0:
                    print(f"[{m_name} warn] S{s_i+1} OOM; enabling split_block checkpoint_loop=True + eager+Triton retry", flush=True)
                retry_loader = StageLoader(
                    toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1001,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                )
                try:
                    b_warm = [retry_loader.next(device) for _ in range(ga_s)]
                    run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                        peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                        if rank == 0:
                            print(f"[{m_name} warmup S{s_i+1} retry] split_ckpt peak_alloc={peak_gb:.2f}GiB", flush=True)
                finally:
                    retry_loader.stop()
        if is_s3_dbl_stage:
            if use_ddp:
                oom_t = torch.tensor([stage_oom], dtype=torch.int32, device=device)
                dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                stage_oom = int(oom_t.item())
            if stage_oom:
                opt.zero_grads()
                torch.cuda.empty_cache()
                s3_dbl = False
                s3_oom_dropped = True
                stages = [stages[0], (stages[1][0], stages[1][1], stages[1][2], 2.0)]
                if rank == 0:
                    print(f"[{m_name} warn] S3 2x batch tight/OOM; falling back to 2-stage {stages}", flush=True)

    model.load_state_dict(init_sd)
    del init_sd
    if hasattr(model, "_ws_dirty"):
        model._ws_dirty = True
    if use_mtp and init_mtp_sd is not None:
        mtp_mod.load_state_dict(init_mtp_sd)
        del init_mtp_sd
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
    opt.reset_from_model()
    opt.swa_free()
    opt.swa_count = 0
    opt.zero_grads()

    # Harvest completed background metadata before S1 if still pending
    if shared["meta_pending"] and not smoke_small:
        if try_meta_hotswap(max_wait_s=2.5, model_for_disp=model):
            resampler_box[0] = GoldenEpochResampler(shared["p_inc"], shared["repo_ids"], shared["train_excl_set"], seed=args.seed + 777)
            epoch_cache.clear()

    if (T_final, 0) not in epoch_cache:
        epoch_cache[(T_final, 0)] = pack_fn(T_final, 0)
    primary_eff_toks = max(float(T_final * B_final), float(len(epoch_cache[(T_final, 0)][0]) * T_final))

    def _build_extra_sched(est_toks_total: float):
        if extra_pool is None or not extra_pool.enabled:
            return {"active": False, "r_pass_raw": round(est_toks_total / primary_eff_toks, 3), "p_plateau": 0.0}
        return DSIR.compute_extra_schedule(
            primary_eff_toks=primary_eff_toks,
            est_budget_toks=est_toks_total,
            max_p_extra=float(args.extra_p_max),
            min_prim_passes=float(args.extra_r_trigger),
            slope_passes=float(args.extra_r_tau),
            anneal_start=float(args.extra_anneal_start),
            anneal_end=float(args.extra_anneal_end),
        )

    post_cal_reserve_s = 35.0 if (args.swa_enable or args.pema_enable) else 1.0
    step_budget_s = max(10.0, member_budget_s - post_cal_reserve_s) if math.isfinite(member_budget_s) else member_budget_s
    act_cost_est = max(10.0, (0.65 if fam == "mhgau" else 0.80) * float(n_logical_visits) * (1.25 + float(args.mlp_dim) / 4096.0))
    est_tok_rate = 1.42e6 * min(1.15, 19.5 / act_cost_est)
    if member_max_steps > 0:
        est_init_toks = float(member_max_steps) * float(sum(t_s * b_s * ga_s for (t_s, b_s, ga_s, _) in stages)) / float(len(stages))
    else:
        est_init_toks = step_budget_s * est_tok_rate
    extra_sched = _build_extra_sched(est_init_toks)
    p_extra_box = [DSIR.eval_p_extra(extra_sched, 0.0)]

    cur_stage_idx = 0
    cur_T, cur_B, cur_ga, cur_end_frac = stages[0]
    base_bt = float(max(1, cur_T * cur_B * cur_ga))
    cur_batch_mult = 1.0
    loader = StageLoader(
        toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
        start_ep=0, start_frac=0.0,
        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
        extra_pool=extra_pool, p_extra_box=p_extra_box,
    )
    first_batch = [loader.next(device) for _ in range(cur_ga)]

    if device.type == "cuda":
        torch.cuda.synchronize()
    if use_ddp:
        dist.barrier()

    # Record member clock origin on rank 0 and broadcast
    clk_off_t = torch.tensor([float(clock.total()) if rank == 0 else 0.0], dtype=torch.float32, device=device)
    if use_ddp:
        dist.broadcast(clk_off_t, src=0)
    clock_offset_s = float(clk_off_t.item())

    pcounts = model.param_counts()
    if rank == 0:
        print(
            f"[member {m_idx}/{k_members} start] name={m_name} arch={fam} L={args.layers} D={args.hidden} M={args.mlp_dim} "
            f"params={pcounts['total_params']/1e6:.2f}M(ne={pcounts['non_embed_params']/1e6:.1f}M) "
            f"seed={args.seed} budget={member_budget_s:.1f}s step_budget={step_budget_s:.1f}s max_steps={member_max_steps} "
            f"stages={[(t, b, ga, e) for (t, b, ga, e) in stages]} extra_sched={extra_sched}",
            flush=True,
        )

    step = 0
    stage_steps = 0
    stage_start_s = 0.0
    total_tokens = 0
    stage_log = []
    milestone_log = []
    ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
    elapsed_s = 0.0
    avg_dt = 0.08
    last_sync_step = 0
    last_sync_tot = 0.0
    finalized_in_clock = False
    selected_tau = 1.0
    swa_info = {
        "enabled": bool(args.swa_enable or args.pema_enable),
        "selected_mode": "final",
        "selected_alpha": 0.0,
        "selected_tau": 1.0,
        "swa_snapshots": 0,
        "pema_snapshots": 0,
    }
    total_extra_bins_r0 = 0
    extra_stopped_local = (extra_pool is None) or (not extra_sched.get("active", False))

    try:
        while True:
            step += 1
            stage_steps += 1
            total_tokens += cur_B * cur_ga * cur_T
            batch_cur = first_batch if step == 1 else [loader.next(device) for _ in range(cur_ga)]
            if step == 1:
                first_batch = None

            clock.start()
            if member_max_steps > 0:
                t_frac_sched = (step - 0.5) / float(max(1, member_max_steps))
                est_tot = elapsed_s + avg_dt
            else:
                est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_tot / max(1.0, step_budget_s))

            p_ex_cur = 0.0 if extra_stopped_local else DSIR.eval_p_extra(extra_sched, t_frac_sched)
            p_extra_box[0] = p_ex_cur
            if (not extra_stopped_local) and t_frac_sched >= float(args.extra_anneal_end):
                p_extra_box[0] = 0.0
                extra_stopped_local = True

            lr_cur, af_cur, mom_cd_cur = clock_wsd_schedule(
                step=step, t_frac=t_frac_sched, peak_lr=peak_lr,
                warmup_steps=args.warmup_steps, wsd_decay=args.wsd_decay,
                min_lr_frac=args.min_lr_frac, anneal_start=args.anneal_start,
                anneal_min=anneal_min, mom_cooldown=bool(args.mom_cooldown),
                batch_mult=cur_batch_mult, stage_steps=stage_steps,
                crit_batch_exp=args.crit_batch_exp, sde_ramp_steps=args.sde_ramp_steps,
            )
            ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * ratio

            prof_tag = f"S{cur_stage_idx+1} T={cur_T} B={cur_B}x{cur_ga}" if stage_steps == 25 else None
            do_swa_snap = bool(args.swa_enable) and (
                (step % max(1, int(args.swa_every)) == 0)
                or (member_max_steps > 0 and step >= member_max_steps - 1)
            )
            do_pema_snap = bool(args.pema_enable) and (
                (step % max(1, int(args.pema_every)) == 0)
                or (member_max_steps > 0 and step >= member_max_steps - 1)
            )
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                do_swa_snap=do_swa_snap, do_pema_snap=do_pema_snap,
            )

            should_finalize_now = (not finalized_in_clock) and (
                (member_max_steps > 0 and step >= member_max_steps)
                or (member_max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
            )
            if should_finalize_now:
                model.eval()
                if args.swa_enable and opt.swa_count == 0 and lr_cur > 0.0:
                    opt.swa_update()
                if args.pema_enable and opt.pema_count == 0 and lr_cur > 0.0:
                    opt.pema_update(max(1e-3, t_frac_sched), gamma=float(args.pema_gamma))
                opt.sync_fp32_to_model()
                t_swa0 = time.perf_counter()
                val_eval_docs = shared["val_eval_docs"]
                # Fit individual member tau ONLY for single-member runs; for K >= 2, ensemble_calib fits joint temps!
                do_ind_tau = bool(args.temp_cal) and (k_members == 1)
                tau_grid = [round(0.88 + 0.02 * k, 4) for k in range(21)] if do_ind_tau else None
                t1_idx = tau_grid.index(1.0) if tau_grid is not None else -1
                if tau_grid is not None:
                    bpb_live, val_b, syn_live, cpy_live, best_doc_tau, best_doc_b = eval_docs_tool_args_bpb(
                        model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world,
                        return_detail=True, taus=tau_grid,
                    )
                else:
                    bpb_live, val_b, syn_live, cpy_live = eval_docs_tool_args_bpb(
                        model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, return_detail=True
                    )
                    best_doc_tau = best_doc_b = None
                cand_scores = {"final": round(bpb_live, 6)}
                best_mode, best_alpha = "final", 0.0
                best_bpb, best_syn, best_cpy = bpb_live, syn_live, cpy_live
                if len(val_eval_docs) > 0 and val_b > 0 and (
                    (args.swa_enable and opt.swa_count >= 1) or (args.pema_enable and opt.pema_count >= 1)
                ):
                    live_bak = None
                    alphas_try = (1.0,) if smoke_small else (0.75, 1.0)
                    cand_specs = []
                    if args.swa_enable and opt.swa_count >= 1:
                        for a_try in alphas_try:
                            cand_specs.append(("swa", float(a_try), f"sph_swa_{a_try}"))
                    if args.pema_enable and opt.pema_count >= 1:
                        for a_try in alphas_try:
                            cand_specs.append(("pema", float(a_try), f"sph_pema_{a_try}"))
                    for c_mode, a_try, c_tag in cand_specs:
                        live_bak = opt.sync_avg_to_model(mode=c_mode, alpha=a_try, live_adam_backup=live_bak)
                        if tau_grid is not None:
                            bpb_a, _, syn_a, cpy_a, doc_tau_a, doc_b_a = eval_docs_tool_args_bpb(
                                model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world,
                                return_detail=True, taus=tau_grid,
                            )
                        else:
                            bpb_a, _, syn_a, cpy_a = eval_docs_tool_args_bpb(
                                model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, return_detail=True
                            )
                            doc_tau_a = doc_b_a = None
                        cand_scores[c_tag] = round(bpb_a, 6)
                        if bpb_a < best_bpb - 1e-5:
                            best_bpb, best_syn, best_cpy = bpb_a, syn_a, cpy_a
                            best_mode, best_alpha = c_mode, float(a_try)
                            best_doc_tau, best_doc_b = doc_tau_a, doc_b_a
                    if best_mode in ("swa", "pema") and best_alpha > 0.0:
                        opt.sync_avg_to_model(mode=best_mode, alpha=best_alpha, live_adam_backup=live_bak)
                    else:
                        opt.restore_live_model(live_bak)
                    del live_bak

                tau_cal_gain = 0.0
                if tau_grid is not None and best_doc_tau is not None and best_doc_b is not None and len(best_doc_b) >= 4 and t1_idx >= 0:
                    ln2_c = math.log(2.0)
                    tot_b_c = float(best_doc_b.sum())
                    ev_b_c = float(best_doc_b[0::2].sum())
                    od_b_c = float(best_doc_b[1::2].sum())
                    if tot_b_c > 0.0 and ev_b_c > 0.0 and od_b_c > 0.0:
                        full_t = (best_doc_tau.sum(axis=0) / ln2_c) / tot_b_c
                        even_t = (best_doc_tau[0::2].sum(axis=0) / ln2_c) / ev_b_c
                        odd_t = (best_doc_tau[1::2].sum(axis=0) / ln2_c) / od_b_c
                        best_ti = int(np.argmin(full_t))
                        g_full = float(full_t[t1_idx] - full_t[best_ti])
                        g_even = float(even_t[t1_idx] - even_t[best_ti])
                        g_odd = float(odd_t[t1_idx] - odd_t[best_ti])
                        if g_full >= 2e-4 and g_even >= 1e-4 and g_odd >= 1e-4:
                            selected_tau = float(tau_grid[best_ti])
                            tau_cal_gain = g_full
                            best_bpb = float(full_t[best_ti])

                swa_info = {
                    "enabled": bool(args.swa_enable or args.pema_enable),
                    "swa_snapshots": int(opt.swa_count),
                    "pema_snapshots": int(opt.pema_count),
                    "selected_mode": best_mode,
                    "selected_alpha": best_alpha,
                    "selected_tau": selected_tau,
                    "tau_cal_gain_bpb": round(tau_cal_gain, 6),
                    "live_bpb": round(bpb_live, 6),
                    "selected_bpb": round(best_bpb, 6),
                    "delta_bpb": round(best_bpb - bpb_live, 6),
                    "candidates": cand_scores,
                    "val_bytes": int(val_b),
                    "eval_s": round(time.perf_counter() - t_swa0, 2),
                }
                opt.swa_free()
                if rank == 0:
                    print(f"[{m_name} swa_select] {swa_info}", flush=True)
                finalized_in_clock = True

            go = clock.stop()

            near_boundary = (
                step <= 4 or (step % 8 == 0) or (not go) or should_finalize_now
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (member_max_steps == 0 and est_tot >= max(0.0, step_budget_s - 25.0))
            )
            if near_boundary:
                if rank == 0:
                    ctrl_t[0] = max(0.0, float(clock.total()) - clock_offset_s)
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t.item())
                if step > last_sync_step and not should_finalize_now:
                    avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                last_sync_tot = new_tot
                last_sync_step = step
                elapsed_s = new_tot
                if step == 24 and member_max_steps == 0 and math.isfinite(step_budget_s) and elapsed_s > 0.2:
                    meas_tok_s = float(total_tokens) / max(0.2, elapsed_s)
                    extra_sched = _build_extra_sched(step_budget_s * meas_tok_s * 1.08)
                    p_extra_box[0] = DSIR.eval_p_extra(extra_sched, t_frac_sched)
                    extra_stopped_local = not extra_sched.get("active", False)
            else:
                elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

            if rank == 0 and (step == 1 or step % args.log_every == 0 or finalized_in_clock or not go):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                tot_r0 = max(0.0, float(clock.total()) - clock_offset_s)
                stg_dt = max(1e-6, tot_r0 - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * cur_B * cur_ga * cur_T) / stg_dt
                print(
                    f"[{m_name}] step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B*cur_ga}) "
                    f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} p_ex={p_ex_cur:.2f} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                    flush=True,
                )

            stop_wall = (member_max_steps == 0 and elapsed_s >= member_budget_s)
            if finalized_in_clock or not go or stop_wall or (member_max_steps > 0 and step >= member_max_steps):
                total_extra_bins_r0 += int(loader.extra_bins_delivered)
                stg_dt = max(1e-6, elapsed_s - stage_start_s)
                stage_log.append({
                    "stage": cur_stage_idx + 1, "T": cur_T, "B": cur_B * cur_ga, "B_micro": cur_B, "ga": cur_ga,
                    "steps": stage_steps, "end_s": round(elapsed_s, 2),
                    "step_s": round(stg_dt / max(1, stage_steps), 5),
                    "tokens_per_s": int(round((stage_steps * cur_B * cur_ga * cur_T) / stg_dt)),
                    "extra_bins_r0": int(loader.extra_bins_delivered),
                })
                break

            t_frac_next = (step / float(max(1, member_max_steps))) if member_max_steps > 0 else (elapsed_s / max(1.0, step_budget_s))
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if member_max_steps == 0 and not near_boundary:
                    if rank == 0:
                        ctrl_t[0] = max(0.0, float(clock.total()) - clock_offset_s)
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = float(ctrl_t.item())
                    last_sync_tot = elapsed_s
                    last_sync_step = step
                    t_frac_next = elapsed_s / max(1.0, step_budget_s)
                if t_frac_next >= cur_end_frac:
                    ep_next, frac_next = loader.cursor_state(stage_steps * cur_ga)
                    total_extra_bins_r0 += int(loader.extra_bins_delivered)
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1, "T": cur_T, "B": cur_B * cur_ga, "B_micro": cur_B, "ga": cur_ga,
                        "steps": stage_steps, "end_s": round(elapsed_s, 2),
                        "step_s": round(stg_dt / max(1, stage_steps), 5),
                        "tokens_per_s": int(round((stage_steps * cur_B * cur_ga * cur_T) / stg_dt)),
                        "handoff": (int(ep_next), round(float(frac_next), 4)),
                        "extra_bins_r0": int(loader.extra_bins_delivered),
                    })
                    loader.stop()
                    loader = None
                    if shared["meta_pending"]:
                        if try_meta_hotswap(max_wait_s=0.25, model_for_disp=model):
                            resampler_box[0] = GoldenEpochResampler(shared["p_inc"], shared["repo_ids"], shared["train_excl_set"], seed=args.seed + 777)
                            epoch_cache.clear()
                    prev_ga = cur_ga
                    cur_stage_idx += 1
                    cur_T, cur_B, cur_ga, cur_end_frac = stages[cur_stage_idx]
                    if cur_ga != prev_ga:
                        avg_dt = avg_dt * (float(cur_ga) / float(max(1, prev_ga)))
                    cur_batch_mult = float(cur_T * cur_B * cur_ga) / base_bt
                    stage_steps = 0
                    stage_start_s = elapsed_s
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                        extra_pool=extra_pool, p_extra_box=p_extra_box,
                    )
                    if rank == 0:
                        print(
                            f"[{m_name} stage->{cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B}x{cur_ga}",
                            flush=True,
                        )
    finally:
        if loader is not None:
            loader.stop()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_member_clock = max(0.0, float(clock.total()) - clock_offset_s) if rank == 0 else elapsed_s

    if not finalized_in_clock:
        model.eval()
        opt.sync_fp32_to_model()
        opt.swa_free()

    # Bit-exact compile-away fold of DualSurface + BurstClamp-Affine (+ single-member tau)
    if getattr(model, "surface_rows", None) is not None and model.surface_rows.numel() > 0:
        LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
        model.surface_rows = None
    if getattr(model, "head_surface_rows", None) is not None and model.head_surface_rows.numel() > 0:
        LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
        model.head_surface_rows = None
    if model.lm_head.bias is not None and getattr(model, "disp_gate", None) is not None and model.disp_gate.numel() > 0:
        with torch.no_grad():
            model.lm_head.bias.data.copy_(model.effective_bias().detach())
        model.disp_gate = None
    if abs(selected_tau - 1.0) > 1e-6:
        inv_tau = 1.0 / float(selected_tau)
        with torch.no_grad():
            model.lm_head.weight.data.mul_(inv_tau)
            if model.lm_head.bias is not None:
                model.lm_head.bias.data.mul_(inv_tau)
    if hasattr(model, "_ws_dirty"):
        model._ws_dirty = True

    # Release all training workspaces & optimizer state cleanly before returning model!
    del ce_ws, opt
    if mtp_ws is not None:
        del mtp_ws, mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views

    mean_step_s = t_member_clock / max(1, step)
    overall_tok_s = total_tokens / max(1e-6, t_member_clock)
    member_summary = {
        "name": m_name,
        "arch_family": fam,
        "seed": int(args.seed),
        "steps": int(step),
        "total_tokens": int(total_tokens),
        "clock_s": round(t_member_clock, 3),
        "wall_s": round(time.perf_counter() - t_m_wall0, 2),
        "mean_step_s": round(mean_step_s, 5),
        "tokens_per_s": int(round(overall_tok_s)),
        "stages": stage_log,
        "smem_ce": bool(smem_ok),
        "ce_chunk": int(ce_chunk_eff),
        "param_counts": pcounts,
        "logical_visits": int(n_logical_visits),
        "extra_sched": extra_sched,
        "extra_bins_r0": int(total_extra_bins_r0),
        "swa": swa_info,
    }
    if rank == 0:
        print(
            f"[member {m_idx}/{k_members} done] name={m_name} arch={fam} steps={step} toks={total_tokens/1e9:.3f}B "
            f"clock={t_member_clock:.2f}s step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M "
            f"extra_bins_r0={total_extra_bins_r0} swa={swa_info}",
            flush=True,
        )
    return model, mcfg, member_summary
