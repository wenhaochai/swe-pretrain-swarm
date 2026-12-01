"""Single-member training loop with OOM-safe batch capping, Layout-RoPE, EM Synthesis-Specialist CE,
non-canceling Hyperball regularization (`emb_wd`, `emb_drop`, `mlp_drop`), and Gated Cooldown SWA.
"""
import copy
import math
import time
import numpy as np
import torch
import torch.distributed as dist

from nanotb import clock
import cuda_kernels as CK
import layout as LY
import model as M
import optim_zero1 as OZ
import pointer as PT
import suffix_prior as SP


def _broadcast_state_dict(model, sd_cpu_r0, rank: int, world: int, use_ddp: bool, device: torch.device):
    """Copies CPU state_dict from rank 0 into `model` across all ranks cleanly."""
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if rank == 0:
                buf = sd_cpu_r0[k].to(device=device, dtype=v.dtype, non_blocking=False).contiguous()
            else:
                buf = torch.empty_like(v)
            if use_ddp and world > 1:
                dist.broadcast(buf, src=0)
            v.copy_(buf)


def build_member_args(base_args, spec: dict):
    """Applies per-member JSON spec overrides onto a copy of CLI args."""
    ma = copy.deepcopy(base_args)
    for k, v in spec.items():
        if k in ("name", "time_frac", "seed_delta"):
            continue
        if hasattr(ma, k):
            cur = getattr(ma, k)
            if isinstance(cur, bool):
                setattr(ma, k, bool(v))
            elif isinstance(cur, int):
                setattr(ma, k, int(v))
            elif isinstance(cur, float):
                setattr(ma, k, float(v))
            else:
                setattr(ma, k, v)
    ma.seed = int(base_args.seed) + int(spec.get("seed_delta", 0))
    return ma


def train_one_member(
    member_idx: int,
    member_name: str,
    m_args,
    member_budget_s: float,
    member_max_steps: int,
    shared: dict,
    helpers: dict,
):
    """Trains one MHGAU member (standalone or ensemble member), runs gated cooldown SWA and TTA calibration,
    and returns `(model_eval, head_fisher, mcfg, dyn_cfg, summary_dict)` with all training buffers freed."""
    rank = shared["rank"]
    world = shared["world"]
    use_ddp = shared["use_ddp"]
    device = shared["device"]
    ctok = shared["ctok"]
    toks = shared["toks"]
    cats_mmap = shared["cats_mmap"]
    offs = shared["offs"]
    tagger = shared["tagger"]
    shard_of = shared["shard_of"]
    eff_shards = shared["eff_shards"]
    sess_hashes = shared["sess_hashes"]
    p_inc = shared["p_inc"]
    p_inc_p1 = shared.get("p_inc_p1", p_inc)
    repo_ids = shared["repo_ids"]
    holdout_set = shared["holdout_set"]
    val_texts = shared["val_texts"]
    train_probe_texts = shared.get("train_probe_texts", [])
    w_tc_shell = shared["w_tc_shell"]
    w_reply = shared["w_reply"]
    anneal_min = shared["anneal_min"]
    smoke_mode = shared["smoke_mode"]

    GoldenEpochResampler = helpers["GoldenEpochResampler"]
    pack_epoch_sharded_bins = helpers["pack_epoch_sharded_bins"]
    StageLoader = helpers["StageLoader"]
    ToolCallMTPAdapter = helpers["ToolCallMTPAdapter"]
    clock_wsd_schedule = helpers["clock_wsd_schedule"]
    build_head_fisher_precond = helpers["build_head_fisher_precond"]
    calibrate_dynamic_eval = helpers["calibrate_dynamic_eval"]
    eval_static_val_bpb = helpers["eval_static_val_bpb"]

    torch.manual_seed(m_args.seed)
    two_phase = bool(getattr(m_args, "two_phase_data", 1))
    resampler_p2 = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=m_args.seed + 777)
    resampler_p1 = GoldenEpochResampler(p_inc_p1, repo_ids, holdout_set, seed=m_args.seed + 1777) if two_phase else resampler_p2

    # 1. Build OOM-safe 3-Stage schedule respecting `--max_b_local`
    T_final = int(m_args.seq_len)
    B_final = max(world, (int(m_args.batch) // world) * world)
    max_loc_cap = max(1, int(m_args.max_b_local)) * T_final

    def _cap_B(T_s: int, B_want: int) -> int:
        max_bl = max(1, max_loc_cap // max(1, T_s))
        bl = min(max(1, B_want // world), max_bl)
        return bl * world

    if m_args.prog_3stage and T_final >= 512 and (member_max_steps == 0 or member_max_steps >= 6):
        if T_final <= 32768:
            T1 = max(128, T_final // 2)
            B1 = _cap_B(T1, B_final * 2)
            T2 = T_final
            B2 = _cap_B(T2, B_final)
            T3 = T_final
            B3 = _cap_B(T3, B_final * 2)
        else:
            T1 = max(128, T_final // 4)
            B1 = _cap_B(T1, B_final * 2)
            T2 = max(256, T_final // 2)
            B2 = _cap_B(T2, B_final)
            T3 = T_final
            B3 = _cap_B(T3, B_final)
        stages = [
            (T1, B1, float(m_args.stage1_end)),
            (T2, B2, float(m_args.stage2_end)),
            (T3, B3, 2.0),
        ]
    else:
        stages = [(T_final, _cap_B(T_final, B_final), 2.0)]

    max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)

    arch_name = str(getattr(m_args, "arch", "mhgau")).lower()
    is_inkling = arch_name == "inkling2"

    win_sched = [int(x.strip()) for x in m_args.window_schedule.split(",") if x.strip()] if m_args.window_schedule else None
    holo_gammas = tuple(float(x.strip()) for x in m_args.holo_gammas.split(",") if x.strip())
    layer_windows = []
    if is_inkling:
        sw_ik = int(getattr(m_args, "sliding_window_size", 1024))
        for l_i in range(m_args.layers):
            layer_windows.append(-1 if ((l_i + 1) % 6 == 0) else sw_ik)
    else:
        for l_i in range(m_args.layers):
            if win_sched:
                w_raw = int(win_sched[l_i % len(win_sched)])
                layer_windows.append(-1 if (w_raw < 0 or l_i == m_args.layers - 1) else w_raw)
            else:
                pat = m_args.window_pattern.upper()
                is_long = (pat[l_i % len(pat)] == "L") or (l_i == m_args.layers - 1)
                layer_windows.append(-1 if is_long else int(m_args.short_window))

    def pack_fn(T_stage: int, ep: int, phase_tag: int = 1):
        cw = min(int(m_args.ctx_warmup), T_stage // 4)
        use_p1 = two_phase and (int(phase_tag) == 1)
        return pack_epoch_sharded_bins(
            offs, T_stage, shard_of, eff_shards,
            resampler_p1 if use_p1 else resampler_p2,
            sess_hashes,
            one_win_per_sess=(False if use_p1 else bool(m_args.one_win_per_sess)),
            ctx_warmup=cw,
            epoch=ep,
            layer_windows=layer_windows,
            non_overlap_tiling=use_p1,
            jitter_stride=use_p1,
        )

    epoch_cache = {}
    for s_idx_c, (T_s, _, _) in enumerate(stages):
        p_tag = 2 if (two_phase and s_idx_c >= 2) else 1
        if (p_tag, T_s, 0) not in epoch_cache:
            epoch_cache[(p_tag, T_s, 0)] = pack_fn(T_s, 0, p_tag)

    # 2. Build member model (`MHGAU` or `Inkling2Model`)
    eot_id_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
    if is_inkling:
        import inkling2 as IK
        inter_dim = int(getattr(m_args, "inter", 2560))
        if inter_dim <= 0:
            inter_dim = int(m_args.mlp_dim)
        mcfg = dict(
            IK.INKLING_CONFIG,
            arch="inkling2",
            vocab=ctok.vocab_size,
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            eot_id=eot_id,
            hidden=int(m_args.hidden),
            inter=inter_dim,
            layers=int(m_args.layers),
            heads=int(m_args.heads),
            kv_heads=int(m_args.kv_heads),
            head_dim=int(m_args.head_dim),
            rope_dim=int(m_args.rope_dim),
            rope_theta=float(m_args.rope_theta),
            sliding_window_size=int(getattr(m_args, "sliding_window_size", 1024)),
            d_rel=int(getattr(m_args, "d_rel", 16)),
            rel_extent=int(getattr(m_args, "rel_extent", 1024)),
            n_layers_per_attn_res_block=int(getattr(m_args, "n_layers_per_attn_res_block", 3)),
            loop_start=int(getattr(m_args, "loop_start", 3)),
            loop_end=int(getattr(m_args, "loop_end", 9)),
            loop_num_passes=int(getattr(m_args, "loop_num_passes", 3)),
            loop_gate_rank=int(getattr(m_args, "loop_gate_rank", 32)),
            moe_experts=int(getattr(m_args, "moe_experts", 0)),
            moe_top_k=int(getattr(m_args, "moe_top_k", 2)),
            moe_shared_inter=int(getattr(m_args, "moe_shared_inter", 1024)),
            moe_exp_inter=int(getattr(m_args, "moe_exp_inter", 1024)),
            moe_start_layer=int(getattr(m_args, "moe_start_layer", int(getattr(m_args, "loop_start", 3)))),
            moe_end_layer=int(getattr(m_args, "moe_end_layer", int(getattr(m_args, "loop_end", 9)))),
            moe_balance_gamma=float(getattr(m_args, "moe_balance_gamma", 0.004)),
            moe_sqrt_gate=bool(int(getattr(m_args, "moe_sqrt_gate", 1))),
            emb_drop=float(m_args.emb_drop),
            mlp_drop=float(m_args.mlp_drop),
            seq_len=T_final,
        )
        model = IK.Inkling2Model(mcfg).to(device)
        model.reset_parameters(m_args.seed)
        if m_args.compile and device.type == "cuda":
            IK.compile_blocks()
        fa3_glob, fa3_win = IK._HAS_TRITON, IK._HAS_TRITON
    else:
        mcfg = dict(
            M.CONFIG,
            arch="mhgau",
            vocab=ctok.vocab_size,
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            eot_id=eot_id,
            layers=m_args.layers,
            hidden=m_args.hidden,
            mlp_dim=m_args.mlp_dim,
            heads=m_args.heads,
            kv_heads=m_args.kv_heads,
            gate_groups=m_args.gate_groups,
            head_dim=m_args.head_dim,
            rope_dim=m_args.rope_dim,
            seq_len=T_final,
            short_window=m_args.short_window,
            window_pattern=m_args.window_pattern,
            window_schedule=win_sched,
            rope_theta=m_args.rope_theta,
            unet_skips=bool(m_args.unet_skips),
            global_shift_nope=bool(m_args.global_shift_nope),
            diag_beta_low=m_args.diag_beta_low,
            diag_beta_high=m_args.diag_beta_high,
            use_ctw_isocopy=bool(m_args.use_ctw_isocopy),
            use_holo=bool(m_args.use_holo),
            use_lexmix_v=bool(m_args.use_lexmix_v),
            use_ssmax=bool(m_args.use_ssmax),
            use_ptr_sink=bool(m_args.use_ptr_sink),
            use_recency=bool(m_args.use_recency),
            use_lexsym_init=bool(m_args.use_lexsym_init),
            moe_experts=int(getattr(m_args, "moe_experts", 0)),
            moe_top_k=int(getattr(m_args, "moe_top_k", 2)),
            moe_shared_inter=int(getattr(m_args, "moe_shared_inter", 1024)),
            moe_exp_inter=int(getattr(m_args, "moe_exp_inter", 512)),
            moe_start_layer=int(getattr(m_args, "moe_start_layer", 4)),
            moe_end_layer=int(getattr(m_args, "moe_end_layer", int(m_args.layers))),
            moe_balance_gamma=float(getattr(m_args, "moe_balance_gamma", 0.004)),
            moe_sqrt_gate=bool(int(getattr(m_args, "moe_sqrt_gate", 1))),
            s_iso_init=float(m_args.s_iso_init),
            ctw0_diag_init=float(m_args.ctw0_diag_init),
            ctw0_bias_init=float(m_args.ctw0_bias_init),
            holo_gammas=holo_gammas,
            atom_init=float(m_args.atom_init),
            use_layout_rope=bool(m_args.use_layout_rope),
            emb_drop=float(m_args.emb_drop),
            mlp_drop=float(m_args.mlp_drop),
        )
        model = M.MHGAU(mcfg).to(device)
        model.reset_parameters(m_args.seed)
        if mcfg["use_layout_rope"]:
            model.set_layout_lut(LY.token_layout(ctok))
        _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])

    if bool(getattr(m_args, "use_surface_emb", 1)) and (int(m_args.hidden) % 8 == 0):
        import lexical as LX
        s_rows = LX.surface_rows(ctok.pb, tagger.canon_lut, ctok.special_tokens.values())
        model.surface_rows = s_rows.to(device)
        if rank == 0:
            print(
                f"[m{member_idx} lexical] grouped_card={[int(torch.unique(s_rows[:, i]).numel()) for i in range(3)]}",
                flush=True,
            )

    if shared.get("pmi_fitted") is not None:
        import lexical as LX
        n_in, n_out = LX.install_pmi_init(
            model.embed.weight, model.lm_head.weight, shared["pmi_fitted"],
            special_ids=ctok.special_tokens.values(),
        )
        if rank == 0:
            print(f"[m{member_idx} pmi_init] installed rank={shared['pmi_fitted'][0].shape[1]} active=(in={n_in}, out={n_out})", flush=True)

    if not m_args.smem_ce and device.type == "cuda":
        CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
    smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, m_args.hidden, device) if m_args.smem_ce else False

    if m_args.compile and device.type == "cuda":
        OZ.compile_optim_helpers()

    if is_inkling:
        import inkling2 as IK
        opt = IK.InklingMuonH(
            model, rank=rank, world=world,
            horizon_b2=bool(m_args.horizon_b2),
            mom_warm_steps=200,
            emb_wd=float(m_args.emb_wd),
        )
    else:
        opt = OZ.ShardedSplitMuonH(
            model, rank=rank, world=world,
            horizon_b2=bool(m_args.horizon_b2),
            mom_warm_steps=200,
            emb_wd=float(m_args.emb_wd),
        )
    if m_args.compile and device.type == "cuda":
        opt.warmup_compiled_helpers()
    rope_cos, rope_sin = M.rope_tables(T_final, m_args.rope_dim, m_args.rope_theta, device)

    use_synth_resp = bool(m_args.use_synth_resp)
    canon_lut_gpu = esc_lut_gpu = None
    if use_synth_resp:
        canon_t, proj_t = PT.tables(ctok, tagger.canon_lut)
        canon_lut_gpu = canon_t.to(device=device, dtype=torch.long)
        esc_lut_gpu = proj_t[1].to(device=device, dtype=torch.long)

    # 3. Detached-head TF-MTP-{2,3}
    use_mtp = (m_args.mtp2_weight > 0.0 or m_args.mtp3_weight > 0.0) and int(m_args.mtp_cap) > 0
    mtp_cap = min(int(m_args.mtp_cap), max_local_toks)
    if use_mtp:
        mtp_mod = ToolCallMTPAdapter(m_args.hidden, eps=mcfg["eps"]).to(device)
        mtp_mod.init_weights(m_args.seed)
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
            chunk=mtp_cap, vocab=ctok.vocab_size, hidden=m_args.hidden, device=device, world=1, alloc_wgrad=False
        )
        mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
    else:
        mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
        mtp_params = []

    w_dead_lut = torch.tensor([m_args.w_tool, 0.0, 0.0, m_args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, m_args.w_sys, m_args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, m_args.w_copy_src], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
    n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
    # Synthesis-specialist EM mode disables conjugate smoothing so exact posterior responsibility activates from step 1
    has_conj_vocab = (not use_synth_resp) and (n_conj_pairs > 0) and (m_args.beta_conj_max > 0.0)

    ce_chunk_eff = min(int(m_args.ce_chunk), max_local_toks)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=m_args.hidden, device=device, world=world
    )
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]

    base_scale = (512.0 / m_args.hidden) ** 0.5 * m_args.lr_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    head_works = []
    anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
    anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
    use_direct_leaf = (not is_inkling) and ((device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON))

    def compute_aux_schedules(t_frac: float):
        if t_frac <= m_args.anneal_start:
            af_dead, af_src = 1.0, 1.0
        else:
            a_prog = min(1.0, max(0.0, (t_frac - m_args.anneal_start) / max(1e-6, 1.0 - m_args.anneal_start)))
            af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
            af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

        p_cal = min(1.0, max(0.0, (t_frac - m_args.stage2_end) / 0.20))
        w6_cur = (1.0 - p_cal) * m_args.w_args_synth + p_cal * m_args.w_args
        w7_cur = (1.0 - p_cal) * m_args.w_args_copy + p_cal * m_args.w_args

        if t_frac >= m_args.stage2_end:
            stg12_scale = 0.0
        elif t_frac <= m_args.stage1_end:
            stg12_scale = 1.0
        else:
            stg12_scale = 1.0 - (t_frac - m_args.stage1_end) / max(1e-6, m_args.stage2_end - m_args.stage1_end)

        beta_conj_cur = (m_args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
        lam2_cur = (m_args.mtp2_weight * stg12_scale) if use_mtp else 0.0
        lam3_cur = (m_args.mtp3_weight * stg12_scale) if use_mtp else 0.0
        return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

    def run_step(
        batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
        t_frac_cur: float = 0.0, batch_mult: float = 1.0, emb_wd_scale: float = 1.0,
    ):
        ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple
        vf = valid.to(torch.float32)
        cat_idx = cat_tgt.long()
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur)

        w_lut_cur = (
            af_dead * w_dead_lut
            + af_cur * w_ctx_lut
            + af_src * w_src_lut
            + w6_cur * w_synth_lut
            + w7_cur * w_copy_lut
        )
        w_tot = w_lut_cur.index_select(0, cat_idx) * vf
        a_mask_base = ((cat_tgt == 6) | (cat_tgt == 7)).to(torch.float32) * vf
        if use_synth_resp:
            resp_odds = SP.target_odds(ids, tgt, pos_ids, canon_lut_gpu, esc_lut_gpu)
            a_mask = a_mask_base + a_mask_base * (resp_odds * float(m_args.resp_scale))
        else:
            a_mask = a_mask_base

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
                w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                k2 = min(mtp_cap, N_loc - 1)
                w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                w2_sum = w2_sel.sum()
            if lam3_cur > 0.0 and N_loc >= 3:
                valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                k3 = min(mtp_cap, N_loc - 2)
                w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                w3_sum = w3_sel.sum()

        w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
        w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if (use_ddp and world > 1) else None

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

        loss_main = CK.FusedDenseBF16CE.apply(
            h, opt.head_act, tgt, w_tot, a_mask,
            w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
            conj_tgt, beta_conj_cur, True,
        )

        total_loss = loss_main
        if mtp_active:
            W_det = opt.head_act.detach()
            if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                m2 = idx2.numel()
                with torch.no_grad():
                    e2 = model.embed_tokens(tgt.index_select(0, idx2)).detach()
                z2 = mtp_mod.head2(h.index_select(0, idx2), e2)
                loss2 = CK.FusedDenseBF16CE.apply(
                    z2, W_det, tgt.index_select(0, idx2 + 1), w2_sel, mtp_zero_amask[:m2],
                    w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                )
                total_loss = total_loss + lam2_cur * loss2
            if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                m3 = idx3.numel()
                with torch.no_grad():
                    e3a = model.embed_tokens(tgt.index_select(0, idx3)).detach()
                    e3b = model.embed_tokens(tgt.index_select(0, idx3 + 1)).detach()
                z3 = mtp_mod.head3(h.index_select(0, idx3), e3a, e3b)
                loss3 = CK.FusedDenseBF16CE.apply(
                    z3, W_det, tgt.index_select(0, idx3 + 2), w3_sel, mtp_zero_amask[:m3],
                    w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                )
                total_loss = total_loss + lam3_cur * loss3

        total_loss.backward()

        mtp_work = None
        if mtp_active and use_ddp and world > 1:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        if (not is_inkling) and (not use_direct_leaf):
            for l_idx, blk in enumerate(model.layers):
                w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf = opt.bf16_layer_views[l_idx]
                w_uvqk_leaf.grad = torch.cat(
                    [blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0
                )
                wo_leaf.grad = blk.w_o.weight.grad
                if blk.mlp_dim > 0 and w_gu_leaf is not None:
                    w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
                    w_down_leaf.grad = blk.w_down.weight.grad
            if opt.w_ve_all_leaf is not None:
                opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0)
            for p in opt.muon_params:
                p.grad = None

        st = opt.step(
            lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, emb_wd_scale=emb_wd_scale,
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

        if (not is_inkling) and (not use_direct_leaf):
            opt.sync_fp32_to_model()
        return loss_main, st

    # 4. Unclocked kernel/allocator warmup
    model.train()
    init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
    seen_shapes = set()
    for s_i, (T_s, B_s, _) in enumerate(stages):
        if device.type != "cuda" and s_i > 0:
            break
        if (T_s, B_s) in seen_shapes:
            continue
        seen_shapes.add((T_s, B_s))
        n_warm = 2 if (s_i == 0 and m_args.compile and device.type == "cuda") else 1
        warm_tf = 0.05 if s_i < 2 else 0.80
        warm_loader = StageLoader(
            toks, cats_mmap, T_s, B_s, rank, world, m_args.seed + 1000,
            ctok.bos_id, ctok.eos_id, m_args.work_match_block, epoch_cache, pack_fn,
            phase_tag=(2 if (two_phase and s_i >= 2) else 1),
        )
        for _ in range(n_warm):
            b_warm = warm_loader.next(device)
            run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
        warm_loader.stop()

    model.load_state_dict(init_sd)
    del init_sd
    if use_mtp and init_mtp_sd is not None:
        mtp_mod.load_state_dict(init_mtp_sd)
        del init_mtp_sd
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
    opt.reset_from_model()
    opt.zero_grads()

    cur_stage_idx = 0
    cur_T, cur_B, cur_end_frac = stages[0]
    base_bt = float(max(1, cur_T * cur_B))
    cur_batch_mult = 1.0
    loader = StageLoader(
        toks, cats_mmap, cur_T, cur_B, rank, world, m_args.seed + 1000,
        ctok.bos_id, ctok.eos_id, m_args.work_match_block, epoch_cache, pack_fn,
        start_ep=0, start_frac=0.0, phase_tag=1,
    )
    first_batch = loader.next(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    if use_ddp:
        dist.barrier()

    ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
    if rank == 0:
        ctrl_t[0] = float(clock.total())
    if use_ddp:
        dist.broadcast(ctrl_t, src=0)
    member_start_clock = float(ctrl_t.item())

    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters())
        print(
            f"[member {member_idx}:{member_name}] arch={arch_name} params={n_params/1e6:.2f}M "
            f"L={m_args.layers} D={m_args.hidden} dff={mcfg.get('inter', mcfg.get('mlp_dim', 0))} H={m_args.heads} "
            f"layout2d={int(mcfg.get('use_layout_rope', False))} synth_resp={int(use_synth_resp)} "
            f"reg=(wd={m_args.emb_wd},ed={m_args.emb_drop},md={m_args.mlp_drop}) "
            f"budget={member_budget_s:.1f}s stages={[(t, b, e) for (t, b, e) in stages]} "
            f"FA3=({fa3_glob},{fa3_win}) smem_ce={smem_ok}",
            flush=True,
        )

    # Dual-Window Cooldown SWA target fractions (CPU-accumulated on rank 0 -> 0 extra GPU VRAM!)
    use_swa = (0.0 < float(m_args.swa_start) < 0.995) and int(m_args.swa_max_ckpts) >= 2 and len(val_texts) > 0
    swa_late_start = max(float(m_args.swa_start), float(getattr(m_args, "swa_late_start", 0.90)))
    if use_swa:
        n_snaps = int(m_args.swa_max_ckpts)
        swa_targets = np.linspace(float(m_args.swa_start), 0.992, n_snaps).tolist()
    else:
        swa_targets = []
    swa_next_i = 0
    swa_wide_cpu = None
    swa_wide_cnt = 0
    swa_late_cpu = None
    swa_late_cnt = 0
    base_emb_drop = float(m_args.emb_drop)
    base_mlp_drop = float(m_args.mlp_drop)
    drop_cd_start = float(getattr(m_args, "drop_cd_start", 0.78))
    drop_cd_end = float(getattr(m_args, "drop_cd_end", 0.94))
    moe_bias_frozen = False
    moe_freeze_at = min(0.78, float(m_args.swa_start)) if float(m_args.swa_start) > 0.0 else 0.78

    step = 0
    stage_steps = 0
    stage_start_s = 0.0
    total_tokens = 0
    stage_log = []
    elapsed_m = 0.0
    avg_dt = 0.08
    last_sync_step = 0
    last_sync_m = 0.0

    try:
        while True:
            step += 1
            stage_steps += 1
            total_tokens += cur_B * cur_T
            batch_cur = first_batch if step == 1 else loader.next(device)
            if step == 1:
                first_batch = None

            clock.start()
            if member_max_steps > 0:
                t_frac_sched = (step - 0.5) / float(max(1, member_max_steps))
            else:
                est_m = last_sync_m + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_m / max(1.0, member_budget_s))

            lr_cur, af_cur, mom_cd_cur = clock_wsd_schedule(
                step=step,
                t_frac=t_frac_sched,
                peak_lr=peak_lr,
                warmup_steps=m_args.warmup_steps,
                wsd_decay=m_args.wsd_decay,
                min_lr_frac=m_args.min_lr_frac,
                anneal_start=m_args.anneal_start,
                anneal_min=anneal_min,
                mom_cooldown=bool(m_args.mom_cooldown),
                batch_mult=cur_batch_mult,
                stage_steps=stage_steps,
                crit_batch_exp=m_args.crit_batch_exp,
                sde_ramp_steps=m_args.sde_ramp_steps,
            )
            ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * ratio

            # Linearly anneal dropout to 0.0 during WSD cooldown (outside torch.compile -> 0 recompiles,
            # eliminates train/eval mismatch across the [0.92..0.99] SWA basin).
            if base_emb_drop > 0.0 or base_mlp_drop > 0.0:
                if t_frac_sched <= drop_cd_start:
                    d_mult = 1.0
                elif t_frac_sched >= drop_cd_end:
                    d_mult = 0.0
                else:
                    d_mult = (drop_cd_end - t_frac_sched) / max(1e-6, drop_cd_end - drop_cd_start)
                if is_inkling:
                    model.drop_scale = d_mult
                else:
                    model.emb_drop = base_emb_drop * d_mult
                    cur_md = base_mlp_drop * d_mult
                    for _blk in model.layers:
                        _blk.mlp_drop = cur_md

            if (not moe_bias_frozen) and t_frac_sched >= moe_freeze_at and hasattr(model, "set_moe_freeze_bias"):
                model.set_moe_freeze_bias(True)
                moe_bias_frozen = True

            emb_wd_scale = max(0.0, 1.0 - t_frac_sched / max(1e-6, drop_cd_start))
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, emb_wd_scale=emb_wd_scale,
            )

            go = clock.stop()

            near_boundary = (
                step <= 4
                or (step % 8 == 0)
                or (not go)
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (swa_next_i < len(swa_targets) and t_frac_sched >= swa_targets[swa_next_i] - 0.01)
                or (member_max_steps == 0 and elapsed_m >= max(0.0, member_budget_s - 24.0))
            )
            if near_boundary:
                if rank == 0:
                    ctrl_t[0] = float(clock.total()) - member_start_clock
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_m = max(0.0, float(ctrl_t.item()))
                if step > last_sync_step:
                    avg_dt = max(1e-4, (new_m - last_sync_m) / float(step - last_sync_step))
                last_sync_m = new_m
                last_sync_step = step
                elapsed_m = new_m
            else:
                elapsed_m = last_sync_m + (step - last_sync_step) * avg_dt

            # CPU-accumulated Dual-Window cooldown SWA snapshot (ONLY on near_boundary where elapsed_m is broadcast bit-identically!)
            t_frac_now = (step / float(max(1, member_max_steps))) if member_max_steps > 0 else (elapsed_m / max(1.0, member_budget_s))
            if near_boundary and swa_next_i < len(swa_targets) and t_frac_now >= swa_targets[swa_next_i]:
                while swa_next_i < len(swa_targets) and t_frac_now >= swa_targets[swa_next_i]:
                    swa_next_i += 1
                opt.sync_fp32_to_model()
                if rank == 0:
                    sd_snap = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
                    if swa_wide_cpu is None:
                        swa_wide_cpu = {k: v.clone() for k, v in sd_snap.items()}
                    else:
                        for k, v in sd_snap.items():
                            swa_wide_cpu[k].add_(v)
                    swa_wide_cnt += 1
                    if t_frac_now >= swa_late_start:
                        if swa_late_cpu is None:
                            swa_late_cpu = {k: v.clone() for k, v in sd_snap.items()}
                        else:
                            for k, v in sd_snap.items():
                                swa_late_cpu[k].add_(v)
                        swa_late_cnt += 1
                    del sd_snap

            if rank == 0 and (step == 1 or step % m_args.log_every == 0 or not go):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                stg_dt = max(1e-6, elapsed_m - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                moe_ld = model.moe_load_summary() if hasattr(model, "moe_load_summary") else None
                moe_str = f" moe=({moe_ld[0]:.2f},{moe_ld[1]:.2f})" if moe_ld is not None else ""
                print(
                    f"[m{member_idx}] step={step:5d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={elapsed_m:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} af={af_cur:.2f} swa=({swa_wide_cnt},{swa_late_cnt}) "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f}){moe_str}",
                    flush=True,
                )

            stop_wall = (member_max_steps == 0 and elapsed_m >= member_budget_s)
            if not go or stop_wall or (member_max_steps > 0 and step >= member_max_steps):
                stg_dt = max(1e-6, elapsed_m - stage_start_s)
                stage_log.append({
                    "stage": cur_stage_idx + 1, "T": cur_T, "B": cur_B, "steps": stage_steps,
                    "end_s": round(elapsed_m, 2), "step_s": round(stg_dt / max(1, stage_steps), 5),
                    "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                })
                break

            if cur_stage_idx + 1 < len(stages) and t_frac_now >= cur_end_frac:
                if member_max_steps == 0 and not near_boundary:
                    if rank == 0:
                        ctrl_t[0] = float(clock.total()) - member_start_clock
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_m = max(0.0, float(ctrl_t.item()))
                    last_sync_m = elapsed_m
                    last_sync_step = step
                    t_frac_now = elapsed_m / max(1.0, member_budget_s)
                if t_frac_now >= cur_end_frac:
                    ep_next, frac_next = loader.cursor_state(stage_steps)
                    stg_dt = max(1e-6, elapsed_m - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1, "T": cur_T, "B": cur_B, "steps": stage_steps,
                        "end_s": round(elapsed_m, 2), "step_s": round(stg_dt / max(1, stage_steps), 5),
                        "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                        "handoff": (int(ep_next), round(float(frac_next), 4)),
                    })
                    loader.stop()
                    cur_stage_idx += 1
                    cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    stage_start_s = elapsed_m
                    next_phase = 2 if (two_phase and cur_stage_idx >= 2) else 1
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, m_args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, m_args.work_match_block, epoch_cache, pack_fn,
                        start_ep=(0 if (two_phase and cur_stage_idx == 2) else ep_next),
                        start_frac=(0.0 if (two_phase and cur_stage_idx == 2) else frac_next),
                        phase_tag=next_phase,
                    )
                    if rank == 0:
                        print(f"[m{member_idx} stage->{cur_stage_idx+1}] t={elapsed_m:.2f}s step={step} T={cur_T} B={cur_B} phase={next_phase}", flush=True)
    finally:
        loader.stop()

    if device.type == "cuda":
        torch.cuda.synchronize()
        max_mem_gb = float(torch.cuda.max_memory_allocated(device)) / 1e9
    else:
        max_mem_gb = 0.0
    t_member_done = elapsed_m
    if rank == 0:
        print(f"[m{member_idx} done_train] steps={step} toks={total_tokens/1e9:.3f}B clock={t_member_done:.1f}s max_mem_gb={max_mem_gb:.2f}", flush=True)

    del ce_ws
    if mtp_ws is not None:
        del mtp_ws, mtp_mod, mtp_opt, mtp_flat_buf
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if is_inkling:
        IK.uncompile_blocks()
    model.eval()
    row_nu_final = opt.sync_fp32_to_model()
    head_fisher = build_head_fisher_precond(
        row_nu_final, opt.cum_b2_head, prior_alpha=m_args.fisher_prior_alpha
    )
    del opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Gated Dual-Window 6-Arm Cooldown SWA selection (exact Hyperball Frobenius-sphere retraction)
    swa_info = {"enabled": False, "n_wide": int(swa_wide_cnt), "n_late": int(swa_late_cnt)}
    best_val_bpb = None
    if use_swa and len(val_texts) > 0:
        has_swa_box = [swa_wide_cnt >= 2, swa_late_cnt >= 1]
        if use_ddp and world > 1:
            dist.broadcast_object_list(has_swa_box, src=0)
        has_wide, has_late = bool(has_swa_box[0]), bool(has_swa_box[1])
        if has_wide:
            bpb_final = eval_static_val_bpb(model, ctok, val_texts, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode)
            final_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if rank == 0 else None
            _sphere_suffixes = (
                ".w_u.weight", ".w_v.weight", ".w_q.weight", ".w_k.weight", ".w_o.weight",
                ".w_gate.weight", ".w_up.weight", ".w_down.weight", ".w_ve.weight",
                ".moe.sh_gu.weight", ".moe.sh_down.weight",
            )
            _sphere_3d_suffixes = (".moe.w_gu", ".moe.w_down")

            def _make_sphere_blend(w_wide: float, w_late: float, w_fin: float):
                if rank != 0:
                    return None
                d_wide = float(swa_wide_cnt + 1)
                d_late = float(swa_late_cnt + 1)
                out_sd = {}
                for k, v_fin in final_sd_cpu.items():
                    if not v_fin.is_floating_point():
                        out_sd[k] = v_fin
                        continue
                    v_fin_f = v_fin.float()
                    avg = w_fin * v_fin_f
                    if w_wide > 0.0:
                        avg = avg + w_wide * ((swa_wide_cpu[k] + v_fin_f) / d_wide)
                    if w_late > 0.0 and swa_late_cpu is not None:
                        avg = avg + w_late * ((swa_late_cpu[k] + v_fin_f) / d_late)
                    if k == "lm_head.weight" or (v_fin.ndim == 2 and (k.endswith(_sphere_suffixes) or (is_inkling and k.startswith("layers.")))):
                        r_tgt = v_fin_f.norm()
                        r_avg = avg.norm().clamp_min(1e-12)
                        avg = avg * (r_tgt / r_avg)
                    elif v_fin.ndim == 3 and k.endswith(_sphere_3d_suffixes):
                        # Per-expert Frobenius-sphere retraction matching per-expert Hyperball MuonH
                        r_tgt = v_fin_f.flatten(1).norm(dim=-1).view(-1, 1, 1)
                        r_avg = avg.flatten(1).norm(dim=-1).clamp_min(1e-12).view(-1, 1, 1)
                        avg = avg * (r_tgt / r_avg)
                    out_sd[k] = avg.to(v_fin.dtype)
                return out_sd

            swa_candidates = [("wide_1.0", 1.0, 0.0, 0.0), ("wide_0.75", 0.75, 0.0, 0.25)]
            if has_late:
                swa_candidates.extend([
                    ("late_1.0", 0.0, 1.0, 0.0),
                    ("late_0.75", 0.0, 0.75, 0.25),
                    ("blend_wl", 0.5, 0.5, 0.0),
                ])
            else:
                swa_candidates.append(("wide_0.5", 0.5, 0.0, 0.5))

            swa_scores = {"final": bpb_final}
            best_name = "final"
            best_bpb = bpb_final
            best_sd_cpu = final_sd_cpu
            loaded_name = "final"
            for cand_name, ww, wl, wf in swa_candidates:
                cand_sd = _make_sphere_blend(ww, wl, wf)
                _broadcast_state_dict(model, cand_sd, rank, world, use_ddp, device)
                loaded_name = cand_name
                cand_bpb = eval_static_val_bpb(model, ctok, val_texts, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode)
                swa_scores[cand_name] = cand_bpb
                if cand_bpb < best_bpb - (1e-5 if best_name == "final" else 0.0):
                    if best_sd_cpu is not final_sd_cpu and best_sd_cpu is not None:
                        del best_sd_cpu
                    best_name = cand_name
                    best_bpb = cand_bpb
                    best_sd_cpu = cand_sd
                else:
                    del cand_sd
            if loaded_name != best_name:
                _broadcast_state_dict(model, best_sd_cpu, rank, world, use_ddp, device)

            best_val_bpb = best_bpb
            swa_info = {
                "enabled": True,
                "chosen": best_name,
                "n_wide": int(swa_wide_cnt) + 1,
                "n_late": int(swa_late_cnt) + (1 if has_late else 0),
                "scores": {k: round(v, 6) for k, v in swa_scores.items()},
                "gain_bpb": round(bpb_final - best_bpb, 6),
            }
            if rank == 0:
                print(f"[m{member_idx} swa_gate] {swa_info}", flush=True)
            if best_sd_cpu is not final_sd_cpu and best_sd_cpu is not None:
                del best_sd_cpu
            del final_sd_cpu, swa_wide_cpu
            if swa_late_cpu is not None:
                del swa_late_cpu

    # Fold compile-away disjoint surface embedding channels back into ordinary `embed.weight` (zero inference cost)
    if getattr(model, "surface_rows", None) is not None:
        model.fold_surface_rows()

    # 5b. Matched Group-B Memorization-Gap Probe (`train_seen_bpb` vs `unseen_val_bpb` after SWA)
    mem_gap_info = {}
    if len(train_probe_texts) > 0 and len(val_texts) > 0:
        bpb_val_post = best_val_bpb if best_val_bpb is not None else eval_static_val_bpb(
            model, ctok, val_texts, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode
        )
        bpb_tr_post = eval_static_val_bpb(
            model, ctok, train_probe_texts, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode
        )
        mem_gap_info = {
            "train_seen_bpb": round(bpb_tr_post, 6),
            "unseen_val_bpb": round(bpb_val_post, 6),
            "gap_bpb": round(bpb_val_post - bpb_tr_post, 6),
            "n_train_probe": len(train_probe_texts),
            "n_val_probe": len(val_texts),
        }
        if rank == 0:
            print(
                f"[m{member_idx} mem_gap] train_seen={bpb_tr_post:.6f} unseen_val={bpb_val_post:.6f} "
                f"gap={bpb_val_post - bpb_tr_post:+.6f}",
                flush=True,
            )

    # 6. Per-member Zero-Stale-KV Final-SwiGLU + 3TS Spherical-Head TTA calibration
    dyn_cfg = {"enabled": False, "lr_head": 0.0}
    dyn_info = {"status": "disabled"}
    if bool(m_args.dyn_eval) and len(val_texts) > 0:
        dyn_cfg, dyn_info = calibrate_dynamic_eval(
            model, ctok, head_fisher, val_texts,
            seq_len=T_final, dyn_chunk=m_args.dyn_chunk,
            device=device, rank=rank, world=world, use_ddp=use_ddp,
            smoke_mode=smoke_mode,
        )
        if rank == 0:
            print(f"[m{member_idx} dyn_cal] {dyn_info}", flush=True)

    summary = {
        "name": member_name,
        "steps": step,
        "total_tokens": int(total_tokens),
        "clock_s": round(t_member_done, 3),
        "mean_step_s": round(t_member_done / max(1, step), 5),
        "tokens_per_s": int(round(total_tokens / max(1e-6, t_member_done))),
        "stages": stage_log,
        "smem_ce": bool(smem_ok),
        "max_mem_gb": round(max_mem_gb, 2),
        "swa": swa_info,
        "mem_gap": mem_gap_info,
        "dyn_calibration": dyn_info,
    }
    return model, head_fisher, mcfg, dyn_cfg, summary
