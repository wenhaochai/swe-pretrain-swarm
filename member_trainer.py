"""Single-member trainer supporting both `Inkling 2 Mini` and `MHGAU` trunks (`sr-35/exp17`).

Strictly pure-static causal training (`test_time_adaptation=false`). Shares retokenized corpus,
0-repo-overlap splits, DualSurface LUTs, and ExtraShardStreamer across all ensemble members.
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

from nanotb import clock
import cuda_kernels as CK
import data_utils as DU
import extra_bash_norm as EBN
import inkling_model as IM
import inkling_optim as IO
import mhgau_model as MM
import mhgau_optim as MO


def _reg_decay_scale(t_frac: float, start: float, end: float, min_frac: float = 0.0) -> float:
    mf = float(min_frac)
    if t_frac <= start:
        return 1.0
    if t_frac >= end:
        return mf
    p = max(0.0, min(1.0, (t_frac - start) / max(1e-6, end - start)))
    return mf + (1.0 - mf) * (1.0 - p)


def _lookup_embed_det(model, ids_1d: torch.Tensor, emb_surf_owners):
    W_e = model.embed.weight.detach()
    if emb_surf_owners is None:
        return W_e.index_select(0, ids_1d)
    D_e = W_e.shape[1]
    d0, d1, d2 = D_e // 2, D_e // 4, D_e // 8
    c1, c2 = d0 + d1, d0 + d1 + d2
    return torch.cat((
        F.embedding(ids_1d, W_e[:, :d0]),
        F.embedding(emb_surf_owners[1, ids_1d], W_e[:, d0:c1]),
        F.embedding(emb_surf_owners[2, ids_1d], W_e[:, c1:c2]),
        F.embedding(emb_surf_owners[3, ids_1d], W_e[:, c2:D_e]),
    ), dim=-1)


@torch.no_grad()
def eval_member_docs_bpb(
    arch: str,
    model,
    docs,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    fixed_N_loc: int,
    bos_id: int,
    eos_id: int,
    eot_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    rope_cos=None,
    rope_sin=None,
):
    """Exact pure-static sliding-window (`L=seq_len, S=seq_len//2`) BPB evaluation for either trunk."""
    was_train = model.training
    model.eval()
    model.mark_weights_dirty()
    W = model.effective_lm_head_weight(torch.bfloat16 if device.type == "cuda" else torch.float32).contiguous()
    hb = model.head_bias.float() if getattr(model, "head_bias", None) is not None else None
    S = max(1, seq_len // 2)
    eval_len = max(int(seq_len), int(fixed_N_loc))
    acc = torch.zeros(8, dtype=torch.float64, device=device)

    for d_i in range(rank, len(docs), max(1, world)):
        ids_np, cats_np = docs[d_i]
        n = len(ids_np)
        if n < 2:
            continue
        lo = 0
        prev_scored = 0
        while True:
            hi = min(n, lo + seq_len)
            w_ids = ids_np[lo:hi]
            w_cats = cats_np[lo:hi]
            L = len(w_ids)
            if L >= 2:
                if arch == "inkling":
                    if L < eval_len:
                        ids_pad = np.full(eval_len, eos_id, dtype=np.int64)
                        ids_pad[:L] = w_ids
                        ids_t = torch.from_numpy(ids_pad).to(device=device, dtype=torch.long)
                    else:
                        ids_t = torch.from_numpy(w_ids).to(device=device, dtype=torch.long)
                    cu, mx = IM.doc_boundaries(ids_t.view(1, eval_len), eos_id=eos_id)
                    h = model.hidden(ids_t, cu, max(1, mx))[:L]
                    ids_flat = ids_t[:L]
                else:
                    ids_t = torch.from_numpy(w_ids).to(device=device, dtype=torch.long).unsqueeze(0)
                    cu, mx, pos_ids, doc_keep = MM.doc_boundaries_and_pos(ids_t, eos_id=eos_id)
                    cos = rope_cos.index_select(0, pos_ids)
                    sin = rope_sin.index_select(0, pos_ids)
                    ids_flat = ids_t.reshape(-1)
                    lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                    sl = (~doc_keep) | (ids_flat == eot_id) if eot_id >= 0 else (~doc_keep)
                    h = model.hidden(ids_flat, cos, sin, doc_keep, cu, max(1, mx), log_pos=lp, sink_local=sl)

                t_start = max(1, prev_scored - lo)
                if t_start < L:
                    h_pred = h[t_start - 1 : L - 1]
                    tgt = ids_flat[t_start:L]
                    cat_t = torch.from_numpy(w_cats[t_start:L]).to(device=device, dtype=torch.uint8)
                    inp_prev = ids_flat[t_start - 1 : L - 1]
                    valid = (inp_prev != eos_id) & (tgt != eos_id)
                    nll = torch.empty(tgt.shape[0], dtype=torch.float32, device=device)
                    for c0 in range(0, tgt.shape[0], 4096):
                        c1 = min(tgt.shape[0], c0 + 4096)
                        logits_c = (h_pred[c0:c1] @ W.t()).float()
                        if hb is not None:
                            logits_c = logits_c + hb
                        nll[c0:c1] = F.cross_entropy(logits_c, tgt[c0:c1], reduction="none")
                    bts = pb_lens_gpu.index_select(0, tgt).to(torch.float64)
                    nll64 = nll.to(torch.float64)
                    m_s = valid & (cat_t == 6)
                    m_c = valid & (cat_t == 7)
                    m_a = m_s | m_c
                    m_x = valid & (~m_a)
                    acc[0] += nll64[m_a].sum()
                    acc[1] += bts[m_a].sum()
                    acc[2] += nll64[m_s].sum()
                    acc[3] += bts[m_s].sum()
                    acc[4] += nll64[m_c].sum()
                    acc[5] += bts[m_c].sum()
                    acc[6] += nll64[m_x].sum()
                    acc[7] += bts[m_x].sum()
            prev_scored = hi
            if hi >= n:
                break
            lo += S

    if use_ddp and world > 1:
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    if was_train:
        model.train()
    a = acc.cpu().tolist()
    il2 = 1.0 / math.log(2.0)
    return {
        "args_bpb": (a[0] * il2 / a[1]) if a[1] > 0 else float("nan"),
        "synth_bpb": (a[2] * il2 / a[3]) if a[3] > 0 else float("nan"),
        "copy_bpb": (a[4] * il2 / a[5]) if a[5] > 0 else float("nan"),
        "ctx_bpb": (a[6] * il2 / a[7]) if a[7] > 0 else float("nan"),
        "args_bytes": a[1],
    }


def _build_inkling_cfg(spec, V: int, bos_id: int, eos_id: int, eot_id: int, seq_len: int, args):
    hd = int(spec.get("head_dim", 64))
    d_rel = int(spec.get("d_rel", 16))
    return dict(
        IM.CONFIG,
        vocab=int(V),
        bos_id=int(bos_id),
        eos_id=int(eos_id),
        eot_id=int(eot_id),
        hidden=int(spec["hidden"]),
        inter=int(spec["mlp_dim"]),
        layers=int(spec["layers"]),
        heads=int(spec["heads"]),
        kv_heads=int(spec["kv_heads"]),
        head_dim=hd,
        seq_len=int(seq_len),
        sliding_window_size=int(spec.get("sliding_window", 1024)),
        d_rel=d_rel,
        rel_extent=int(spec.get("rel_extent", 1024)),
        qk_l2_clip_threshold=round(2.0 * math.sqrt(hd), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(d_rel), 6),
        sconv_kernel_size=int(spec.get("sconv_kernel", 4)),
        n_layers_per_attn_res_block=int(spec.get("attn_res_block", 4)),
        loop_start=int(spec.get("loop_start", 4)),
        loop_end=int(spec.get("loop_end", 12)),
        loop_num_passes=int(spec.get("loop_passes", 1)),
        loop_gate_rank=int(spec.get("loop_gate_rank", 32)),
        checkpoint_loop=bool(spec.get("checkpoint_loop", False)),
        indep_head_init=True,
        use_smear=True,
        sublayer_scale=True,
        attn_res_scale=2.0,
        mlp_res_scale=0.5,
        mlp_x0_scale=0.0,
        mlp_x0_learnable=False,
        v_x0_scale=0.0,
        v_x0_learnable=False,
        ar_reset_boundary=True,
        full_attn_period=int(spec.get("full_attn_period", 4)),
        full_attn_offset=int(spec.get("full_attn_offset", 3)),
        use_lexmix_v=False,
        ve_every=3,
        ve_bias_init=-3.0,
        use_fourier=bool(spec.get("use_fourier", True)),
        fourier_near=int(spec.get("fourier_near", 64)),
        fourier_nfreq=int(spec.get("fourier_nfreq", 32)),
        use_hydra_mem=bool(spec.get("use_hydra_mem", True)),
        hydra_source0=True,
        hydra_rows=int(spec.get("hydra_rows", 8192)),
        hydra_head_dim=int(spec.get("hydra_head_dim", 64)),
        hydra_heads=int(spec.get("hydra_heads", 2)),
        use_head_bias=(args.head_marginal != "none"),
        eps=1e-6,
    )


def _build_mhgau_cfg(spec, V: int, bos_id: int, eos_id: int, eot_id: int, seq_len: int, args):
    hd = int(spec.get("head_dim", 64))
    return {
        "vocab": int(V),
        "hidden": int(spec["hidden"]),
        "mlp_dim": int(spec["mlp_dim"]),
        "layers": int(spec["layers"]),
        "heads": int(spec["heads"]),
        "kv_heads": int(spec.get("kv_heads", spec["heads"])),
        "gate_groups": int(spec.get("gate_groups", 2)),
        "head_dim": hd,
        "rope_dim": int(spec.get("rope_dim", hd // 2)),
        "rope_theta": 1000000.0,
        "seq_len": int(seq_len),
        "short_window": 2048,
        "window_pattern": "SSSL",
        "window_schedule": list(spec.get("window_schedule", [1024, 2048, 4096, 2048, 8192, -1])),
        "unet_skips": True,
        "global_shift_nope": True,
        "diag_beta_low": 0.05,
        "diag_beta_high": 0.80,
        "use_ctw_isocopy": True,
        "use_holo": True,
        "use_lexmix_v": True,
        "use_ssmax": False,
        "use_ptr_sink": False,
        "use_recency": True,
        "use_lexsym_init": True,
        "s_iso_init": 0.25,
        "ctw0_diag_init": 0.5,
        "ctw0_bias_init": -2.0,
        "holo_gammas": [0.35, 0.65, 0.82],
        "atom_init": 0.25,
        "use_head_bias": (args.head_marginal != "none"),
        "eps": 1e-6,
        "bos_id": int(bos_id),
        "eos_id": int(eos_id),
        "eot_id": int(eot_id),
    }


def train_one_member(
    m_idx: int,
    n_members: int,
    spec: dict,
    m_out_dir: str,
    m_budget_s: float,
    hard_wall_deadline: float,
    shared: dict,
    args,
    rank: int,
    world: int,
    device: torch.device,
    use_ddp: bool,
):
    """Train one pure-static member (`inkling` or `mhgau`), select SWA/PEMA on val_sel, save to `m_out_dir`."""
    arch = str(spec["arch"])
    m_seed = int(args.seed) + int(spec["seed_delta"])
    torch.manual_seed(m_seed)
    np.random.seed(m_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(m_seed)

    if rank == 0:
        os.makedirs(m_out_dir, exist_ok=True)
    if use_ddp:
        dist.barrier()

    V = shared["V"]
    bos_id = shared["bos_id"]
    eos_id = shared["eos_id"]
    eot_id = shared["eot_id"]
    toks = shared["toks"]
    offs = shared["offs"]
    cats_mmap = shared["cats_mmap"]
    tagger = shared["tagger"]
    arg_blk_ps = shared["arg_blk_ps"]
    arg_blk_shift = shared["arg_blk_shift"]
    val_sel_docs = shared["val_sel_docs"]
    unseen_val_docs = shared["unseen_val_docs"]
    seen_train_docs = shared["seen_train_docs"]
    pb_lens_gpu = shared["pb_lens_gpu"]
    extra_streamer = shared["extra_streamer"]

    # Member-specific staggered Group B Data-v3 view (diversity across ensemble members)
    m_prop_alpha = float(spec.get("prop_alpha", args.argdense_prop_alpha))
    m_extra_p_max = float(spec.get("extra_p_max", args.extra_p_max))
    m_extra_a_start = float(spec.get("extra_anneal_start", args.extra_anneal_start))
    m_extra_a_end = float(spec.get("extra_anneal_end", args.extra_anneal_end))
    m_wsd_decay = float(spec.get("wsd_decay", args.wsd_decay))
    m_decay_shape = str(spec.get("decay_shape", args.decay_shape))
    m_res1_dup = float(spec.get("cool_res1_dup_rel", args.cool_res1_dup_rel))
    m_lr_mult = float(spec.get("lr_mult", 1.0 if arch == "inkling" else 0.85))
    m_hidden = int(spec["hidden"])

    # Per-member selection plan if cool_res1_dup_rel differs, else reuse shared plan
    p_inc_main = shared["p_inc_main"]
    repo_ids_main = shared["repo_ids_main"]
    p_inc_cool = shared["p_inc_cool"]
    repo_ids_cool = shared["repo_ids_cool"]
    if abs(m_res1_dup - float(args.cool_res1_dup_rel)) > 1e-4:
        p_c_obj = None
        if rank == 0:
            p_c_m, r_c_m, _ = DU.compute_selection_plan(
                offs, shared["meta"], shared["prompt_hashes"], shared["holdout_set"], T=args.seq_len,
                one_win_per_sess=bool(args.cool_one_win), tier_a_frac=args.cool_tier_a_frac,
                repo_alpha=args.cool_repo_alpha, res0_rel=args.cool_res0_rel,
                dup_rel=args.cool_dup_rel, sampler_mode=args.sampler_mode, res1_dup_rel=m_res1_dup,
            )
            p_c_obj = (p_c_m, r_c_m)
        if use_ddp and world > 1:
            box = [p_c_obj]
            dist.broadcast_object_list(box, src=0)
            p_c_obj = box[0]
        p_inc_cool, repo_ids_cool = p_c_obj

    # Build model & optimizer
    rope_cos = rope_sin = None
    if arch == "inkling":
        model_cfg = _build_inkling_cfg(spec, V, bos_id, eos_id, eot_id, args.seq_len, args)
        IM.patch_train_kernels(use_split_ckpt=True, split_far=True)
        if device.type == "cuda":
            if getattr(IM, "_AR2", None) is None:
                raise RuntimeError("CUDA Inkling requires inkling_attnres_v2 (_AR2)")
            if bool(model_cfg["use_fourier"]) and getattr(IM, "_FOURIER_ATTN", None) is None:
                raise RuntimeError("CUDA Fourier attention requires inkling_attn_fourier (_FOURIER_ATTN)")
        if bool(args.compile) and device.type == "cuda":
            IM.compile_blocks()
            IO.compile_optim_helpers()
        model = IM.Inkling2Mini(model_cfg).to(device)
        model.init_weights(seed=m_seed, indep_head=True)
        layer_windows = model.logical_windows()
    else:
        model_cfg = _build_mhgau_cfg(spec, V, bos_id, eos_id, eot_id, args.seq_len, args)
        if bool(args.compile) and device.type == "cuda":
            MM.compile_blocks()
            MO.compile_optim_helpers()
        model = MM.MHGAU(model_cfg).to(device)
        model.reset_parameters(seed=m_seed)
        rope_cos, rope_sin = MM.rope_tables(args.seq_len, model_cfg["rope_dim"], model_cfg["rope_theta"], device)
        layer_windows = [w for w in model.window_schedule] if hasattr(model, "window_schedule") else [1024, 2048, -1]

    if shared["head_bias_np"] is not None and getattr(model, "head_bias", None) is not None:
        model.head_bias.data.copy_(torch.from_numpy(shared["head_bias_np"]).to(device=device, dtype=torch.float32))
    if use_ddp and world > 1:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    emb_surf_owners = shared["emb_surf_owners"]
    head_surf_owners = shared["head_surf_owners"]
    emb_is_owner_4v = shared["emb_is_owner_4v"]
    head_is_owner_4v = shared["head_is_owner_4v"]
    if emb_surf_owners is not None or head_surf_owners is not None:
        model.set_surface_owners(emb_surf_owners, head_surf_owners)

    OptCls = IO.ShardedInklingMuonH if arch == "inkling" else MO.ShardedSplitMuonH
    opt = OptCls(
        model, rank=rank, world=world,
        momentum=0.95, beta1=0.90, beta2=0.98, muon_beta2=0.95,
        horizon_b2=bool(args.horizon_b2),
        eps=(1e-8 if arch == "inkling" else 1e-20),
        max_grad_norm=1.0,
        mom_warm_steps=(150 if arch == "inkling" else 200),
        emb_wd=float(args.emb_wd),
        adamc_wd=bool(args.adamc_wd),
        cooldown_b2=float(args.cooldown_b2),
        cooldown_muon_b2=float(args.cooldown_muon_b2),
        head_row_eq=float(args.head_row_eq),
    )
    if emb_is_owner_4v is not None or head_is_owner_4v is not None:
        opt.set_surface_owner_masks(emb_is_owner_4v, head_is_owner_4v)
    opt.sync_fp32_to_model()
    use_direct_leaf = (arch == "mhgau") and (device.type == "cuda") and (getattr(opt, "bf16_layer_views", None) is not None)

    if arch == "inkling":
        peak_lr = 0.02 * math.sqrt(512.0 / float(m_hidden)) * m_lr_mult
        adam_lr_ratio = 0.40
    else:
        peak_lr = 0.015 * math.sqrt(768.0 / float(m_hidden)) * m_lr_mult
        adam_lr_ratio = 0.35

    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(
            f"[member {m_idx}/{n_members}] START {spec['subdir']} ({arch} {spec['layers']}L x {m_hidden}D "
            f"params={n_params / 1e6:.2f}M) seed={m_seed} budget={m_budget_s:.1f}s "
            f"p_ex={m_extra_p_max:.2f}({m_extra_a_start:.2f}->{m_extra_a_end:.2f}) "
            f"prop={m_prop_alpha:.2f} wsd={m_wsd_decay:.2f}({m_decay_shape}) lr={peak_lr:.5f}",
            flush=True,
        )

    use_mtp = (args.mtp2_weight > 0.0) or (args.mtp3_weight > 0.0)
    mtp_mod = mtp_flat_buf = mtp_opt = None
    mtp_params = []
    mtp_flat_views = []
    if use_mtp:
        mtp_mod = DU.ToolCallMTPAdapter(m_hidden, eps=1e-6).to(device)
        mtp_mod.init_weights(m_seed + 777)
        if use_ddp and world > 1:
            for p in mtp_mod.parameters():
                dist.broadcast(p.data, src=0)
        mtp_params = list(mtp_mod.parameters())
        mtp_flat_buf = torch.zeros(sum(p.numel() for p in mtp_params), dtype=torch.float32, device=device)
        off_m = 0
        for p in mtp_params:
            n_p = p.numel()
            mtp_flat_views.append(mtp_flat_buf[off_m : off_m + n_p].view_as(p))
            off_m += n_p
        mtp_opt = torch.optim.AdamW(mtp_params, lr=3e-3, betas=(0.9, 0.98), weight_decay=0.0)

    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=int(args.ce_chunk), vocab=V, hidden=m_hidden, device=device, world=world, alloc_wgrad=True
    )
    mtp_cap = int(args.mtp_cap)
    mtp_ws = (
        CK.DenseBF16CEWorkspace(
            chunk=max(256, mtp_cap), vocab=V, hidden=m_hidden, device=device, world=1, alloc_wgrad=False
        )
        if use_mtp else None
    )
    mtp_zero_amask = torch.zeros(max(1, mtp_cap), dtype=torch.float32, device=device)
    args_stats_out = torch.zeros(2, dtype=torch.float32, device=device)
    head_works = []

    # Shared loss LUTs
    w_dead_lut = shared["w_dead_lut"]
    w_ctx_lut = shared["w_ctx_lut"]
    w_sys_lut = shared["w_sys_lut"]
    w_src_lut = shared["w_src_lut"]
    w_synth_lut = shared["w_synth_lut"]
    w_copy_lut = shared["w_copy_lut"]
    mtp_cat_lut = shared["mtp_cat_lut"]
    phi_lut_gpu = shared["phi_lut_gpu"]
    conj_cat_lut = shared["conj_cat_lut"]
    has_conj_vocab = shared["has_conj_vocab"]
    anneal_min = shared["anneal_min"]
    anneal_min_dead = 1.0 if anneal_min >= 0.999 else float(anneal_min)
    anneal_min_src = (
        1.0 if anneal_min >= 0.999
        else (0.50 if float(anneal_min) >= 0.25 else min(0.50, max(0.25, float(anneal_min) * 1.5)))
    )

    # Member-specific loaders with staggered seed & prop_alpha
    force_one = (args.sampler_mode == "sr37")
    resampler_main = DU.GoldenEpochResampler(
        p_inc_main, repo_ids_main, shared["holdout_set"], seed=m_seed, force_one_per_repo=force_one
    )
    resampler_cool = DU.GoldenEpochResampler(
        p_inc_cool, repo_ids_cool, shared["holdout_set"], seed=m_seed + 50000, force_one_per_repo=force_one
    )
    epoch_cache_main = {}
    epoch_cache_cool = {}

    def pack_main(T_req: int, ep: int):
        return DU.pack_epoch_sharded_bins(
            offs, T_req, shared["shard_of"], shared["eff_shards"], resampler_main, shared["sess_hashes"],
            one_win_per_sess=bool(args.main_one_win), ctx_warmup=args.ctx_warmup,
            epoch=ep, layer_windows=layer_windows, window_jitter=bool(args.main_window_jitter),
            golden_part_tile=bool(args.golden_part_tile),
            arg_blk_ps=arg_blk_ps, argdense_k=int(args.argdense_k), arg_blk_shift=arg_blk_shift,
            argdense_prop_alpha=m_prop_alpha,
        )

    def pack_cool(T_req: int, ep: int):
        return DU.pack_epoch_sharded_bins(
            offs, T_req, shared["shard_of"], shared["eff_shards"], resampler_cool, shared["sess_hashes"],
            one_win_per_sess=bool(args.cool_one_win), ctx_warmup=args.ctx_warmup,
            epoch=ep, layer_windows=layer_windows, window_jitter=False,
            golden_part_tile=bool(args.golden_part_tile),
            arg_blk_ps=arg_blk_ps, argdense_k=int(args.argdense_k), arg_blk_shift=arg_blk_shift,
            argdense_prop_alpha=m_prop_alpha,
        )

    base_B = max(world, int(args.batch))
    base_T = int(args.seq_len)
    fixed_N_loc = max(base_T, (base_B // max(1, world)) * base_T)
    if bool(args.prog_3stage) and base_T >= 8192:
        stages = [(base_T // 4, base_B * 4, 1.0), (base_T // 2, base_B * 2, 1.0), (base_T, base_B, 1.0)]
    else:
        stages = [(base_T, base_B, 1.0)]

    cur_stage = 0
    in_cool_phase = False
    cur_T, cur_B, cur_batch_mult = stages[cur_stage]

    def make_loader(T_req, B_req, cool: bool, start_ep=0, start_frac=0.0, extra_prob: float = 0.0):
        return DU.StageLoader(
            toks, cats_mmap, T_req, B_req, rank, world,
            data_seed=m_seed + (9000 if cool else 0),
            bos_id=bos_id, eos_id=eos_id, work_match_block=args.work_match_block,
            epoch_cache=epoch_cache_cool if cool else epoch_cache_main,
            pack_fn=pack_cool if cool else pack_main,
            start_ep=start_ep, start_frac=start_frac, autostart=True,
            extra_streamer=(None if cool else extra_streamer),
            extra_prob=(0.0 if cool else float(extra_prob)),
            canon_lut=tagger.canon_lut,
            offs=offs,
        )

    loader = make_loader(cur_T, cur_B, cool=False)
    est_toks_per_ep = max(1, int(round(float(np.sum(p_inc_main.astype(np.float64) * (offs[:, 1] - offs[:, 0]))))))

    def run_step(batch_tuple, lr_cur, adam_lr_cur, af_cur, mom_cd_cur, b2_cd_cur, t_frac_cur, batch_mult, pass_est):
        ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid, cat_in, _ = batch_tuple
        vf = valid.to(torch.float32)
        cat_idx = cat_tgt.long()
        if t_frac_cur <= args.anneal_start:
            af_dead, af_src = 1.0, 1.0
        else:
            ap = min(1.0, max(0.0, (t_frac_cur - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
            af_dead = 1.0 - (1.0 - anneal_min_dead) * ap
            af_src = 1.0 - (1.0 - anneal_min_src) * ap
        p_cal = min(1.0, max(0.0, (t_frac_cur - 0.72) / 0.20))
        w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
        w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args
        w_sys_cur = float(args.w_sys_pass2) if (bool(args.ibd_mask) and pass_est >= 1.0) else float(args.w_sys)
        stg12 = max(0.0, 1.0 - max(0.0, (t_frac_cur - 0.65) / 0.25))
        beta_conj_cur = (args.beta_conj_max * stg12) if has_conj_vocab else 0.0
        lam2_cur = (args.mtp2_weight * stg12) if use_mtp else 0.0
        lam3_cur = (args.mtp3_weight * stg12) if use_mtp else 0.0

        w_lut = (
            af_dead * w_dead_lut + af_cur * w_ctx_lut + (w_sys_cur * af_cur) * w_sys_lut
            + af_src * w_src_lut + w6_cur * w_synth_lut + w7_cur * w_copy_lut
        )
        w_tot = w_lut.index_select(0, cat_idx) * vf
        a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 16) | (cat_tgt == 17)).to(torch.float32) * vf
        conj_tgt = (
            torch.where(conj_cat_lut.index_select(0, cat_idx) & valid, phi_lut_gpu.index_select(0, tgt), -1)
            if beta_conj_cur > 0.0 else None
        )

        mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)
        idx2 = idx3 = w2_sel = w3_sel = None
        w2_sum = torch.zeros((), dtype=torch.float32, device=device)
        w3_sum = torch.zeros((), dtype=torch.float32, device=device)
        if mtp_active:
            N_loc = valid.shape[0]
            if lam2_cur > 0.0 and N_loc >= 2:
                w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * (valid[:-1] & valid[1:]).to(torch.float32)
                k2 = min(mtp_cap, N_loc - 1)
                _, idx2 = torch.topk(w2_cand + 1e-4 * torch.rand_like(w2_cand), k=k2, largest=True, sorted=False)
                w2_sel = w2_cand.index_select(0, idx2)
                w2_sum = w2_sel.sum()
            if lam3_cur > 0.0 and N_loc >= 3:
                w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * (valid[:-2] & valid[1:-1] & valid[2:]).to(torch.float32)
                k3 = min(mtp_cap, N_loc - 2)
                _, idx3 = torch.topk(w3_cand + 1e-4 * torch.rand_like(w3_cand), k=k3, largest=True, sorted=False)
                w3_sel = w3_cand.index_select(0, idx3)
                w3_sum = w3_sel.sum()

        w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum, a_mask.sum()])
        w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if (use_ddp and world > 1) else None

        opt.zero_grads()
        if mtp_flat_buf is not None:
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
        head_works.clear()

        if arch == "inkling":
            h = model.hidden(ids, cu, mx)
        else:
            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)
            h = model.hidden(
                ids, cos, sin, doc_keep, cu, mx,
                log_pos=log_pos, sink_local=sink_local,
                bf16_layer_views=opt.bf16_layer_views if use_direct_leaf else None,
                w_ve_all_leaf=opt.w_ve_all_leaf if use_direct_leaf else None,
            )

        hb_arg = getattr(model, "head_bias", None)
        loss_main = CK.FusedDenseBF16CE.apply(
            h, opt.head_act, tgt, w_tot, a_mask,
            w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
            conj_tgt, beta_conj_cur, True, float(args.z_loss_coeff), None, head_surf_owners, hb_arg,
        )
        total_loss = loss_main

        if mtp_active:
            W_det = (
                ce_ws.W_surf_buf if (head_surf_owners is not None and ce_ws.W_surf_buf is not None)
                else (CK.compose_surface_matrix(opt.head_act.detach(), head_surf_owners) if head_surf_owners is not None else opt.head_act.detach())
            )
            if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                m2 = idx2.numel()
                z2 = mtp_mod.head2(h.index_select(0, idx2), _lookup_embed_det(model, tgt.index_select(0, idx2), emb_surf_owners))
                total_loss = total_loss + lam2_cur * CK.FusedDenseBF16CE.apply(
                    z2, W_det, tgt.index_select(0, idx2 + 1), w2_sel, mtp_zero_amask[:m2],
                    w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0, None, None, hb_arg,
                )
            if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                m3 = idx3.numel()
                z3 = mtp_mod.head3(
                    h.index_select(0, idx3),
                    _lookup_embed_det(model, tgt.index_select(0, idx3), emb_surf_owners),
                    _lookup_embed_det(model, tgt.index_select(0, idx3 + 1), emb_surf_owners),
                )
                total_loss = total_loss + lam3_cur * CK.FusedDenseBF16CE.apply(
                    z3, W_det, tgt.index_select(0, idx3 + 2), w3_sel, mtp_zero_amask[:m3],
                    w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0, None, None, hb_arg,
                )

        total_loss.backward()

        mtp_work = None
        if mtp_active and use_ddp and world > 1:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        opt.step(
            lr=lr_cur, adam_lr=adam_lr_cur,
            gW_full_or_pad=ce_ws.gW_fp32_pad, head_works_list=head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
            b2_cd_frac=b2_cd_cur, lr_frac=(lr_cur / max(1e-12, peak_lr)),
        )
        if mtp_active:
            if mtp_work is not None:
                mtp_work.wait()
            for pg in mtp_opt.param_groups:
                pg["lr"] = max(1e-5, adam_lr_cur * 1.5)
            torch.nn.utils.clip_grad_norm_(mtp_params, 1.0)
            mtp_opt.step()

        return loss_main.detach()

    # Unclocked warmup + Inkling S3 HBM preflight + clean weight reset
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
    first_batch = loader.next(device)

    if device.type == "cuda":
        opt.warmup_compiled_helpers()
        if arch == "inkling" and (not bool(model.c["checkpoint_loop"])):
            ids_p, tgt_p = first_batch[0], first_batch[5]
            N_p = int(ids_p.numel())
            cu_p = torch.tensor([0, N_p], dtype=torch.int32, device=device)
            w_p = torch.ones((N_p,), dtype=torch.float32, device=device)
            z_p = torch.zeros((N_p,), dtype=torch.float32, device=device)
            ws_p = torch.tensor(float(N_p), dtype=torch.float32, device=device)
            opt.zero_grads()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            oom_loc, peak_loc = 0, 0.0
            try:
                h_p = model.hidden(ids_p, cu_p, N_p)
                lp = CK.FusedDenseBF16CE.apply(
                    h_p, opt.head_act, tgt_p, w_p, z_p, ws_p, None, 1.0, ce_ws, None, None, None,
                    None, 0.0, True, float(args.z_loss_coeff), None, head_surf_owners, getattr(model, "head_bias", None),
                )
                lp.backward()
                torch.cuda.synchronize()
                peak_loc = float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 3)
                del h_p, lp
            except torch.cuda.OutOfMemoryError:
                oom_loc, peak_loc = 1, 999.0
            opt.zero_grads()
            del cu_p, w_p, z_p, ws_p
            torch.cuda.empty_cache()
            chk_t = torch.tensor([float(oom_loc), float(peak_loc)], dtype=torch.float32, device=device)
            if use_ddp and world > 1:
                dist.all_reduce(chk_t, op=dist.ReduceOp.MAX)
            if float(chk_t[0].item()) > 0.5 or float(chk_t[1].item()) > float(args.no_ckpt_max_gib):
                model.c["checkpoint_loop"] = True
                if rank == 0:
                    print(f"[m{m_idx} preflight] no_ckpt FALLBACK -> split_ckpt=1 (peak={float(chk_t[1].item()):.2f} GiB)", flush=True)
            elif rank == 0:
                print(f"[m{m_idx} preflight] no_ckpt PASS (S3 peak={float(chk_t[1].item()):.2f} GiB)", flush=True)

        run_step(first_batch, 1e-6, 1e-6, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        if arch == "inkling":
            eval_len_w = max(int(args.seq_len), int(fixed_N_loc))
            with torch.no_grad():
                model.eval()
                w0 = torch.full((eval_len_w,), bos_id, dtype=torch.long, device=device)
                cu0, mx0 = IM.doc_boundaries(w0.view(1, eval_len_w), eos_id=eos_id)
                _ = model.hidden(w0, cu0, mx0)
                model.train()
        torch.cuda.synchronize()
        model.load_state_dict(init_sd)
        opt.reset_from_model()
        if use_mtp:
            mtp_mod.load_state_dict(init_mtp_sd)
            mtp_opt = torch.optim.AdamW(mtp_params, lr=3e-3, betas=(0.9, 0.98), weight_decay=0.0)
        torch.cuda.synchronize()
    del init_sd, init_mtp_sd
    if use_ddp:
        dist.barrier()

    # Clocked training loop for this member
    ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
    if rank == 0:
        ctrl_t[0] = float(clock.total())
    if use_ddp and world > 1:
        dist.broadcast(ctrl_t, src=0)
    m_t0_clock = float(ctrl_t.item())

    step = 0
    stage_steps = 0
    total_tokens = 0
    train_tokens_est = 0.0
    p_ex_cur = 0.0
    m_elapsed_s = 0.0
    avg_dt = 0.16
    last_sync_step = 0
    last_sync_tot = 0.0
    bema_anchored = False
    t_loop0 = time.perf_counter()

    while True:
        step += 1
        stage_steps += 1
        total_tokens += cur_B * cur_T
        ex_active = (extra_streamer is not None) and (not in_cool_phase) and p_ex_cur > 0.0 and extra_streamer.stats_summary()[0] > 0
        train_tokens_est += float(cur_B * cur_T) * (1.0 - (p_ex_cur if ex_active else 0.0))
        batch_cur = first_batch if step == 1 else loader.next(device)
        if step == 1:
            first_batch = None

        clock.start()
        if args.max_steps > 0:
            t_frac_sched = (step - 0.5) / float(max(1, args.max_steps))
        else:
            est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
            t_frac_sched = min(1.0, est_tot / max(1.0, m_budget_s))

        lr_cur, af_cur, mom_cd_cur, b2_cd_cur = DU.clock_wsd_schedule(
            step=step, t_frac=t_frac_sched, peak_lr=peak_lr,
            warmup_steps=args.warmup_steps, wsd_decay=m_wsd_decay,
            min_lr_frac=args.min_lr_frac, anneal_start=args.anneal_start,
            anneal_min=anneal_min, mom_cooldown=bool(args.mom_cooldown),
            batch_mult=cur_batch_mult, stage_steps=stage_steps,
            crit_batch_exp=args.crit_batch_exp, sde_ramp_steps=args.sde_ramp_steps,
            decay_shape=m_decay_shape, air_alpha_frac=args.air_alpha_frac,
        )
        adam_lr_cur = lr_cur * adam_lr_ratio
        pass_est = float(train_tokens_est) / float(est_toks_per_ep)

        loss_v = run_step(
            batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur, b2_cd_cur,
            t_frac_sched, cur_batch_mult, pass_est,
        )

        if bool(args.use_swa) and bool(args.use_bema) and (not bema_anchored) and t_frac_sched >= args.swa_mid_start:
            opt.capture_bema_anchor()
            bema_anchored = True
        if bool(args.use_swa) and (step % max(1, int(args.swa_every)) == 0):
            if t_frac_sched >= float(args.pema_start_frac):
                t_rel = max(0.04, (t_frac_sched - float(args.pema_start_frac)) / max(1e-3, 1.0 - float(args.pema_start_frac)))
                opt.update_pema("pema_010", t_rel, 6.94)
                opt.update_pema("pema_020", t_rel, 1.94)
            if t_frac_sched >= args.swa_wide_start:
                opt.update_swa("wide")
            if t_frac_sched >= args.swa_mid_start:
                opt.update_swa("mid")
            if t_frac_sched >= args.swa_tight_start:
                opt.update_swa("tight")

        go = clock.stop()

        need_sync = (step <= 5) or (step % 10 == 0) or (args.max_steps > 0 and step >= args.max_steps)
        if need_sync:
            if rank == 0:
                ctrl_t[0] = float(clock.total()) - m_t0_clock
            if use_ddp and world > 1:
                dist.broadcast(ctrl_t, src=0)
            m_elapsed_s = float(ctrl_t.item())
            if step > last_sync_step:
                dt_win = (m_elapsed_s - last_sync_tot) / float(step - last_sync_step)
                if dt_win > 0.0:
                    avg_dt = 0.6 * avg_dt + 0.4 * dt_win
            last_sync_step = step
            last_sync_tot = m_elapsed_s

        t_frac_now = (
            float(step) / float(max(1, args.max_steps))
            if args.max_steps > 0 else min(1.0, m_elapsed_s / max(1.0, m_budget_s))
        )

        if extra_streamer is not None:
            p_ex_cur = EBN.compute_extra_mix_prob(
                t_frac_now, p_max=m_extra_p_max, ramp_in_end=float(args.extra_ramp_in),
                anneal_start=m_extra_a_start, anneal_end=m_extra_a_end,
            )
            loader.set_extra_prob(0.0 if in_cool_phase else p_ex_cur)
            if (step == 2) or (step % max(1, int(args.extra_sync_every)) == 0):
                extra_streamer.sync_slabs(dist if (use_ddp and world > 1) else None)

        want_stage = cur_stage
        if len(stages) == 3:
            if t_frac_now >= args.stage2_end:
                want_stage = 2
            elif t_frac_now >= args.stage1_end:
                want_stage = 1
        want_cool = bool(args.two_phase_curr) and (t_frac_now >= args.cool_phase_start) and (want_stage == len(stages) - 1)
        if (want_stage != cur_stage) or (want_cool != in_cool_phase):
            ep_cur, frac_cur = loader.cursor_state(stage_steps)
            if use_ddp and world > 1:
                cs = [int(ep_cur), float(frac_cur)]
                dist.broadcast_object_list(cs, src=0)
                ep_cur, frac_cur = int(cs[0]), float(cs[1])
            loader.stop()
            cur_stage = want_stage
            in_cool_phase = want_cool
            cur_T, cur_B, cur_batch_mult = stages[cur_stage]
            stage_steps = 0
            loader = make_loader(
                cur_T, cur_B, cool=in_cool_phase,
                start_ep=0 if in_cool_phase else ep_cur,
                start_frac=0.0 if in_cool_phase else frac_cur,
                extra_prob=(0.0 if in_cool_phase else p_ex_cur),
            )
            if rank == 0:
                print(f"[m{m_idx} curr] step={step} tf={t_frac_now:.3f} stage={cur_stage} cool={in_cool_phase} B={cur_B} T={cur_T}", flush=True)

        if rank == 0 and (step == 1 or step % args.log_every == 0):
            a_sum = float(args_stats_out[0].item())
            a_cnt = max(1e-6, float(args_stats_out[1].item()))
            tps = total_tokens / max(1e-3, time.perf_counter() - t_loop0)
            print(
                f"[m{m_idx} step {step:5d}] tf={t_frac_now:.3f} B={cur_B} T={cur_T} cool={int(in_cool_phase)} "
                f"loss={float(loss_v.item()):.4f} args_ce={a_sum / a_cnt:.4f} lr={lr_cur:.5f} "
                f"pass={pass_est:.2f} tok/s={tps / 1e6:.2f}M m_wall={m_elapsed_s:.1f}s",
                flush=True,
            )

        stop_flag = False
        if args.max_steps > 0:
            stop_flag = step >= args.max_steps
        else:
            wall_hit = (hard_wall_deadline > 0.0) and (time.perf_counter() >= hard_wall_deadline)
            stop_flag = (not go) or (m_elapsed_s >= m_budget_s) or (rank == 0 and wall_hit)
        sf_t = torch.tensor([1 if stop_flag else 0], dtype=torch.int32, device=device)
        if use_ddp and world > 1:
            dist.broadcast(sf_t, src=0)
        if int(sf_t.item()) != 0:
            break

    loader.stop()

    # SWA / PEMA selection on held-out val_sel_docs
    opt.sync_fp32_to_model()
    best_name = "final"
    best_cfg = (None, False, 0.0)
    best_val_sel = float("inf")
    if len(val_sel_docs) > 0:
        cands = [("final", None, False, 0.0)]
        if bool(args.use_swa):
            for bk in ("wide", "mid", "tight", "pema_010", "pema_020"):
                if opt.swa_count(bk) >= 2:
                    lbl = bk if bk.startswith("pema_") else f"swa_{bk}"
                    cands.append((lbl, bk, False, 0.0))
                    cands.append((f"{lbl}_sph", bk, True, 0.0))
            if opt.swa_count("mid") >= 2 and opt.swa_count("tight") >= 2:
                cands.append(("blend_50m_50t_sph", [("mid", 0.50), ("tight", 0.50)], True, 0.0))
        for name, bk, sph, ba in cands:
            if bk is None:
                opt.restore_final_to_model()
            elif isinstance(bk, list):
                opt.sync_swa_blend_to_model(bk, sphere_reproject=sph)
            else:
                opt.sync_swa_to_model(bank=bk, sphere_reproject=sph, bema_alpha=ba)
            res = eval_member_docs_bpb(
                arch, model, val_sel_docs, pb_lens_gpu, args.seq_len, fixed_N_loc,
                bos_id, eos_id, eot_id, device, rank, world, use_ddp, rope_cos=rope_cos, rope_sin=rope_sin,
            )
            if math.isfinite(res["args_bpb"]) and res["args_bpb"] < best_val_sel:
                best_val_sel = res["args_bpb"]
                best_name = name
                best_cfg = (bk, sph, ba)
        wbk, wsph, wba = best_cfg
        if wbk is None:
            opt.restore_final_to_model()
        elif isinstance(wbk, list):
            opt.sync_swa_blend_to_model(wbk, sphere_reproject=wsph)
        else:
            opt.sync_swa_to_model(bank=wbk, sphere_reproject=wsph, bema_alpha=wba)

    model.fold_surface_weights_()

    # Single-member unseen vs seen diagnostic
    unseen_bpb = seen_bpb = float("nan")
    if len(unseen_val_docs) > 0 and len(seen_train_docs) > 0:
        u_res = eval_member_docs_bpb(
            arch, model, unseen_val_docs, pb_lens_gpu, args.seq_len, fixed_N_loc,
            bos_id, eos_id, eot_id, device, rank, world, use_ddp, rope_cos=rope_cos, rope_sin=rope_sin,
        )
        s_res = eval_member_docs_bpb(
            arch, model, seen_train_docs, pb_lens_gpu, args.seq_len, fixed_N_loc,
            bos_id, eos_id, eot_id, device, rank, world, use_ddp, rope_cos=rope_cos, rope_sin=rope_sin,
        )
        unseen_bpb = float(u_res["args_bpb"])
        seen_bpb = float(s_res["args_bpb"])

    # Save member checkpoint (pure-static BF16 weights + config.json)
    if rank == 0:
        sd = {k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
        torch.save(sd, os.path.join(m_out_dir, "model.pt"))
        with open(os.path.join(m_out_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"arch": arch, "model": model_cfg}, f, indent=2)
        print(
            f"[member {m_idx}/{n_members}] DONE {spec['subdir']} steps={step} toks={total_tokens / 1e9:.3f}B "
            f"swa={best_name} val_sel={best_val_sel:.5f} seen={seen_bpb:.5f} unseen={unseen_bpb:.5f} "
            f"gap={unseen_bpb - seen_bpb:+.5f}",
            flush=True,
        )
    if use_ddp:
        dist.barrier()

    # Release all GPU memory cleanly before the next member
    summary = {
        "subdir": spec["subdir"], "arch": arch, "layers": int(spec["layers"]), "hidden": m_hidden,
        "params_M": round(n_params / 1e6, 2), "steps": int(step), "tokens": int(total_tokens),
        "swa_winner": best_name, "val_sel_bpb": round(best_val_sel, 6),
        "seen_bpb": round(seen_bpb, 6), "unseen_bpb": round(unseen_bpb, 6),
        "gap": round(unseen_bpb - seen_bpb, 6), "wall_s": round(time.perf_counter() - t_loop0, 1),
    }
    del opt, model, ce_ws, mtp_ws, mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, rope_cos, rope_sin
    gc.collect()
    if device.type == "cuda":
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        torch.cuda.empty_cache()
    return summary
