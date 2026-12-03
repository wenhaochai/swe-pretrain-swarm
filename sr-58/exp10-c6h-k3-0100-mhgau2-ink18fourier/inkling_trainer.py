"""Orthogonal Cross-Family Member Trainer for Pure-Static `Inkling 2 Mini` (`exp10`).

Trains Unlooped `18L x 1024D` All-18L Orthonormal DCT-II Split-Band FA3 `Inkling 2 Mini`
with XSA full attention, Fused SM90 Canon-D + Softcap-SwiGLU, BoundaryLexMixV, SMEAR,
SublayerScale(2.0, 0.5), Compile-Away DualSurface, Asymmetric `[0, 23]` Logit Softcap +
`z_loss=2e-4`, 8x ZeRO-1 PolarExpress-NorMuonH + RowEq-AdamH (`inkling_optim.py`),
Fixed Linear Clock-WSD (`stable_end=0.78`), OpenHandsBashNorm `ExtraDocStreamBuffer`,
and post-extra `PEMA(0.77)` + `Sphere-SWA(0.84)` OOS selection.

Hardened against all `RECENT_FAILURES.md` Causes N1-N6:
  - Cause N1: HBM preflight probe executes on BOTH CUDA and CPU (`NANOTB_TEST_PROBE=1`),
    unpacking the identical 8-tuple from `StageLoader.next(device)` across all ranks;
    uses `clock.total()` / wall-clock budget directly; never swallows exceptions to save 0-step weights.
  - Cause N2: `inkling_split_band_attn.py` computes `_block_bounds` unconditionally;
    `inkling_attn_ref` hard-asserts `not q.is_cuda`.
  - Cause N5: Wall-clock synced from Rank 0 via `dist.broadcast`, anchored to budget.
"""
from __future__ import annotations

import gc
import math
import os
import sys as _sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

_IT_DIR = os.path.dirname(os.path.abspath(__file__))
if _IT_DIR not in _sys.path:
    _sys.path.insert(0, _IT_DIR)

import cuda_kernels as CK
import inkling_optim as IO
import inkling_v2 as INK
import lexical as LEX
from extra_stream import ExtraDocStreamBuffer, extra_mix_prob_schedule


def build_inkling_cfg(args, ctok) -> dict:
    """Build production `18L x 1024D` DCT-II Fourier-FA3 Inkling config (or scaled smoke config)."""
    use_softcap = bool(getattr(args, "logit_softcap", 1))
    sc_mode = "asym_sigmoid" if use_softcap else "none"
    if int(args.hidden) <= 256 or int(args.layers) <= 6:
        D = int(args.hidden)
        n_layers = max(3, min(6, int(args.layers)))
        H = max(4, D // 32)
        KV = 2 if (H % 2 == 0) else 1
        hd = D // H
        T = int(args.seq_len)
        win = min(64, max(16, T // 2))
        rel_ext = min(64, max(16, T // 2))
        f_near = min(16, rel_ext // 2)
        f_freqs = 8
        cfg = dict(INK.CONFIG_INK18_FOURIER)
        cfg.update(
            vocab=int(ctok.vocab_size),
            bos_id=int(ctok.bos_id),
            eos_id=int(ctok.eos_id),
            hidden=D,
            inter=max(256, D * 2),
            layers=n_layers,
            heads=H,
            kv_heads=KV,
            head_dim=hd,
            sliding_window_size=win,
            d_rel=8,
            rel_extent=rel_ext,
            fourier_rel_near=f_near,
            fourier_rel_freqs=f_freqs,
            n_layers_per_attn_res_block=3 if (n_layers >= 3) else 1,
            full_attn_every=3,
            full_attn_offset=2 if n_layers >= 3 else 0,
            loop_start=min(2, n_layers),
            loop_end=n_layers,
            loop_num_passes=1,
            blex_every=3,
            blex_gate_dim=min(32, D),
            logit_softcap=sc_mode,
            seq_len=T,
        )
        return cfg

    cfg = dict(INK.CONFIG_INK18_FOURIER)
    cfg.update(
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        layers=int(getattr(args, "ink_layers", 18)),
        hidden=int(getattr(args, "ink_hidden", 1024)),
        inter=int(getattr(args, "ink_inter", 3072)),
        heads=int(getattr(args, "ink_heads", 16)),
        kv_heads=int(getattr(args, "ink_kv_heads", 4)),
        head_dim=int(getattr(args, "ink_head_dim", 64)),
        fourier_rel_near=int(getattr(args, "ink_fourier_near", 64)),
        fourier_rel_freqs=int(getattr(args, "ink_fourier_freqs", 32)),
        use_xsa_full=bool(getattr(args, "ink_use_xsa_full", 0)),
        use_canon_d=bool(getattr(args, "ink_use_canon_d", 1)),
        use_blexmixv=bool(getattr(args, "ink_use_blexmixv", 1)),
        logit_softcap=sc_mode,
        seq_len=int(args.seq_len),
    )
    cfg["loop_start"] = min(6, cfg["layers"])
    cfg["loop_end"] = cfg["layers"]
    return cfg


@torch.no_grad()
def eval_inkling_tool_args_bpb(
    model: INK.Inkling2Mini,
    ctok,
    toks,
    cats_mmap,
    offs: np.ndarray,
    doc_indices: list,
    rank: int,
    world: int,
    device: torch.device,
) -> tuple[float, float]:
    """Distributed exact `<tool_args>` (cats 6|7) BPB evaluation for Inkling2Mini."""
    was_training = model.training
    model.eval()
    eos_id = int(ctok.eos_id)
    ctx = int(model.c["seq_len"])
    S = max(1, ctx // 2)
    pb_lens = ctok.pb_lens
    sc_mode = str(model.c.get("logit_softcap", "none"))
    W = model.effective_lm_head_weight(torch.bfloat16 if device.type == "cuda" else torch.float32).contiguous()
    b_raw = getattr(model, "head_bias", None)
    b_add = (
        b_raw.detach().float().view(1, -1).contiguous()
        if (b_raw is not None and bool(b_raw.any().item()))
        else None
    )

    nll_sum = 0.0
    byte_sum = 0.0
    for idx, d in enumerate(doc_indices):
        if (idx % world) != rank:
            continue
        slo, shi = int(offs[d, 0]), int(offs[d, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        n = (shi - int(has_eos)) - slo
        if n < 2:
            continue
        lo, prev_hi = 0, 0
        while True:
            hi = min(n, lo + ctx)
            arr = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
            cats = np.asarray(cats_mmap[slo + lo : slo + hi], dtype=np.uint8)
            score_from = max(1, prev_hi - lo)
            arg_mask = (cats[score_from:] == 6) | (cats[score_from:] == 7)
            if np.any(arg_mask):
                ids_t = torch.from_numpy(arr).to(device=device, dtype=torch.long)
                cu, mx = INK.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)
                h = model.hidden(ids_t, cu, mx)
                q_pos = np.flatnonzero(arg_mask) + (score_from - 1)
                q_ix = torch.from_numpy(q_pos).to(device=device, dtype=torch.long)
                h_sel = h.index_select(0, q_ix)
                y_sel = ids_t.index_select(0, q_ix + 1)
                for c0 in range(0, h_sel.shape[0], 2048):
                    hc = h_sel[c0 : c0 + 2048]
                    yc = y_sel[c0 : c0 + 2048]
                    lg = (hc @ W.t()).float()
                    if b_add is not None:
                        lg.add_(b_add)
                    lg = INK.apply_logit_softcap(lg, sc_mode)
                    nll_sum += float(F.cross_entropy(lg, yc, reduction="sum").item())
                byte_sum += float(pb_lens[arr[q_pos + 1]].sum())
            if hi >= n:
                break
            prev_hi = hi
            lo += S

    vec = torch.tensor([nll_sum, byte_sum], device=device, dtype=torch.float64)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    if was_training:
        model.train()
    tot_nll, tot_b = float(vec[0].item()), float(vec[1].item())
    if tot_b <= 0.0:
        return float("inf"), 0.0
    return tot_nll / (tot_b * math.log(2.0)), tot_b


def _cap_stages_for_inkling(base_stages: list, world: int, max_loc_toks: int = 32768) -> list:
    """Cap every stage so local tokens/GPU `(B // world) * T <= max_loc_toks` (53.4 GiB peak at ckpt=0)."""
    out = []
    w = max(1, int(world))
    for T_s, B_s, end_f in base_stages:
        T_i = int(T_s)
        B_i = int(B_s)
        max_b_loc = max(1, int(max_loc_toks) // max(1, T_i))
        B_cap = min(B_i, max_b_loc * w)
        if B_cap < w:
            B_cap = w
        out.append((T_i, B_cap, float(end_f)))
    # Deduplicate adjacent identical (T, B) stages (keeping latest end_f)
    merged = []
    for st in out:
        if merged and merged[-1][0] == st[0] and merged[-1][1] == st[1]:
            merged[-1] = (st[0], st[1], max(merged[-1][2], st[2]))
        else:
            merged.append(st)
    if merged:
        merged[-1] = (merged[-1][0], merged[-1][1], 2.0)
    return merged


def train_inkling_member(
    *,
    args,
    ctok,
    toks,
    cats_mmap,
    offs,
    val_eval_docs: list,
    seen_eval_docs: list,
    hold_repos: set,
    train_res1_repos: set,
    oh_sys_block: str,
    stages: list,
    pack_fn,
    epoch_cache: dict,
    stage_loader_cls,
    tag_fn,
    w_lut_fn,
    surf_rows_all,
    conj_lut_gpu,
    rank: int,
    world: int,
    device: torch.device,
    member_idx: int,
    member_budget_s: float,
    member_max_steps: int,
    extra_dirs: list,
    ckpt_out_path: str,
    clock_mod=None,
    extra_disc_info=None,
):
    """Train Pure-Static `Inkling 2 Mini` Member 2 end-to-end across all GPUs and save folded checkpoint."""
    use_ddp = world > 1 and dist.is_initialized()
    seed = int(args.seed) + 3037 * (member_idx + 1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    icfg = build_inkling_cfg(args, ctok)
    V = int(icfg["vocab"])
    D = int(icfg["hidden"])
    use_softcap = (str(icfg.get("logit_softcap", "none")) == "asym_sigmoid")
    z_loss_w = float(getattr(args, "ink_z_loss", 2e-4))
    neftune_eta0 = float(getattr(args, "ink_neftune_eta", 0.03))
    emb_drop0 = float(getattr(args, "ink_emb_drop", 0.02))

    # Cap per-GPU tokens <= 32,768 so 18L x 1024D runs at ckpt=0 (~53.4 GiB on H100)
    ink_stages = _cap_stages_for_inkling(stages, world, max_loc_toks=32768)

    model = INK.Inkling2Mini(icfg, init_weights=False).to(device)
    model.init_weights(seed)

    emb_is_owner_4v = None
    head_is_owner_4v = None
    if surf_rows_all is not None and (bool(args.use_in_surface) or bool(args.use_surf_head)):
        s_dev = surf_rows_all.to(device=device, dtype=torch.long).contiguous()
        idx_v = torch.arange(V, dtype=torch.long, device=device)
        io_4v = torch.stack((
            torch.ones(V, dtype=torch.bool, device=device),
            idx_v == s_dev[:, 0],
            idx_v == s_dev[:, 1],
            idx_v == s_dev[:, 2],
        ), dim=0)
        if bool(args.use_in_surface):
            model.surface_rows = s_dev.clone()
            LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
            emb_is_owner_4v = io_4v
        if bool(args.use_surf_head):
            model.head_surface_rows = s_dev.clone()
            LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)
            head_is_owner_4v = io_4v

    if use_ddp:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        for b in model.buffers():
            dist.broadcast(b.data, src=0)

    p_counts = model.param_counts()
    full_idxs = [i for i, blk in enumerate(model.layers) if not blk.is_sliding]
    blex_idxs = [i for i, blk in enumerate(model.layers) if blk.has_blex]
    if rank == 0:
        print(
            f"[member {member_idx} inkling2_mini] layers={icfg['layers']} D={D} I={icfg['inter']} "
            f"params={p_counts['total_params']/1e6:.2f}M non_emb={p_counts['non_embed_params']/1e6:.2f}M "
            f"full={full_idxs} blex={blex_idxs} fourier={icfg['fourier_rel_near']}/{icfg['fourier_rel_freqs']} "
            f"xsa={icfg['use_xsa_full']} canond={icfg['use_canon_d']} softcap={use_softcap} z_loss={z_loss_w:.1e} "
            f"stages={ink_stages} budget={member_budget_s:.1f}s max_steps={member_max_steps} extra={extra_dirs}",
            flush=True,
        )

    opt = IO.ShardedInklingMuonH(
        model,
        rank=rank,
        world=world,
        momentum=0.95,
        beta1=0.90,
        beta2=0.98,
        muon_beta2=0.95,
        horizon_b2=True,
        eps=1e-20,
        max_grad_norm=1.0,
        mom_warm_steps=150,
        emb_wd=0.02,
        cooldown_b2=0.992,
        cooldown_muon_b2=0.985,
        head_row_eq=0.15,
        canon_lr_scale=3.0,
    )
    if emb_is_owner_4v is not None or head_is_owner_4v is not None:
        opt.set_surface_owner_masks(emb_is_owner_4v, head_is_owner_4v)
    opt.sync_fp32_to_model()

    ce_chunk = 2048 if device.type == "cuda" else 512
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk,
        vocab=V,
        hidden=D,
        device=device,
        world=world,
        alloc_wgrad=True,
        surf_rows=model.head_surface_rows,
    )

    # Width-calibrated MuonH/AdamH/Adam LR (matches sr-10 / sr-69 / nanotb/399 D=1024 winner)
    lr_mult = float(getattr(args, "ink_lr_mult", 1.0))
    peak_lr = 0.02 * math.sqrt(512.0 / float(D)) * lr_mult
    adam_lr_ratio = float(getattr(args, "ink_adam_lr_ratio", 0.40))

    # Cause N1-hardened HBM preflight probe: runs on CUDA AND on CPU when NANOTB_TEST_PROBE=1
    # Unpacks the exact same 8-tuple from StageLoader and uses dist.all_reduce(MAX) across all ranks.
    run_probe = (device.type == "cuda") or (os.environ.get("NANOTB_TEST_PROBE", "0") == "1")
    ckpt_mode_chosen = "none"
    probe_peak_gib = 0.0
    if run_probe:
        T_pf, B_pf, _ = ink_stages[-1]
        N_pf = max(16, (B_pf // max(1, world)) * T_pf)
        if device.type != "cuda":
            N_pf = min(N_pf, 128)
        pf_ids = torch.randint(0, V, (N_pf,), device=device, dtype=torch.long)
        pf_tgt = torch.randint(0, V, (N_pf,), device=device, dtype=torch.long)
        pf_cu = torch.tensor([0, N_pf], device=device, dtype=torch.int32)
        pf_w = torch.ones((N_pf,), device=device, dtype=torch.float32)
        pf_am = torch.ones((N_pf,), device=device, dtype=torch.float32)
        pf_wmean = pf_w.sum()
        pf_works = []

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        model.train()
        model.loop_ckpt_mode = "none"
        opt.zero_grads()
        W_pf = LEX.compose_vocab(opt.head_act, model.head_surface_rows) if model.head_surface_rows is not None else opt.head_act
        h_pf = model.hidden(pf_ids, pf_cu, max_seqlen=N_pf)
        loss_pf = CK.FusedDenseBF16CE.apply(
            h_pf, W_pf, pf_tgt, pf_w, pf_am,
            pf_wmean, None, 1.0, ce_ws, opt.g_head_sh, pf_works, None,
            None, 0.0, True, use_softcap, z_loss_w,
        )
        loss_pf.backward()
        for wk in pf_works:
            wk.wait()
        pf_works.clear()

        if device.type == "cuda":
            torch.cuda.synchronize()
            loc_gib = float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 3)
        else:
            loc_gib = 0.0
        peak_t = torch.tensor([loc_gib], device=device, dtype=torch.float32)
        if use_ddp:
            dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
        probe_peak_gib = float(peak_t.item())
        if probe_peak_gib > 66.0:
            ckpt_mode_chosen = "split"
        else:
            ckpt_mode_chosen = "none"
        model.loop_ckpt_mode = ckpt_mode_chosen
        icfg["checkpoint_loop"] = (ckpt_mode_chosen != "none")
        icfg["loop_ckpt_mode"] = ckpt_mode_chosen

        # Cleanly clear probe gradients & buffers before training
        opt.zero_grads()
        model.zero_grad(set_to_none=True)
        for fv, p in zip(opt._adam_flat_views, opt.adam_params):
            p.grad = fv
        ce_ws.gW_fp32_pad.zero_()
        opt.g_head_sh.zero_()
        del pf_ids, pf_tgt, pf_cu, pf_w, pf_am, pf_wmean, W_pf, h_pf, loss_pf
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if rank == 0:
            print(
                f"[m{member_idx} inkling probe] N_loc={N_pf} peak_hbm={probe_peak_gib:.2f}GiB -> loop_ckpt_mode={ckpt_mode_chosen}",
                flush=True,
            )

    if args.compile and device.type == "cuda" and ckpt_mode_chosen == "none":
        INK.compile_inkling_blocks()
        IO.compile_optim_helpers()

    # Optional per-rank zero-idle ExtraDocStreamBuffer (hold_repos isolated!)
    t_frac_box = [0.0]
    extra_base_p = float(getattr(args, "m2_extra_mix_prob", -1.0))
    if extra_base_p < 0.0:
        extra_base_p = float(getattr(args, "extra_mix_prob", 0.0))
    extra_r0 = float(getattr(args, "m2_extra_ramp_start", -1.0))
    if extra_r0 < 0.0:
        extra_r0 = float(getattr(args, "extra_ramp_start", 0.56))
    extra_r1 = float(getattr(args, "m2_extra_ramp_end", -1.0))
    if extra_r1 < 0.0:
        extra_r1 = float(getattr(args, "extra_ramp_end", 0.76))

    extra_buf = None
    if extra_dirs and extra_base_p > 0.0:
        data_train_dir = args.data if os.path.isfile(os.path.join(args.data, "tokens.bin")) else os.path.join(args.data, "train")
        extra_buf = ExtraDocStreamBuffer(
            data_root=data_train_dir,
            rel_dirs=extra_dirs,
            tok=ctok,
            tag_fn=tag_fn,
            bos_id=int(ctok.bos_id),
            eos_id=int(ctok.eos_id),
            rank=rank,
            world=world,
            hold_repos=hold_repos,
            train_res1_repos=train_res1_repos,
            oh_sys_block=oh_sys_block,
            resolved_only=True,
            py_stride=int(getattr(args, "extra_py_stride", 3)),
            role_gate=bool(getattr(args, "extra_role_gate", 0)),
            max_queue=48,
            seed=seed + 37,
            discovered_info=extra_disc_info,
            member_idx=member_idx,
        )

    def extra_prob_fn() -> float:
        return extra_mix_prob_schedule(t_frac_box[0], extra_base_p, extra_r0, extra_r1)

    cur_stage_idx = 0
    cur_T, cur_B, cur_end_frac = ink_stages[0]
    base_bt = float(max(1, cur_T * cur_B))
    loader = stage_loader_cls(
        toks, cats_mmap, cur_T, cur_B, rank, world, seed + 500,
        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
        start_ep=0, start_frac=0.0,
        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
        extra_buf=extra_buf, extra_prob_fn=extra_prob_fn,
    )

    # Reserve enough tail budget for PEMA + SWA OOS selection & save (never exceed budget!)
    finalize_reserve = min(90.0, max(6.0, 0.03 * member_budget_s)) if member_max_steps == 0 else 0.0
    step_budget_s = max(2.0, member_budget_s - finalize_reserve) if math.isfinite(member_budget_s) else float("inf")
    t0 = time.perf_counter()
    ctrl_t = torch.zeros(1, device=device, dtype=torch.float64)

    pema_enable = bool(getattr(args, "pema_enable", 1))
    pema_start = float(getattr(args, "pema_start", 0.77))
    pema_every = max(1, int(getattr(args, "pema_every", 20)))
    swa_enable = bool(getattr(args, "swa_enable", 1))
    swa_start = float(getattr(args, "swa_start", 0.84))
    swa_every = max(1, int(getattr(args, "swa_every", 20)))
    wsd_decay = float(getattr(args, "wsd_decay", 0.78))
    stable_end = max(0.0, 1.0 - wsd_decay)
    min_lr_frac = float(getattr(args, "min_lr_frac", 0.015))
    use_conj = (conj_lut_gpu is not None) and (float(getattr(args, "beta_conj_max", 0.10)) > 0.0)
    beta_conj_max = float(getattr(args, "beta_conj_max", 0.10))
    conj_end = float(getattr(args, "conj_end", 0.92))
    ctx_only_conj = bool(getattr(args, "ctx_only_conj", 1))

    step = 0
    stage_steps = 0
    total_tokens = 0
    stage_start_s = 0.0
    elapsed_s = 0.0
    last_sync_s = 0.0
    last_sync_step = 0
    avg_dt = 0.5
    extra_stopped = False
    stage_log = []
    head_works = []
    args_stats_out = [torch.zeros((), device=device), torch.zeros((), device=device)]

    try:
        model.train()
        while True:
            step += 1
            stage_steps += 1
            t_frac = (
                (step - 1) / float(max(1, member_max_steps))
                if member_max_steps > 0
                else min(1.0, elapsed_s / max(1e-3, step_budget_s))
            )
            t_frac_box[0] = t_frac
            if extra_buf is not None and (not extra_stopped) and t_frac >= extra_r1:
                extra_buf.stop()
                extra_stopped = True

            # Linear Clock-WSD (`stable_end = 1 - wsd_decay = 0.22`, matching #395/#399/#447/#453)
            warm_steps = 25 if member_max_steps == 0 else max(1, min(25, member_max_steps // 10))
            if step <= warm_steps:
                lr_scale = max(0.05, float(step) / float(max(1, warm_steps)))
                cd_frac = 0.0
            elif t_frac <= stable_end:
                lr_scale = 1.0
                cd_frac = 0.0
            else:
                cd_frac = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
                lr_scale = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * cd_frac)
            b2_cd_frac = min(1.0, max(0.0, (t_frac - 0.75) / 0.25))

            batch_mult = float(cur_T * cur_B) / base_bt
            lr_m = peak_lr * lr_scale * (max(0.5, batch_mult) ** 0.35)
            lr_a = lr_m * adam_lr_ratio

            # Anneal NEFTune + EmbDrop smoothly to 0 over [0.50, 0.70]
            if t_frac <= 0.50:
                reg_s = 1.0
            elif t_frac >= 0.70:
                reg_s = 0.0
            else:
                reg_s = (0.70 - t_frac) / 0.20
            nef_cur = neftune_eta0 * reg_s
            edrop_cur = emb_drop0 * reg_s

            # Exact 8-tuple unpack matching exp10/train.py StageLoader.next(device)
            batch = loader.next(device)
            ids_flat, cu, max_len, _pos, _dk, tgt_flat, cat_tgt_flat, valid_flat = batch
            cat_l = cat_tgt_flat.long()
            w_lut_cur = w_lut_fn(t_frac)
            w_tot = w_lut_cur.index_select(0, cat_l) * valid_flat.to(torch.float32)
            a_mask = (
                ((cat_l == 6) | (cat_l == 7) | (cat_l == 16) | (cat_l == 17)) & valid_flat
            ).to(torch.float32)

            conj_tgt = None
            beta_conj_cur = 0.0
            if use_conj and t_frac < conj_end:
                beta_conj_cur = beta_conj_max * min(1.0, t_frac / 0.15)
                conj_tgt = conj_lut_gpu.index_select(0, tgt_flat)
                if ctx_only_conj:
                    is_ta = (cat_l == 6) | (cat_l == 7) | (cat_l == 16) | (cat_l == 17)
                    conj_tgt = torch.where(is_ta, torch.full_like(conj_tgt, -1), conj_tgt)

            w_sum = w_tot.sum()
            w_work = (
                dist.all_reduce(w_sum, op=dist.ReduceOp.AVG, async_op=True)
                if (use_ddp and world > 1)
                else None
            )

            if clock_mod is not None:
                clock_mod.start()

            opt.zero_grads()
            head_works.clear()
            h = model.hidden(
                ids_flat, cu, max_seqlen=max(1, int(max_len)),
                neftune_eta=nef_cur, emb_drop_p=edrop_cur,
            )
            W_eff = (
                LEX.compose_vocab(opt.head_act, model.head_surface_rows)
                if model.head_surface_rows is not None
                else opt.head_act
            )
            main_loss = CK.FusedDenseBF16CE.apply(
                h, W_eff, tgt_flat, w_tot, a_mask,
                w_sum, w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True,
                use_softcap, z_loss_w,
            )
            main_loss.backward()

            st = opt.step(
                lr_m, lr_a, ce_ws.gW_fp32_pad, head_works,
                mom_cd_frac=cd_frac, batch_mult=batch_mult, b2_cd_frac=b2_cd_frac,
            )
            go_clock = True if clock_mod is None else bool(clock_mod.stop())
            gnorm = float(st.get("gnorm_muon", 0.0))
            total_tokens += int(cur_B * cur_T)

            # Post-extra weight averaging: EDM2 Power-EMA (`pema_start=0.77`) + Sphere-SWA (`swa_start=0.84`)
            if pema_enable and t_frac >= pema_start and (step % pema_every == 0 or (member_max_steps > 0 and step == member_max_steps)):
                opt.update_pema(t_frac=max(t_frac, pema_start + 1e-4), gamma=12.0, bank="pema_g12", t_origin=pema_start)
            if swa_enable and t_frac >= swa_start and (step % swa_every == 0 or (member_max_steps > 0 and step == member_max_steps)):
                opt.update_swa(bank="swa")

            near_bd = (
                (not go_clock)
                or (step <= 4)
                or (step % 8 == 0)
                or (member_max_steps > 0 and step >= member_max_steps)
                or (cur_stage_idx + 1 < len(ink_stages) and abs(t_frac - cur_end_frac) < 0.025)
                or (member_max_steps == 0 and elapsed_s >= max(0.0, step_budget_s - 25.0))
            )
            if near_bd:
                if rank == 0:
                    ctrl_t[0] = time.perf_counter() - t0
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_s = float(ctrl_t.item())
                if step > last_sync_step:
                    avg_dt = max(1e-4, (new_s - last_sync_s) / float(step - last_sync_step))
                last_sync_s = new_s
                last_sync_step = step
                elapsed_s = new_s
            else:
                elapsed_s = last_sync_s + (step - last_sync_step) * avg_dt

            if rank == 0 and (step == 1 or step % max(1, int(args.log_every)) == 0):
                dt_s = max(1e-6, elapsed_s - stage_start_s)
                tps = (stage_steps * cur_B * cur_T) / dt_s
                print(
                    f"[m{member_idx} inkling] step={step:5d} stg={cur_stage_idx+1}({cur_T}x{cur_B}) "
                    f"t={elapsed_s:6.1f}s step_s={dt_s/max(1,stage_steps):.4f}s tok/s={tps/1e6:.2f}M "
                    f"loss={float(main_loss.item()):.4f} lr={lr_m:.5f} gn={gnorm:.2f} p_ex={extra_prob_fn():.2f}",
                    flush=True,
                )

            stop_now = (
                (not go_clock)
                or (member_max_steps > 0 and step >= member_max_steps)
                or (member_max_steps == 0 and elapsed_s >= step_budget_s)
            )
            if stop_now:
                stage_log.append({
                    "stage": cur_stage_idx + 1, "T": cur_T, "B": cur_B,
                    "steps": stage_steps, "end_s": round(elapsed_s, 2),
                })
                break

            t_frac_next = (
                step / float(max(1, member_max_steps))
                if member_max_steps > 0
                else elapsed_s / max(1e-3, step_budget_s)
            )
            if cur_stage_idx + 1 < len(ink_stages) and t_frac_next >= cur_end_frac:
                ep_next, frac_next = loader.cursor_state(stage_steps)
                stage_log.append({
                    "stage": cur_stage_idx + 1, "T": cur_T, "B": cur_B,
                    "steps": stage_steps, "end_s": round(elapsed_s, 2),
                })
                loader.stop()
                cur_stage_idx += 1
                cur_T, cur_B, cur_end_frac = ink_stages[cur_stage_idx]
                stage_steps = 0
                stage_start_s = elapsed_s
                loader = stage_loader_cls(
                    toks, cats_mmap, cur_T, cur_B, rank, world, seed + 500,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    start_ep=ep_next, start_frac=frac_next,
                    orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                    extra_buf=extra_buf if not extra_stopped else None,
                    extra_prob_fn=extra_prob_fn,
                )

        loader.stop()
        loader = None
        if extra_buf is not None:
            extra_stats = extra_buf.stats()
            extra_buf.stop()
        else:
            extra_stats = {"active": False}

        # Sync exact FP32 master weights onto model & run OOS PEMA + Sphere-SWA selection
        INK.reset_compiled_inkling_blocks()
        opt.sync_fp32_to_model()
        bpb_live, val_bytes = eval_inkling_tool_args_bpb(
            model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, device
        )
        best_cand = "live"
        best_bpb = bpb_live
        cand_scores = {"live": round(bpb_live, 6)}

        has_pema = opt.swa_count("pema_g12") >= 1
        has_swa = opt.swa_count("swa") >= 1
        cands = []
        if has_pema:
            cands.append(("pema_g12", [("pema_g12", 1.0)]))
        if has_swa:
            cands.append(("swa", [("swa", 1.0)]))
            cands.append(("live50_swa50", [(None, 0.5), ("swa", 0.5)]))
        if has_pema and has_swa:
            cands.append(("pema50_swa50", [("pema_g12", 0.5), ("swa", 0.5)]))

        if val_bytes > 0.0 and cands:
            for cname, bspec in cands:
                if opt.sync_swa_blend_to_model(bspec, sphere_reproject=True):
                    bpb_c, _ = eval_inkling_tool_args_bpb(
                        model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, device
                    )
                    cand_scores[cname] = round(bpb_c, 6)
                    if bpb_c < best_bpb - 1e-5:
                        best_bpb = bpb_c
                        best_cand = cname
            if best_cand == "live":
                opt.sync_fp32_to_model()
            else:
                win_spec = dict(cands)[best_cand]
                opt.sync_swa_blend_to_model(win_spec, sphere_reproject=True)

        # Bit-exact compile-away DualSurface fold (0.000 s eval cost)
        model.fold_surface_weights_()

        save_err = None
        if rank == 0:
            try:
                os.makedirs(os.path.dirname(ckpt_out_path) or ".", exist_ok=True)
                torch.save(model.state_dict(), ckpt_out_path)
                print(
                    f"[m{member_idx} inkling done] steps={step} toks={total_tokens/1e9:.3f}B "
                    f"wall={time.perf_counter()-t0:.1f}s val_bpb={best_bpb:.5f} "
                    f"winner={best_cand} cands={cand_scores} pema={opt.swa_count('pema_g12')} "
                    f"swa={opt.swa_count('swa')} ckpt={ckpt_mode_chosen} extra={extra_stats}",
                    flush=True,
                )
            except Exception as exc:
                save_err = f"{type(exc).__name__}: {exc}"
        if use_ddp:
            eb = [save_err]
            dist.broadcast_object_list(eb, src=0)
            save_err = eb[0]
        if save_err is not None:
            raise RuntimeError(f"Rank-0 save failed for {ckpt_out_path}: {save_err}")

        summary = {
            "arch": "inkling2_mini",
            "steps": int(step),
            "total_tokens": int(total_tokens),
            "wall_s": round(time.perf_counter() - t0, 2),
            "val_bpb": round(best_bpb, 6),
            "swa_pema_winner": best_cand,
            "swa_pema_candidates": cand_scores,
            "pema_snapshots": int(opt.swa_count("pema_g12")),
            "swa_snapshots": int(opt.swa_count("swa")),
            "loop_ckpt_mode": ckpt_mode_chosen,
            "probe_peak_gib": round(probe_peak_gib, 2),
            "stages": stage_log,
            "extra": extra_stats,
        }
        return icfg, summary
    finally:
        if loader is not None:
            loader.stop()
        if extra_buf is not None:
            extra_buf.stop()
        INK.reset_compiled_inkling_blocks()
        del model, opt, ce_ws
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
