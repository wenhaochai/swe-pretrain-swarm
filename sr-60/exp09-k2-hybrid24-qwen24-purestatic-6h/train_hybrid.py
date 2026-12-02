"""Member 0 Trainer: 24L CompleteP Hybrid Copy-GAU+SwiGLU + 4-Tap <eos>-Isolated Pre-Attn K/V ShortConv.

Pure-static Family A trunk for Cross-Family K=2 (`exp09_k2_purestatic_6h`):
  - 24L x 1024D (`mlp_dim=2048`, `419.76M`), CompleteP (`alpha=0.5, ref_layers=16, lr_mult=0.88`)
  - 4-tap `<eos>`-isolated Pre-Attn K/V ShortConv (`kv_sconv=kv, taps=3`)
  - Bilateral DualSurface (`InSurface` + `SurfHead`) folded bit-exactly at export (`0.000s` eval)
  - ZeRO-1 `ShardedSplitMuonH` + `RowEq-AdamH(0.15)` + `wd_emb=0.04` + `emb_drop=0.05` + `NEFTune(0.06->0.0)`
  - Auto-curated zero-stall `ExtraCurriculumManager` (`20-cat ExtraRoleGate` LUTs, WSD cooldown `p_extra->0`)
  - Frobenius `Sphere-SWA` + zero-FLOP folded `1/tau*` `lm_head` calibration on unseen-repo `val_docs`
  - Returns exact token-aligned `(sd_cpu, lps_val, val_bytes, info)` matching `train_qwen.train_one_member`.
"""
import gc
import math
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import data_infra as DI
import extra_stream as ES
import hybrid_cuda as CK
import hybrid_lexical as LEX
import hybrid_model as HM
import optim_zero1 as OZ
import train_qwen as TQ


def _lr_factor(t_frac: float, warm_frac: float = 0.03, wsd_decay: float = 0.72, lr_min: float = 0.05) -> float:
    if t_frac < warm_frac:
        return max(1e-3, t_frac / max(1e-6, warm_frac))
    if t_frac < wsd_decay:
        return 1.0
    p = min(1.0, max(0.0, (t_frac - wsd_decay) / max(1e-6, 1.0 - wsd_decay)))
    return lr_min + (1.0 - lr_min) * (1.0 - math.sqrt(p))


def _chunked_ce_fallback(h: torch.Tensor, W: torch.Tensor, tgt: torch.Tensor, w_tot: torch.Tensor, chunk: int = 2048):
    """Exact float32 chunked weighted cross-entropy fallback for CPU / non-SMEM paths."""
    N = h.shape[0]
    w_sum = w_tot.sum().clamp(min=1e-6)
    loss_acc = torch.zeros((), dtype=torch.float32, device=h.device)
    Wt = W.t()
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        wb = w_tot[a:b]
        if not bool((wb > 0).any()):
            continue
        lg = (h[a:b].float() @ Wt.float())
        ce = F.cross_entropy(lg, tgt[a:b], reduction="none")
        loss_acc = loss_acc + (ce * wb).sum()
    return loss_acc / w_sum


@torch.no_grad()
def eval_hybrid_probe_bpb(
    model: HM.MHGAU,
    ctok,
    toks: np.ndarray,
    offs: np.ndarray,
    doc_indices: list,
    seq_len: int,
    rank: int,
    world: int,
    device: torch.device,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    eot_id: int,
    max_wins_per_doc: int = 0,
    collect_target_logprobs: bool = False,
):
    """Exact official-metric `dev_bpb_tool_args` using `train_qwen._get_probe_doc` for 100% aligned `lps`."""
    if not doc_indices:
        return (float("nan"), None, 0.0) if collect_target_logprobs else float("nan")
    was_train = model.training
    model.eval()
    ln2 = math.log(2.0)
    eos_id = int(ctok.eos_id)
    S = max(1, int(seq_len) // 2)

    W_head = (
        LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        if (model.head_surface_rows is not None and model.head_surface_rows.numel() > 0)
        else model.lm_head.weight
    )
    W_bf = W_head.to(torch.bfloat16) if device.type == "cuda" else W_head.float()

    tot_bits = torch.zeros((), dtype=torch.float64, device=device)
    tot_bytes = torch.zeros((), dtype=torch.float64, device=device)
    lps_chunks = [] if collect_target_logprobs else None

    for idx_pos in range(rank, len(doc_indices), world):
        d_idx = int(doc_indices[idx_pos])
        entry = TQ._get_probe_doc(d_idx, ctok, toks, offs)
        if entry is None:
            continue
        ids_list, a_mask, arg_bytes = entry
        tot_bytes += arg_bytes

        n_tok = len(ids_list)
        lo, prev, n_win = 0, 0, 0
        while lo < n_tok:
            hi = min(lo + int(seq_len), n_tok)
            sf = max(1, prev - lo)
            if hi - lo > sf and bool(np.any(a_mask[lo + sf:hi])):
                t_ids = torch.tensor(ids_list[lo:hi], dtype=torch.long, device=device)
                cu, _, pos, dk = HM.doc_boundaries_and_pos(t_ids.unsqueeze(0), eos_id)
                sl = (~dk) | (t_ids == eot_id) if eot_id >= 0 else (~dk)
                h = model.hidden(
                    t_ids, rope_cos[pos], rope_sin[pos], dk, cu, len(t_ids),
                    log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                    sink_local=sl,
                )
                sel = torch.from_numpy(a_mask[lo + sf:hi]).to(device=device, dtype=torch.bool)
                pos_idx = torch.nonzero(sel, as_tuple=False).squeeze(-1)
                if pos_idx.numel() > 0:
                    h_sel = h[sf - 1 + pos_idx]
                    tgt_sel = t_ids[sf + pos_idx]
                    for ci in range(0, h_sel.shape[0], 2048):
                        hq = h_sel[ci:ci + 2048]
                        lg = (hq.to(W_bf.dtype) @ W_bf.t()).float()
                        lse = torch.logsumexp(lg, dim=-1)
                        tl = lg.gather(1, tgt_sel[ci:ci + 2048, None]).squeeze(1)
                        lp = tl - lse
                        tot_bits += (-lp.sum() / ln2).double()
                        if collect_target_logprobs:
                            lps_chunks.append(lp.cpu())
                n_win += 1
                if max_wins_per_doc > 0 and n_win >= max_wins_per_doc:
                    break
            if hi >= n_tok:
                break
            prev = hi
            lo += S

    if world > 1:
        dist.all_reduce(tot_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(tot_bytes, op=dist.ReduceOp.SUM)
    if was_train:
        model.train()
    b_val = float(tot_bytes.item())
    bpb = float(tot_bits.item()) / b_val if b_val > 0.0 else float("nan")
    if collect_target_logprobs:
        lps = torch.cat(lps_chunks, dim=0) if lps_chunks else torch.zeros(0, dtype=torch.float32)
        return bpb, lps, b_val
    return bpb


@torch.no_grad()
def calibrate_hybrid_tau(
    model: HM.MHGAU,
    ctok,
    toks: np.ndarray,
    offs: np.ndarray,
    doc_indices: list,
    seq_len: int,
    rank: int,
    world: int,
    device: torch.device,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    eot_id: int,
    min_bytes: int = 4096,
):
    """Single-pass 21-point temperature calibration folded directly into `lm_head.weight` (`0.000s` eval)."""
    if not doc_indices:
        return {"applied": False, "tau": 1.0}
    taus = [round(0.82 + 0.024 * k, 4) for k in range(21)]
    if 1.0 not in taus:
        taus.append(1.0)
        taus.sort()
    inv_taus = [1.0 / t for t in taus]
    n_t = len(taus)
    bits_t = torch.zeros(n_t, dtype=torch.float64, device=device)
    tot_bytes = torch.zeros((), dtype=torch.float64, device=device)

    was_train = model.training
    model.eval()
    ln2 = math.log(2.0)
    eos_id = int(ctok.eos_id)
    S = max(1, int(seq_len) // 2)
    W_bf = model.lm_head.weight.to(torch.bfloat16) if device.type == "cuda" else model.lm_head.weight.float()

    for idx_pos in range(rank, len(doc_indices), world):
        d_idx = int(doc_indices[idx_pos])
        entry = TQ._get_probe_doc(d_idx, ctok, toks, offs)
        if entry is None:
            continue
        ids_list, a_mask, arg_bytes = entry
        tot_bytes += arg_bytes

        n_tok = len(ids_list)
        lo, prev = 0, 0
        while lo < n_tok:
            hi = min(lo + int(seq_len), n_tok)
            sf = max(1, prev - lo)
            if hi - lo > sf and bool(np.any(a_mask[lo + sf:hi])):
                t_ids = torch.tensor(ids_list[lo:hi], dtype=torch.long, device=device)
                cu, _, pos, dk = HM.doc_boundaries_and_pos(t_ids.unsqueeze(0), eos_id)
                sl = (~dk) | (t_ids == eot_id) if eot_id >= 0 else (~dk)
                h = model.hidden(
                    t_ids, rope_cos[pos], rope_sin[pos], dk, cu, len(t_ids),
                    log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                    sink_local=sl,
                )
                sel = torch.from_numpy(a_mask[lo + sf:hi]).to(device=device, dtype=torch.bool)
                pos_idx = torch.nonzero(sel, as_tuple=False).squeeze(-1)
                if pos_idx.numel() > 0:
                    h_sel = h[sf - 1 + pos_idx]
                    tgt_sel = t_ids[sf + pos_idx]
                    for ci in range(0, h_sel.shape[0], 1024):
                        hq = h_sel[ci:ci + 1024]
                        tc = tgt_sel[ci:ci + 1024, None]
                        raw_lg = (hq.to(W_bf.dtype) @ W_bf.t()).float()
                        raw_tl = raw_lg.gather(1, tc).squeeze(1)
                        for ti, inv_t in enumerate(inv_taus):
                            scaled = raw_lg * inv_t
                            lse = torch.logsumexp(scaled, dim=-1)
                            bits_t[ti] += ((lse - raw_tl * inv_t).sum() / ln2).double()
            if hi >= n_tok:
                break
            prev = hi
            lo += S

    if world > 1:
        dist.all_reduce(bits_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(tot_bytes, op=dist.ReduceOp.SUM)
    if was_train:
        model.train()

    all_b = float(tot_bytes.item())
    if all_b < float(min_bytes):
        return {"applied": False, "tau": 1.0, "val_bytes": int(all_b)}
    bpbs = [float(bits_t[i].item()) / all_b for i in range(n_t)]
    i1 = taus.index(1.0)
    base_bpb = bpbs[i1]
    best_i = min(range(n_t), key=lambda i: bpbs[i])
    best_tau = float(taus[best_i])
    best_bpb = float(bpbs[best_i])
    applied = (best_bpb < base_bpb - 5e-5) and (abs(best_tau - 1.0) > 1e-4)
    if applied:
        model.lm_head.weight.data.mul_(1.0 / best_tau)
    return {
        "applied": bool(applied),
        "tau": best_tau if applied else 1.0,
        "base_bpb": round(base_bpb, 6),
        "best_bpb": round(best_bpb, 6),
        "delta_bpb": round(best_bpb - base_bpb, 6),
        "val_bytes": int(all_b),
    }


def train_hybrid_member(
    m_idx: int,
    seed_m: int,
    member_budget_s: float,
    args,
    ctok, toks, cats, offs, shs, shard_of, eff_shards,
    resamp_p1, resamp_p2, val_docs, train_probe_docs,
    rank: int, world: int, device: torch.device, use_cuda: bool,
    t_proc_start: float, log0, do_compile: bool,
    split_dir: str = "", holdout_repos: set = None, train_res1_repos: set = None,
):
    """Train Member 0 (24L CompleteP Hybrid Copy-GAU+KVsconv) on the shared data_infra context."""
    use_ddp = world > 1
    eot_id_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_id_tok is None else int(eot_id_tok)

    h_layers = int(args.hybrid_layers)
    h_hidden = int(args.hybrid_hidden)
    h_mlp = int(args.hybrid_mlp_dim)
    h_heads = int(args.hybrid_heads)
    h_kv = int(args.hybrid_kv_heads)
    h_hd = int(args.hybrid_head_dim)
    h_rdim = int(args.hybrid_rope_dim)
    T_final = int(args.stage3_t)
    win_sched = [1024 if (i % 4 != 3) else -1 for i in range(h_layers)]

    mcfg = dict(
        HM.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        eot_id=eot_id,
        layers=h_layers,
        hidden=h_hidden,
        mlp_dim=h_mlp,
        heads=h_heads,
        kv_heads=h_kv,
        gate_groups=2 if (h_heads % 2 == 0 and h_heads >= 2) else 1,
        head_dim=h_hd,
        rope_dim=h_rdim,
        seq_len=T_final,
        short_window=1024,
        window_pattern="SSSL",
        window_schedule=win_sched,
        rope_theta=float(args.rope_theta),
        unet_skips=True,
        global_shift_nope=True,
        kv_sconv="kv",
        kv_sconv_taps=3,
        completep_alpha=0.5,
        completep_ref_layers=16.0,
        emb_drop=float(args.hybrid_emb_drop),
        neftune_noise=float(args.hybrid_neftune),
    )

    model = HM.MHGAU(mcfg).to(device)
    model.reset_parameters(seed_m)

    # Bilateral DualSurface (keeping special tokens + dynamic system_bodies strictly private)
    canon_lut = DI._build_canon_lut(ctok)
    surf_specials = tuple(set((ctok.bos_id, ctok.eos_id, *ctok.special_tokens.values(), *ctok.system_bodies.values())))
    surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)
    model.surface_rows = surf_rows_all.clone()
    LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
    model.head_surface_rows = surf_rows_all.clone()
    LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)

    if use_ddp:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        for b in model.buffers():
            dist.broadcast(b.data, src=0)

    n_params = sum(p.numel() for p in model.parameters())
    _, fa3_glob, fa3_win = HM.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])

    want_smem = use_cuda and bool(args.use_smem_ce)
    smem_ok = False
    if want_smem:
        smem_ok = bool(CK.verify_dense_bf16_ce(int(ctok.vocab_size), h_hidden, device))
        if use_ddp:
            ok_t = torch.tensor([1 if smem_ok else 0], dtype=torch.int32, device=device)
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
            smem_ok = bool(ok_t.item() == 1)

    if do_compile and use_cuda:
        OZ.compile_optim_helpers()

    opt = OZ.ShardedSplitMuonH(
        model, rank=rank, world=world,
        horizon_b2=True,
        mom_warm_steps=200,
        head_row_eq=float(args.hybrid_head_row_eq),
        wd_emb=float(args.hybrid_wd_emb),
    )
    if do_compile and use_cuda:
        opt.warmup_compiled_helpers()

    rope_cos, rope_sin = HM.rope_tables(T_final, h_rdim, float(args.rope_theta), device)

    # Constant N_loc = 32,768 across all 3 stages (16Kx16 -> 32Kx8 -> 32Kx8 on 8 GPUs)
    tpg = int(args.tokens_per_gpu)
    h_t1 = int(args.hybrid_stage1_t)
    h_t2 = int(args.hybrid_stage2_t)
    h_t3 = int(args.stage3_t)
    stages = [
        (h_t1, max(world, (tpg // max(1, h_t1)) * world), float(args.hybrid_stage1_end)),
        (h_t2, max(world, (tpg // max(1, h_t2)) * world), float(args.hybrid_stage2_end)),
        (h_t3, max(world, (tpg // max(1, h_t3)) * world), 2.0),
    ]
    max_local_toks = max(max(1, B // world) * T for (T, B, _) in stages)
    ce_chunk_eff = min(16384, max_local_toks)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=int(ctok.vocab_size), hidden=h_hidden, device=device, world=world,
        surf_rows=model.head_surface_rows,
    ) if smem_ok else None

    # 20-category ExtraRoleGate LUTs (0..9 = /data/train, 10..19 = extra/)
    erw = float(args.extra_role_w)
    _dead_10 = [0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    _ctx_10 = [0.0, 0.02, 0.28, 0.0, 0.28, 0.45, 0.0, 0.0, 0.0, 0.0]
    _src_10 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.14, 0.0]
    _synth_10 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    _copy_10 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.50]
    w_dead_lut = torch.tensor(_dead_10 + [erw * x for x in _dead_10], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor(_ctx_10 + [erw * x for x in _ctx_10], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor(_src_10 + [erw * x for x in _src_10], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor(_synth_10 + _synth_10, dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor(_copy_10 + _copy_10, dtype=torch.float32, device=device)

    base_scale = (512.0 / h_hidden) ** 0.5 * float(args.hybrid_lr_mult)
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    use_direct_leaf = (device.type == "cuda") or (HM.TK._TRITON_CPU and HM.TK._HAS_TRITON)
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]
    w_stats = torch.zeros(1, dtype=torch.float32, device=device)

    # ExtraCurriculumManager (auto-curated /data/train/extra/ -> 0% in WSD cooldown)
    extra_mgr = None
    if bool(args.use_extra) and split_dir:
        extra_tagger = DI.ToolArgsTokenTagger(ctok)
        extra_mgr = ES.ExtraCurriculumManager(
            split_dir=split_dir,
            ctok=ctok,
            tagger=extra_tagger,
            rank=rank,
            world=world,
            seed=seed_m + 31337,
            exclude_repos=holdout_repos,
            train_res1_repos=train_res1_repos,
            p_t0_plateau=float(args.hybrid_extra_p_t0),
            p_t1_plateau=float(args.hybrid_extra_p_t1),
            mid_start=float(args.extra_mid_start),
            cool_start=float(args.extra_cool_start),
            t0_r2_keep=float(args.extra_t0_r2_keep),
            t1_r2_keep=float(args.extra_t1_r2_keep),
            t0_res0_prob=float(args.extra_t0_res0_prob),
            t0_unk_prob=float(args.extra_t0_unk_prob),
        )
        extra_mgr.start()

    # StageLoader pack_fn using shared data_infra (matches train_qwen.py exact bin packer)
    layer_windows = [1024 if w > 0 else 0 for w in win_sched]
    epoch_cache_p1 = {}
    epoch_cache_p2 = {}

    def make_pack_fn(phase: int):
        resamp = resamp_p1 if phase == 1 else resamp_p2
        mw = int(args.p1_max_wins) if phase == 1 else int(args.p2_max_wins)
        jitter = (phase == 1)
        def _pack(T_val: int, ep_idx: int):
            return DI.pack_epoch_sharded_bins(
                offs, T_val, shard_of, eff_shards, resamp, shs,
                max_wins_per_sess=mw, ctx_warmup=min(4096, T_val // 8),
                epoch=ep_idx, offset_jitter=jitter, seed=seed_m + phase * 1000,
                layer_windows=layer_windows,
            )
        return _pack

    def make_loader(stage_i: int, start_ep: int = 0, start_frac: float = 0.0):
        T_s, B_s, _ = stages[stage_i]
        phase = 1 if stage_i < 2 else 2
        ec = epoch_cache_p1 if phase == 1 else epoch_cache_p2
        return DI.StageLoader(
            toks, cats, T_s, B_s, rank=rank, world=world,
            data_seed=seed_m + stage_i * 17,
            bos_id=int(ctok.bos_id), eos_id=int(ctok.eos_id),
            work_match_block=int(args.work_match_block),
            epoch_cache=ec, pack_fn=make_pack_fn(phase),
            start_ep=start_ep, start_frac=start_frac,
            extra_mgr=extra_mgr,
        )

    log0(
        f"[M{m_idx} Hybrid24+KVsconv] params={n_params/1e6:.2f}M L={h_layers} D={h_hidden} "
        f"FA3=(glob={fa3_glob},win={fa3_win}) smem_ce={smem_ok} stages={stages} budget={member_budget_s:.1f}s"
    )

    extra_active = False
    if extra_mgr is not None:
        extra_active = bool(extra_mgr.wait_discovery(timeout=15.0))
        if use_ddp:
            ea_t = torch.tensor([1 if extra_active else 0], dtype=torch.int32, device=device)
            dist.all_reduce(ea_t, op=dist.ReduceOp.MIN)
            extra_active = bool(ea_t.item() == 1)
        if not extra_active:
            extra_mgr.set_t_frac(1.0)
        log0(
            f"[M{m_idx} Hybrid] ExtraCurriculum active={extra_active} "
            f"mix=({float(args.hybrid_extra_p_t0):.2f}/{float(args.hybrid_extra_p_t1):.2f} -> 0@[{float(args.extra_mid_start):.2f},{float(args.extra_cool_start):.2f}]) "
            f"curated={extra_mgr.curation_info}"
        )

    cur_stage = 0
    stage_steps = 0
    loader = make_loader(0, 0, 0.0)
    t_start = time.perf_counter()
    step = 0
    total_tokens = 0
    max_steps = int(args.max_steps)
    swa_start = float(args.hybrid_swa_start)
    swa_every = max(1, int(args.hybrid_swa_every))
    wsd_decay = float(args.hybrid_stage2_end)
    reserve_s = min(90.0, max(5.0, 0.03 * member_budget_s)) if max_steps == 0 else 0.0
    train_budget_s = max(5.0, member_budget_s - reserve_s)
    ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
    elapsed_s = 0.0

    try:
        model.train()
        while True:
            step += 1
            if max_steps > 0:
                t_frac = min(1.0, (step - 1) / max(1, max_steps))
            else:
                t_frac = min(1.0, elapsed_s / max(1e-6, train_budget_s))

            # Stage handoff
            while cur_stage + 1 < len(stages) and t_frac >= stages[cur_stage][2]:
                cur_ep, cur_frac = loader.cursor_state(stage_steps)
                loader.stop()
                cur_stage += 1
                s_ep = 0 if cur_stage == 2 else cur_ep
                s_fr = 0.0 if cur_stage == 2 else cur_frac
                loader = make_loader(cur_stage, s_ep, s_fr)
                stage_steps = 0
                log0(f"[M{m_idx}] stage -> {cur_stage + 1} (T={stages[cur_stage][0]} B={stages[cur_stage][1]}) at step={step} t={elapsed_s:.1f}s")

            if extra_mgr is not None:
                extra_mgr.set_t_frac(t_frac)

            # Linear NEFTune anneal -> 0.0 over WSD cooldown
            if float(args.hybrid_neftune) > 0.0:
                if t_frac < wsd_decay:
                    model.neftune_noise = float(args.hybrid_neftune)
                else:
                    p_nef = min(1.0, max(0.0, (t_frac - wsd_decay) / max(1e-6, 1.0 - wsd_decay)))
                    model.neftune_noise = float(args.hybrid_neftune) * (1.0 - p_nef)

            T_cur, B_cur, _ = stages[cur_stage]
            bl = max(1, B_cur // world)
            ids_gpu, cu_gpu, tgt_gpu, cat_gpu, val_gpu = loader.next(device)
            stage_steps += 1
            ids_2d = ids_gpu.view(bl, T_cur)
            cu, mx, pos, dk = HM.doc_boundaries_and_pos(ids_2d, int(ctok.eos_id))
            sl = (~dk) | (ids_gpu == eot_id) if eot_id >= 0 else (~dk)
            cos_b = rope_cos[pos]
            sin_b = rope_sin[pos]
            log_pos = torch.log1p(pos.float() * (1.0 / 16.0))

            # Category weights + WSD context anneal
            af = 1.0
            if t_frac > wsd_decay:
                p_a = min(1.0, max(0.0, (t_frac - wsd_decay) / max(1e-6, 1.0 - wsd_decay)))
                af = 1.0 - 0.85 * p_a
            af_dead = 1.0 - 0.75 * max(0.0, min(1.0, (t_frac - wsd_decay) / max(1e-6, 1.0 - wsd_decay)))
            af_src = 1.0 - 0.50 * max(0.0, min(1.0, (t_frac - wsd_decay) / max(1e-6, 1.0 - wsd_decay)))
            cat_idx = cat_gpu.to(torch.long)
            w_tot = (
                w_dead_lut[cat_idx] * af_dead
                + w_ctx_lut[cat_idx] * af
                + w_src_lut[cat_idx] * af_src
                + w_synth_lut[cat_idx] * 1.15
                + w_copy_lut[cat_idx] * 0.90
            ) * val_gpu.to(torch.float32)
            cat_base = cat_gpu % 10
            a_mask = ((cat_base == 6) | (cat_base == 7)) & val_gpu

            if use_direct_leaf:
                h = model.hidden(
                    ids_gpu, cos_b, sin_b, dk, cu, mx,
                    log_pos=log_pos, sink_local=sl,
                    bf16_layer_views=opt.bf16_layer_views,
                    w_ve_all_leaf=opt.w_ve_all_leaf,
                )
            else:
                h = model.hidden(ids_gpu, cos_b, sin_b, dk, cu, mx, log_pos=log_pos, sink_local=sl)

            head_works = []
            if smem_ok and ce_ws is not None:
                w_stats[0] = w_tot.sum()
                w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None
                loss = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt_gpu, w_tot, a_mask.to(torch.float32),
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    None, 0.0, True,
                )
                loss.backward()
                gW_pad = ce_ws.gW_fp32_pad
            else:
                W_act = (
                    LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
                    if (model.head_surface_rows is not None and model.head_surface_rows.numel() > 0)
                    else model.lm_head.weight
                )
                loss = _chunked_ce_fallback(h, W_act, tgt_gpu, w_tot, chunk=1024)
                loss.backward()
                g_lm = model.lm_head.weight.grad
                if g_lm is None:
                    g_lm = torch.zeros_like(model.lm_head.weight)
                if use_ddp:
                    dist.all_reduce(g_lm, op=dist.ReduceOp.AVG)
                # Pad g_lm to opt's sharded shape if needed
                gW_pad = g_lm.float()
                model.lm_head.weight.grad = None

            if not use_direct_leaf:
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

            lrf = _lr_factor(t_frac, warm_frac=0.03, wsd_decay=wsd_decay, lr_min=0.05)
            lr_cur = peak_lr * lrf
            adam_lr_cur = peak_adam_lr * lrf
            mom_cd = min(1.0, max(0.0, (t_frac - wsd_decay) / max(1e-6, 1.0 - wsd_decay)))
            st = opt.step(lr_cur, adam_lr_cur, gW_pad, head_works, mom_cd_frac=mom_cd, batch_mult=1.0)

            total_tokens += B_cur * T_cur
            if t_frac >= swa_start and (step % swa_every == 0 or (max_steps > 0 and step == max_steps)):
                opt.swa_update()

            if step <= 4 or (step % 8 == 0) or (max_steps > 0 and step >= max_steps):
                if rank == 0:
                    ctrl_t[0] = float(time.perf_counter() - t_start)
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                elapsed_s = float(ctrl_t.item())

            if rank == 0 and (step == 1 or step % max(1, int(args.log_every)) == 0 or (max_steps > 0 and step >= max_steps)):
                tok_s = total_tokens / max(1e-6, elapsed_s)
                log0(
                    f"[M{m_idx} Hybrid] step={step:4d} stg={cur_stage+1} t={elapsed_s:6.1f}s "
                    f"tok/s={tok_s/1e6:.2f}M loss={float(loss.item()):.4f} lr={lr_cur:.5f} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f}) swa={opt.swa_count}"
                )

            if (max_steps > 0 and step >= max_steps) or (max_steps == 0 and elapsed_s >= train_budget_s):
                break
    finally:
        loader.stop()
        extra_stats = extra_mgr.stats() if extra_mgr is not None else None
        if extra_mgr is not None:
            extra_mgr.stop()

    # Finalize: sync fp32 weights + select best Frobenius Sphere-SWA chord on unseen-repo val_docs
    model.eval()
    opt.sync_fp32_to_model()
    bpb_live = eval_hybrid_probe_bpb(
        model, ctok, toks, offs, val_docs, T_final, rank, world, device, rope_cos, rope_sin, eot_id
    )
    best_alpha = 0.0
    best_bpb = bpb_live
    cand_scores = {"0.0": round(bpb_live, 6) if math.isfinite(bpb_live) else 99.0}
    if opt.swa_count >= 1 and val_docs and math.isfinite(bpb_live):
        live_bak = None
        for a_try in (0.5, 0.75, 1.0):
            live_bak = opt.sync_swa_to_model(alpha=a_try, live_adam_backup=live_bak)
            bpb_a = eval_hybrid_probe_bpb(
                model, ctok, toks, offs, val_docs, T_final, rank, world, device, rope_cos, rope_sin, eot_id
            )
            cand_scores[str(a_try)] = round(bpb_a, 6) if math.isfinite(bpb_a) else 99.0
            if math.isfinite(bpb_a) and bpb_a < best_bpb - 1e-5:
                best_bpb = bpb_a
                best_alpha = float(a_try)
        if best_alpha > 0.0:
            opt.sync_swa_to_model(alpha=best_alpha, live_adam_backup=live_bak)
        else:
            opt.restore_live_model(live_bak)
        del live_bak
    opt.swa_free()

    # Bit-exact DualSurface fold -> zero inference overhead
    if model.surface_rows is not None and model.surface_rows.numel() > 0:
        LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
        model.surface_rows = None
    if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
        LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
        model.head_surface_rows = None
    model.neftune_noise = 0.0

    # Zero-FLOP folded 1/tau* lm_head calibration
    temp_cal = calibrate_hybrid_tau(
        model, ctok, toks, offs, val_docs, T_final, rank, world, device, rope_cos, rope_sin, eot_id,
        min_bytes=(64 if max_steps > 0 else 4096),
    )

    # Collect exact aligned per-token log-probs on val_docs for K=2 cross-family ensemble tuning!
    val_bpb_final, lps_val, val_bytes = eval_hybrid_probe_bpb(
        model, ctok, toks, offs, val_docs, T_final, rank, world, device, rope_cos, rope_sin, eot_id,
        collect_target_logprobs=True,
    )
    train_bpb_final = eval_hybrid_probe_bpb(
        model, ctok, toks, offs, train_probe_docs, T_final, rank, world, device, rope_cos, rope_sin, eot_id,
        max_wins_per_doc=0,
    )
    log0(
        f"[M{m_idx} Hybrid DONE] steps={step} toks={total_tokens/1e9:.3f}B wall={time.perf_counter()-t_start:.1f}s "
        f"swa_alpha={best_alpha} swa={cand_scores} temp_cal={temp_cal} "
        f"val_bpb={val_bpb_final:.5f} train_bpb={train_bpb_final:.5f} extra={extra_stats}"
    )

    sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if rank == 0 else None
    info = {
        "family": "hybrid_gau",
        "config": {"model": mcfg},
        "steps": int(step),
        "tokens": int(total_tokens),
        "swa": {"alpha": best_alpha, "candidates": cand_scores},
        "temp_cal": temp_cal,
        "val_bpb": float(val_bpb_final),
        "train_bpb": float(train_bpb_final),
        "extra": extra_stats,
    }

    del opt, model, ce_ws, rope_cos, rope_sin
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    return sd_cpu, lps_val, val_bytes, info
