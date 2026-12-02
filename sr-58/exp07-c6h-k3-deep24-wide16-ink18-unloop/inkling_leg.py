"""Self-contained Leg Trainer for Fast 4-Kernel-Fused True-RelLag `Inkling 2 Mini` (`sr-58/exp07-k3-crossfam`).

Integrates seamlessly into `train.py`'s shared pre-CUDA `SystemBodyMacro` `CopyTikTok` corpus,
`StageLoader` (`RING_DEPTH=4` pre-pinned H2D), `GoldenEpochResampler`, `ExtraShardPool` (`{b4,b3,b1,a,c8,c12}`),
`eval_docs_tool_args_bpb`, `calibrate_head_temperature`, and `nanotb.clock`.

Compliance & Stability Invariants:
  1. Strict `nanotb.clock` compliance: unclocked compile warmup steps save & restore `init_sd` + `init_mtp_sd`
     and rebuild fresh `ShardedMuonH` state BEFORE `clock.start()`. Every operation that trains, selects, or
     scales saved weights (`opt.step`, SWA/PowerEMA OOS selection, `tau*` head calibration) runs inside
     `clock.start() ... clock.stop()`.
  2. Owner 08:00 & 10:00 UTC Directives: starts from `Inkling 2 Mini` (`L=12` looped `3..9 x 3 = 24` visits,
     `5:1` sliding-1024 : full attention, K/V causal `ShortConv`, true input-conditioned `RelLag`, `Block AttnRes`,
     4 bit-exact Group D kernels) trained with **norm-preserving `ShardedMuonH` + linear WSD** (NO AIR / NO MuonC)
     and ZERO hand-built external copy or cache priors.
  3. `KNOWN_FAILURES.md` Item 7: calls `torch._dynamo.reset()` on entry and exit so switching from `MHGAU` legs
     to `Inkling2Mini` never hits Inductor cache or recompile limits.
  4. Constant `N_per_gpu` (`2 x T/2 -> 1 x T`, `32,768` tok/GPU on 8xH100) across Stage 1 and Stage 2 -> zero
     Inductor shape recompiles at the stage transition!
"""
from __future__ import annotations

import math
import os
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from nanotb import clock
import extra_stream as ES
import inkling_model as IM
import lexical as LEX
import optim_muonh as OM


def _streaming_ce_chunk(h_c: torch.Tensor, W_dt: torch.Tensor, tgt_c: torch.Tensor, w_c: torch.Tensor, inv_n: torch.Tensor):
    """Exact cross-entropy + gradient for one chunk WITHOUT allocating a one-hot `[C, V]` tensor (<0.5 GiB VRAM)."""
    logits = (h_c @ W_dt.t()).float()
    lse = torch.logsumexp(logits, dim=-1)
    tl = logits.gather(1, tgt_c[:, None]).squeeze(1)
    loss_c = ((lse - tl) * w_c).sum()
    p = torch.exp(logits - lse[:, None])
    neg1 = torch.full((tgt_c.shape[0], 1), -1.0, dtype=p.dtype, device=p.device)
    p.scatter_add_(1, tgt_c[:, None], neg1)
    g_c = (p * (w_c * inv_n)[:, None]).to(h_c.dtype)
    return loss_c, g_c


_streaming_ce_chunk_c = _streaming_ce_chunk


class StreamingChunkedCE(torch.autograd.Function):
    """Memory-optimal chunked LM-head CE with exact FP32/BF16 `gW` accumulation and global `w_sum_avg` normalization."""

    @staticmethod
    def forward(ctx, h, W32, tgt, w, w_sum_avg, chunk: int, gW_out, accum_gW: bool):
        dt = h.dtype
        W_dt = W32.to(dt)
        inv_n = 1.0 / w_sum_avg.clamp(min=1.0)
        f = _streaming_ce_chunk_c
        N, D = h.shape
        gh = torch.empty((N, D), dtype=dt, device=h.device)
        gW_acc = torch.zeros_like(W32, dtype=torch.float32) if gW_out is not None else None
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        step_c = max(256, int(chunk))
        for i in range(0, N, step_c):
            j = min(N, i + step_c)
            h_c = h[i:j]
            loss_c, g_c = f(h_c, W_dt, tgt[i:j], w[i:j], inv_n)
            loss = loss + loss_c
            if gW_acc is not None:
                gW_acc.add_((g_c.t() @ h_c).float())
            gh[i:j] = g_c @ W_dt
        if gW_out is not None:
            if accum_gW:
                gW_out.add_(gW_acc.to(gW_out.dtype))
            else:
                gW_out.copy_(gW_acc.to(gW_out.dtype))
        ctx.save_for_backward(gh)
        return loss * inv_n

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return gh * go.to(gh.dtype), None, None, None, None, None, None, None


class MTP2Head(nn.Module):
    """Detached training-only 2-step-ahead Multi-Token Prediction head (NOT saved in `leg*.pt`, 0.000s eval cost)."""

    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.h_norm = nn.Parameter(torch.ones(hidden))
        self.e_norm = nn.Parameter(torch.ones(hidden))
        self.proj1 = nn.Linear(2 * hidden, hidden, bias=False)
        self.proj2 = nn.Linear(hidden, hidden, bias=False)

    @torch.no_grad()
    def reset_parameters(self, seed: int):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 4040)
        self.h_norm.fill_(1.0)
        self.e_norm.fill_(1.0)
        std1 = 1.0 / math.sqrt(2.0 * self.proj1.out_features)
        w1 = torch.empty(self.proj1.weight.shape, dtype=torch.float32)
        nn.init.normal_(w1, mean=0.0, std=std1, generator=gen)
        self.proj1.weight.copy_(w1.to(self.proj1.weight.device))
        self.proj2.weight.zero_()

    def forward(self, h: torch.Tensor, next_emb: torch.Tensor) -> torch.Tensor:
        dt = h.dtype
        hn = IM.rms_norm(h, self.h_norm, self.eps).to(dt)
        en = IM.rms_norm(next_emb.to(dt), self.e_norm, self.eps).to(dt)
        x = torch.cat([hn, en], dim=-1)
        x = F.silu(F.linear(x, self.proj1.weight.to(dt)))
        return (h.float() + F.linear(x, self.proj2.weight.to(dt)).float()).to(dt)


def linear_wsd_mult(step: int, progress: float, warmup_steps: int, cooldown_start: float, min_lr_ratio: float) -> float:
    """Norm-preserving MuonH + linear WSD schedule (Owner 10:00 UTC directive: 0.12377 winner)."""
    warm = float(step) / float(max(1, warmup_steps)) if warmup_steps > 0 else 1.0
    warm = min(1.0, max(1e-3, warm))
    if progress <= cooldown_start:
        wsd = 1.0
    else:
        u = min(1.0, max(0.0, (progress - cooldown_start) / max(1e-6, 1.0 - cooldown_start)))
        wsd = float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * (1.0 - u)
    return min(warm, wsd)


def compute_drop_scale(progress: float, cooldown_start: float, anneal_end: float) -> float:
    if progress <= cooldown_start:
        return 1.0
    end_p = max(cooldown_start + 1e-6, min(1.0, float(anneal_end)))
    u = min(1.0, max(0.0, (progress - cooldown_start) / (end_p - cooldown_start)))
    return max(0.0, 1.0 - u)


def build_inkling_cfg(args, leg_spec: dict, ctok, T_final: int) -> dict:
    hidden = int(leg_spec.get("hidden", getattr(args, "ink_hidden", 1280)))
    inter = int(leg_spec.get("inter", getattr(args, "ink_inter", 3584)))
    layers = int(leg_spec.get("layers", getattr(args, "ink_layers", 18)))
    heads = int(leg_spec.get("heads", getattr(args, "ink_heads", 20)))
    kv_heads = int(leg_spec.get("kv_heads", getattr(args, "ink_kv_heads", 5)))
    head_dim = int(leg_spec.get("head_dim", getattr(args, "ink_head_dim", 64)))
    d_rel = int(leg_spec.get("d_rel", getattr(args, "ink_d_rel", 16)))
    rel_extent = int(leg_spec.get("rel_extent", getattr(args, "ink_rel_extent", 1024)))
    sw = int(leg_spec.get("sliding_window", getattr(args, "ink_sliding_window", 1024)))
    l_start = int(leg_spec.get("loop_start", getattr(args, "ink_loop_start", 6)))
    l_end = int(leg_spec.get("loop_end", getattr(args, "ink_loop_end", 18)))
    l_passes = int(leg_spec.get("loop_num_passes", getattr(args, "ink_loop_passes", 1)))
    ar_blk = int(leg_spec.get("attn_res_block", getattr(args, "ink_attn_res_block", 6)))
    gate_r = int(leg_spec.get("loop_gate_rank", max(8, hidden // 32)))
    sub_scale = bool(leg_spec.get("sublayer_scale", getattr(args, "ink_sublayer_scale", 0)))
    pa_scale = float(leg_spec.get("post_attn_scale_init", getattr(args, "ink_post_attn_scale", 2.0)))
    pm_scale = float(leg_spec.get("post_mlp_scale_init", getattr(args, "ink_post_mlp_scale", 0.5)))
    use_smear = bool(leg_spec.get("use_smear", getattr(args, "ink_use_smear", 1)))
    lexmix_mode = str(leg_spec.get("lexmix_mode", getattr(args, "ink_lexmix_mode", "boundary8")))
    lexmix_gd = int(leg_spec.get("lexmix_gate_dim", getattr(args, "ink_lexmix_gate_dim", 32)))
    lexmix_gb = float(leg_spec.get("lexmix_gate_bias", getattr(args, "ink_lexmix_gate_bias", -1.5)))
    return dict(
        IM.CONFIG,
        vocab=int(ctok.vocab_size),
        hidden=hidden,
        inter=inter,
        layers=layers,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        sliding_window_size=sw,
        d_rel=d_rel,
        rel_extent=rel_extent,
        qk_l2_clip_threshold=float(2.0 * math.sqrt(head_dim)),
        rel_l2_clip_threshold=float(2.0 * math.sqrt(d_rel)),
        n_layers_per_attn_res_block=ar_blk,
        loop_start=l_start,
        loop_end=l_end,
        loop_num_passes=l_passes,
        loop_gate_rank=gate_r,
        sublayer_scale=sub_scale,
        post_attn_scale_init=pa_scale,
        post_mlp_scale_init=pm_scale,
        use_smear=use_smear,
        lexmix_mode=lexmix_mode,
        lexmix_gate_dim=lexmix_gd,
        lexmix_gate_bias=lexmix_gb,
        seq_len=int(T_final),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        checkpoint_loop=True,
        checkpoint_ends=False,
    )


def run_inkling_leg(
    *,
    leg_idx: int,
    leg_spec: dict,
    num_legs: int,
    args,
    ctok,
    tagger,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    shard_of: np.ndarray,
    eff_shards: int,
    sess_hashes: np.ndarray,
    p_inc: np.ndarray,
    repo_ids: np.ndarray,
    train_excl_set: set,
    val_eval_docs: list,
    seen_eval_docs: list,
    sel_stats: dict,
    probe_counts: np.ndarray,
    w_tc_shell: float,
    w_reply: float,
    anneal_min: float,
    extra_pool,
    extra_prob_box: list,
    extra_streamer,
    extra_subs: list,
    t_wall0: float,
    leg_wall_deadline: float,
    total_budget_s: float,
    raw_budget_s: float,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    StageLoaderCls,
    GoldenEpochResamplerCls,
    pack_epoch_sharded_bins_fn,
    eval_docs_bpb_fn,
    calibrate_head_temp_fn,
) -> dict:
    """Trains one `Inkling2Mini` leg and returns its `leg_results` dict."""
    global _streaming_ce_chunk_c
    use_cuda = (device.type == "cuda")
    smoke_small = (0 < args.max_steps <= 16) or (len(offs) < 1024)
    leg_seed = int(leg_spec["seed"])
    torch.manual_seed(leg_seed)

    # Item 7 safeguard: clean Inductor/Dynamo state before switching architecture family
    try:
        torch._dynamo.reset()
    except Exception:
        pass

    T_final = int(args.seq_len)
    icfg = build_inkling_cfg(args, leg_spec, ctok, T_final)

    # Constant N_per_gpu curriculum (2 x T/2 -> 1 x T; 32,768 tok/GPU on 8xH100 -> 0 stage recompiles!)
    B_final = max(world, (int(args.batch) // world) * world)
    n_per_gpu = max(T_final, (B_final // world) * T_final)
    ga_ink = max(1, int(getattr(args, "ink_grad_accum", 1)))
    while n_per_gpu > 32768 and (B_final % (2 * world) == 0):
        B_final //= 2
        n_per_gpu //= 2
        ga_ink *= 2

    s1_end = float(getattr(args, "ink_stage1_end", 0.30))
    if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
        T1 = max(128, T_final // 2)
        B1_micro = B_final * 2
        ink_stages = [
            (T1, B1_micro, ga_ink, s1_end),
            (T_final, B_final, ga_ink, 2.0),
        ]
    else:
        ink_stages = [(T_final, B_final, ga_ink, 2.0)]

    # Exact 5:1 sliding-window-1024 : full attention bin-area cost model for serpentine work-matching
    sw_sz = int(icfg["sliding_window_size"])
    layer_windows = [sw_sz if ((i + 1) % 6 != 0) else -1 for i in range(int(icfg["layers"]))]
    resampler = GoldenEpochResamplerCls(p_inc, repo_ids, train_excl_set, seed=leg_seed + 777)
    if leg_idx > 0 and extra_pool is not None:
        extra_pool._rng = np.random.default_rng((leg_seed + 31337, 88123, rank))

    def pack_fn(T_stage: int, ep: int):
        cw = min(int(args.ctx_warmup), T_stage // 4)
        return pack_epoch_sharded_bins_fn(
            offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
            one_win_per_sess=bool(args.one_win_per_sess),
            ctx_warmup=cw,
            epoch=ep,
            layer_windows=layer_windows,
        )

    epoch_cache = {}
    for (T_s, _, _, _) in ink_stages:
        if (T_s, 0) not in epoch_cache:
            epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

    # Instantiate Inkling2Mini + DualSurface + detached MTP2Head
    model = IM.Inkling2Mini(icfg).to(device)
    model.init_weights(leg_seed)
    surf_rows_all = None
    if args.use_in_surface or args.use_surf_head:
        surf_rows_all = LEX.surface_rows(
            ctok.pb,
            tagger.canon_lut,
            specials=(*ctok.special_tokens.values(), *ctok.system_bodies.values(), ctok.bos_id, ctok.eos_id),
        ).to(device=device, dtype=torch.long)
    if args.use_in_surface:
        model.attach_surface_rows(surf_rows_all.clone())
    if args.use_surf_head:
        model.attach_head_surface_rows(surf_rows_all.clone())

    mtp_weight = float(getattr(args, "ink_mtp_weight", 0.14))
    mtp_head = MTP2Head(icfg["hidden"], eps=icfg["eps"]).to(device) if mtp_weight > 0.0 else None
    if mtp_head is not None:
        mtp_head.reset_parameters(leg_seed)
    extra_adam = list(mtp_head.parameters()) if mtp_head is not None else []

    # Patch Group D fused kernels & enable SPLIT_FAR (FA3 on lags >= 1024 for Full-32K layers)
    if use_cuda:
        import inkling_attn_fused
        import inkling_attnres
        import inkling_sconv
        import inkling_static_sconv
        inkling_attn_fused.InklingAttnFused.SPLIT_FAR = True
        IM._BLOCK_AR = inkling_attnres.block_attn_res
        inkling_sconv.patch(IM)
        inkling_static_sconv.patch(IM)
    import inkling_ckpt
    inkling_ckpt.patch(IM)

    # Collective-safe pre-compile HBM probe for uncheckpointed 1-pass Inkling (18 fwds/step vs 30):
    # ZERO NCCL collectives inside try/except; decision synced across all ranks via MAX all_reduce.
    if use_cuda and (not smoke_small) and int(icfg.get("loop_num_passes", 1)) == 1:
        model.c["checkpoint_loop"] = False
        need_ckpt_local = 0
        peak_gb = 0.0
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            model.train()
            ids_p = torch.zeros((1, int(T_final)), dtype=torch.long, device=device)
            cu_p = torch.tensor([0, int(T_final)], dtype=torch.int32, device=device)
            h_p = model.hidden(ids_p, cu_p, int(T_final))
            h_p.float().sum().backward()
            peak_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
            if peak_gb > 64.0:
                need_ckpt_local = 1
            del h_p, ids_p, cu_p
        except RuntimeError:
            need_ckpt_local = 1
            peak_gb = -1.0
        for p in model.parameters():
            p.grad = None
        torch.cuda.empty_cache()
        flag_ckpt = torch.tensor([need_ckpt_local], dtype=torch.int32, device=device)
        if use_ddp and world > 1:
            dist.all_reduce(flag_ckpt, op=dist.ReduceOp.MAX)
        use_ckpt_final = bool(int(flag_ckpt.item()) > 0)
        model.c["checkpoint_loop"] = use_ckpt_final
        icfg["checkpoint_loop"] = use_ckpt_final
        if is_master:
            print(
                f"[leg{leg_idx}/ink] SPLIT_FAR=True | unckpt HBM probe: peak={peak_gb:.2f}GiB -> checkpoint_loop={use_ckpt_final}",
                flush=True,
            )

    if args.compile and use_cuda:
        IM.compile_blocks()
        OM.compile_optim()
        _streaming_ce_chunk_c = torch.compile(_streaming_ce_chunk)
    else:
        _streaming_ce_chunk_c = _streaming_ce_chunk

    wd_emb_ink = float(getattr(args, "ink_wd_emb", 0.04))

    def _make_opt_and_hooks():
        opt_obj = OM.ShardedMuonH(
            model,
            extra_adam_params=extra_adam,
            momentum=0.95,
            beta1=0.90,
            beta2=0.98,
            max_grad_norm=1.0,
            wd_emb=wd_emb_ink,
            head_row_eq=float(args.head_row_eq),
            rank=rank,
            world=world,
            use_ddp=use_ddp,
        )
        grp_of = {}
        for p in opt_obj.muon:
            grp_of[p] = "muon"
        for p in opt_obj.adam_params:
            grp_of[p] = "adam"
        wks = {"muon": [], "head": [], "adam": []}
        s_grads = [True]
        nccl_avg = bool(use_ddp and use_cuda)
        inv_w = 1.0 / float(world)
        h_handles = []
        if use_ddp and world > 1:
            def _reduce_hook(p):
                if not s_grads[0] or p.grad is None:
                    return
                op = dist.ReduceOp.AVG if nccl_avg else dist.ReduceOp.SUM
                wks[grp_of[p]].append((p.grad, dist.all_reduce(p.grad, op=op, async_op=True)))

            for p in grp_of:
                h_handles.append(p.register_post_accumulate_grad_hook(_reduce_hook))

        def _wait_group(group: str):
            if not (use_ddp and world > 1):
                return
            for grad_t, wk in wks[group]:
                wk.wait()
                if not nccl_avg:
                    grad_t.mul_(inv_w)
            wks[group] = []

        return opt_obj, wks, s_grads, nccl_avg, h_handles, _wait_group

    gW_buf = torch.zeros_like(model.lm_head.weight)
    gW_surf_tmp = (
        torch.empty((model.lm_head.weight.shape[0], model.lm_head.weight.shape[1] // 4), dtype=gW_buf.dtype, device=device)
        if model.head_surface_rows is not None
        else None
    )

    # 10-category role loss weights (matching train.py's 0..9 categories, including 9:args_copy_orphan)
    orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
    cooldown_start = float(getattr(args, "ink_cooldown_start", 0.22))
    aux_fade_start = float(getattr(args, "ink_aux_fade_start", 0.58))
    role_anneal_start = float(getattr(args, "ink_role_anneal_start", 0.68))
    min_lr_ratio = float(getattr(args, "ink_min_lr_ratio", 0.015))
    swa_start_frac = float(getattr(args, "ink_swa_start", 0.85))
    pema_start_frac = float(getattr(args, "ink_pema_start", 0.78))
    swa_snaps_target = 4 if smoke_small else int(getattr(args, "ink_swa_snaps", 16))
    pema_updates_target = 4 if smoke_small else int(getattr(args, "ink_pema_updates", 32))
    ce_chunk_ink = min(8192, n_per_gpu)
    base_scale_ink = (512.0 / float(icfg["hidden"])) ** 0.5 * float(getattr(args, "ink_lr_mult", 1.0))
    peak_lr = float(getattr(args, "ink_lr", 0.020)) * base_scale_ink
    peak_adam_lr = float(getattr(args, "ink_adam_lr", 0.008)) * base_scale_ink
    emb_drop_max = float(getattr(args, "ink_emb_drop", 0.02))
    mlp_drop_max = float(getattr(args, "ink_mlp_drop", 0.02))
    head_drop_max = float(getattr(args, "ink_head_drop", 0.03))
    loop_dp_max = float(getattr(args, "ink_loop_drop_path", 0.02))
    fball_final = float(getattr(args, "ink_fball_scale", 1.0))
    fball_head = float(getattr(args, "ink_fball_head_scale", 0.85))
    fball_emb = float(getattr(args, "ink_fball_emb_scale", 0.0))
    eos_id = int(ctok.eos_id)

    def build_cat_lut_10(progress: float) -> torch.Tensor:
        if progress <= role_anneal_start:
            ctx_s = 1.0
        else:
            u = min(1.0, max(0.0, (progress - role_anneal_start) / max(1e-6, 1.0 - role_anneal_start)))
            ctx_s = 1.0 - u * (1.0 - max(0.35, float(anneal_min)))
        p_cal = min(1.0, max(0.0, (progress - 0.70) / 0.20))
        w6 = (1.0 - p_cal) * float(args.w_args_synth) + p_cal * float(args.w_args)
        w7 = (1.0 - p_cal) * float(args.w_args_copy) + p_cal * float(args.w_args)
        lut = [
            float(args.w_tool) * ctx_s,          # 0: tool_dead
            max(0.08, float(args.w_sys)) * ctx_s, # 1: sys
            float(args.w_user) * ctx_s,          # 2: user
            float(args.w_think) * ctx_s,         # 3: think_dead
            float(w_reply) * (0.5 + 0.5 * ctx_s), # 4: reply
            max(0.45, float(w_tc_shell)),        # 5: tc_shell
            w6,                                  # 6: args_synth
            w7,                                  # 7: args_copy
            float(args.w_copy_src) * (0.5 + 0.5 * ctx_s), # 8: copy_src
            w7 * orphan_w,                       # 9: args_copy_orphan
        ]
        return torch.tensor(lut, dtype=torch.float32, device=device)

    def run_ink_step(batches, progress: float, lr_cur: float, adam_lr_cur: float, opt_cur, wks_cur, s_grads_cur, nccl_avg_cur, wait_fn):
        mb_list = batches if isinstance(batches, list) else [batches]
        ga = len(mb_list)
        inv_ga = 1.0 / float(ga)
        drop_s = compute_drop_scale(progress, aux_fade_start, swa_start_frac)
        model.set_drop_rates(
            emb_drop=emb_drop_max * drop_s,
            mlp_drop=mlp_drop_max * drop_s,
            loop_drop_path=loop_dp_max * drop_s,
        )
        head_drop_p = head_drop_max * drop_s
        mtp_w_cur = (mtp_weight * drop_s) if mtp_head is not None else 0.0
        cat_lut = build_cat_lut_10(progress)

        for p in model.parameters():
            p.grad = None
        if mtp_head is not None:
            for p in mtp_head.parameters():
                p.grad = None
        gW_buf.zero_()

        W_eff = model.effective_lm_head_weight().detach()
        loss_main_val = 0.0
        args_nll_sum = 0.0
        args_cnt_sum = 0.0

        # Precompute per-microbatch weights and globalAVG denominators (1 tiny async all_reduce)
        mb_prep = []
        w_main_tot = torch.zeros((), dtype=torch.float32, device=device)
        w_mtp_tot = torch.zeros((), dtype=torch.float32, device=device)
        for batch_tuple in mb_list:
            ids, cu, mx, _, _, tgt, cat_tgt, valid = batch_tuple
            vf = valid.to(torch.float32)
            cat_idx = cat_tgt.long()
            w_tok = cat_lut.index_select(0, cat_idx) * vf
            w_main_tot = w_main_tot + w_tok.sum()
            if mtp_w_cur > 0.0 and tgt.numel() > 2:
                tgt2 = torch.empty_like(tgt)
                tgt2[:-1] = tgt[1:]
                tgt2[-1] = eos_id
                v2 = torch.zeros_like(valid)
                v2[:-1] = valid[:-1] & valid[1:]
                cat2 = torch.zeros_like(cat_idx)
                cat2[:-1] = cat_idx[1:]
                w_m2 = cat_lut.index_select(0, cat2) * v2.to(torch.float32)
                w_mtp_tot = w_mtp_tot + w_m2.sum()
            else:
                tgt2 = w_m2 = None
            mb_prep.append((ids, cu, mx, tgt, cat_tgt, valid, w_tok, tgt2, w_m2))

        w_stats = torch.stack([w_main_tot, w_mtp_tot])
        if use_ddp and world > 1:
            if nccl_avg_cur:
                dist.all_reduce(w_stats, op=dist.ReduceOp.AVG)
            else:
                dist.all_reduce(w_stats, op=dist.ReduceOp.SUM)
                w_stats.mul_(1.0 / float(world))
        # Divide w_stats by `ga` because each microbatch calls StreamingChunkedCE separately with `loss * inv_ga`
        w_main_mb_denom = (w_stats[0] * inv_ga).clamp(min=1.0)
        w_mtp_mb_denom = (w_stats[1] * inv_ga).clamp(min=1.0)

        for mb_idx, (ids, cu, mx, tgt, cat_tgt, valid, w_tok, tgt2, w_m2) in enumerate(mb_prep):
            s_grads_cur[0] = (mb_idx == ga - 1)
            h = model.hidden(ids, cu, max(1, int(mx)))
            h_head = F.dropout(h, p=head_drop_p, training=True) if head_drop_p > 0.0 else h
            loss_main = StreamingChunkedCE.apply(
                h_head, W_eff, tgt, w_tok, w_main_mb_denom, ce_chunk_ink, gW_buf, (mb_idx > 0)
            )
            loss_tot = loss_main * inv_ga
            loss_main_val += float(loss_main.detach().item()) * inv_ga

            if mtp_w_cur > 0.0 and tgt2 is not None:
                with torch.no_grad():
                    next_e = model.embed_tokens(tgt)
                h_mtp = mtp_head(h, next_e)
                loss_mtp = StreamingChunkedCE.apply(
                    h_mtp, W_eff, tgt2, w_m2, w_mtp_mb_denom, ce_chunk_ink, None, False
                )
                loss_tot = loss_tot + (mtp_w_cur * inv_ga) * loss_mtp

            if s_grads_cur[0]:
                if model.head_surface_rows is not None:
                    LEX.scatter_surface_grad_(gW_buf, model.head_surface_rows, gW_surf_tmp)
                gW_buf.mul_(inv_ga)
                model.lm_head.weight.grad = gW_buf
                if use_ddp and world > 1:
                    op = dist.ReduceOp.AVG if nccl_avg_cur else dist.ReduceOp.SUM
                    wks_cur["head"].append((gW_buf, dist.all_reduce(gW_buf, op=op, async_op=True)))

            loss_tot.backward()
            del h, h_head, loss_tot, loss_main

        fb_scale = OM.fball_scale_schedule(progress, final_scale=fball_final, cooldown_start=cooldown_start, min_lr_ratio=min_lr_ratio, linear=True)
        fb_head = OM.fball_scale_schedule(progress, final_scale=fball_head, cooldown_start=cooldown_start, min_lr_ratio=min_lr_ratio, linear=True)
        fb_emb = OM.fball_scale_schedule(progress, final_scale=fball_emb, cooldown_start=cooldown_start, min_lr_ratio=min_lr_ratio, linear=True) if fball_emb > 0.0 else 0.0

        st = opt_cur.step(
            lr=lr_cur,
            adam_lr=adam_lr_cur,
            wd_emb=wd_emb_ink,
            fball_scale=fb_scale,
            fball_head_scale=fb_head,
            fball_emb_scale=fb_emb,
            wait=wait_fn,
        )
        return loss_main_val, st, args_nll_sum, args_cnt_sum

    # Unclocked compile/allocator warmup -> restore exact `init_sd` BEFORE `clock.start()` (`nanotb.clock` spec!)
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_head.state_dict().items()} if mtp_head is not None else None
    if use_cuda and args.compile:
        opt_w, wks_w, sg_w, nccl_w, hh_w, wait_w = _make_opt_and_hooks()
        T_w, B_w, ga_w, _ = ink_stages[0]
        warm_loader = StageLoaderCls(
            toks, cats_mmap, T_w, B_w, rank, world, leg_seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
        )
        model.train()
        if mtp_head is not None:
            mtp_head.train()
        for _ in range(2):
            b_warm = [warm_loader.next(device) for _ in range(ga_w)]
            run_ink_step(b_warm, 0.05, 0.0, 0.0, opt_w, wks_w, sg_w, nccl_w, wait_w)
        warm_loader.stop()
        for h_rm in hh_w:
            h_rm.remove()
        del opt_w, wks_w, warm_loader
        model.load_state_dict(init_sd)
        if mtp_head is not None and init_mtp_sd is not None:
            mtp_head.load_state_dict(init_mtp_sd)
        for p in model.parameters():
            p.grad = None
        if mtp_head is not None:
            for p in mtp_head.parameters():
                p.grad = None
        gW_buf.zero_()
        torch.cuda.empty_cache()
    del init_sd, init_mtp_sd

    # Fresh optimizer & DDP hooks for the clocked training loop
    opt, works, sync_grads, use_nccl_avg, hook_handles, wait_group = _make_opt_and_hooks()

    cur_stage_idx = 0
    cur_T, cur_B_micro, cur_ga, cur_end_frac = ink_stages[0]
    cur_B = cur_B_micro * cur_ga
    loader = StageLoaderCls(
        toks, cats_mmap, cur_T, cur_B_micro, rank, world, leg_seed + 1000,
        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
        start_ep=0, start_frac=0.0,
        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
        extra_pool=extra_pool, extra_prob_box=extra_prob_box,
    )
    first_batches = [loader.next(device) for _ in range(cur_ga)]

    pc = model.param_counts()
    fl = IM.flops_per_token(icfg, seq_len=T_final)
    if use_cuda:
        torch.cuda.synchronize()
    if use_ddp:
        dist.barrier()

    if leg_idx == 0:
        clock.init(args.out)

    # Compute exact leg budget bounded by BOTH `clock.total()` and `leg_wall_deadline` (`KNOWN_FAILURES.md` Item 1)
    ctrl_init = torch.zeros(2, dtype=torch.float64, device=device)
    if rank == 0:
        clk_now = float(clock.total())
        wall_now = time.perf_counter() - t_wall0
        ctrl_init[0] = clk_now
        ctrl_init[1] = wall_now
    if use_ddp:
        dist.broadcast(ctrl_init, src=0)
    leg_clock_start = float(ctrl_init[0].item())
    wall_at_leg_start = float(ctrl_init[1].item())

    rem_clock = max(10.0, total_budget_s - leg_clock_start) if math.isfinite(total_budget_s) else float("inf")
    rem_wall = max(10.0, float(leg_wall_deadline) - wall_at_leg_start) if math.isfinite(leg_wall_deadline) else float("inf")
    if leg_idx == num_legs - 1:
        budget_s = min(rem_clock, rem_wall)
    else:
        budget_s = min(rem_clock, rem_wall, max(10.0, total_budget_s * float(leg_spec["frac"])))
    swa_cal_reserve_s = 28.0 if (args.swa_enable and not smoke_small) else (3.0 if args.swa_enable else 1.0)
    step_budget_s = max(8.0, budget_s - swa_cal_reserve_s) if math.isfinite(budget_s) else budget_s

    if rank == 0:
        print(
            f"[setup][leg{leg_idx}] Inkling2Mini L={icfg['layers']}({icfg['loop_start']}+{icfg['loop_num_passes']}x"
            f"{icfg['loop_end']-icfg['loop_start']}+{icfg['layers']-icfg['loop_end']}) D={icfg['hidden']} I={icfg['inter']} "
            f"H={icfg['heads']}/{icfg['kv_heads']} phys={pc['total_params']/1e6:.2f}M log_non_emb={pc['logical_non_embed_params']/1e6:.2f}M "
            f"fwd_GF/tok={fl['forward_gflops_per_tok']} lr={peak_lr:.5f} stages={ink_stages} "
            f"wall={wall_at_leg_start:.1f}s train_budget={budget_s:.1f}s step_budget={step_budget_s:.1f}s",
            flush=True,
        )

    swa_tracker = OM.SphereSWATracker(max_snaps=swa_snaps_target) if (rank == 0 and args.swa_enable) else None
    swa_marks = (
        [swa_start_frac + (1.0 - swa_start_frac) * (i + 1) / max(1, swa_snaps_target) for i in range(swa_snaps_target)]
        if args.swa_enable and swa_snaps_target > 0
        else []
    )
    next_swa_idx = 0

    pema20 = OM.PowerEMATracker(gamma=2.5) if (rank == 0 and args.swa_enable and pema_updates_target > 0) else None
    pema70 = OM.PowerEMATracker(gamma=4.5) if (rank == 0 and args.swa_enable and pema_updates_target > 0) else None
    pema_marks = (
        [pema_start_frac + (1.0 - pema_start_frac) * (i + 1) / max(1, pema_updates_target) for i in range(pema_updates_target)]
        if args.swa_enable and pema_updates_target > 0
        else []
    )
    next_pema_idx = 0

    step = 0
    stage_steps = 0
    stage_start_s = 0.0
    total_tokens = 0
    stage_log = []
    milestone_log = []
    ctrl_t = torch.zeros(2, dtype=torch.float64, device=device)
    elapsed_s = 0.0
    avg_dt = 0.35
    last_sync_step = 0
    last_sync_tot = 0.0
    finalized_in_clock = False
    swa_info = {"enabled": bool(args.swa_enable), "selected": "final", "swa_snapshots": 0}
    temp_cal_info = {"enabled": False, "tau_star": 1.0}

    model.train()
    if mtp_head is not None:
        mtp_head.train()

    try:
        while True:
            step += 1
            stage_steps += 1
            total_tokens += cur_B * cur_T
            batches_cur = first_batches if step == 1 else [loader.next(device) for _ in range(cur_ga)]
            if step == 1:
                first_batches = None

            clock.start()

            if args.max_steps > 0:
                t_frac_sched = min(1.0, (step - 0.5) / float(max(1, args.max_steps)))
                est_tot = elapsed_s + avg_dt
            else:
                est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_tot / max(1.0, step_budget_s))

            # Non-blocking DDP-safe poll for newly committed `/data/train/extra/` shards + WSD anneal
            if extra_subs and float(args.extra_mix_prob) > 0.0 and (step % max(1, int(args.extra_poll_every)) == 0):
                new_sh = []
                if rank == 0 and extra_streamer is not None:
                    try:
                        new_sh = extra_streamer.poll_new_shards()
                    except Exception:
                        traceback.print_exc()
                        new_sh = []
                if use_ddp:
                    sh_box = [new_sh]
                    dist.broadcast_object_list(sh_box, src=0)
                    new_sh = sh_box[0]
                if new_sh and extra_pool is not None:
                    added = extra_pool.mount_shards(new_sh)
                    if rank == 0 and added > 0:
                        print(
                            f"[extra_mount][leg{leg_idx}] step={step} +{added} shards -> total={extra_pool.n_shards} "
                            f"toks={extra_pool.total_toks/1e6:.1f}M",
                            flush=True,
                        )
            if extra_pool is not None:
                extra_prob_box[0] = ES.extra_mix_prob_at(
                    t_frac_sched,
                    float(args.extra_mix_prob),
                    float(args.extra_anneal_start),
                    float(args.extra_anneal_end),
                    extra_pool.n_shards,
                )

            lr_m = linear_wsd_mult(
                step=step,
                progress=t_frac_sched,
                warmup_steps=max(10, int(args.warmup_steps)),
                cooldown_start=cooldown_start,
                min_lr_ratio=min_lr_ratio,
            )
            lr_cur = peak_lr * lr_m
            adam_lr_cur = peak_adam_lr * lr_m

            loss_val, st, _, _ = run_ink_step(
                batches_cur, t_frac_sched, lr_cur, adam_lr_cur, opt, works, sync_grads, use_nccl_avg, wait_group
            )

            if next_pema_idx < len(pema_marks) and t_frac_sched >= pema_marks[next_pema_idx]:
                if rank == 0 and pema20 is not None:
                    pema20.update(model, float(step))
                    pema70.update(model, float(step))
                while next_pema_idx < len(pema_marks) and t_frac_sched >= pema_marks[next_pema_idx]:
                    next_pema_idx += 1

            if next_swa_idx < len(swa_marks) and t_frac_sched >= swa_marks[next_swa_idx]:
                if rank == 0 and swa_tracker is not None:
                    swa_tracker.add_snapshot(model)
                while next_swa_idx < len(swa_marks) and t_frac_sched >= swa_marks[next_swa_idx]:
                    next_swa_idx += 1

            should_finalize_now = (not finalized_in_clock) and (
                (args.max_steps > 0 and step >= args.max_steps)
                or (args.max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
            )

            if should_finalize_now:
                for h_rm in hook_handles:
                    h_rm.remove()
                hook_handles.clear()
                IM.uncompile_blocks()
                if rank == 0 and swa_tracker is not None:
                    swa_tracker.add_snapshot(model)
                if rank == 0 and pema20 is not None:
                    pema20.update(model, float(max(1, step)))
                    pema70.update(model, float(max(1, step)))
                model.fold_surface_rows()
                model.eval()

                t_swa0 = time.perf_counter()
                bpb_live, val_b = eval_docs_bpb_fn(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
                cand_scores = {"final": round(bpb_live, 6)}
                best_name = "final"
                best_bpb = bpb_live
                final_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if rank == 0 else None
                best_sd_cpu = final_sd_cpu

                n_snaps_t = torch.tensor([len(swa_tracker.snaps) if (rank == 0 and swa_tracker is not None) else 0], dtype=torch.int64, device=device)
                if use_ddp:
                    dist.broadcast(n_snaps_t, src=0)
                n_snaps = int(n_snaps_t.item())

                if args.swa_enable and n_snaps >= 2 and len(val_eval_docs) > 0 and val_b > 0:
                    if smoke_small:
                        swa_cands = [(f"w{n_snaps}_sph", n_snaps, 1.0)]
                    elif n_snaps >= 12:
                        swa_cands = [
                            (f"w{n_snaps}_sph", n_snaps, 1.0),
                            (f"w{n_snaps}_sph07", n_snaps, 0.7),
                            ("w10_sph", 10, 1.0),
                            ("w10_sph07", 10, 0.7),
                            ("w05_sph", 5, 1.0),
                            ("w05_lin", 5, 0.0),
                        ]
                    else:
                        swa_cands = [
                            (f"w{n_snaps}_sph", n_snaps, 1.0),
                            (f"w{n_snaps}_sph07", n_snaps, 0.7),
                            (f"w{min(5, n_snaps)}_sph", min(5, n_snaps), 1.0),
                            (f"w{min(5, n_snaps)}_lin", min(5, n_snaps), 0.0),
                        ]

                    best_swa_name, best_swa_bpb, best_swa_sd = None, float("inf"), None
                    for cname, win_k, sph_a in swa_cands:
                        if rank == 0:
                            avg_sd = swa_tracker.build_average(win_k, sphere_alpha=sph_a)
                            model.load_state_dict(avg_sd)
                        if use_ddp:
                            for p in model.parameters():
                                dist.broadcast(p.data, src=0)
                        c_bpb, _ = eval_docs_bpb_fn(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
                        cand_scores[cname] = round(c_bpb, 6)
                        if rank == 0:
                            if c_bpb < best_swa_bpb:
                                best_swa_bpb, best_swa_name = c_bpb, cname
                                best_swa_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                            if c_bpb < best_bpb - 1e-5:
                                best_bpb, best_name = c_bpb, cname
                                best_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                    has_bswa = torch.tensor([1 if (rank == 0 and best_swa_sd is not None and not smoke_small) else 0], dtype=torch.int32, device=device)
                    if use_ddp:
                        dist.broadcast(has_bswa, src=0)
                    if int(has_bswa.item()) == 1:
                        for bname, sph_a in ((f"blend_{best_swa_name}_sph", 1.0), (f"blend_{best_swa_name}_sph07", 0.7)):
                            if rank == 0:
                                bl_sd = swa_tracker.build_blend(best_swa_sd, final_sd_cpu, alpha=0.5, sphere_alpha=sph_a)
                                model.load_state_dict(bl_sd)
                            if use_ddp:
                                for p in model.parameters():
                                    dist.broadcast(p.data, src=0)
                            b_bpb, _ = eval_docs_bpb_fn(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
                            cand_scores[bname] = round(b_bpb, 6)
                            if rank == 0 and b_bpb < best_bpb - 1e-5:
                                best_bpb, best_name = b_bpb, bname
                                best_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                n_pema_t = torch.tensor([pema20.n_updates if (rank == 0 and pema20 is not None and not smoke_small) else 0], dtype=torch.int64, device=device)
                if use_ddp:
                    dist.broadcast(n_pema_t, src=0)
                if int(n_pema_t.item()) >= 2 and len(val_eval_docs) > 0 and val_b > 0:
                    for pname, p_obj, sph_a in (("pema20_sph", pema20, 1.0), ("pema70_sph", pema70, 1.0)):
                        if rank == 0:
                            p_sd = p_obj.build(sphere_alpha=sph_a)
                            model.load_state_dict(p_sd)
                        if use_ddp:
                            for p in model.parameters():
                                dist.broadcast(p.data, src=0)
                        p_bpb, _ = eval_docs_bpb_fn(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
                        cand_scores[pname] = round(p_bpb, 6)
                        if rank == 0 and p_bpb < best_bpb - 1e-5:
                            best_bpb, best_name = p_bpb, pname
                            best_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                # Load winning checkpoint across all ranks
                if rank == 0 and best_sd_cpu is not None:
                    model.load_state_dict(best_sd_cpu)
                if use_ddp:
                    for p in model.parameters():
                        dist.broadcast(p.data, src=0)

                seen_fin, seen_b_fin = eval_docs_bpb_fn(model, ctok, toks, cats_mmap, offs, seen_eval_docs, rank, world)
                swa_info = {
                    "enabled": bool(args.swa_enable),
                    "swa_snapshots": int(n_snaps),
                    "selected": best_name,
                    "live_bpb": round(bpb_live, 6),
                    "selected_bpb": round(best_bpb, 6),
                    "delta_bpb": round(best_bpb - bpb_live, 6),
                    "candidates": cand_scores,
                    "val_bytes": int(val_b),
                    "eval_s": round(time.perf_counter() - t_swa0, 2),
                }
                milestone_log.append({
                    "tag": "final_post_swa",
                    "step": int(step),
                    "tokens": int(total_tokens),
                    "seen_train_bpb": round(seen_fin, 6),
                    "unseen_val_bpb": round(best_bpb, 6),
                    "mem_gap_bpb": round(best_bpb - seen_fin, 6),
                    "seen_bytes": int(seen_b_fin),
                    "unseen_bytes": int(val_b),
                    "selected": best_name,
                })
                if args.head_temp_cal and len(val_eval_docs) > 0:
                    temp_cal_info = calibrate_head_temp_fn(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
                    tau_star = float(temp_cal_info.get("tau_star", 1.0))
                    if abs(tau_star - 1.0) > 1e-6:
                        model.lm_head.weight.data.mul_(1.0 / tau_star)
                    if rank == 0:
                        print(f"[head_temp_cal][leg{leg_idx}] {temp_cal_info}", flush=True)
                if rank == 0:
                    print(f"[swa_select][leg{leg_idx}] {swa_info}", flush=True)
                finalized_in_clock = True

            go = clock.stop()

            near_boundary = (
                step <= 4
                or (step % 8 == 0)
                or (not go)
                or should_finalize_now
                or (cur_stage_idx + 1 < len(ink_stages) and abs(t_frac_sched - cur_end_frac) < 0.03)
                or (args.max_steps == 0 and est_tot >= max(0.0, step_budget_s - 35.0))
            )
            if near_boundary:
                if rank == 0:
                    clk_elapsed = max(0.0, float(clock.total()) - leg_clock_start)
                    wall_elapsed = max(0.0, (time.perf_counter() - t_wall0) - wall_at_leg_start)
                    ctrl_t[0] = max(clk_elapsed, wall_elapsed)
                    ctrl_t[1] = 1.0 if bool(go) else 0.0
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t[0].item())
                go_all = float(ctrl_t[1].item()) > 0.5
                if step > last_sync_step and not should_finalize_now:
                    avg_dt = max(1e-3, (new_tot - last_sync_tot) / float(step - last_sync_step))
                last_sync_tot = new_tot
                last_sync_step = step
                elapsed_s = new_tot
            else:
                go_all = True
                elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

            if rank == 0 and (step == 1 or step % max(1, int(args.log_every) // 2) == 0 or finalized_in_clock or not go_all):
                tot_r0 = max(0.0, float(clock.total()) - leg_clock_start)
                stg_dt = max(1e-6, tot_r0 - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                print(
                    f"[ink][leg{leg_idx}] step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={loss_val:.4f} lr={lr_cur:.5f} prog={t_frac_sched:.3f} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                    flush=True,
                )

            stop_wall = (args.max_steps == 0 and elapsed_s >= budget_s)
            if finalized_in_clock or (not go_all) or stop_wall or (args.max_steps > 0 and step >= args.max_steps):
                stg_dt = max(1e-6, elapsed_s - stage_start_s)
                stage_log.append({
                    "stage": cur_stage_idx + 1,
                    "T": cur_T,
                    "B": cur_B,
                    "steps": stage_steps,
                    "end_s": round(elapsed_s, 2),
                    "step_s": round(stg_dt / max(1, stage_steps), 5),
                    "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                })
                break

            t_frac_next = (step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, step_budget_s))
            if cur_stage_idx + 1 < len(ink_stages) and t_frac_next >= cur_end_frac:
                ep_next, frac_next = loader.cursor_state(stage_steps * cur_ga)
                stg_dt = max(1e-6, elapsed_s - stage_start_s)
                stage_log.append({
                    "stage": cur_stage_idx + 1,
                    "T": cur_T,
                    "B": cur_B,
                    "ga": cur_ga,
                    "steps": stage_steps,
                    "end_s": round(elapsed_s, 2),
                    "step_s": round(stg_dt / max(1, stage_steps), 5),
                    "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                    "handoff": (int(ep_next), round(float(frac_next), 4)),
                })
                loader.stop()
                cur_stage_idx += 1
                cur_T, cur_B_micro, cur_ga, cur_end_frac = ink_stages[cur_stage_idx]
                cur_B = cur_B_micro * cur_ga
                stage_steps = 0
                stage_start_s = elapsed_s
                loader = StageLoaderCls(
                    toks, cats_mmap, cur_T, cur_B_micro, rank, world, leg_seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    start_ep=ep_next, start_frac=frac_next,
                    orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                    extra_pool=extra_pool, extra_prob_box=extra_prob_box,
                )
                if rank == 0:
                    print(
                        f"[ink][stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                        f"(B_micro={cur_B_micro}xga={cur_ga}) (cursor ep={ep_next}, frac={frac_next:.3f})",
                        flush=True,
                    )
    finally:
        loader.stop()
        for h_rm in hook_handles:
            h_rm.remove()
        hook_handles.clear()
        IM.uncompile_blocks()

    if use_cuda:
        torch.cuda.synchronize()
    t_train_done = max(0.0, float(clock.total()) - leg_clock_start) if rank == 0 else elapsed_s

    if not finalized_in_clock:
        model.fold_surface_rows()
        model.eval()

    leg_model_file = "model.pt" if num_legs == 1 else f"leg{leg_idx}.pt"
    mean_step_s = t_train_done / max(1, step)
    overall_tok_s = total_tokens / max(1e-6, t_train_done)
    leg_summary = {
        "leg": leg_idx,
        "arch": "inkling2",
        "name": leg_spec["name"],
        "layers": int(icfg["layers"]),
        "logical_visits": int(
            icfg["loop_start"]
            + icfg["loop_num_passes"] * (icfg["loop_end"] - icfg["loop_start"])
            + (icfg["layers"] - icfg["loop_end"])
        ),
        "hidden": int(icfg["hidden"]),
        "inter": int(icfg["inter"]),
        "seed": leg_seed,
        "steps": step,
        "total_tokens": int(total_tokens),
        "clock_s": round(t_train_done, 3),
        "mean_step_s": round(mean_step_s, 5),
        "tokens_per_s": int(round(overall_tok_s)),
        "wall_s": round(time.perf_counter() - t_wall0, 2),
        "stages": stage_log,
        "milestones": milestone_log,
        "selection": sel_stats,
        "swa": swa_info,
        "temp_cal": temp_cal_info,
        "extra": {
            "n_shards": int(extra_pool.n_shards) if extra_pool is not None else 0,
            "total_docs": int(extra_pool.total_docs) if extra_pool is not None else 0,
            "total_toks": int(extra_pool.total_toks) if extra_pool is not None else 0,
            "subsets": sorted(extra_pool.subset_keys) if extra_pool is not None else [],
        },
        "probe_counts": [int(x) for x in probe_counts.tolist()],
    }
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        if leg_idx == 0:
            ctok.save(os.path.join(args.out, "custom_tok.json"))
        torch.save(model.state_dict(), os.path.join(args.out, leg_model_file))
        print(
            f"[done][leg{leg_idx}] arch=inkling2 file={leg_model_file} L={icfg['layers']}({leg_summary['logical_visits']}v) D={icfg['hidden']} "
            f"steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s step_s={mean_step_s:.4f}s "
            f"tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s swa={swa_info} temp_cal={temp_cal_info}",
            flush=True,
        )

    del model, opt, gW_buf, gW_surf_tmp, swa_tracker, pema20, pema70
    if mtp_head is not None:
        del mtp_head
    if use_cuda:
        torch.cuda.empty_cache()
    try:
        torch._dynamo.reset()
    except Exception:
        pass
    if use_ddp:
        dist.barrier()

    return {
        "arch": "inkling2",
        "model": icfg,
        "model_path": leg_model_file,
        "weight": 1.0 / float(num_legs),
        "summary": leg_summary,
    }
