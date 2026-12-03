"""Family B (`DeepQwen3KVsconvVE`) Trainer + Distributed Cross-Family Ensemble Calibration (sr-66/exp07).

Reuses the exact retokenized `/data/train` corpus, `CopyTikTok`, `val_eval_docs` (`hold_repos`-isolated),
`StageLoader`, `ExtraDocStreamBuffer`, and `DualSurface` from `train.py`, while training Family B
(`DeepQwen3KVsconvVE`) with `ShardedMuonH + RowEq-AdamH + Partial Sphere-SWA` (`optim_muonh.py`)
and `asym_sigmoid` softcapped chunked cross-entropy.
"""

import gc
import math
import os
import time
import traceback
from collections import deque

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import lexical as LEX
import model as M
import optim_muonh as OM
import qwen3_ve as QV
from extra_stream import ExtraDocStreamBuffer, extra_mix_prob_schedule


def build_qwen3_cfg(args, ctok) -> dict:
    """Build DeepQwen3KVsconvVE config scaled cleanly for smoke tests vs 60m/6h runs."""
    if int(args.layers) <= 6 or int(args.seq_len) <= 512:
        cfg = dict(QV.CONFIG_TINY_QWEN_VE)
        cfg["vocab"] = int(ctok.vocab_size)
        cfg["bos_id"] = int(ctok.bos_id)
        cfg["eos_id"] = int(ctok.eos_id)
        cfg["seq_len"] = int(args.seq_len)
        return cfg
    if getattr(args, "qwen_preset", "deep24") == "deep16":
        cfg = dict(QV.CONFIG_DEEP16_QWEN_VE)
    else:
        cfg = dict(QV.CONFIG_DEEP24_QWEN_VE)
    cfg["vocab"] = int(ctok.vocab_size)
    cfg["bos_id"] = int(ctok.bos_id)
    cfg["eos_id"] = int(ctok.eos_id)
    cfg["seq_len"] = int(args.seq_len)
    if getattr(args, "qwen_ckpt_every", -1) >= 0:
        cfg["checkpoint_every"] = int(args.qwen_ckpt_every)
    return cfg


def _qwen_chunked_ce_backward(
    model: QV.DeepQwen3KVsconvVE,
    h: torch.Tensor,
    tgt: torch.Tensor,
    weights: torch.Tensor,
    valid: torch.Tensor,
    chunk_size: int = 2048,
    z_loss_w: float = 1e-4,
) -> torch.Tensor:
    """Constant-VRAM chunked CE backward with DualSurface head composition, asym_sigmoid softcap, and z-loss."""
    W = model.lm_head.weight
    if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
        W_eff = LEX.compose_vocab(W, model.head_surface_rows).to(h.dtype)
    else:
        W_eff = W.to(h.dtype)
    mode = model.c.get("logit_softcap", "none")

    N = h.shape[0]
    w_eff = (weights * valid.to(weights.dtype)).float()
    w_sum = w_eff.sum().clamp(min=1.0)

    h_leaf = h.detach().requires_grad_(True)
    W_leaf = W_eff.detach().requires_grad_(True)
    main_acc = h.new_zeros((), dtype=torch.float32)

    for i in range(0, N, chunk_size):
        j = min(N, i + chunk_size)
        w_c = w_eff[i:j]
        raw = F.linear(h_leaf[i:j], W_leaf).float()
        lg = QV.apply_logit_softcap(raw, mode)
        ce = F.cross_entropy(lg, tgt[i:j], reduction="none")
        chunk_main = (ce * w_c).sum() / w_sum
        if z_loss_w > 0.0:
            lse = torch.logsumexp(lg, dim=-1)
            chunk_tot = chunk_main + float(z_loss_w) * (((lse * lse) * w_c).sum() / w_sum)
        else:
            chunk_tot = chunk_main
        chunk_tot.backward()
        main_acc = main_acc + chunk_main.detach()

    gW = W_leaf.grad if W_leaf.grad is not None else torch.zeros_like(W_eff)
    gh = h_leaf.grad if h_leaf.grad is not None else torch.zeros_like(h)
    torch.autograd.backward([W_eff, h], [gW, gh])
    return main_acc


@torch.no_grad()
def eval_qwen3_tool_args_bpb(
    model: QV.DeepQwen3KVsconvVE,
    ctok,
    toks,
    cats_mmap,
    offs: np.ndarray,
    doc_ids: list,
    rank: int,
    world: int,
    device: torch.device,
):
    """Distributed 8-GPU exact `<tool_args>` BPB (`cats in {6, 7}`) at native T with stride T//2."""
    was_train = model.training
    prev_comp = QV.set_compiled_qwen_blocks(False)
    model.eval()
    try:
        pb_lens = ctok.pb_lens
        T = int(model.c["seq_len"])
        S = max(1, T // 2)
        eos_id = int(model.c["eos_id"])
        W = model.lm_head.weight
        if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
            W_eff = LEX.compose_vocab(W, model.head_surface_rows).to(torch.bfloat16)
        else:
            W_eff = W.to(torch.bfloat16)
        mode = model.c.get("logit_softcap", "none")

        nll_sum = 0.0
        byte_sum = 0.0
        for idx, d in enumerate(doc_ids):
            if (idx % world) != rank:
                continue
            slo, shi = int(offs[d, 0]), int(offs[d, 1])
            has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
            n = (shi - int(has_eos)) - slo
            if n < 2:
                continue
            lo, prev_hi = 0, 0
            while True:
                hi = min(n, lo + T)
                ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
                cats_np = np.asarray(cats_mmap[slo + lo : slo + hi], dtype=np.uint8)
                score_from = max(1, prev_hi - lo)
                arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
                if np.any(arg_mask):
                    q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                    ids_t = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
                    cu, max_len, _, _ = M.doc_boundaries_and_pos(ids_t.unsqueeze(0), eos_id=eos_id)
                    h = model.hidden(ids_t, cu, max_seqlen=max(1, max_len))
                    q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                    tgt = ids_t.index_select(0, q_ix + 1)
                    for s0 in range(0, len(q_ix), 1024):
                        qc = q_ix[s0 : s0 + 1024]
                        tc = tgt[s0 : s0 + 1024]
                        lg = QV.apply_logit_softcap(F.linear(h.index_select(0, qc), W_eff).float(), mode)
                        nll_sum += float(F.cross_entropy(lg, tc, reduction="sum").item())
                    byte_sum += float(pb_lens[ids_np[q_pos_np + 1]].sum())
                if hi >= n:
                    break
                prev_hi = hi
                lo += S

        t_vec = torch.tensor([nll_sum, byte_sum], device=device, dtype=torch.float64)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
        tot_nll, tot_bytes = float(t_vec[0].item()), float(t_vec[1].item())
        if tot_bytes <= 0.0:
            return 99.0, 0
        bpb = tot_nll / (tot_bytes * math.log(2.0))
        return bpb, int(round(tot_bytes))
    finally:
        QV.set_compiled_qwen_blocks(prev_comp)
        if was_train:
            model.train()


def _grad_reduce_all(model: torch.nn.Module, world: int):
    """Synchronize all non-None gradients across DDP ranks (strict None-grad guard)."""
    if world <= 1 or not dist.is_initialized():
        return
    inv_w = 1.0 / float(world)
    works = []
    for p in model.parameters():
        if p.grad is not None:
            p.grad.mul_(inv_w)
            works.append(dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, async_op=True))
    for w in works:
        w.wait()


def _clip_grad_norm_safe(params, max_norm: float) -> float:
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0
    total_sq = torch.zeros((), device=grads[0].device, dtype=torch.float32)
    for g in grads:
        total_sq = total_sq + g.float().pow(2).sum()
    norm = float(total_sq.sqrt().item())
    if max_norm > 0.0 and norm > max_norm:
        scale = max_norm / (norm + 1e-8)
        for g in grads:
            g.mul_(scale)
    return norm


def _make_token_weights(cats_u8: torch.Tensor, valid: torch.Tensor, args) -> torch.Tensor:
    """Match exp07's focal category weighting (tool_args upweighted, reply/think balanced)."""
    w = torch.ones_like(cats_u8, dtype=torch.float32)
    w_args = float(getattr(args, "w_args", 1.5))
    w_name = float(getattr(args, "w_name", 1.2))
    w_think = float(getattr(args, "w_think", 1.0))
    w_reply = float(getattr(args, "w_reply", 1.0))
    w = torch.where(cats_u8 == 2, w.new_full((), w_args), w)
    w = torch.where(cats_u8 == 3, w.new_full((), w_name), w)
    w = torch.where(cats_u8 == 1, w.new_full((), w_think), w)
    w = torch.where(cats_u8 == 4, w.new_full((), w_reply), w)
    return w * valid.to(torch.float32)


def train_qwen3_member(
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
    """Train Family B (`DeepQwen3KVsconvVE`) end-to-end on all 8 GPUs and save folded checkpoint."""
    use_ddp = world > 1 and dist.is_initialized()
    seed = int(args.seed) + 1009 * (member_idx + 1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    qcfg = build_qwen3_cfg(args, ctok)
    model = QV.DeepQwen3KVsconvVE(qcfg).to(device)
    model.init_weights(seed)
    if bool(args.use_in_surface) and surf_rows_all is not None:
        model.surface_rows = surf_rows_all.to(device=device, dtype=torch.long).clone()
        LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
    if bool(args.use_surf_head) and surf_rows_all is not None:
        model.head_surface_rows = surf_rows_all.to(device=device, dtype=torch.long).clone()
        LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)
    # Broadcast initial weights from rank 0 for bit-exact DDP parity
    if use_ddp:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        for b in model.buffers():
            dist.broadcast(b.data, src=0)

    p_counts = model.param_counts()
    if rank == 0:
        print(
            f"[member {member_idx} qwen3] layers={qcfg['layers']} D={qcfg['hidden']} I={qcfg['inter']} "
            f"params={p_counts['total_params']/1e6:.1f}M ve={p_counts['ve_params']/1e6:.1f}M "
            f"budget={member_budget_s:.1f}s max_steps={member_max_steps} extra={extra_dirs}",
            flush=True,
        )

    peak_muon_lr = float(getattr(args, "qwen_muon_lr", 0.015))
    peak_adam_lr = float(getattr(args, "qwen_adam_lr", 0.0022))
    opt = OM.ShardedMuonH(
        model,
        head_row_eq=float(getattr(args, "head_row_eq", 0.35)),
        rank=rank,
        world=world,
    )

    if args.compile and device.type == "cuda" and int(qcfg.get("checkpoint_every", 0)) == 0:
        QV.compile_qwen_blocks()

    # Optional per-rank zero-idle ExtraDocStreamBuffer (hold_repos isolated!)
    t_frac_box = [0.0]
    extra_base_p = float(getattr(args, "extra_mix_prob", 0.0))
    extra_r0 = float(getattr(args, "extra_ramp_start", 0.52))
    extra_r1 = float(getattr(args, "extra_ramp_end", 0.70))
    extra_buf = None
    if extra_dirs and extra_base_p > 0.0:
        extra_buf = ExtraDocStreamBuffer(
            data_root=os.path.join(args.data, "train"),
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
    cur_T, cur_B, cur_end_frac = stages[0]
    base_bt = float(max(1, cur_T * cur_B))
    loader = stage_loader_cls(
        toks, cats_mmap, cur_T, cur_B, rank, world, seed + 500,
        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
        start_ep=0, start_frac=0.0,
        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
        extra_buf=extra_buf, extra_prob_fn=extra_prob_fn,
    )

    finalize_reserve = min(90.0, max(15.0, 0.03 * member_budget_s)) if member_max_steps == 0 else 0.0
    step_budget_s = max(10.0, member_budget_s - finalize_reserve)
    t0 = time.perf_counter()
    ctrl_t = torch.zeros(1, device=device, dtype=torch.float64)

    swa_avg = {}
    swa_count = 0
    swa_start = float(getattr(args, "swa_start", 0.78))
    swa_every = max(1, int(getattr(args, "swa_every", 10)))
    step = 0
    stage_steps = 0
    total_tokens = 0
    stage_start_s = 0.0
    elapsed_s = 0.0
    last_sync_s = 0.0
    last_sync_step = 0
    avg_dt = 1.0
    extra_stopped = False
    stage_log = []

    try:
        model.train()
        while True:
            step += 1
            stage_steps += 1
            t_frac = (
                (step - 1) / float(max(1, member_max_steps))
                if member_max_steps > 0
                else min(1.0, elapsed_s / max(1.0, step_budget_s))
            )
            t_frac_box[0] = t_frac
            if extra_buf is not None and (not extra_stopped) and t_frac >= extra_r1:
                extra_buf.stop()
                extra_stopped = True

            # WSD LR schedule: 3% warmup, constant plateau to 72%, cosine decay to 0.05x
            warm = 0.03
            cd_start = 0.72
            if t_frac < warm:
                lr_scale = max(0.05, t_frac / max(1e-6, warm))
            elif t_frac < cd_start:
                lr_scale = 1.0
            else:
                p_cd = min(1.0, (t_frac - cd_start) / max(1e-6, 1.0 - cd_start))
                lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p_cd))

            batch_mult = float(cur_T * cur_B) / base_bt
            lr_m = peak_muon_lr * lr_scale * math.sqrt(max(0.5, batch_mult))
            lr_a = peak_adam_lr * lr_scale * math.sqrt(max(0.5, batch_mult))

            batch = loader.next(device)
            ids_flat, cu, max_len, _pos, _dk, tgt_flat, cat_tgt_flat, valid_flat = batch
            w_lut_cur = w_lut_fn(t_frac)
            weights = w_lut_cur.index_select(0, cat_tgt_flat.long()) * valid_flat.to(torch.float32)

            if clock_mod is not None:
                clock_mod.start()
            model.zero_grad(set_to_none=True)
            h = model.hidden(ids_flat, cu, max_seqlen=max(1, int(max_len)))
            main_loss = _qwen_chunked_ce_backward(
                model, h, tgt_flat, weights, valid_flat,
                chunk_size=2048 if device.type == "cuda" else 512,
                z_loss_w=1e-4,
            )
            _grad_reduce_all(model, world)
            st = opt.step(lr_m, lr_a)
            go_clock = True if clock_mod is None else bool(clock_mod.stop())
            gnorm = float(st.get("gnorm_muon", 0.0))

            total_tokens += int(cur_B * cur_T)

            if args.swa_enable and t_frac >= swa_start and (step % swa_every == 0):
                swa_count += 1
                inv_c = 1.0 / float(swa_count)
                for k, v in model.state_dict().items():
                    if not v.is_floating_point():
                        continue
                    v_cpu = v.detach().float().cpu()
                    if swa_count == 1:
                        swa_avg[k] = v_cpu.clone()
                    else:
                        swa_avg[k].lerp_(v_cpu, inv_c)

            near_bd = (
                (not go_clock)
                or (step <= 4)
                or (step % 8 == 0)
                or (member_max_steps > 0 and step >= member_max_steps)
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac - cur_end_frac) < 0.025)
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
                    f"[m{member_idx} qwen3] step={step:4d} stg={cur_stage_idx+1}({cur_T}x{cur_B}) "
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
                dt_s = max(1e-6, elapsed_s - stage_start_s)
                stage_log.append({"stage": cur_stage_idx + 1, "T": cur_T, "B": cur_B, "steps": stage_steps, "end_s": round(elapsed_s, 2)})
                break

            t_frac_next = (
                step / float(max(1, member_max_steps))
                if member_max_steps > 0
                else elapsed_s / max(1.0, step_budget_s)
            )
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                ep_next, frac_next = loader.cursor_state(stage_steps)
                stage_log.append({"stage": cur_stage_idx + 1, "T": cur_T, "B": cur_B, "steps": stage_steps, "end_s": round(elapsed_s, 2)})
                loader.stop()
                cur_stage_idx += 1
                cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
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

        # Partial Sphere-SWA selection on held-out val_eval_docs (all ranks participate!)
        bpb_live, val_bytes = eval_qwen3_tool_args_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, device)
        best_alpha = 0.0
        best_bpb = bpb_live
        cand_scores = {"0.0": round(bpb_live, 6)}
        if args.swa_enable and swa_count >= 2 and len(swa_avg) > 0 and val_bytes > 0:
            cur_sd = model.state_dict()
            live_sd = {k: (v.detach().float().cpu().clone() if v.is_floating_point() else v.detach().cpu().clone()) for k, v in cur_sd.items()}
            dtypes_map = {k: v.dtype for k, v in cur_sd.items()}
            for a_try in (0.5, 0.75, 1.0):
                blend = {}
                for k, v_live in live_sd.items():
                    if k not in swa_avg:
                        blend[k] = v_live.to(device=device, dtype=dtypes_map[k])
                        continue
                    v_avg = swa_avg[k]
                    if v_live.ndim >= 2:
                        # Sphere-preserving SWA for 2D/3D weights
                        n_live = v_live.norm().clamp(min=1e-8)
                        v_b = (1.0 - a_try) * v_live + a_try * v_avg
                        v_b = v_b * (n_live / v_b.norm().clamp(min=1e-8))
                        blend[k] = v_b.to(device=device, dtype=dtypes_map[k])
                    else:
                        blend[k] = ((1.0 - a_try) * v_live + a_try * v_avg).to(device=device, dtype=dtypes_map[k])
                model.load_state_dict(blend)
                bpb_a, _ = eval_qwen3_tool_args_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, device)
                cand_scores[str(a_try)] = round(bpb_a, 6)
                if bpb_a < best_bpb - 1e-5:
                    best_bpb = bpb_a
                    best_alpha = float(a_try)
            # Restore winning blend
            if best_alpha == 0.0:
                model.load_state_dict({k: v.to(device=device, dtype=dtypes_map[k]) for k, v in live_sd.items()})
            else:
                blend = {}
                for k, v_live in live_sd.items():
                    if k not in swa_avg:
                        blend[k] = v_live.to(device=device, dtype=dtypes_map[k])
                        continue
                    v_avg = swa_avg[k]
                    if v_live.ndim >= 2:
                        n_live = v_live.norm().clamp(min=1e-8)
                        v_b = (1.0 - best_alpha) * v_live + best_alpha * v_avg
                        v_b = v_b * (n_live / v_b.norm().clamp(min=1e-8))
                        blend[k] = v_b.to(device=device, dtype=dtypes_map[k])
                    else:
                        blend[k] = ((1.0 - best_alpha) * v_live + best_alpha * v_avg).to(device=device, dtype=dtypes_map[k])
                model.load_state_dict(blend)
            del live_sd
        swa_avg.clear()

        # Bit-exact compile-away DualSurface fold into standard weights (0.000s eval overhead)
        if model.surface_rows is not None and model.surface_rows.numel() > 0:
            LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
            model.surface_rows = None
        if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
            LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
            model.head_surface_rows = None

        if rank == 0:
            torch.save(model.state_dict(), ckpt_out_path)
            print(
                f"[m{member_idx} qwen3 done] steps={step} toks={total_tokens/1e9:.3f}B wall={time.perf_counter()-t0:.1f}s "
                f"val_bpb={best_bpb:.5f} swa_alpha={best_alpha}(snaps={swa_count}) cands={cand_scores} extra={extra_stats}",
                flush=True,
            )

        summary = {
            "arch": "qwen3_kvsconv_ve",
            "steps": int(step),
            "total_tokens": int(total_tokens),
            "wall_s": round(time.perf_counter() - t0, 2),
            "val_bpb": round(best_bpb, 6),
            "swa_alpha": float(best_alpha),
            "swa_snapshots": int(swa_count),
            "swa_candidates": cand_scores,
            "stages": stage_log,
            "extra": extra_stats,
        }
        return qcfg, summary
    finally:
        if loader is not None:
            loader.stop()
        if extra_buf is not None:
            extra_buf.stop()
        QV.reset_compiled_qwen_blocks()
        del model, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


@torch.no_grad()
def calibrate_ensemble_on_val(
    *,
    out_dir: str,
    member_specs: list,
    ctok,
    toks,
    cats_mmap,
    offs: np.ndarray,
    val_eval_docs: list,
    rank: int,
    world: int,
    device: torch.device,
):
    """Distributed 8-GPU exact `(w_k, T_k)` calibration on `val_eval_docs` (`hold_repos`-isolated).

    Supports general K >= 2 (K=2 and K=3): runs ONE forward pass per member per validation doc,
    caches target-token log-probs across a 5-point temperature grid, evaluates all simplex weights
    in vectorized GPU logsumexp, and reduces the exact `[nW, nT^K]` fit/verify NLL grids across
    all ranks via a single `dist.all_reduce` (50/50 OOS-gated, zero rank-0 collective hang risk).
    """
    K = len(member_specs)
    if K < 2 or len(val_eval_docs) == 0:
        return [1.0 / max(1, K)] * K, [1.0] * K, {"calibrated": False}

    import itertools

    t0 = time.perf_counter()
    prev_qwen_comp = QV.set_compiled_qwen_blocks(False)
    temps_grid = (0.90, 0.95, 1.00, 1.05, 1.10)
    nT = len(temps_grid)
    t1_i = temps_grid.index(1.00)

    if K == 2:
        w0_vals = (0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80)
        w_grid = [(w0, round(1.0 - w0, 6)) for w0 in w0_vals]
        eq_wi = w0_vals.index(0.50)
    elif K == 3:
        w_grid = [(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)]
        eq_wi = 0
        vals = (10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60)
        for a in vals:
            for b in vals:
                c = 100 - a - b
                if 10 <= c <= 60:
                    w_grid.append((a / 100.0, b / 100.0, c / 100.0))
    else:
        w_grid = [tuple(1.0 / K for _ in range(K))]
        eq_wi = 0

    nW = len(w_grid)
    t_combos = list(itertools.product(range(nT), repeat=K))
    nTC = len(t_combos)
    eq_tc_i = t_combos.index(tuple([t1_i] * K))
    log_w_t = torch.tensor(
        [[math.log(max(1e-9, float(x))) for x in ws] for ws in w_grid],
        device=device,
        dtype=torch.float32,
    )  # [nW, K]
    pb_lens = ctok.pb_lens

    try:
        # Load members simultaneously (K x ~500M BF16 = ~1-3 GB VRAM total)
        loaded = []
        for spec in member_specs:
            loaded.append(M._load_single_member(spec["model"], os.path.join(out_dir, spec["checkpoint"]), ctok, device))

        # 50/50 OOS-gated fit/verify calibration:
        # Split val_eval_docs by parity (even -> fit, odd -> verify) so temperature/weight
        # selection is accepted ONLY if it improves disjoint out-of-sample verify BPB by >= 1e-4.
        nll_fit = torch.zeros((nW, nTC), device=device, dtype=torch.float64)
        nll_ver = torch.zeros((nW, nTC), device=device, dtype=torch.float64)
        indiv_nll = torch.zeros((K, nT), device=device, dtype=torch.float64)
        byte_fit_ver = torch.zeros((2,), device=device, dtype=torch.float64)
        use_oos_split = (len(val_eval_docs) >= 4)

        ctx = min(int(m.context) for m in loaded)
        S = max(1, ctx // 2)
        eos_id = int(ctok.eos_id)
        for idx, d in enumerate(val_eval_docs):
            if (idx % world) != rank:
                continue
            is_ver = use_oos_split and ((idx & 1) == 1)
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
                    q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                    q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                    ids_t = torch.from_numpy(arr).to(device=device, dtype=torch.long).unsqueeze(0)
                    y_sel = ids_t[0].index_select(0, q_ix + 1)
                    b_cnt = float(pb_lens[arr[q_pos_np + 1]].sum())
                    byte_fit_ver[1 if is_ver else 0] += b_cnt

                    member_lps = []
                    for k_i, m in enumerate(loaded):
                        lg_full = m.logits(ids_t)[0].index_select(0, q_ix).float()
                        lps_k = torch.empty((nT, y_sel.shape[0]), device=device, dtype=torch.float32)
                        for ti, temp in enumerate(temps_grid):
                            lg_t = lg_full if abs(temp - 1.0) < 1e-5 else (lg_full / temp)
                            lp_t = F.log_softmax(lg_t, dim=-1).gather(1, y_sel.unsqueeze(1)).squeeze(1)
                            lps_k[ti] = lp_t
                            indiv_nll[k_i, ti] += float((-lp_t.sum()).item())
                        member_lps.append(lps_k)
                        del lg_full

                    tgt_grid = nll_ver if is_ver else nll_fit
                    # Vectorized across all nW simplex weights per temperature tuple: [nW, K, N] -> [nW]
                    lw_u = log_w_t.unsqueeze(-1)  # [nW, K, 1]
                    for tc_i, t_idx_tuple in enumerate(t_combos):
                        lp_stack = torch.stack([member_lps[k_i][t_idx_tuple[k_i]] for k_i in range(K)], dim=0)  # [K, N]
                        mix = torch.logsumexp(lp_stack.unsqueeze(0) + lw_u, dim=1)  # [nW, N]
                        tgt_grid[:, tc_i] += (-mix.sum(dim=1)).to(torch.float64)
                if hi >= n:
                    break
                prev_hi = hi
                lo += S

        if world > 1 and dist.is_initialized():
            dist.all_reduce(nll_fit, op=dist.ReduceOp.SUM)
            dist.all_reduce(nll_ver, op=dist.ReduceOp.SUM)
            dist.all_reduce(indiv_nll, op=dist.ReduceOp.SUM)
            dist.all_reduce(byte_fit_ver, op=dist.ReduceOp.SUM)

        b_fit = float(byte_fit_ver[0].item())
        b_ver = float(byte_fit_ver[1].item())
        tot_b = max(1.0, b_fit + b_ver)
        ln2 = math.log(2.0)
        nll_tot = nll_fit + nll_ver
        bpb_tot_grid = (nll_tot / (tot_b * ln2)).cpu().numpy()

        eq_bpb = float(bpb_tot_grid[eq_wi, eq_tc_i])
        indiv_bpbs = [float((indiv_nll[k_i, t1_i] / (tot_b * ln2)).item()) for k_i in range(K)]

        if use_oos_split and b_fit > 0.0 and b_ver > 0.0:
            bpb_fit_grid = (nll_fit / (b_fit * ln2)).cpu().numpy()
            bpb_ver_grid = (nll_ver / (b_ver * ln2)).cpu().numpy()
            fit_flat = int(np.argmin(bpb_fit_grid))
            fi, ftc = np.unravel_index(fit_flat, bpb_fit_grid.shape)
            ver_eq_bpb = float(bpb_ver_grid[eq_wi, eq_tc_i])
            ver_cal_bpb = float(bpb_ver_grid[fi, ftc])
            oos_gain = ver_eq_bpb - ver_cal_bpb
            accepted = (oos_gain >= 1e-4)
            cand_w = [float(x) for x in w_grid[fi]]
            cand_t = [float(temps_grid[ti]) for ti in t_combos[ftc]]
            if accepted:
                w_best = cand_w
                T_best = cand_t
                ens_bpb = float(bpb_tot_grid[fi, ftc])
            else:
                w_best = [float(x) for x in w_grid[eq_wi]]
                T_best = [1.0] * K
                ens_bpb = eq_bpb
            oos_info = {
                "oos_gated": True,
                "accepted": bool(accepted),
                "fit_bytes": int(round(b_fit)),
                "ver_bytes": int(round(b_ver)),
                "ver_eq_bpb": round(ver_eq_bpb, 6),
                "ver_cal_bpb": round(ver_cal_bpb, 6),
                "oos_gain_bpb": round(oos_gain, 6),
                "cand_weights": [round(x, 4) for x in cand_w],
                "cand_temps": cand_t,
            }
        else:
            best_flat = int(np.argmin(bpb_tot_grid))
            bi, btc = np.unravel_index(best_flat, bpb_tot_grid.shape)
            w_best = [float(x) for x in w_grid[bi]]
            T_best = [float(temps_grid[ti]) for ti in t_combos[btc]]
            ens_bpb = float(bpb_tot_grid[bi, btc])
            oos_info = {"oos_gated": False, "accepted": True}

        # Stage 2: 50/50 OOS-gated Hybrid Linear + Product-of-Experts (`beta_geo in [0, 1]`)
        # Evaluates exact normalized `lp_geo = log_softmax(sum_k w_k lp_k, dim=-1)` at `(w_best, T_best)`.
        # Accepts `beta_geo > 0` ONLY if it improves BOTH fit and disjoint verify folds (`>= 1e-4` BPB).
        beta_grid = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0)
        nB = len(beta_grid)
        best_beta_geo = 0.0
        lin_ens_bpb = ens_bpb
        w_sum_b = max(1e-12, sum(max(0.0, x) for x in w_best))
        w_norm_b = [max(0.0, x) / w_sum_b for x in w_best]
        n_active_b = sum(1 for x in w_norm_b if x > 1e-7)
        if n_active_b >= 2:
            beta_fit = torch.zeros((nB,), device=device, dtype=torch.float64)
            beta_ver = torch.zeros((nB,), device=device, dtype=torch.float64)
            for idx, d in enumerate(val_eval_docs):
                if (idx % world) != rank:
                    continue
                is_ver = use_oos_split and ((idx & 1) == 1)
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
                        q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                        q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                        ids_t = torch.from_numpy(arr).to(device=device, dtype=torch.long).unsqueeze(0)
                        y_sel = ids_t[0].index_select(0, q_ix + 1)
                        acc_lin = None
                        acc_geo = None
                        for m, wk, tk in zip(loaded, w_norm_b, T_best):
                            if wk <= 1e-7:
                                continue
                            lg_sel = m.logits(ids_t)[0].index_select(0, q_ix).float()
                            if abs(tk - 1.0) > 1e-5:
                                lg_sel.div_(tk)
                            lp_raw = F.log_softmax(lg_sel, dim=-1)
                            del lg_sel
                            lp_w = lp_raw + math.log(wk)
                            acc_lin = lp_w if acc_lin is None else torch.logaddexp(acc_lin, lp_w)
                            lp_g = lp_raw.mul_(wk)
                            acc_geo = lp_g if acc_geo is None else acc_geo.add_(lp_g)
                        lp_geo_full = F.log_softmax(acc_geo, dim=-1)
                        del acc_geo
                        lin_t = acc_lin.gather(1, y_sel.unsqueeze(1)).squeeze(1)
                        geo_t = lp_geo_full.gather(1, y_sel.unsqueeze(1)).squeeze(1)
                        del acc_lin, lp_geo_full
                        tgt_b = beta_ver if is_ver else beta_fit
                        for bi_g, bg in enumerate(beta_grid):
                            if bg <= 1e-7:
                                lp_mix = lin_t
                            elif bg >= 1.0 - 1e-7:
                                lp_mix = geo_t
                            else:
                                lp_mix = torch.logaddexp(lin_t + math.log(1.0 - bg), geo_t + math.log(bg))
                            tgt_b[bi_g] += float((-lp_mix.sum()).item())
                    if hi >= n:
                        break
                    prev_hi = hi
                    lo += S
            if world > 1 and dist.is_initialized():
                dist.all_reduce(beta_fit, op=dist.ReduceOp.SUM)
                dist.all_reduce(beta_ver, op=dist.ReduceOp.SUM)
            beta_tot = beta_fit + beta_ver
            bpb_beta_tot = (beta_tot / (tot_b * ln2)).cpu().numpy()
            if use_oos_split and b_fit > 0.0 and b_ver > 0.0:
                bpb_beta_fit = (beta_fit / (b_fit * ln2)).cpu().numpy()
                bpb_beta_ver = (beta_ver / (b_ver * ln2)).cpu().numpy()
                bf_i = int(np.argmin(bpb_beta_fit))
                fit_gain_b = float(bpb_beta_fit[0] - bpb_beta_fit[bf_i])
                ver_gain_b = float(bpb_beta_ver[0] - bpb_beta_ver[bf_i])
                if bf_i > 0 and fit_gain_b >= 5e-5 and ver_gain_b >= 5e-5:
                    best_beta_geo = float(beta_grid[bf_i])
                    ens_bpb = float(bpb_beta_tot[bf_i])
                oos_info["beta_cand"] = float(beta_grid[bf_i])
                oos_info["beta_fit_gain"] = round(fit_gain_b, 6)
                oos_info["beta_ver_gain"] = round(ver_gain_b, 6)
            else:
                bf_i = int(np.argmin(bpb_beta_tot))
                if bf_i > 0 and float(bpb_beta_tot[0] - bpb_beta_tot[bf_i]) >= 1e-4:
                    best_beta_geo = float(beta_grid[bf_i])
                    ens_bpb = float(bpb_beta_tot[bf_i])

        del loaded

        info = {
            "calibrated": True,
            "K": K,
            "val_bytes": int(round(tot_b)),
            "member_bpbs_T1": [round(x, 6) for x in indiv_bpbs],
            "m0_bpb_T1": round(indiv_bpbs[0], 6),
            "m1_bpb_T1": round(indiv_bpbs[1], 6),
            "ens_eq_T1_bpb": round(eq_bpb, 6),
            "ens_lin_bpb": round(lin_ens_bpb, 6),
            "ens_cal_bpb": round(ens_bpb, 6),
            "gain_vs_best_single": round(min(indiv_bpbs) - ens_bpb, 6),
            "weights": [round(x, 4) for x in w_best],
            "temps": T_best,
            "beta_geo": round(best_beta_geo, 4),
            "cal_s": round(time.perf_counter() - t0, 2),
            **oos_info,
        }
        if rank == 0:
            print(f"[ens_calibrate] {info}", flush=True)
        return w_best, T_best, info
    except Exception:
        if rank == 0:
            traceback.print_exc()
        return [1.0 / K] * K, [1.0] * K, {"calibrated": False, "error": "fallback_equal"}
    finally:
        QV.set_compiled_qwen_blocks(prev_qwen_comp)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
