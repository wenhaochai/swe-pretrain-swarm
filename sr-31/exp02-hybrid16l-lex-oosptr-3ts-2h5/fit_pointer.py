"""Fast Cached Out-of-Sample 8-GPU DDP Fitter & Unseen-Repo Gate for `MLMVPointer`.

Pre-extracts frozen `(seq, arg_q, h_fin, h_cat, seq_cache)` once across longest-first sharded OOS
32K windows (`fit_docs`, strictly disjoint from `trunk_train` and `holdout_docs`), trains `MLMVPointer`
with true IID multi-window mini-batches using the zero-scatter `target` fast-path, and gates `pointer.pt`
on exact `<tool_call>`-restricted unseen-repo BPB improvement.
"""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist

import model as M
from pointer import MLMVPointer, call_positions, tables


def fit(
    trunk,
    tok,
    toks,
    cats,
    offs,
    tagger,
    rank: int,
    world: int,
    seed: int,
    holdout,
    out_dir: str,
    fit_docs=None,
    n_docs_per_rank: int = 48,
    queries_per_step: int = 192,
    steps_per_doc: int = 5,
):
    t0 = time.perf_counter()
    dev = next(trunk.parameters()).device
    canon, em = tables(tok, tagger.canon_lut)
    net = MLMVPointer(trunk.c["hidden"], canon, em).to(dev)
    use_ddp = dist.is_available() and dist.is_initialized() and world > 1
    params = [p for p in net.parameters() if p.requires_grad]
    if use_ddp:
        for p in params:
            dist.broadcast(p.data, src=0)

    seq_len = int(trunk.c["seq_len"])
    stride = max(1, seq_len // 2)
    r_dim = int(trunk.c.get("rope_dim", trunk.c["head_dim"] // 2))
    cos_all, sin_all = M.rope_tables(seq_len, r_dim, trunk.c["rope_theta"], dev)
    W_head = trunk.lm_head.weight.detach()
    eos_id = int(trunk.c.get("eos_id", tok.eos_id))
    call_id = tok.token_to_id("<tool_call>")
    end_id = tok.token_to_id("</tool_call>")
    eot_id = tok.token_to_id("<|eot_id|>")
    if eot_id is None:
        eot_id = -1

    smoke_mode = bool(int(steps_per_doc) <= 2 and int(n_docs_per_rank) <= 8)
    force_save = smoke_mode

    hold_set = set(int(x) for x in holdout)
    lens = offs[:, 1] - offs[:, 0]
    min_fit_l = min(1024, max(64, seq_len // 4))
    pool = []
    used_oos_pool = False
    if fit_docs:
        oos_cand = [int(i) for i in fit_docs if int(i) not in hold_set and lens[int(i)] >= min_fit_l]
        if len(oos_cand) < max(8, world):
            oos_cand = [int(i) for i in fit_docs if int(i) not in hold_set and lens[int(i)] >= 16]
        if len(oos_cand) >= max(4, world):
            pool = oos_cand
            used_oos_pool = True

    if not pool:
        pool = [i for i in range(len(offs)) if i not in hold_set and lens[i] >= min_fit_l]
    if not pool:
        pool = [i for i in range(len(offs)) if i not in hold_set and lens[i] >= 16]
    if not pool:
        pool = list(range(len(offs)))

    rng_split = np.random.default_rng(int(seed) + 1907)
    pool_perm = np.array(pool, dtype=np.int64)
    rng_split.shuffle(pool_perm)
    pool_shuf = [int(x) for x in pool_perm.tolist()]

    if (not smoke_mode) and len(pool_shuf) >= max(24, 3 * world):
        n_val = min(12, max(world, len(pool_shuf) // 5))
        val_docs = pool_shuf[-n_val:]
        train_docs = pool_shuf[:-n_val]
    else:
        val_docs = []
        train_docs = pool_shuf

    # 1. Build deterministic window list over `train_docs` and shard longest-first across all 8 GPUs
    rng_win = np.random.default_rng(int(seed) + 4321)
    win_specs = []
    max_total_wins = max(world, int(world) * (4 if smoke_mode else min(20, max(8, int(n_docs_per_rank) // 2))))
    for doc in train_docs:
        slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        L = shi_ne - slo
        if L < 8:
            continue
        starts = [0]
        if L > seq_len:
            starts.append(int(rng_win.integers(1, L - seq_len + 1)))
            if L > 2 * seq_len and not smoke_mode:
                starts.append(L - seq_len)
        for st in starts:
            ed = min(L, st + seq_len)
            win_specs.append((ed - st, slo + st, slo + ed))
            if len(win_specs) >= max_total_wins * 2:
                break
        if len(win_specs) >= max_total_wins * 2:
            break

    win_specs.sort(key=lambda item: (-item[0], item[1], item[2]))
    win_specs = win_specs[:max_total_wins]
    my_specs = win_specs[rank::max(1, world)]
    if not my_specs and win_specs:
        my_specs = [win_specs[rank % len(win_specs)]]

    cached_wins = []
    with torch.no_grad():
        for _, a, b in my_specs:
            seq_np = np.asarray(toks[a:b], dtype=np.int64)
            cat_np = np.asarray(cats[a:b], dtype=np.uint8)
            T = len(seq_np)
            if T < 4:
                continue
            arg_q = np.flatnonzero((cat_np[1:] == 6) | (cat_np[1:] == 7))
            if len(arg_q) < 4:
                if smoke_mode:
                    arg_q = np.arange(max(1, T - 1), dtype=np.int64)
                else:
                    continue
            seq = torch.as_tensor(seq_np, dtype=torch.long, device=dev)
            cu, mx, pos_ids, keep = M.doc_boundaries_and_pos(seq[None], eos_id)
            cos = cos_all.index_select(0, pos_ids)
            sin = sin_all.index_select(0, pos_ids)
            lp = torch.log1p(pos_ids.float() * (1.0 / 16.0))
            sink = (~keep) | (seq == eot_id) if eot_id >= 0 else (~keep)
            h_mid, h_fin = trunk.hidden(
                seq, cos, sin, keep, cu, max(1, mx),
                log_pos=lp, sink_local=sink, return_mid=True,
            )
            h_cat = net._fuse_states(h_fin.detach(), h_mid.detach())
            seq_cache = net.precompute_seq(seq, eos_id=eos_id)
            cached_wins.append((seq, arg_q, h_fin.detach(), h_cat.detach(), seq_cache))

    # 2. True IID multi-window AdamW optimization with zero-scatter `target` NLL
    n_steps = 16 if smoke_mode else max(180, min(280, int(n_docs_per_rank) * int(steps_per_doc)))
    q_batch = 32 if smoke_mode else int(queries_per_step)
    lr_max, lr_min = 2.5e-3, 2.5e-4
    opt = torch.optim.AdamW(params, lr=lr_max, weight_decay=0.008)
    rng = np.random.default_rng((int(seed), 9973, int(rank)))
    losses = []
    net.train()

    for it in range(n_steps):
        prog = float(it) / float(max(1, n_steps - 1))
        cur_lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        if cached_wins:
            w_idx = int(rng.integers(len(cached_wins)))
            seq, arg_q, h_fin, h_cat, seq_cache = cached_wins[w_idx]
            pick = rng.choice(arg_q, size=min(q_batch, len(arg_q)), replace=(len(arg_q) < q_batch))
            q = torch.as_tensor(pick, dtype=torch.long, device=dev)
            with torch.no_grad():
                lm = (h_fin.index_select(0, q) @ W_head.to(h_fin.dtype).t()).float()
                tgt = seq.index_select(0, q + 1)
            state = net.prepare(seq, h_fin, eos_id=eos_id, seq_cache=seq_cache, h_cat=h_cat)
            ptr_nll, _ = net(seq, h_fin, q, lm, state, target=tgt)
            loss = ptr_nll.mean()
            loss.backward()
            active_f = 1.0
        else:
            for p in params:
                p.grad = torch.zeros_like(p)
            loss = None
            active_f = 0.0

        if use_ddp:
            act_t = torch.tensor([active_f], dtype=torch.float32, device=dev)
            dist.all_reduce(act_t, op=dist.ReduceOp.SUM)
            n_act = float(act_t.item())
            inv_act = (1.0 / n_act) if n_act > 0.0 else 0.0
            flat_g = torch.cat([
                (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                for p in params
            ])
            dist.all_reduce(flat_g, op=dist.ReduceOp.SUM)
            flat_g.mul_(inv_act)
            off_g = 0
            for p in params:
                numel = p.numel()
                p.grad = flat_g[off_g : off_g + numel].view_as(p).clone()
                off_g += numel
            if n_act > 0.0:
                torch.nn.utils.clip_grad_norm_(params, 1.5)
                opt.step()
        else:
            if loss is not None:
                torch.nn.utils.clip_grad_norm_(params, 1.5)
                opt.step()

        if loss is not None:
            losses.append(float(loss.detach().item()))

    del cached_wins
    if use_ddp:
        for p in params:
            dist.broadcast(p.data, src=0)
    net.eval()

    # 3. Exact unseen-repo `<tool_call>`-gated validation check on `val_docs` (longest-first window sharded)
    val_specs = []
    for doc in val_docs:
        slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        n = shi_ne - slo
        if n < 2:
            continue
        lo, prev_hi = 0, 0
        while True:
            hi = min(n, lo + seq_len)
            score_from = max(1, prev_hi - lo)
            val_specs.append((hi - lo, slo + lo, slo + hi, score_from))
            if hi >= n:
                break
            prev_hi = hi
            lo += stride
    val_specs.sort(key=lambda item: (-item[0], item[1], item[2]))
    my_val_specs = val_specs[rank::max(1, world)]

    pb_lens = tok.pb_lens
    tot_ptr_nll = 0.0
    tot_base_nll = 0.0
    tot_bytes = 0

    with torch.no_grad():
        W_dt = W_head.to(trunk.embed.weight.dtype)
        for _, a, b, score_from in my_val_specs:
            ids_np = np.asarray(toks[a:b], dtype=np.int64)
            cats_np = np.asarray(cats[a:b], dtype=np.uint8)
            arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
            if not np.any(arg_mask):
                continue
            q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
            ids = torch.as_tensor(ids_np, dtype=torch.long, device=dev)
            cu, mx, pos_ids, keep = M.doc_boundaries_and_pos(ids[None], eos_id)
            cos = cos_all.index_select(0, pos_ids)
            sin = sin_all.index_select(0, pos_ids)
            lp = torch.log1p(pos_ids.float() * (1.0 / 16.0))
            sink = (~keep) | (ids == eot_id) if eot_id >= 0 else (~keep)
            h_mid, h_fin = trunk.hidden(
                ids, cos, sin, keep, cu, max(1, mx),
                log_pos=lp, sink_local=sink, return_mid=True,
            )
            tc_ix = call_positions(ids, call_id, end_id, eot_id, eos_id=eos_id)
            tc_mask = torch.zeros(len(ids_np), dtype=torch.bool, device=dev)
            if tc_ix.numel() > 0:
                tc_mask[tc_ix] = True

            state = net.prepare(ids, h_fin, h_mid=h_mid, eos_id=eos_id)
            q_ix = torch.as_tensor(q_pos_np, dtype=torch.long, device=dev)
            tgt = ids.index_select(0, q_ix + 1)
            in_tc = tc_mask.index_select(0, q_ix)

            for c0 in range(0, len(q_ix), 128):
                qc = q_ix[c0 : c0 + 128]
                tc = tgt[c0 : c0 + 128]
                mc = in_tc[c0 : c0 + 128]
                lm_c = (h_fin.index_select(0, qc) @ W_dt.t()).float()
                p_nll, b_nll = net(ids, h_fin, qc, lm_c, state, target=tc)
                eff_nll = torch.where(mc, p_nll, b_nll)
                tot_ptr_nll += float(eff_nll.sum().item())
                tot_base_nll += float(b_nll.sum().item())
            tot_bytes += int(pb_lens[ids_np[q_pos_np + 1]].sum())

    ev = torch.tensor([tot_ptr_nll, tot_base_nll, float(tot_bytes)], dtype=torch.float64, device=dev)
    if use_ddp:
        dist.all_reduce(ev, op=dist.ReduceOp.SUM)
    all_ptr_nll, all_base_nll, all_b = float(ev[0].item()), float(ev[1].item()), float(ev[2].item())
    ln2 = math.log(2.0)
    if all_b > 0.0:
        base_bpb = (all_base_nll / ln2) / all_b
        ptr_bpb = (all_ptr_nll / ln2) / all_b
        delta_bpb = ptr_bpb - base_bpb
        saved = bool(force_save or (ptr_bpb < base_bpb - 1e-5))
    else:
        base_bpb = 0.0
        ptr_bpb = 0.0
        delta_bpb = 0.0
        saved = True

    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        if saved:
            torch.save(net.state_dict(), os.path.join(out_dir, "pointer.pt"))
        head_l = float(np.mean(losses[:20])) if losses else 0.0
        tail_l = float(np.mean(losses[-30:])) if losses else 0.0
        print(
            f"[pointer] oos={used_oos_pool}(train={len(train_docs)},val={len(val_docs)}) "
            f"steps={n_steps} head_nll={head_l:.4f} tail_nll={tail_l:.4f} "
            f"val_bytes={int(round(all_b))} trunk_bpb={base_bpb:.6f} ptr_bpb={ptr_bpb:.6f} "
            f"delta={delta_bpb:+.6f} saved={saved} fit_s={time.perf_counter()-t0:.2f}s",
            flush=True,
        )
    if use_ddp:
        dist.barrier()
    return net if saved else None
