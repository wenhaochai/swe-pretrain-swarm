"""2-Stage Out-of-Fold + Diverse Fitting of DualSessionPointer5V with LPT Window Validation."""
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist

import model as M
from pointer import DualSessionPointer5V, tables, build_zone_ids, concat_member_hidden


@torch.no_grad()
def _compute_trunk_features_and_base_lp(models, weights, ropelist, ids_1d: torch.Tensor, eos_id: int, eot_id: int):
    """Computes concatenated normalized hidden state `[T, sum(D)]` and static ensemble log-probs `[Q, V]` helper."""
    T = ids_1d.numel()
    cu, _, pos, dk = M.doc_boundaries_and_pos(ids_1d[None], eos_id=eos_id)
    log_pos = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
    sink_local = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
    h_list = []
    W_list = []
    for m, (rcos, rsin) in zip(models, ropelist):
        cos = rcos.index_select(0, pos)
        sin = rsin.index_select(0, pos)
        hm = m.hidden(ids_1d, cos, sin, dk, cu, max(1, T), log_pos=log_pos, sink_local=sink_local, n_seqs=1).detach()
        h_list.append(hm)
        W_list.append((hm, m.lm_head.weight.detach().to(hm.dtype)))
    h_cat = concat_member_hidden(h_list)
    return h_cat, W_list


@torch.no_grad()
def _eval_base_logits_at_ix(W_list, weights, ix: torch.Tensor) -> torch.Tensor:
    if len(W_list) == 1:
        hm, Wm = W_list[0]
        return (hm.index_select(0, ix) @ Wm.t()).float()
    lp_acc = None
    for (hm, Wm), w_m in zip(W_list, weights):
        lg = (hm.index_select(0, ix) @ Wm.t()).float()
        lp = F.log_softmax(lg, dim=-1) + math.log(max(1e-8, float(w_m)))
        lp_acc = lp if lp_acc is None else torch.logaddexp(lp_acc, lp)
    return lp_acc


def _sync_grads(params, world: int):
    if world <= 1 or not dist.is_initialized():
        return
    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
    off = 0
    for p in params:
        n = p.numel()
        if p.grad is None:
            p.grad = flat[off:off + n].view_as(p).clone()
        else:
            p.grad.copy_(flat[off:off + n].view_as(p))
        off += n


def fit(
    models,
    member_weights,
    ctok,
    toks,
    cats,
    offs,
    tagger,
    rank: int,
    world: int,
    seed: int,
    oof_docs,
    cal_docs,
    out_dir: str,
    smoke_mode: bool = False,
):
    """2-Stage Pointer Training:
      - Stage 1: All parameters (`key, valkey, query, controls, mix`) on diverse `train_docs + oof_docs`.
      - Stage 2: Wolpert OOF gate calibration (`mix + controls[-1]`) strictly on unseen-repo `oof_docs`.
      - Validation: LPT window-balanced evaluation on disjoint unseen-repo `cal_docs`; gated by `val_gain_bpb > 0`.
    """
    t0 = time.perf_counter()
    device = models[0].embed.weight.device
    T = int(models[0].c["seq_len"])
    total_d = sum(int(m.c["hidden"]) for m in models)
    zids = build_zone_ids(ctok)
    eos_id = int(zids["eos"])
    eot_id = int(zids["eot"])

    head = DualSessionPointer5V(total_d, *tables(ctok, tagger.canon_lut), zone_ids=zids).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    ropelist = [
        M.rope_tables(T, int(m.c.get("rope_dim", m.c["head_dim"] // 2)), m.c["rope_theta"], device)
        for m in models
    ]

    oof_set = set(int(x) for x in oof_docs)
    cal_set = set(int(x) for x in cal_docs)
    hold_all = oof_set | cal_set
    train_pool = np.asarray([i for i in range(len(offs)) if i not in hold_all], dtype=np.int64)
    oof_pool = np.asarray(sorted(oof_set), dtype=np.int64)
    if len(train_pool) == 0:
        train_pool = np.arange(len(offs), dtype=np.int64)
    if len(oof_pool) == 0:
        oof_pool = train_pool

    n_stg1 = 8 if smoke_mode else 192
    n_stg2 = 4 if smoke_mode else 56
    n_rnd = 1 if smoke_mode else 3
    q_batch = 64 if smoke_mode else 128

    all_params = list(head.parameters())
    opt1 = torch.optim.AdamW(all_params, lr=0.0022, weight_decay=0.005, fused=(device.type == "cuda"))
    rng = np.random.default_rng((int(seed), 4321, int(rank)))

    def _sample_window(pool_arr: np.ndarray):
        doc = int(rng.choice(pool_arr))
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        span = hi - lo
        if span > T:
            lo += int(rng.integers(0, span - T + 1))
            hi = lo + T
        if hi - lo < 4:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1:hi], dtype=np.uint8)
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(max(1, len(ids) - 1))
        return ids, qi

    # Stage 1: Representation + Gate joint training on diverse corpus + OOF mix
    head.train()
    for it in range(n_stg1):
        prog = it / float(max(1, n_stg1 - 1))
        lr_cur = 0.00035 + 0.5 * (0.0022 - 0.00035) * (1.0 + math.cos(math.pi * prog))
        opt1.param_groups[0]["lr"] = lr_cur
        use_oof = (len(oof_pool) > 0) and (rng.random() < (0.15 + 0.35 * prog))
        ids, qi = _sample_window(oof_pool if use_oof else train_pool)
        h_cat, W_list = _compute_trunk_features_and_base_lp(models, member_weights, ropelist, ids, eos_id, eot_id)
        for _ in range(n_rnd):
            ix_np = rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch))
            ix = torch.as_tensor(ix_np, dtype=torch.long, device=device)
            lm = _eval_base_logits_at_ix(W_list, member_weights, ix)
            tgt = ids.index_select(0, ix + 1)
            state = head.prepare(ids, h_cat)
            nll, base = head(ids, h_cat, ix, lm, state, tgt)
            opt1.zero_grad(set_to_none=True)
            nll.mean().backward()
            _sync_grads(all_params, world)
            torch.nn.utils.clip_grad_norm_(all_params, 2.0)
            opt1.step()
        if (it % 48 == 0 or it == n_stg1 - 1) and rank == 0:
            print(
                f"[pointer S1] it={it+1}/{n_stg1} lr={lr_cur:.5f} nll={float(nll.detach().mean()):.4f} base={float(base.detach().mean()):.4f}",
                flush=True,
            )

    # Stage 2: Freeze matching projections (`key, valkey, query, controls[0]`); fine-tune gate on unseen-repo OOF docs
    if n_stg2 > 0 and len(oof_set) > 0:
        gate_params = head.gate_parameters()
        gate_set = {id(p) for p in gate_params}
        for p in all_params:
            p.requires_grad_(id(p) in gate_set)
        opt2 = torch.optim.AdamW(gate_params, lr=0.0008, weight_decay=0.01, fused=(device.type == "cuda"))
        for it in range(n_stg2):
            prog = it / float(max(1, n_stg2 - 1))
            lr_cur = 0.0001 + 0.5 * (0.0008 - 0.0001) * (1.0 + math.cos(math.pi * prog))
            opt2.param_groups[0]["lr"] = lr_cur
            ids, qi = _sample_window(oof_pool)
            h_cat, W_list = _compute_trunk_features_and_base_lp(models, member_weights, ropelist, ids, eos_id, eot_id)
            with torch.no_grad():
                state = head.prepare(ids, h_cat)
            for _ in range(n_rnd):
                ix_np = rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch))
                ix = torch.as_tensor(ix_np, dtype=torch.long, device=device)
                lm = _eval_base_logits_at_ix(W_list, member_weights, ix)
                tgt = ids.index_select(0, ix + 1)
                nll, base = head(ids, h_cat, ix, lm, state, tgt)
                opt2.zero_grad(set_to_none=True)
                nll.mean().backward()
                _sync_grads(gate_params, world)
                torch.nn.utils.clip_grad_norm_(gate_params, 1.5)
                opt2.step()
        for p in all_params:
            p.requires_grad_(True)

    # LPT Window-Balanced Validation on disjoint `cal_docs`
    head.eval()
    val_docs = sorted(cal_set) if len(cal_set) > 0 else sorted(oof_set)[:16]
    all_val_wins = []
    for doc in val_docs:
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        pos_w = lo
        while pos_w < hi:
            end_w = min(hi, pos_w + T)
            if end_w - pos_w >= 4:
                all_val_wins.append((end_w - pos_w, doc, pos_w, end_w))
            if end_w == hi:
                break
            pos_w += max(1, T // 2)
    all_val_wins.sort(key=lambda x: x[0], reverse=True)
    my_wins = all_val_wins[rank::world]

    stats = torch.zeros(4, dtype=torch.float64, device=device)
    with torch.no_grad():
        for _, doc, w_lo, w_hi in my_wins:
            ids = torch.from_numpy(np.array(toks[w_lo:w_hi], dtype=np.int64)).to(device)
            tags = np.array(cats[w_lo + 1:w_hi], dtype=np.uint8)
            qi = np.flatnonzero((tags == 6) | (tags == 7))
            if len(qi) == 0:
                continue
            h_cat, W_list = _compute_trunk_features_and_base_lp(models, member_weights, ropelist, ids, eos_id, eot_id)
            state = head.prepare(ids, h_cat)
            for s_q in range(0, len(qi), 256):
                ix_sub = torch.as_tensor(qi[s_q:s_q + 256], dtype=torch.long, device=device)
                lm = _eval_base_logits_at_ix(W_list, member_weights, ix_sub)
                tgt = ids.index_select(0, ix_sub + 1)
                nll, base = head(ids, h_cat, ix_sub, lm, state, tgt)
                n_bytes = float(ctok.pb_lens[tgt.cpu().numpy()].sum())
                stats[0] += nll.double().sum()
                stats[1] += base.double().sum()
                stats[2] += float(nll.numel())
                stats[3] += n_bytes

    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    tot_nll, tot_base, tot_toks, tot_bytes = stats.cpu().tolist()
    ln2 = math.log(2.0)
    ptr_bpb = (tot_nll / ln2) / max(1.0, tot_bytes)
    base_bpb = (tot_base / ln2) / max(1.0, tot_bytes)
    gain_bpb = base_bpb - ptr_bpb
    enabled = bool(tot_bytes <= 0 or gain_bpb > 0.0)
    info = {
        "enabled": enabled,
        "base_bpb": round(base_bpb, 6),
        "ptr_bpb": round(ptr_bpb, 6),
        "gain_bpb": round(gain_bpb, 6),
        "val_tokens": int(round(tot_toks)),
        "val_bytes": int(round(tot_bytes)),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[pointer cal] {info}", flush=True)
        if enabled:
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))
    return (head if enabled else None), info
