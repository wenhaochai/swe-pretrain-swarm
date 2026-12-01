"""Two-phase Wolpert out-of-fold `SessionPointer` trainer + unseen holdout A/B gate (`sr-12/exp02`).

Cites:
  - Wolpert 1992, "Stacked Generalization" (`Neural Networks` 5(2):241-259; `DIGEST_01` §1 / §6)
  - `sr-45/scaled-pointer-stack@336b80fc` (`fit_pointer.py`)
"""
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist

import model as M
from pointer import SessionPointer, tables


def _eval_query_base_logits(model, h, W_head_bf16, ix, copy_feats):
    """Compute exact `[Q, V]` base logits (including `PlanRolloutCopyRouter` when active) ONLY on `ix`."""
    raw_logits = (h.index_select(0, ix) @ W_head_bf16.t()).float()
    if not getattr(model, "use_copy_router", False) or copy_feats is None:
        return raw_logits
    cand_ids, rollout_ids, cand_feats, ctx_feats = copy_feats
    return model.apply_copy_router_logits_at(
        h.index_select(0, ix),
        raw_logits,
        W_head_bf16,
        cand_ids.index_select(0, ix),
        rollout_ids.index_select(0, ix),
        cand_feats.index_select(0, ix),
        ctx_feats.index_select(0, ix),
    )


def fit(
    model,
    ctok,
    toks,
    cats,
    offs,
    canon_lut,
    rank: int,
    world: int,
    seed: int,
    ptr_holdout_docs,
    eval_holdout_docs,
    out: str,
    ppm_engine=None,
    n_phase1: int = 128,
    n_phase2: int = 40,
):
    """Fit `SessionPointer` with Phase-1 representation learning + Phase-2 out-of-fold gate calibration."""
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])

    canon_k, emit_tbl, gut_m, nl_c, nl_e = tables(ctok, canon_lut)
    head = SessionPointer(
        dim,
        canon_k,
        emit_tbl,
        gutter_mask=gut_m,
        nl_indent_canon=nl_c,
        nl_indent_esc=nl_e,
        n_heads=2,
        head_dim=64,
        eos_id=int(ctok.eos_id),
    ).to(device)

    use_dist = dist.is_initialized() and world > 1
    if use_dist:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    rope = M.rope_tables(T, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)
    et = ctok.token_to_id("<|eot_id|>")
    et_id = -1 if et is None else int(et)

    ptr_hold_list = sorted(int(x) for x in ptr_holdout_docs)
    eval_hold_set = set(int(x) for x in eval_holdout_docs)
    ptr_hold_set = set(ptr_hold_list)
    all_excl = ptr_hold_set | eval_hold_set
    train_docs = np.asarray(sorted(set(range(len(offs))) - all_excl), dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)
    oof_docs = np.asarray(ptr_hold_list if len(ptr_hold_list) > 0 else train_docs.tolist(), dtype=np.int64)

    optim = torch.optim.AdamW(
        head.parameters(), lr=2.0e-3, weight_decay=5.0e-3, fused=(device.type == "cuda")
    )
    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    W_head_bf16 = model.lm_head.weight.detach().to(
        torch.bfloat16 if device.type == "cuda" else torch.float32
    )

    def _encode_doc_window(doc_id: int):
        lo, hi = int(offs[doc_id, 0]), int(offs[doc_id, 1])
        span = hi - lo
        if span > T:
            lo += int(rng.integers(span - T + 1))
            hi = lo + T
        if hi - lo < 2:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(max(1, len(ids) - 1))
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            lp = torch.log1p(pos.float() * (1.0 / 16.0))
            sl = (~dk) | (ids == et_id) if et_id >= 0 else (~dk)
            copy_feats = model.extract_copy_features(ids, cu)
            h = model.hidden(
                ids, rope[0].index_select(0, pos), rope[1].index_select(0, pos),
                dk, cu, len(ids), log_pos=lp, sink_local=sl, copy_feats=copy_feats,
            ).detach()
        return ids, h, qi, copy_feats

    def _sync_and_step(active_params):
        if use_dist:
            grad = torch.cat([
                (p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), device=device))
                for p in active_params
            ])
            dist.all_reduce(grad, op=dist.ReduceOp.SUM)
            grad.mul_(1.0 / float(world))
            splits = [p.numel() for p in active_params]
            for p, g in zip(active_params, grad.split(splits)):
                if p.grad is None:
                    p.grad = g.view_as(p).clone()
                else:
                    p.grad.copy_(g.view_as(p))
        torch.nn.utils.clip_grad_norm_(active_params, 2.0)
        optim.step()

    # Phase 1: Joint representation training (`key, valkey, query, controls, mix`)
    head.train()
    all_params = list(head.parameters())
    lr_drop_it = max(1, int(0.70 * n_phase1))
    for it in range(int(n_phase1)):
        if it == lr_drop_it:
            optim.param_groups[0]["lr"] = 7.0e-4
        use_oof = (len(oof_docs) > 0) and (it % 4 != 0)
        pool = oof_docs if use_oof else train_docs
        doc = int(rng.choice(pool))
        ids, h, qi, copy_feats = _encode_doc_window(doc)
        for _ in range(3):
            q_sz = min(192, max(16, len(qi)))
            ix_np = rng.choice(qi, size=q_sz, replace=(len(qi) < q_sz))
            ix = torch.from_numpy(np.asarray(ix_np, dtype=np.int64)).to(device)
            tgt = ids.index_select(0, ix + 1)
            with torch.no_grad():
                lm = _eval_query_base_logits(model, h, W_head_bf16, ix, copy_feats)
            state = head.prepare(ids, h)
            nll, base = head(ids, h, ix, lm, state, target=tgt)
            optim.zero_grad(set_to_none=True)
            nll.mean().backward()
            _sync_and_step(all_params)
        if (it % 32 == 0 or it == n_phase1 - 1) and rank == 0:
            print(
                f"[pointer P1 {it + 1}/{n_phase1}] mean nll={float(nll.detach().mean().item()):.4f} "
                f"base={float(base.detach().mean().item()):.4f}",
                flush=True,
            )

    # Phase 2: Wolpert out-of-fold gate & control calibration strictly on unseen `oof_docs`
    if n_phase2 > 0 and len(oof_docs) > 0:
        for mod in (head.key, head.valkey, head.query):
            for p in mod.parameters():
                p.requires_grad_(False)
        gate_params = [p for p in head.parameters() if p.requires_grad]
        optim = torch.optim.AdamW(
            gate_params, lr=5.0e-4, weight_decay=2.0e-3, fused=(device.type == "cuda")
        )
        for it in range(int(n_phase2)):
            doc = int(oof_docs[(it * world + rank) % len(oof_docs)])
            ids, h, qi, copy_feats = _encode_doc_window(doc)
            for _ in range(3):
                q_sz = min(256, max(16, len(qi)))
                ix_np = rng.choice(qi, size=q_sz, replace=(len(qi) < q_sz))
                ix = torch.from_numpy(np.asarray(ix_np, dtype=np.int64)).to(device)
                tgt = ids.index_select(0, ix + 1)
                with torch.no_grad():
                    lm = _eval_query_base_logits(model, h, W_head_bf16, ix, copy_feats)
                state = head.prepare(ids, h)
                nll, base = head(ids, h, ix, lm, state, target=tgt)
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                _sync_and_step(gate_params)
        for p in head.parameters():
            p.requires_grad_(True)

    # Phase 3: Exact unseen evaluation on `eval_holdout_docs` (sharded BY WINDOW longest-first across ranks)
    head.eval()
    val_pool = sorted(eval_hold_set) if len(eval_hold_set) > 0 else oof_docs.tolist()
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    stride = max(1, T // 2)
    all_val_windows = []
    for doc in val_pool:
        d_lo, d_hi = int(offs[doc, 0]), int(offs[doc, 1])
        d_len = d_hi - d_lo
        if d_len < 2:
            continue
        pos_cursor = 0
        n_doc_w = 0
        while pos_cursor < d_len - 1 and n_doc_w < 12:
            w_hi = min(d_len, pos_cursor + T)
            w_lo = max(0, w_hi - T) if (w_hi == d_len and d_len > T) else pos_cursor
            scored_from = 0 if pos_cursor == 0 else max(0, (pos_cursor + stride // 2) - w_lo)
            abs_lo, abs_hi = int(d_lo + w_lo), int(d_lo + w_hi)
            tags_w = np.asarray(cats[abs_lo + 1 : abs_hi])
            qi_w = np.flatnonzero((tags_w == 6) | (tags_w == 7))
            if np.any(qi_w >= scored_from):
                all_val_windows.append((-(w_hi - w_lo), int(doc), abs_lo, abs_hi, int(scored_from)))
                n_doc_w += 1
            if w_hi >= d_len:
                break
            pos_cursor += stride
    all_val_windows.sort()
    my_val_windows = all_val_windows[rank::world]

    with torch.no_grad():
        for _, _doc, abs_lo, abs_hi, scored_from in my_val_windows:
            ids = torch.from_numpy(np.array(toks[abs_lo:abs_hi], dtype=np.int64)).to(device)
            tags = np.array(cats[abs_lo + 1 : abs_hi])
            qi_all = np.flatnonzero((tags == 6) | (tags == 7))
            qi = qi_all[qi_all >= scored_from]
            if len(qi) > 0:
                cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
                lp = torch.log1p(pos.float() * (1.0 / 16.0))
                sl = (~dk) | (ids == et_id) if et_id >= 0 else (~dk)
                copy_feats = model.extract_copy_features(ids, cu)
                h = model.hidden(
                    ids, rope[0].index_select(0, pos), rope[1].index_select(0, pos),
                    dk, cu, len(ids), log_pos=lp, sink_local=sl, copy_feats=copy_feats,
                )
                ix = torch.from_numpy(np.asarray(qi, dtype=np.int64)).to(device)
                tgt = ids.index_select(0, ix + 1)
                lm = _eval_query_base_logits(model, h, W_head_bf16, ix, copy_feats)
                state = head.prepare(ids, h)
                nll, base = head(ids, h, ix, lm, state, target=tgt, pos_chunk=256)
                n_bytes = float(ctok.pb_lens[tgt.cpu().numpy()].sum())
                stats[0] += nll.double().sum()
                stats[1] += base.double().sum()
                stats[2] += float(nll.numel())
                stats[3] += n_bytes

    if use_dist:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    tot_nll, tot_base, tot_toks, tot_bytes = [float(x) for x in stats.cpu().tolist()]
    ln2 = math.log(2.0)
    denom = max(1.0, tot_bytes * ln2)
    ptr_bpb = float(tot_nll / denom)
    base_bpb = float(tot_base / denom)
    keep_ptr = (tot_toks > 0) and (ptr_bpb < base_bpb - 1e-5)
    dt_s = time.perf_counter() - t0

    if rank == 0:
        print(
            f"[pointer unseen-eval] base_bpb={base_bpb:.6f} -> ptr_bpb={ptr_bpb:.6f} "
            f"(delta={ptr_bpb - base_bpb:+.6f}, toks={int(tot_toks)}, bytes={int(tot_bytes)}, "
            f"keep={keep_ptr}) in {dt_s:.2f}s",
            flush=True,
        )
        if keep_ptr:
            os.makedirs(out, exist_ok=True)
            torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))

    return (head if keep_ptr else None), {
        "enabled": bool(keep_ptr),
        "base_bpb": round(base_bpb, 6),
        "ptr_bpb": round(ptr_bpb, 6),
        "delta_bpb": round(ptr_bpb - base_bpb, 6),
        "eval_tokens": int(tot_toks),
        "eval_bytes": int(tot_bytes),
        "fit_s": round(dt_s, 2),
    }
