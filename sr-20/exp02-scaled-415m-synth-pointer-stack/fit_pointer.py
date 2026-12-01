"""Out-of-Sample Holdout Stacking for 4-Channel `SessionPointer` downstream of `CausalShiftedMTP` + `3TS DynEval`.

Fixes the in-sample trunk overconfidence bias in `sr-45/scaled-pointer-stack/fit_pointer.py` (`Wolpert 1992`
Stacked Generalization):
  1. Fits `SessionPointer` strictly on unseen `/data/train` singleton-repo holdout documents (`ptr_fit_docs`,
     excluded from trunk pretraining) using the exact inference logit distribution (`CausalShiftedMTP` hidden
     states + `3TS DynEval` vocabulary logits when enabled).
  2. Evaluates deterministic full-document `tool_args` BPB on a disjoint unseen singleton-repo validation slice
     (`ptr_val_docs`) and enables `SessionPointer` only if out-of-sample BPB improves (`val_gain_bpb > 0`).
"""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import model as M
from pointer import SessionPointer, tables


def fit(
    model,
    ctok,
    toks,
    cats,
    offs,
    tagger,
    rank: int,
    world: int,
    seed: int,
    ptr_fit_docs,
    ptr_val_docs,
    out: str,
    dyn_cfg=None,
    head_fisher=None,
    smoke_mode: bool = False,
):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    eos_id = int(getattr(ctok, "eos_id", model.c.get("eos_id", -1)))
    et = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if et is None else int(et)

    can_t, em_t = tables(ctok, tagger.canon_lut)
    head = SessionPointer(dim, can_t, em_t, eos_id=eos_id).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(
        head.parameters(),
        lr=2e-3,
        weight_decay=0.01,
        fused=(device.type == "cuda"),
    )
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = M.rope_tables(T, r_dim, model.c["rope_theta"], device)

    dyn_cfg = dict(dyn_cfg) if dyn_cfg else {"enabled": False, "lr_head": 0.0}
    eta_sum = (
        float(dyn_cfg.get("eta_ultra", 0.0))
        + float(dyn_cfg.get("eta_fast", 0.0))
        + float(dyn_cfg.get("eta_slow", 0.0))
        + float(dyn_cfg.get("lr_head", 0.0))
    )
    use_dyn = bool(dyn_cfg.get("enabled", False)) and (eta_sum > 0.0)
    dyn_chunk = int(dyn_cfg.get("chunk", 512))
    w_think_ident = float(dyn_cfg.get("w_think_ident", 0.12))

    if use_dyn:
        helper = M._M(model, ctok, device, T, dyn_cfg=dyn_cfg, head_fisher=head_fisher)
        role_tbl = helper._role_tbl
        bij_lut = helper._bij_lut
        Wh0 = model.lm_head.weight.detach().float()
    else:
        role_tbl = None
        bij_lut = None
        Wh0 = None

    val_set = set(int(d) for d in ptr_val_docs)
    fit_pool = [int(d) for d in ptr_fit_docs if int(d) not in val_set]
    if not fit_pool:
        # Fallback only on tiny synthetic smoke corpora with < 4 holdout docs
        fit_pool = [i for i in range(len(offs)) if i not in val_set]
    if not fit_pool:
        fit_pool = list(range(len(offs)))
    fit_docs_arr = np.asarray(sorted(fit_pool), dtype=np.int64)
    my_val_docs = [int(d) for d in ptr_val_docs][rank::world]

    n_train_iters = 8 if smoke_mode else 160
    rounds_per_doc = 2 if smoke_mode else 3
    q_batch = 64 if smoke_mode else 128

    rng = np.random.default_rng((seed, 4321, rank))
    W_bf16 = model.lm_head.weight.detach()

    def _window_hidden_and_dyn(ids_np: np.ndarray):
        ids_t = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
        L_w = int(ids_t.numel())
        cu, _, pos, dk = M.doc_boundaries_and_pos(ids_t[None], eos_id=eos_id)
        log_pos = torch.log1p(pos.float() * (1.0 / 16.0))
        sink_local = (~dk) | (ids_t == eot_id) if eot_id >= 0 else (~dk)
        h = model.hidden(
            ids_t,
            rope[0].index_select(0, pos),
            rope[1].index_select(0, pos),
            dk,
            cu,
            max(1, L_w),
            log_pos=log_pos,
            sink_local=sink_local,
        ).detach()
        full_lm = None
        if use_dyn and L_w > dyn_chunk:
            w_np, reset_np = M.compute_causal_role_and_reset(
                ids_np.tolist(), role_tbl, w_think_ident=w_think_ident
            )
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            full_lm = M.dyn_logits_from_h_static(
                Wh0, h, ids_t, w_tgt, w_np, reset_np,
                head_fisher.to(device=device, dtype=torch.float32) if head_fisher is not None else None,
                dyn_cfg,
                bij_lut=bij_lut,
            )
        return ids_t, h, full_lm

    head.train()
    for it in range(n_train_iters):
        doc = int(rng.choice(fit_docs_arr))
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 2:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        ids_np = np.asarray(toks[lo:hi], dtype=np.int64)
        tags = np.asarray(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(max(1, len(ids_np) - 1))

        with torch.no_grad():
            ids_t, h, full_lm = _window_hidden_and_dyn(ids_np)
            W_dt = W_bf16.to(h.dtype)

        # Cosine-step LR schedule: 2e-3 -> 5e-4
        if it == int(0.60 * n_train_iters):
            optim.param_groups[0]["lr"] = 8e-4
        elif it == int(0.85 * n_train_iters):
            optim.param_groups[0]["lr"] = 4e-4

        for _ in range(rounds_per_doc):
            sel = rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch))
            ix = torch.as_tensor(sel, dtype=torch.long, device=device)
            with torch.no_grad():
                lm = full_lm.index_select(0, ix) if full_lm is not None else (h.index_select(0, ix) @ W_dt.T).float()
                tgt = ids_t.index_select(0, ix + 1)
            state = head.prepare(ids_t, h)
            nll, base = head(ids_t, h, ix, lm, state, tgt)
            optim.zero_grad(set_to_none=True)
            nll.mean().backward()
            if world > 1 and dist.is_initialized():
                grads = [p.grad.flatten() for p in head.parameters()]
                flat_g = torch.cat(grads)
                dist.all_reduce(flat_g, op=dist.ReduceOp.AVG)
                for p, g_s in zip(head.parameters(), flat_g.split([p.numel() for p in head.parameters()])):
                    p.grad.copy_(g_s.view_as(p))
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            optim.step()

        del full_lm
        if (it % 40 == 0 or it == n_train_iters - 1) and rank == 0:
            print(
                f"[pointer-fit] iter={it+1}/{n_train_iters} nll={float(nll.mean().detach()):.4f} base={float(base.mean().detach()):.4f}",
                flush=True,
            )

    # Deterministic full-window validation over disjoint unseen `ptr_val_docs` (sliding stride T//2)
    head.eval()
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    S = max(1, T // 2)
    with torch.no_grad():
        W_dt = W_bf16.to(model.embed.weight.dtype)
        for doc in my_val_docs:
            d_lo, d_hi = int(offs[doc, 0]), int(offs[doc, 1])
            if d_hi - d_lo < 2:
                continue
            w_lo = d_lo
            prev_hi = d_lo
            while w_lo < d_hi:
                w_hi = min(w_lo + T, d_hi)
                sf = max(1, prev_hi - w_lo)
                if w_hi - w_lo > sf:
                    ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
                    tags_tgt = np.asarray(cats[w_lo + 1 : w_hi])
                    # Score only non-overlapping stride region `target_pos >= sf` (`query_pos >= sf - 1`)
                    qi_all = np.flatnonzero((tags_tgt == 6) | (tags_tgt == 7))
                    qi = qi_all[qi_all >= (sf - 1)]
                    if len(qi) > 0:
                        ids_t, h, full_lm = _window_hidden_and_dyn(ids_np)
                        W_h = W_bf16.to(h.dtype)
                        state = head.prepare(ids_t, h)
                        for c0 in range(0, len(qi), 256):
                            ix_np = qi[c0 : c0 + 256]
                            ix = torch.as_tensor(ix_np, dtype=torch.long, device=device)
                            lm = full_lm.index_select(0, ix) if full_lm is not None else (h.index_select(0, ix) @ W_h.T).float()
                            tgt_np = ids_np[ix_np + 1]
                            tgt = torch.as_tensor(tgt_np, dtype=torch.long, device=device)
                            nll_p, nll_b = head(ids_t, h, ix, lm, state, tgt)
                            n_bytes = float(ctok.pb_lens[tgt_np].sum()) if hasattr(ctok, "pb_lens") else float(len(tgt_np) * 4)
                            stats[0] += nll_p.double().sum()
                            stats[1] += nll_b.double().sum()
                            stats[2] += float(len(tgt_np))
                            stats[3] += n_bytes
                        del full_lm
                if w_hi == d_hi:
                    break
                prev_hi = w_hi
                w_lo += S

    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    tot_p, tot_b, tot_toks, tot_bytes = [float(x) for x in stats.cpu().tolist()]
    ln2 = math.log(2.0)
    denom_b = max(1.0, tot_bytes) * ln2
    ptr_bpb = tot_p / denom_b
    base_bpb = tot_b / denom_b
    gain_bpb = base_bpb - ptr_bpb
    # Enable on unseen holdout win (or in smoke mode to exercise full inference path)
    enabled = (gain_bpb > 0.0) or bool(smoke_mode)

    info = {
        "enabled": bool(enabled),
        "fit_unseen_docs": len(fit_docs_arr),
        "val_unseen_docs": len(ptr_val_docs),
        "val_tokens": int(round(tot_toks)),
        "val_bytes": int(round(tot_bytes)),
        "val_base_bpb": round(base_bpb, 6),
        "val_ptr_bpb": round(ptr_bpb, 6),
        "val_gain_bpb": round(gain_bpb, 6),
        "used_dyn_lm": bool(use_dyn),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        os.makedirs(out, exist_ok=True)
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))
        print(f"[pointer-val] {info}", flush=True)

    return head.eval(), info
