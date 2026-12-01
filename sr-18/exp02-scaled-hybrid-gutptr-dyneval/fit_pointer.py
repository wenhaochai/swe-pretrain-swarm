"""Fits Gutter-Compacted 4-Way SessionPointer conditioned on post-DynEval logits (`sr-45` + `sr-18`)."""
import math
import os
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
    holdout_all,
    val_docs_list,
    out: str,
    dyn_cfg: dict = None,
    head_fisher: torch.Tensor = None,
    smoke_mode: bool = False,
):
    device = model.embed.weight.device
    use_dist = dist.is_initialized() and world > 1
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if use_dist:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(
        head.parameters(), lr=0.002, weight_decay=0.005, fused=(device.type == "cuda")
    )
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = M.rope_tables(T, r_dim, model.c["rope_theta"], device)
    et = ctok.token_to_id("<|eot_id|>")
    et = -1 if et is None else int(et)

    dyn_cfg = dyn_cfg or {"enabled": False}
    eta_sum = (
        float(dyn_cfg.get("eta_ultra", 0.0))
        + float(dyn_cfg.get("eta_fast", 0.0))
        + float(dyn_cfg.get("eta_slow", 0.0))
        + float(dyn_cfg.get("lr_head", 0.0))
    )
    use_dyn = bool(dyn_cfg.get("enabled", False)) and eta_sum > 0.0
    dyn_chunk = int(dyn_cfg.get("chunk", 256))
    w_think_ident = float(dyn_cfg.get("w_think_ident", 0.12))
    Wh0 = model.lm_head.weight.detach().float()
    hf_dev = head_fisher.to(device=device, dtype=torch.float32) if head_fisher is not None else None
    role_tbl = M.build_vocab_role_tables(ctok, int(model.c["vocab"]), model.c.get("bos_id", M.BOS_ID), int(model.c["eos_id"]))
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, int(model.c["vocab"]))
    bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None

    rng = np.random.default_rng((seed, 4321, rank))
    hold_set = set(holdout_all)
    avail = sorted(set(range(len(offs))) - hold_set)
    if not avail:
        avail = list(range(len(offs)))
    train_docs = np.asarray(avail, dtype=np.int64)
    val = list(val_docs_list)[rank::world] if val_docs_list else []
    n_train = 6 if smoke_mode else 128
    lr_drop_it = max(3, (n_train * 3) // 4)

    stats = torch.zeros(4, dtype=torch.float64, device=device)
    for it in range(n_train + len(val)):
        is_train = it < n_train
        if is_train:
            doc = int(rng.choice(train_docs))
        else:
            doc = int(val[it - n_train])
        lo, hi = map(int, offs[doc])
        if hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 2:
            lo, hi = map(int, offs[0])
            hi = min(hi, lo + T)
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if not len(qi):
            qi = np.arange(max(1, len(ids) - 1))

        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            sink_l = (~dk) | (ids == et) if et >= 0 else (~dk)
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() / 16.0), sink_local=sink_l,
            ).detach()
            if use_dyn and len(ids) > dyn_chunk:
                w_np, reset_np = M.compute_causal_role_and_reset(ids_np.tolist(), role_tbl, w_think_ident=w_think_ident)
                w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                full_lm = M.dyn_logits_from_h_static(
                    Wh0, h, ids, w_tgt, w_np, reset_np, hf_dev, dyn_cfg, bij_lut=bij_lut
                )
            else:
                full_lm = None
            W = model.lm_head.weight.to(h.dtype)

        n_rnd = (1 if smoke_mode else 3) if is_train else (2 if smoke_mode else 5)
        q_batch = min(128, max(8, len(qi)))
        for _ in range(n_rnd):
            ix = torch.tensor(rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch)), dtype=torch.long, device=device)
            lm = full_lm.index_select(0, ix) if full_lm is not None else (h.index_select(0, ix) @ W.T).float()
            tgt = ids.index_select(0, ix + 1)
            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h)
                nll, base = head(ids, h, ix, lm, state, tgt)
            if is_train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if use_dist:
                    grads = [p.grad.flatten() for p in head.parameters()]
                    flat_g = torch.cat(grads)
                    dist.all_reduce(flat_g, op=dist.ReduceOp.AVG)
                    for p, g in zip(head.parameters(), flat_g.split([p.numel() for p in head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                if it == lr_drop_it:
                    optim.param_groups[0]["lr"] = 0.00065
                optim.step()
            else:
                b_sum = float(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                stats += torch.tensor(
                    [float(nll.double().sum().item()), float(base.double().sum().item()), float(nll.numel()), b_sum],
                    dtype=torch.float64, device=device,
                )
        if is_train and (it % 32 == 0) and rank == 0:
            print(
                f"[pointer] iter={it}/{n_train} mean_nll={float(nll.detach().mean().item()):.4f} "
                f"base={float(base.detach().mean().item()):.4f}",
                flush=True,
            )

    if use_dist:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    tot_nll, tot_base, tot_toks, tot_bytes = [float(x) for x in stats.tolist()]
    ln2 = math.log(2.0)
    denom_b = max(1.0, tot_bytes) * ln2
    ptr_bpb = tot_nll / denom_b
    base_bpb = tot_base / denom_b
    gain_bpb = ptr_bpb - base_bpb
    enabled = bool(tot_bytes > 0 and tot_nll < tot_base)

    info = {
        "enabled": enabled,
        "val_docs": len(val_docs_list) if val_docs_list else 0,
        "val_tokens": int(round(tot_toks)),
        "val_bytes": int(round(tot_bytes)),
        "base_bpb": round(base_bpb, 6),
        "pointer_bpb": round(ptr_bpb, 6),
        "delta_bpb": round(gain_bpb, 6),
        "post_dyneval_conditioned": bool(use_dyn),
    }
    if rank == 0:
        os.makedirs(out, exist_ok=True)
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))
        print(f"[pointer] holdout summary: {info}", flush=True)

    return head.eval(), enabled, info
