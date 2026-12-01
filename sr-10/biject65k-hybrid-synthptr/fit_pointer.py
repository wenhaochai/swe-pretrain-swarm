"""Distributed post-pretraining fitting & paired unseen-repo holdout validation for SessionPointer."""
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
    holdout,
    out: str,
    n_train_iters: int = 160,
    smoke_mode: bool = False,
    fit_docs=None,
):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(
        head.parameters(), lr=2.5e-3, weight_decay=5e-3, fused=(device.type == "cuda")
    )
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = M.rope_tables(T, r_dim, model.c["rope_theta"], device)
    et = int(ctok.token_to_id("<|eot_id|>") or -1)
    eos_id = int(ctok.eos_id)
    rng = np.random.default_rng((seed, 4321, rank))

    hold_set = set(int(x) for x in holdout)
    val_all = sorted(hold_set)
    val = val_all[rank::world] if world > 1 else val_all
    if fit_docs is not None and len(fit_docs) >= 8:
        train_docs = np.asarray(sorted(set(int(x) for x in fit_docs) - hold_set), dtype=np.int64)
    else:
        train_docs = np.asarray(sorted(set(range(len(offs))) - hold_set), dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)

    iters = 4 if smoke_mode else int(n_train_iters)
    val_rounds = 1 if smoke_mode else 5
    stats = torch.zeros(5, dtype=torch.float64, device=device)

    model.eval()
    for it in range(iters + len(val)):
        is_train = it < iters
        if is_train:
            doc = int(rng.choice(train_docs))
        else:
            doc = int(val[it - iters])
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(0, hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 4:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        if len(ids_np) < 2:
            continue
        ids = torch.from_numpy(ids_np).to(device)
        tags = np.array(cats[lo + 1:hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(len(ids_np) - 1)

        with torch.no_grad():
            cu, max_l, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            sink_loc = (~dk) | (ids == et) if et >= 0 else (~dk)
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, max_l,
                log_pos=torch.log1p(pos.float() / 16.0),
                sink_local=sink_loc,
            ).detach()
            W = model.lm_head.weight.to(h.dtype)

        n_rnd = (1 if smoke_mode else 3) if is_train else val_rounds
        for _ in range(n_rnd):
            q_sz = min(128, max(16, len(qi))) if not is_train else 128
            ix = torch.tensor(
                rng.choice(qi, size=q_sz, replace=(len(qi) < q_sz)),
                dtype=torch.long,
                device=device,
            )
            lm = (h[ix] @ W.T).float()
            tgt = ids[ix + 1]
            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h)
                nll, base = head(ids, h, ix, lm, state, tgt)
            if is_train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if world > 1 and dist.is_initialized():
                    grads = [p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), device=device) for p in head.parameters()]
                    flat_g = torch.cat(grads)
                    dist.all_reduce(flat_g, op=dist.ReduceOp.AVG)
                    for p, g_sl in zip(head.parameters(), flat_g.split([p.numel() for p in head.parameters()])):
                        if p.grad is None:
                            p.grad = g_sl.view_as(p).clone()
                        else:
                            p.grad.copy_(g_sl.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                if it == int(0.65 * iters):
                    optim.param_groups[0]["lr"] = 8e-4
                elif it == int(0.85 * iters):
                    optim.param_groups[0]["lr"] = 2.5e-4
                optim.step()
            else:
                with torch.no_grad():
                    nll_plain, _ = head(ids, h, ix, lm, state, tgt, ablate_plain=True)
                b_cnt = float(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                stats[0] += nll.double().sum()
                stats[1] += base.double().sum()
                stats[2] += float(nll.numel())
                stats[3] += b_cnt
                stats[4] += nll_plain.double().sum()

        if is_train and (it == 0 or (it + 1) % 40 == 0) and rank == 0:
            print(
                f"[pointer] iter={it+1}/{iters} nll={float(nll.mean()):.4f} base={float(base.mean()):.4f} "
                f"dt={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    tot_nll, tot_base, tot_toks, tot_bytes, tot_plain = [float(x) for x in stats.tolist()]
    ln2 = math.log(2.0)
    denom_b = max(1.0, tot_bytes) * ln2
    ptr_bpb = tot_nll / denom_b
    plain_ptr_bpb = tot_plain / denom_b
    trunk_bpb = tot_base / denom_b
    gain_bpb = trunk_bpb - ptr_bpb
    smart_vs_plain_bpb = plain_ptr_bpb - ptr_bpb
    enabled = bool(smoke_mode or tot_toks == 0 or ptr_bpb < trunk_bpb)

    info = {
        "fit_s": round(time.perf_counter() - t0, 2),
        "tokens": int(round(tot_toks)),
        "bytes": int(round(tot_bytes)),
        "trunk_bpb": round(trunk_bpb, 6),
        "plain_ptr_bpb": round(plain_ptr_bpb, 6),
        "pointer_bpb": round(ptr_bpb, 6),
        "gain_bpb": round(gain_bpb, 6),
        "smart_vs_plain_bpb": round(smart_vs_plain_bpb, 6),
        "enabled": enabled,
    }
    if rank == 0:
        print(f"[pointer_holdout] {info}", flush=True)
        if enabled:
            os.makedirs(out, exist_ok=True)
            torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))
    return (head.eval() if enabled else None), info
