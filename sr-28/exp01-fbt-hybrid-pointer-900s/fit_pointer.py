"""Post-training fit and paired unseen-repo holdout evaluation for DualPassSessionPointer."""
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
import model as M
from pointer import DualPassSessionPointer, tables


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out, smoke_mode=False):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    use_fbt = bool(model.c.get("use_fbt", False)) and (getattr(model, "fbt", None) is not None)
    d_in = 2 * dim if use_fbt else dim
    T = int(model.c["seq_len"])

    head = DualPassSessionPointer(d_in, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.005, fused=(device.type == "cuda"))
    rope = M.rope_tables(T, model.c["rope_dim"], model.c["rope_theta"], device)
    et = ctok.token_to_id("<|eot_id|>")
    rng = np.random.default_rng((seed, 4321, rank))
    holdout_set = set(int(x) for x in holdout)
    val = sorted(holdout_set)[rank::world]
    train_pool = sorted(set(range(len(offs))) - holdout_set)
    if not train_pool:
        train_pool = list(range(len(offs)))
    train_docs = np.asarray(train_pool, dtype=np.int64)

    n_train_iters = 4 if smoke_mode else 128
    lr_drop_it = max(2, (3 * n_train_iters) // 4)

    # Holdout paired accumulators: [nll_pass1_base, nll_pass2_base, nll_pass2_ptr, n_tokens, n_bytes]
    stats = torch.zeros(5, dtype=torch.float64, device=device)

    for it in range(n_train_iters + len(val)):
        is_train = it < n_train_iters
        if is_train:
            doc = int(rng.choice(train_docs))
            lo, hi_doc = map(int, offs[doc])
            lo += int(rng.integers(max(1, hi_doc - lo - T + 1)))
            hi = min(hi_doc, lo + T)
            if hi - lo < 2:
                lo, hi = map(int, offs[0])
                hi = min(hi, lo + T)
            windows = [(lo, hi, 0)]
        else:
            doc = int(val[it - n_train_iters])
            lo_doc, hi_doc = map(int, offs[doc])
            if hi_doc - lo_doc < 2:
                continue
            windows = []
            S = max(1, T // 2)
            w_lo, prev_hi = lo_doc, lo_doc
            max_wins = 2 if smoke_mode else 4
            while w_lo < hi_doc and len(windows) < max_wins:
                w_hi = min(hi_doc, w_lo + T)
                min_q = max(0, prev_hi - w_lo - 1)
                windows.append((w_lo, w_hi, min_q))
                if w_hi >= hi_doc:
                    break
                prev_hi = w_hi
                w_lo += S

        for (lo, hi, min_q) in windows:
            ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
            tags = np.array(cats[lo + 1:hi])
            qi = np.flatnonzero((tags == 6) | (tags == 7))
            if not is_train and min_q > 0:
                qi = qi[qi >= min_q]
            has_arg_qi = len(qi) > 0
            if not has_arg_qi:
                if not is_train:
                    continue
                qi = np.arange(len(ids) - 1)

            with torch.no_grad():
                cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
                cos_p = rope[0][pos]
                sin_p = rope[1][pos]
                lp = torch.log1p(pos.float() / 16.0)
                sk_loc = (~dk) | (ids == et) if et >= 0 else (~dk)
                if use_fbt:
                    h1, h2 = model.hidden_dual(ids, cos_p, sin_p, dk, cu, len(ids), log_pos=lp, sink_local=sk_loc)
                    h1 = h1.detach()
                    h2 = h2.detach()
                    h_out = h2
                    h_cat = torch.cat((h1, h2), dim=-1)
                else:
                    h1 = model.hidden(ids, cos_p, sin_p, dk, cu, len(ids), log_pos=lp, sink_local=sk_loc).detach()
                    h2 = h1
                    h_out = h1
                    h_cat = h1
                W = model.lm_head.weight.to(h_out.dtype)

            if is_train:
                n_rnd = 1 if smoke_mode else 3
                for _ in range(n_rnd):
                    ix = torch.tensor(
                        rng.choice(qi, size=min(128, max(8, len(qi))) if smoke_mode else 128, replace=len(qi) < 128),
                        device=device, dtype=torch.long,
                    )
                    lm = (h_out[ix] @ W.T).float()
                    tgt = ids[ix + 1]
                    state = head.prepare(ids, h_cat)
                    nll, base = head(ids, h_cat, ix, lm, state, tgt)
                    optim.zero_grad(set_to_none=True)
                    nll.mean().backward()
                    if world > 1:
                        grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                        dist.all_reduce(grad)
                        grad.div_(world)
                        for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                            p.grad.copy_(g.view_as(p))
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                    if it == lr_drop_it:
                        optim.param_groups[0]["lr"] = 0.00065
                    optim.step()
                if (it == 0 or (it + 1) % 32 == 0) and rank == 0:
                    print(
                        f"[pointer] doc_it={it+1}/{n_train_iters} "
                        f"mean_nll={float(nll.detach().mean().item()):.4f} base={float(base.detach().mean().item()):.4f}",
                        flush=True,
                    )
            else:
                # Exact deterministic sliding-window scoring over unseen-repo holdout sessions:
                head.eval()
                with torch.no_grad():
                    state = head.prepare(ids, h_cat)
                    qi_t = torch.as_tensor(qi, device=device, dtype=torch.long)
                    for s0 in range(0, len(qi_t), 256):
                        ix = qi_t[s0:s0 + 256]
                        tgt = ids[ix + 1]
                        lm2 = (h_out[ix] @ W.T).float()
                        nll_ptr, nll_p2 = head(ids, h_cat, ix, lm2, state, tgt)
                        if use_fbt:
                            lm1 = F.log_softmax((h1[ix] @ W.T).float(), dim=-1)
                            nll_p1 = -lm1.gather(1, tgt[:, None])[:, 0]
                        else:
                            nll_p1 = nll_p2
                        b_sum = float(ctok.pb_lens[tgt.cpu().numpy()].sum())
                        stats[0] += nll_p1.double().sum()
                        stats[1] += nll_p2.double().sum()
                        stats[2] += nll_ptr.double().sum()
                        stats[3] += float(ix.numel())
                        stats[4] += b_sum

    if world > 1:
        dist.all_reduce(stats)

    ln2 = math.log(2.0)
    tot_b = max(1.0, float(stats[4].item()))
    bpb_p1 = float(stats[0].item()) / (tot_b * ln2)
    bpb_p2 = float(stats[1].item()) / (tot_b * ln2)
    bpb_ptr = float(stats[2].item()) / (tot_b * ln2)
    fit_info = {
        "use_fbt": bool(use_fbt),
        "d_in": int(d_in),
        "holdout_tokens": int(round(float(stats[3].item()))),
        "holdout_bytes": int(round(float(stats[4].item()))),
        "pass1_base_bpb": round(bpb_p1, 6),
        "pass2_fbt_base_bpb": round(bpb_p2, 6),
        "pass2_fbt_pointer_bpb": round(bpb_ptr, 6),
        "fbt_gain_bpb": round(bpb_p1 - bpb_p2, 6),
        "pointer_gain_bpb": round(bpb_p2 - bpb_ptr, 6),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        os.makedirs(out, exist_ok=True)
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))
        print(f"[pointer holdout] {fit_info}", flush=True)

    return head.eval(), fit_info
