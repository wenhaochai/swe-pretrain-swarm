import math
import os
import numpy as np
import torch
import torch.distributed as dist
import model as M
from pointer import SessionPointer, tables


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out, smoke_mode: bool = False):
    device = model.embed.weight.device
    dim = model.c["hidden"]
    T = model.c["seq_len"]
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    lr_max, lr_min = 2.5e-3, 2.5e-4
    optim = torch.optim.AdamW(
        head.parameters(), lr=lr_max, weight_decay=0.005, fused=(device.type == "cuda")
    )
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = M.rope_tables(T, r_dim, model.c["rope_theta"], device)
    et_raw = ctok.token_to_id("<|eot_id|>")
    et = -1 if et_raw is None else int(et_raw)

    rng = np.random.default_rng((seed, 4321, rank))
    val = list(holdout)[rank::world]
    train_set = sorted(set(range(len(offs))) - set(holdout))
    if not train_set:
        train_set = list(range(len(offs)))
    train_docs = np.asarray(train_set, dtype=np.int64)

    n_train_iters = 6 if smoke_mode else 224
    stats = torch.zeros(4, dtype=torch.float64, device=device)

    for it in range(n_train_iters + len(val)):
        is_train = it < n_train_iters
        if is_train:
            if len(train_docs) == 0:
                continue
            doc = int(rng.choice(train_docs))
            prog = it / max(1, n_train_iters - 1)
            lr_t = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            optim.param_groups[0]["lr"] = lr_t
        else:
            doc = int(val[it - n_train_iters])

        lo, hi = map(int, offs[doc])
        if hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 2:
            if len(offs) > 0 and int(offs[0][1] - offs[0][0]) >= 2:
                lo, hi = int(offs[0][0]), min(int(offs[0][1]), int(offs[0][0]) + T)
            else:
                continue

        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if not len(qi):
            qi = np.arange(len(ids) - 1)
        if not len(qi):
            continue

        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            sl = (~dk) | (ids == et) if et >= 0 else (~dk)
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                sink_local=sl,
            ).detach()
            W = model.lm_head.weight.to(h.dtype)

        n_rnd = 1 if smoke_mode else (3 if is_train else 5)
        q_batch = min(128, max(16, len(qi))) if smoke_mode else 128
        for _ in range(n_rnd):
            ix = torch.tensor(rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch)), device=device)
            lm = (h[ix] @ W.T).float()
            tgt = ids[ix + 1]
            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h)
                nll, base = head(ids, h, ix, lm, state, tgt)
            if is_train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if world > 1 and dist.is_initialized():
                    grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                    dist.all_reduce(grad)
                    grad.div_(world)
                    for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                optim.step()
            else:
                tok_bytes = float(ctok.pb_lens[tgt.cpu().numpy()].sum())
                stats += torch.tensor(
                    [float(nll.sum().item()), float(base.sum().item()), float(nll.numel()), tok_bytes],
                    dtype=torch.float64,
                    device=device,
                )
        if is_train and (it % 48 == 0 or it == n_train_iters - 1) and rank == 0:
            print(
                f"[pointer] doc_batch={it}/{n_train_iters} lr={optim.param_groups[0]['lr']:.5f} "
                f"mean_nll={float(nll.detach().mean()):.4f} base_nll={float(base.detach().mean()):.4f}",
                flush=True,
            )

    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats)
    if rank == 0:
        tot_b = max(1.0, float(stats[3].item()))
        ptr_bpb = float(stats[0].item()) / (tot_b * math.log(2.0))
        base_bpb = float(stats[1].item()) / (tot_b * math.log(2.0))
        print(
            f"[pointer train-holdout sampled] ptr_bpb={ptr_bpb:.5f} base_bpb={base_bpb:.5f} "
            f"delta={ptr_bpb - base_bpb:+.5f} raw={stats.tolist()}",
            flush=True,
        )
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))

    return head.eval()
