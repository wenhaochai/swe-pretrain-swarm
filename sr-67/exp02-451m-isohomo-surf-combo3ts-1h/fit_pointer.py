"""Fast 8-GPU DDP fitting of SessionPointer v2 on training docs, evaluated on unseen train holdout docs."""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import model as M
from pointer import SessionPointer, tables


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out, n_iters: int = 160, fit_docs=None):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    optim = torch.optim.AdamW(head.parameters(), lr=0.0022, weight_decay=0.005, fused=(device.type == "cuda"))
    rope = M.rope_tables(T, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)
    et = ctok.token_to_id("<|eot_id|>")
    et = -1 if et is None else int(et)
    rng = np.random.default_rng((seed, 4321, rank))
    val = list(holdout)[rank::world]
    if fit_docs is not None and len(fit_docs) >= 8:
        train_docs = np.asarray(sorted(set(int(d) for d in fit_docs) - set(holdout)), dtype=np.int64)
        fit_src = f"unseen_holdout({len(train_docs)})"
    else:
        train_docs = np.asarray(sorted(set(range(len(offs))) - set(holdout)), dtype=np.int64)
        fit_src = f"train_docs({len(train_docs)})"
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs))
    stats = torch.zeros(4, device=device)

    for it in range(n_iters + len(val)):
        is_train = it < n_iters
        doc = int(rng.choice(train_docs)) if is_train else int(val[it - n_iters])
        lo, hi = map(int, offs[doc])
        if hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 2:
            lo, hi = map(int, offs[0])
            hi = min(hi, lo + T)
        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if not len(qi):
            qi = np.arange(len(ids) - 1)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            sink_loc = (~dk) | (ids == et) if et >= 0 else (~dk)
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() / 16.0), sink_local=sink_loc,
            ).detach()
            W = model.lm_head.weight.to(h.dtype)

        n_rnd = 3 if is_train else 5
        for _ in range(n_rnd):
            ix = torch.tensor(rng.choice(qi, size=128, replace=len(qi) < 128), device=device, dtype=torch.long)
            lm = (h[ix] @ W.T).float()
            tgt = ids[ix + 1]
            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h)
                nll, base = head(ids, h, ix, lm, state, tgt)
            if is_train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if world > 1:
                    grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                    dist.all_reduce(grad)
                    grad.div_(world)
                    for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                if it == int(n_iters * 0.72):
                    optim.param_groups[0]["lr"] = 0.00065
                optim.step()
            else:
                stats += torch.stack((
                    nll.sum(),
                    base.sum(),
                    torch.as_tensor(nll.numel(), device=device, dtype=torch.float32),
                    torch.as_tensor(ctok.pb_lens[tgt.cpu().numpy()].sum(), device=device, dtype=torch.float32),
                ))
        if is_train and it % 40 == 0 and rank == 0:
            print(f"[pointer_v2 {fit_src}] it={it}/{n_iters} nll={float(nll.detach().mean()):.4f} base={float(base.detach().mean()):.4f}", flush=True)

    if world > 1:
        dist.all_reduce(stats)
    if rank == 0:
        s_nll, s_base, s_tok, s_byt = stats.tolist()
        ln2 = math.log(2.0)
        bpb_ptr = s_nll / max(1.0, s_byt) / ln2
        bpb_base = s_base / max(1.0, s_byt) / ln2
        print(
            f"[pointer_v2 holdout] base_bpb={bpb_base:.5f} ptr_bpb={bpb_ptr:.5f} "
            f"delta={bpb_ptr - bpb_base:+.5f} toks={int(s_tok)} bytes={int(s_byt)} wall={time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))
    return head.eval()
