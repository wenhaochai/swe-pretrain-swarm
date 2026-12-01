"""Fit sr-45/sr-46 SessionPointer on frozen trunk hidden states (distributed 8xH100 or CPU)."""
import os
import numpy as np
import torch
import torch.distributed as dist

import model as M
from pointer import SessionPointer, tables


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out, n_iters=128, ptr_fit_docs=None):
    device = model.embed.weight.device
    dim = model.c["hidden"]
    T = model.c["seq_len"]
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    optim = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.02, fused=(device.type == "cuda"))
    rope = M.rope_tables(T, model.c["rope_dim"], model.c["rope_theta"], device)
    et = ctok.token_to_id("<|eot_id|>")
    et = -1 if et is None else int(et)
    rng = np.random.default_rng((seed, 4321, rank))
    val = list(holdout)[rank::world]
    if ptr_fit_docs is not None and len(ptr_fit_docs) >= 16:
        train_docs = np.asarray(sorted(int(x) for x in ptr_fit_docs))
    else:
        train_docs = np.asarray(sorted(set(range(len(offs))) - set(holdout)))
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs))
    stats = torch.zeros(4, device=device)
    model.eval()
    for it in range(n_iters + len(val)):
        is_train = it < n_iters
        if is_train:
            doc = int(rng.choice(train_docs))
        else:
            doc = val[it - n_iters]
        lo, hi = map(int, offs[doc])
        lo += int(rng.integers(max(1, hi - lo - T + 1)))
        hi = min(hi, lo + T)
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
            sl = (~dk) | (ids == et) if et >= 0 else (~dk)
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() / 16.0), sink_local=sl,
            ).detach()
            W = model.lm_head.weight.to(h.dtype)
        for _ in range(3 if is_train else 5):
            ix = torch.tensor(rng.choice(qi, size=128, replace=len(qi) < 128), device=device)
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
                if it == int(0.75 * n_iters):
                    optim.param_groups[0]["lr"] = 0.00065
                optim.step()
            else:
                stats += torch.stack((
                    nll.sum(),
                    base.sum(),
                    torch.as_tensor(nll.numel(), device=device, dtype=torch.float32),
                    torch.as_tensor(ctok.pb_lens[tgt.cpu().numpy()].sum(), device=device, dtype=torch.float32),
                ))
        if it % max(1, n_iters // 4) == 0 and rank == 0:
            print("[pointer] doc batch", it, "mean nll/base", float(nll.detach().mean()), float(base.detach().mean()), flush=True)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats)
    if rank == 0:
        nll_s, base_s, ntok_s, nbyt_s = stats.tolist()
        if nbyt_s > 0:
            bpb_ptr = (nll_s / np.log(2.0)) / nbyt_s
            bpb_base = (base_s / np.log(2.0)) / nbyt_s
            print(
                f"[pointer train-holdout sampled] bpb_ptr={bpb_ptr:.6f} bpb_base={bpb_base:.6f} "
                f"delta={bpb_ptr - bpb_base:+.6f} toks={int(ntok_s)} bytes={int(nbyt_s)}",
                flush=True,
            )
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))
    return head.eval()
