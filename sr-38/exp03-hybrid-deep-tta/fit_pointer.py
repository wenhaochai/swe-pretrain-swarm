import math
import os
import numpy as np
import torch
import torch.distributed as dist
import model as M
from pointer import SessionPointer, tables


def fit(
    model, ctok, toks, cats, offs, tagger, rank, world, seed,
    holdout, out, ptr_fit_docs=None, n_iters: int = 256,
):
    """Train SessionPointer on unseen-repo `ptr_fit_docs` (eliminating multi-epoch trunk
    memorization overconfidence bias in the `lm_top`/`lm_ent` gate) and evaluate on disjoint
    unseen-repo `holdout` (`cal_eval_docs`).
    """
    device = model.embed.weight.device
    dim = model.c["hidden"]
    T = model.c["seq_len"]
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    lr_max, lr_min = 0.002, 0.0003
    optim = torch.optim.AdamW(
        head.parameters(), lr=lr_max, weight_decay=0.01, fused=(device.type == "cuda"),
    )
    rope = M.rope_tables(T, model.c["rope_dim"], model.c["rope_theta"], device)
    et = ctok.token_to_id("<|eot_id|>")
    rng = np.random.default_rng((seed, 4321, rank))
    val = list(holdout)[rank::world]
    if ptr_fit_docs is not None and len(ptr_fit_docs) > 0:
        fit_pool = np.asarray(sorted(set(int(x) for x in ptr_fit_docs)), dtype=np.int64)
        pool_tag = f"unseen_ptr_fit({len(fit_pool)})"
    else:
        fit_pool = np.asarray(sorted(set(range(len(offs))) - set(holdout)), dtype=np.int64)
        pool_tag = f"train_fallback({len(fit_pool)})"
    if len(fit_pool) == 0:
        fit_pool = np.arange(len(offs), dtype=np.int64)

    n_iters = max(1, int(n_iters))
    if rank == 0:
        print(
            f"[pointer] fitting SessionPointer on {pool_tag} for {n_iters} iters "
            f"(eval on {len(holdout)} unseen cal_eval docs)...",
            flush=True,
        )

    stats = torch.zeros(4, device=device)
    for it in range(n_iters + len(val)):
        train = it < n_iters
        if train:
            doc = int(rng.choice(fit_pool))
            prog = float(it) / float(max(1, n_iters - 1))
            lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            optim.param_groups[0]["lr"] = lr_cur
        else:
            doc = int(val[it - n_iters])
        lo, hi = map(int, offs[doc])
        if train:
            lo += int(rng.integers(max(1, hi - lo - T + 1)))
        else:
            lo = max(lo, hi - T)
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
            sl = (~dk) | (ids == et) if (et is not None and et >= 0) else (~dk)
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() / 16.0), sink_local=sl,
            ).detach()
            W = model.lm_head.weight.to(h.dtype)
        for _ in range(3 if train else 5):
            ix = torch.tensor(rng.choice(qi, size=128, replace=len(qi) < 128), device=device)
            lm = (h[ix] @ W.T).float()
            tgt = ids[ix + 1]
            with torch.set_grad_enabled(train):
                state = head.prepare(ids, h)
                nll, base = head(ids, h, ix, lm, state, tgt)
            if train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if world > 1:
                    grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                    dist.all_reduce(grad)
                    grad.div_(world)
                    for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                optim.step()
            else:
                stats += torch.stack((
                    nll.sum(),
                    base.sum(),
                    torch.as_tensor(nll.numel(), device=device, dtype=torch.float32),
                    torch.as_tensor(ctok.pb_lens[tgt.cpu().numpy()].sum(), device=device, dtype=torch.float32),
                ))
        if train and (it % 64 == 0 or it == n_iters - 1) and rank == 0:
            print(
                f"[pointer] iter {it:3d}/{n_iters} lr={optim.param_groups[0]['lr']:.5f} "
                f"nll={float(nll.detach().mean().item()):.4f} base={float(base.detach().mean().item()):.4f}",
                flush=True,
            )
    if world > 1:
        dist.all_reduce(stats)
    if rank == 0:
        nll_s, base_s, n_tok, n_byt = stats.tolist()
        ln2 = math.log(2.0)
        bpb_ptr = nll_s / max(1.0, n_byt * ln2)
        bpb_base = base_s / max(1.0, n_byt * ln2)
        print(
            f"[pointer unseen-cal_eval] bpb_base={bpb_base:.5f} -> bpb_ptr={bpb_ptr:.5f} "
            f"(delta={bpb_ptr - bpb_base:+.5f}) toks={int(n_tok)} bytes={int(n_byt)}",
            flush=True,
        )
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))

    return head.eval()
