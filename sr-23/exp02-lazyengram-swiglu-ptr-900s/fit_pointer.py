"""Distributed unseen-repo SessionPointer fitter (calibrated to unseen-repository neural uncertainty)."""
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
    rank,
    world,
    seed,
    ptr_fit_docs,
    val_docs,
    out,
    n_iters: int = 112,
):
    device = model.embed.weight.device
    dim = model.c["hidden"]
    T = model.c["seq_len"]
    eos_id = int(model.c.get("eos_id", ctok.eos_id))
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut), eos_id=eos_id).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    optim = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.005, fused=device.type == "cuda")
    rope = M.rope_tables(T, model.c["rope_dim"], model.c["rope_theta"], device)
    et = ctok.token_to_id("<|eot_id|>")
    rng = np.random.default_rng((seed, 4321, rank))

    fit_pool = np.asarray(sorted(ptr_fit_docs), dtype=np.int64)
    if len(fit_pool) == 0:
        excl = set(val_docs)
        fit_pool = np.asarray(sorted(set(range(len(offs))) - excl), dtype=np.int64)
    if len(fit_pool) == 0:
        fit_pool = np.arange(len(offs), dtype=np.int64)

    my_val = list(val_docs)[rank::world]
    stats = torch.zeros(4, device=device, dtype=torch.float64)
    lr_drop_it = max(1, (3 * int(n_iters)) // 4)

    for it in range(int(n_iters) + len(my_val)):
        is_train = it < int(n_iters)
        if is_train:
            doc = int(rng.choice(fit_pool))
        else:
            doc = int(my_val[it - int(n_iters)])
        lo, hi = map(int, offs[doc])
        if is_train:
            lo += int(rng.integers(max(1, hi - lo - T + 1)))
        hi = min(hi, lo + T)
        if hi - lo < 2:
            lo, hi = map(int, offs[int(fit_pool[0])])
            hi = min(hi, lo + T)

        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1:hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if not len(qi):
            qi = np.arange(len(ids) - 1)

        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            h = model.hidden(
                ids,
                rope[0][pos],
                rope[1][pos],
                dk,
                cu,
                len(ids),
                log_pos=torch.log1p(pos.float() / 16.0),
                sink_local=(~dk) | (ids == et),
            ).detach()
            W = model.lm_head.weight.to(h.dtype)

        n_rnd = 3 if is_train else 5
        for _ in range(n_rnd):
            q_sz = min(128, max(1, len(qi))) if not is_train else 128
            ix = torch.tensor(rng.choice(qi, size=q_sz, replace=len(qi) < q_sz), device=device, dtype=torch.long)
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
                if it == lr_drop_it:
                    optim.param_groups[0]["lr"] = 0.00065
                optim.step()
            else:
                b_cnt = float(ctok.pb_lens[tgt.cpu().numpy()].sum())
                stats += torch.tensor(
                    [float(nll.double().sum().item()), float(base.double().sum().item()), float(nll.numel()), b_cnt],
                    device=device,
                    dtype=torch.float64,
                )
        if is_train and (it % 32 == 0 or it == int(n_iters) - 1) and rank == 0:
            print(
                f"[pointer] unseen-repo fit step {it + 1}/{n_iters} mean_nll={float(nll.detach().mean()):.4f} base={float(base.detach().mean()):.4f}",
                flush=True,
            )

    if world > 1:
        dist.all_reduce(stats)
    head.eval()
    ln2 = float(np.log(2.0))
    tot_b = max(1.0, float(stats[3].item()))
    ptr_bpb = float(stats[0].item()) / (ln2 * tot_b)
    base_bpb = float(stats[1].item()) / (ln2 * tot_b)
    if rank == 0:
        print(
            f"[pointer unseen-val sampled] ptr_bpb={ptr_bpb:.5f} base_bpb={base_bpb:.5f} "
            f"delta={ptr_bpb - base_bpb:+.5f} toks={int(stats[2].item())} bytes={int(stats[3].item())}",
            flush=True,
        )
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))
    return head, {"ptr_bpb": ptr_bpb, "base_bpb": base_bpb, "delta_bpb": ptr_bpb - base_bpb}
