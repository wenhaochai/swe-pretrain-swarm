import math
import os
import numpy as np
import torch
import torch.distributed as dist
import model as M
from pointer import SessionPointer, tables


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out):
    device = model.embed.weight.device
    dim = model.c["hidden"]
    T = model.c["seq_len"]
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    lr_max, lr_min = 0.0025, 0.0003
    optim = torch.optim.AdamW(head.parameters(), lr=lr_max, weight_decay=0.005, fused=(device.type == "cuda"))
    rope = M.rope_tables(T, model.c["rope_dim"], model.c["rope_theta"], device)
    et = ctok.token_to_id("<|eot_id|>")
    rng = np.random.default_rng((seed, 4321, rank))
    val = list(holdout)[rank::world]
    holdout_set = set(holdout)
    train_docs = np.asarray([i for i in range(len(offs)) if i not in holdout_set], dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)
    n_train = 180 if (device.type == "cuda" and T >= 4096) else 8
    stats = torch.zeros(4, device=device, dtype=torch.float64)
    for it in range(n_train + len(val)):
        train = it < n_train
        if train:
            prog = it / max(1, n_train - 1)
            optim.param_groups[0]["lr"] = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            doc = int(rng.choice(train_docs))
        else:
            doc = int(val[it - n_train])
        lo, hi = map(int, offs[doc])
        if hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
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
            val_state = None if train else head.prepare(ids, h)
        for rnd in range(3 if train else 5):
            ix = torch.tensor(rng.choice(qi, size=128, replace=len(qi) < 128), device=device, dtype=torch.long)
            lm = (h[ix] @ W.T).float()
            tgt = ids[ix + 1]
            with torch.set_grad_enabled(train):
                state = head.prepare(ids, h) if train else val_state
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
                pb_b = float(ctok.pb_lens[tgt.cpu().numpy()].sum())
                stats += torch.tensor(
                    [float(nll.sum().item()), float(base.sum().item()), float(nll.numel()), pb_b],
                    device=device,
                    dtype=torch.float64,
                )
        if train and (it % 45 == 0) and rank == 0:
            print(
                f"[pointer] iter={it}/{n_train} lr={optim.param_groups[0]['lr']:.5f} "
                f"nll={float(nll.detach().mean()):.4f} base={float(base.detach().mean()):.4f}",
                flush=True,
            )
    if world > 1:
        dist.all_reduce(stats)
    if rank == 0:
        tot_b = max(1.0, float(stats[3].item()))
        ptr_bpb = float(stats[0].item()) / (tot_b * math.log(2.0))
        base_bpb = float(stats[1].item()) / (tot_b * math.log(2.0))
        print(
            f"[pointer holdout sampled] base_bpb={base_bpb:.5f} -> ptr_bpb={ptr_bpb:.5f} "
            f"(delta={ptr_bpb - base_bpb:+.5f}, tokens={int(stats[2].item())}, bytes={int(tot_b)})",
            flush=True,
        )
        os.makedirs(out, exist_ok=True)
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))

    return head.eval()
