import os
import time
import numpy as np
import torch
import torch.distributed as dist
import model as M
from pointer import SessionPointer, tables


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out, n_steps: int = 160, train_docs_override=None):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    eos_id = int(model.c["eos_id"])
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    optim = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.005, fused=(device.type == "cuda"))
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), float(model.c["rope_theta"]), device)
    et_tok = ctok.token_to_id("<|eot_id|>")
    et = int(et_tok) if et_tok is not None else -1
    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    holdout_set = set(int(i) for i in holdout)
    val = list(holdout)[rank::world]
    if train_docs_override is not None and len(train_docs_override) > 0:
        train_docs = np.asarray([int(i) for i in train_docs_override if int(i) not in holdout_set], dtype=np.int64)
    else:
        train_docs = np.asarray(sorted(set(range(len(offs))) - holdout_set), dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    decay_step = max(1, (3 * int(n_steps)) // 4)
    for it in range(int(n_steps) + len(val)):
        train = it < int(n_steps)
        if train:
            doc = int(rng.choice(train_docs))
        else:
            doc = int(val[it - int(n_steps)])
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
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id=eos_id)
            sl = (~dk) | (ids == et) if et >= 0 else (~dk)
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
                if it == decay_step:
                    optim.param_groups[0]["lr"] = 0.00065
                optim.step()
            else:
                stats += torch.stack((
                    nll.double().sum(),
                    base.double().sum(),
                    torch.as_tensor(nll.numel(), dtype=torch.float64, device=device),
                    torch.as_tensor(int(ctok.pb_lens[tgt.cpu().numpy()].sum()), dtype=torch.float64, device=device),
                ))
        if it % 40 == 0 and rank == 0:
            print(f"[pointer] it={it:3d}/{n_steps} nll={float(nll.detach().mean()):.4f} base={float(base.detach().mean()):.4f}", flush=True)
    if world > 1:
        dist.all_reduce(stats)
    if rank == 0:
        b = max(1.0, float(stats[3].item()))
        ln2 = float(np.log(2.0))
        ptr_bpb = float(stats[0].item()) / (b * ln2)
        base_bpb = float(stats[1].item()) / (b * ln2)
        print(
            f"[pointer done] wall={time.perf_counter()-t0:.2f}s sampled_holdout: "
            f"base={base_bpb:.5f} ptr={ptr_bpb:.5f} delta={ptr_bpb - base_bpb:+.5f}",
            flush=True,
        )
        os.makedirs(out, exist_ok=True)
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))

    return head.eval()
