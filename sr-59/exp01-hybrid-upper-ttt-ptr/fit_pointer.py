"""DDP-parallel fitting of canonical 3-expert SessionPointer on frozen trunk hidden states."""
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import model as M
from pointer import SessionPointer, tables


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out, n_train_iters: int = 128):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = model.c["hidden"]
    T = model.c["seq_len"]
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    optim = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.005, fused=(device.type == "cuda"))
    rope = M.rope_tables(T, model.c["rope_dim"], model.c["rope_theta"], device)
    et = ctok.token_to_id("<|eot_id|>")
    et_id = -1 if et is None else int(et)
    rng = np.random.default_rng((seed, 4321, rank))
    val = list(holdout)[rank::world]
    train_docs = np.asarray(sorted(set(range(len(offs))) - set(holdout)))
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)
    stats = torch.zeros(4, device=device)
    lr_drop_it = max(1, int(round(0.75 * n_train_iters)))

    for it in range(n_train_iters + len(val)):
        is_train = it < n_train_iters
        if is_train:
            doc = int(rng.choice(train_docs))
        else:
            doc = val[it - n_train_iters]
        lo, hi = map(int, offs[doc])
        if hi - lo > T:
            lo += int(rng.integers(max(1, hi - lo - T + 1)))
            hi = min(hi, lo + T)
        if hi - lo < 2:
            lo, hi = map(int, offs[0])
            hi = min(hi, lo + T)
        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1:hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if not len(qi):
            qi = np.arange(len(ids) - 1)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            sl = (~dk) | (ids == et_id) if et_id >= 0 else (~dk)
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
                stats += torch.stack((
                    nll.sum(),
                    base.sum(),
                    torch.as_tensor(nll.numel(), device=device),
                    torch.as_tensor(ctok.pb_lens[tgt.cpu().numpy()].sum(), device=device),
                ))
        if it % 32 == 0 and rank == 0:
            print("[pointer] doc batch", it, "mean nll/base", round(float(nll.detach().mean()), 4), round(float(base.detach().mean()), 4), flush=True)

    if world > 1:
        dist.all_reduce(stats)
    fit_s = round(time.perf_counter() - t0, 2)
    s_list = stats.tolist()
    ln2 = float(np.log(2.0))
    ptr_bpb = (s_list[0] / ln2 / max(1.0, s_list[3])) if s_list[3] > 0 else 0.0
    base_bpb = (s_list[1] / ln2 / max(1.0, s_list[3])) if s_list[3] > 0 else 0.0
    info = {
        "fit_s": fit_s,
        "sampled_ptr_bpb": round(ptr_bpb, 6),
        "sampled_base_bpb": round(base_bpb, 6),
        "sampled_gain_bpb": round(base_bpb - ptr_bpb, 6),
        "sampled_tokens": int(round(s_list[2])),
        "sampled_bytes": int(round(s_list[3])),
    }
    if rank == 0:
        print(
            f"[pointer train-holdout sampled] ptr_bpb={ptr_bpb:.5f} base_bpb={base_bpb:.5f} "
            f"gain={base_bpb - ptr_bpb:+.5f} toks={info['sampled_tokens']} fit_s={fit_s}s",
            flush=True,
        )
        os.makedirs(out, exist_ok=True)
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))
    return head.eval(), info
