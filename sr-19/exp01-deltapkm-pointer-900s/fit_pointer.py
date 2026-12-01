"""8-GPU Parallel Fitting of 4-Channel `SessionPointer` on `/data/train` (`sr-19/exp01`)."""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import model as M
from pointer import SessionPointer, tables


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out, n_train_iters: int = 224, smoke_mode: bool = False):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    canon_k, em_tbl = tables(ctok, tagger.canon_lut)
    head = SessionPointer(dim, canon_k, em_tbl, eos_id=int(ctok.eos_id)).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    lr_max, lr_min = 0.0025, 0.00025
    optim = torch.optim.AdamW(head.parameters(), lr=lr_max, weight_decay=0.005, fused=(device.type == "cuda"))
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = M.rope_tables(T, r_dim, model.c["rope_theta"], device)
    et_raw = ctok.token_to_id("<|eot_id|>")
    et = -1 if et_raw is None else int(et_raw)

    rng = np.random.default_rng((seed, 4321, rank))
    val = list(holdout)[rank::world]
    if smoke_mode:
        n_train_iters = 4
        val = val[:1]
    train_set = sorted(set(range(len(offs))) - set(holdout))
    if not train_set:
        train_set = list(range(len(offs)))
    train_docs = np.asarray(train_set, dtype=np.int64)

    n_rounds_tr = 1 if smoke_mode else 4
    n_rounds_val = 1 if smoke_mode else 5
    q_batch = 32 if smoke_mode else 128
    stats = torch.zeros(4, dtype=torch.float64, device=device)

    for it in range(n_train_iters + len(val)):
        is_train = it < n_train_iters
        if is_train:
            doc = int(rng.choice(train_docs))
        else:
            doc = int(val[it - n_train_iters])
        lo, hi = map(int, offs[doc])
        if smoke_mode:
            hi = min(hi, lo + min(T, 512))
        else:
            lo += int(rng.integers(max(1, hi - lo - T + 1)))
            hi = min(hi, lo + T)
        if hi - lo < 2:
            lo, hi = map(int, offs[0])
            hi = min(hi, lo + (min(T, 512) if smoke_mode else T))
        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if not len(qi):
            qi = np.arange(max(1, len(ids) - 1))

        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            sink_loc = (~dk) | (ids == et) if et >= 0 else (~dk)
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() / 16.0), sink_local=sink_loc, n_seqs=1,
            ).detach()
            W = model.lm_head.weight.to(h.dtype)

        if is_train:
            prog = float(it) / float(max(1, n_train_iters - 1))
            lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            optim.param_groups[0]["lr"] = lr_cur

        for _ in range(n_rounds_tr if is_train else n_rounds_val):
            ix = torch.tensor(rng.choice(qi, size=q_batch, replace=len(qi) < q_batch), dtype=torch.long, device=device)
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
                    dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                    for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                optim.step()
            else:
                pb_b = float(ctok.pb_lens[tgt.cpu().numpy()].sum())
                stats += torch.tensor(
                    [float(nll.double().sum().item()), float(base.double().sum().item()), float(nll.numel()), pb_b],
                    dtype=torch.float64, device=device,
                )
        if is_train and (it % 64 == 0 or it == n_train_iters - 1) and rank == 0:
            print(f"[pointer] it={it}/{n_train_iters} lr={optim.param_groups[0]['lr']:.5f} nll={float(nll.detach().mean().item()):.4f} base={float(base.detach().mean().item()):.4f}", flush=True)

    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    s_list = stats.cpu().tolist()
    ln2 = math.log(2.0)
    tot_b = max(1.0, s_list[3])
    ptr_bpb = (s_list[0] / ln2) / tot_b
    trk_bpb = (s_list[1] / ln2) / tot_b
    info = {
        "tokens": int(round(s_list[2])),
        "bytes": int(round(s_list[3])),
        "trunk_bpb": round(trk_bpb, 6),
        "pointer_bpb": round(ptr_bpb, 6),
        "gain_bpb": round(trk_bpb - ptr_bpb, 6),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        os.makedirs(out, exist_ok=True)
        print(f"[pointer holdout] {info}", flush=True)
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))
    return head.eval(), info
