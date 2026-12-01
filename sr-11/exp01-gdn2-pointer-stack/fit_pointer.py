"""Fits `SessionPointer` on frozen `model.hidden` over `--data/train` `<tool_args>` positions."""
import os
import time
import numpy as np
import torch
import torch.distributed as dist

import model as M
from pointer import SessionPointer, tables


def fit(model, ctok, toks, cats, offs, tagger, rank: int, world: int, seed: int, holdout, out: str, smoke_mode: bool = False):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = model.c["hidden"]
    T = model.c["seq_len"]
    eos_id = int(ctok.eos_id)
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    optim = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.005, fused=(device.type == "cuda"))
    rope = M.rope_tables(T, model.c["rope_dim"], model.c["rope_theta"], device)
    et_tok = ctok.token_to_id("<|eot_id|>")
    et = -1 if et_tok is None else int(et_tok)
    rng = np.random.default_rng((seed, 4321, rank))
    hold_set = set(int(x) for x in holdout)
    val = sorted(hold_set)[rank::world]
    train_pool = sorted(set(range(len(offs))) - hold_set)
    if not train_pool:
        train_pool = list(range(len(offs)))
    train_docs = np.asarray(train_pool, dtype=np.int64)

    n_train_it = 6 if smoke_mode else 144
    lr_drop_it = max(2, int(round(0.75 * n_train_it)))
    q_batch = 32 if smoke_mode else 128
    n_rnd_train = 1 if smoke_mode else 3
    n_rnd_val = 1 if smoke_mode else 5
    val_use = val[:2] if smoke_mode else val

    stats = torch.zeros(4, dtype=torch.float64, device=device)
    for it in range(n_train_it + len(val_use)):
        is_train = it < n_train_it
        doc = int(rng.choice(train_docs)) if is_train else int(val_use[it - n_train_it])
        lo, hi = map(int, offs[doc])
        if hi - lo > T:
            lo += int(rng.integers(max(1, hi - lo - T + 1)))
            hi = min(hi, lo + T)
        if hi - lo < 2:
            lo, hi = map(int, offs[0])
            hi = min(hi, lo + T)
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        if lo > int(offs[doc, 0]) and len(ids_np) == T and ids_np[0] != ctok.bos_id and bool(model.c.get("bos_align", True)):
            ids_np = np.concatenate([[int(ctok.bos_id)], ids_np[:-1]])
            tags = np.concatenate([[0], np.array(cats[lo + 1:hi - 1], dtype=np.uint8)])
        else:
            tags = np.array(cats[lo + 1:hi], dtype=np.uint8)
        ids = torch.from_numpy(ids_np).to(device)
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(max(1, len(ids) - 1))
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id=eos_id)
            sk = (~dk) | (ids == et) if et >= 0 else (~dk)
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() / 16.0), sink_local=sk, n_seqs=1,
            ).detach()
            W = model.lm_head.weight.to(h.dtype)
        for _ in range(n_rnd_train if is_train else n_rnd_val):
            ix = torch.tensor(rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch)), dtype=torch.long, device=device)
            lm = (h[ix] @ W.T).float()
            tgt = ids[ix + 1]
            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h, eos_id=eos_id)
                nll, base = head(ids, h, ix, lm, state, tgt)
            if is_train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if world > 1 and dist.is_initialized():
                    grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                    dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                    off_g = 0
                    for p in head.parameters():
                        nm = p.numel()
                        p.grad.copy_(grad[off_g:off_g + nm].view_as(p))
                        off_g += nm
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                if it == lr_drop_it:
                    optim.param_groups[0]["lr"] = 0.00065
                optim.step()
            else:
                b_len = float(ctok.pb_lens[tgt.cpu().numpy()].sum())
                stats += torch.tensor(
                    [float(nll.double().sum().item()), float(base.double().sum().item()), float(nll.numel()), b_len],
                    dtype=torch.float64, device=device,
                )
        if it % 48 == 0 and rank == 0:
            print(f"[pointer] it={it} mean_nll={float(nll.detach().mean()):.4f} base={float(base.detach().mean()):.4f}", flush=True)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    if rank == 0:
        os.makedirs(out, exist_ok=True)
        torch.save(head.state_dict(), os.path.join(out, "pointer.pt"))
        tot_b = max(1.0, float(stats[3].item()))
        ln2 = np.log(2.0)
        print(
            f"[pointer done] fit_s={time.perf_counter()-t0:.2f}s "
            f"holdout_bpb={float(stats[0].item())/(tot_b*ln2):.5f} (base={float(stats[1].item())/(tot_b*ln2):.5f})",
            flush=True,
        )
    return head.eval()
