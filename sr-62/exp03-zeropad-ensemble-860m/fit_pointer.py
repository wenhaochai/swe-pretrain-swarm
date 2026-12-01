import math
import os
import numpy as np
import torch
import torch.distributed as dist
import model as M
from pointer import SessionPointer, tables, extract_field_ids


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out, n_iters=384):
    device = model.embed.weight.device
    dim = model.c['hidden']
    T = model.c['seq_len']
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    lr_max = 0.0025
    lr_min = 0.00025
    optim = torch.optim.AdamW(head.parameters(), lr=lr_max, weight_decay=0.005, fused=device.type == 'cuda')
    rope = M.rope_tables(T, model.c['rope_dim'], model.c['rope_theta'], device)
    en = ctok.token_to_id('<tool_call>')
    ex = ctok.token_to_id('</tool_call>')
    et = ctok.token_to_id('<|eot_id|>')
    en_i = -1 if en is None else int(en)
    ex_i = -1 if ex is None else int(ex)
    et_i = -1 if et is None else int(et)
    rng = np.random.default_rng((seed, 4321, rank))
    val = list(holdout)[rank::world]
    train_docs = np.asarray(sorted(set(range(len(offs))) - set(holdout)))
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs))
    stats = torch.zeros(4, device=device)
    for it in range(n_iters + len(val)):
        train = it < n_iters
        if train:
            doc = int(rng.choice(train_docs))
        else:
            doc = val[it - n_iters]
        lo, hi = map(int, offs[doc])
        lo += int(rng.integers(max(1, hi - lo - T + 1)))
        hi = min(hi, lo + T)
        if hi - lo < 2:
            lo, hi = map(int, offs[0])
            hi = min(hi, lo + T)
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        field_ids = extract_field_ids(ids_np.tolist(), ctok.pb, en_i, ex_i, et_i).to(device)
        tags = np.array(cats[lo + 1:hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if not len(qi):
            qi = np.arange(len(ids) - 1)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() / 16.0),
                sink_local=(~dk) | (ids == et_i) if et_i >= 0 else (~dk),
            ).detach()
            W = model.lm_head.weight.to(h.dtype)
        for rnd in range(3 if train else 5):
            ix = torch.tensor(rng.choice(qi, size=128, replace=len(qi) < 128), device=device)
            lm = (h[ix] @ W.T).float()
            tgt = ids[ix + 1]
            with torch.set_grad_enabled(train):
                state = head.prepare(ids, h)
                nll, base = head(ids, h, ix, lm, state, tgt, field_ids=field_ids)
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
                prog = float(it) / max(1.0, float(n_iters - 1))
                lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
                optim.param_groups[0]['lr'] = lr_cur
                optim.step()
            else:
                stats += torch.stack((
                    nll.sum(),
                    base.sum(),
                    torch.as_tensor(nll.numel(), device=device, dtype=torch.float32),
                    torch.as_tensor(ctok.pb_lens[tgt.cpu().numpy()].sum(), device=device, dtype=torch.float32),
                ))
        if it % 64 == 0 and rank == 0:
            print('[pointer_v2] doc batch', it, 'mean nll/base', float(nll.mean()), float(base.mean()), flush=True)
    if world > 1:
        dist.all_reduce(stats)
    if rank == 0:
        os.makedirs(out, exist_ok=True)
        nll_s, base_s, tok_s, byt_s = stats.tolist()
        ptr_bpb = nll_s / max(1.0, byt_s) / math.log(2.0)
        base_bpb = base_s / max(1.0, byt_s) / math.log(2.0)
        print(
            f'[pointer_v2 holdout sampled] base_bpb={base_bpb:.5f} ptr_bpb={ptr_bpb:.5f} '
            f'gain={ptr_bpb - base_bpb:+.5f} toks={int(tok_s)} bytes={int(byt_s)}',
            flush=True,
        )
        torch.save(head.state_dict(), os.path.join(out, 'pointer.pt'))

    return head.eval()
