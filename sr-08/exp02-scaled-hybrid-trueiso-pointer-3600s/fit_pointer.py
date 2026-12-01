import math
import os
import numpy as np
import torch
import torch.distributed as dist
import model as M
from pointer import SessionPointer, tables


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out, n_train_docs=200):
    device = model.embed.weight.device
    dim = model.c['hidden']
    T = model.c['seq_len']
    d_qk = 96 if dim >= 768 else 64
    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut), d_qk=d_qk).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    base_lr = 0.002
    min_lr = 0.00025
    optim = torch.optim.AdamW(head.parameters(), lr=base_lr, weight_decay=0.005, fused=device.type == 'cuda')
    rope = M.rope_tables(T, model.c['rope_dim'], model.c['rope_theta'], device)
    et = ctok.token_to_id('<|eot_id|>')
    rng = np.random.default_rng((seed, 4321, rank))
    val = list(holdout)[rank::world]
    avail = sorted(set(range(len(offs))) - set(holdout))
    if not avail:
        avail = list(range(len(offs)))
    train_docs = np.asarray(avail)
    stats = torch.zeros(4, device=device)
    n_tr = max(4, int(n_train_docs))
    for it in range(n_tr + len(val)):
        train = it < n_tr
        if train:
            doc = int(rng.choice(train_docs))
            prog = it / float(max(1, n_tr - 1))
            cur_lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
            optim.param_groups[0]['lr'] = cur_lr
        else:
            doc = val[it - n_tr]
        lo, hi = map(int, offs[doc])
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
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() / 16.),
                sink_local=(~dk) | (ids == et) if (et is not None and et >= 0) else (~dk),
            ).detach()
            W = model.lm_head.weight.to(h.dtype)
        n_rnds = 4 if train else 5
        for rnd in range(n_rnds):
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
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.)
                optim.step()
            else:
                stats += torch.stack((
                    nll.sum(),
                    base.sum(),
                    torch.as_tensor(nll.numel(), device=device),
                    torch.as_tensor(ctok.pb_lens[tgt.cpu().numpy()].sum(), device=device),
                ))
        if it % 40 == 0 and rank == 0:
            print('[pointer] doc batch', it, 'mean nll/base', float(nll.detach().mean()), float(base.detach().mean()), flush=True)
    if world > 1:
        dist.all_reduce(stats)
    if rank == 0:
        tot_b = max(1.0, float(stats[3].item()))
        ptr_bpb = float(stats[0].item()) / tot_b / math.log(2.0)
        base_bpb = float(stats[1].item()) / tot_b / math.log(2.0)
        print(
            f'[pointer train-holdout sampled] nll/base/tokens/bytes={stats.tolist()} '
            f'ptr_bpb={ptr_bpb:.5f} base_bpb={base_bpb:.5f} gain_bpb={base_bpb - ptr_bpb:+.5f}',
            flush=True,
        )
        os.makedirs(out, exist_ok=True)
        torch.save(head.state_dict(), os.path.join(out, 'pointer.pt'))

    return head.eval()
