"""Fit the LM/local interpolation gate using only held training sessions."""
import os
import time
import numpy as np
import torch
import torch.distributed as dist
from localexpert import LocalExpert
import mix


@torch.no_grad()
def _extract(M, model, tok, toks, offs, cats, doc_ids, seed, rank, rope):
    device = next(model.parameters()).device
    canon = M.build_transducer_conjugate_tables(tok, tok.vocab_size)[2]
    local = LocalExpert(tok, canon, tok.eos_id)
    records = []
    T = model.c['seq_len']
    rng = np.random.default_rng((seed, rank, 8291))
    W = model.lm_head.weight
    for di in doc_ids:
        a, b = map(int, offs[di]); lo = int(rng.integers(max(1, b-a-T+1))) + a; hi = min(b, lo+T)
        x = torch.as_tensor(np.array(toks[lo:hi], dtype=np.int64), device=device)
        cat = torch.as_tensor(np.array(cats[lo:hi], dtype=np.int32), device=device)
        q = mix.call_positions(x, tok); q = q[q+1 < x.numel()]; q = q[(cat[q+1] == 6) | (cat[q+1] == 7)]
        if q.numel() == 0: continue
        if len(q) > 3072: q = q[torch.from_numpy(np.sort(rng.choice(len(q), 3072, replace=False))).to(device)]
        cu, _, pos, keep = M.doc_boundaries_and_pos(x[None], eos_id=tok.eos_id)
        h = model.hidden(x, rope[0][pos], rope[1][pos], keep, cu, x.numel(),
                         log_pos=torch.log1p(pos.float()/16.), sink_local=~keep | x.eq(model.c['eot_id']))
        idx, sim = local.neighbors(h, x, q)
        W = W.to(h.dtype)
        parts = []
        for j in range(0, len(q), 512):
            sl = slice(j, j+512); qs = q[sl]; lg = (h[qs] @ W.T).float()
            parts.append(mix.signals(lg, idx[sl], sim[sl], x[qs+1]))
        records.append(tuple(torch.cat(v).cpu() for v in zip(*parts)))
    return records


def fit_all(M, model, tok, toks, offs, cats, held, out, rank, world, seed, tmp, rope):
    start = time.monotonic()
    device = next(model.parameters()).device
    records = _extract(M, model, tok, toks, offs, cats, held[rank::world], seed, rank, rope)
    if world > 1:
        # Exchange compact gate examples via the shared training scratch directory.
        here = os.path.join(tmp, 'local-calibration')
        os.makedirs(here, exist_ok=True)
        torch.save(records, os.path.join(here, f'cal.{rank}.pt'))
        del records
        dist.barrier()
        if rank == 0:
            records = []
            for r in range(world):
                path = os.path.join(here, f'cal.{r}.pt')
                records.extend(torch.load(path, map_location='cpu', weights_only=True))
                os.remove(path)
    stats = {}
    if rank == 0:
        gate, stats = mix.fit_gate(records, device, seed)
        os.makedirs(out, exist_ok=True)
        torch.save(gate.state_dict(), os.path.join(out, 'blend.pt'))
        stats['local_calibration_seconds'] = round(time.monotonic() - start, 2)
        print(f'[local calibration] {stats}', flush=True)
    if world > 1: dist.barrier()
    return stats
