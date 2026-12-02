"""In-clock diagnostic: parent chooses weights, both routes evaluate identical states."""
import math
import time

import torch
import torch.distributed as dist

from full_eval import eval_trunk_bpb as full
from trunk_eval import eval_trunk_bpb as prefix


def measure(model, ctok, toks, cats, offs, docs, rank, world, reverse):
    device = model.embed.weight.device
    # First two calls include any process-local setup; neither is a guaranteed cold kernel.
    order = (1, 0, 1, 0, 0, 1) if reverse else (0, 1, 0, 1, 1, 0)
    rows = []
    for route in order:
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        if world > 1:
            dist.barrier()
        start = time.perf_counter()
        score, size = (full, prefix)[route](model, ctok, toks, cats, offs, docs, rank, world)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        wall = torch.tensor(time.perf_counter() - start, dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(wall, op=dist.ReduceOp.MAX)
        rows.append((route, score, size, float(wall.item())))
    return rows


def compare(raw, ema, reverse=False):
    samples = []
    for i, rows in enumerate((raw, ema)):
        expected = (1,0,1,0,0,1) if (i ^ reverse) else (0,1,0,1,1,0)
        if tuple(row[0] for row in rows) != expected:
            raise ValueError('invalid EMA gate chronology')
        if not all(math.isfinite(s) and math.isfinite(w) and w > 0 and n >= 0 for _,s,n,w in rows):
            raise ValueError('invalid EMA gate reading')
        samples.append([[row for row in rows if row[0]==route] for route in (0,1)])
    a, b = samples
    size = a[0][0][2]
    if not all(n==size for rows in (raw,ema) for _,_,n,_ in rows):
        raise ValueError('unequal argument byte totals')
    scores = [[arm[0][1] for arm in state] for state in samples]
    decision = [bool(size and scores[1][k] < scores[0][k] - 1e-5) for k in (0,1)]
    repeat_delta = max(abs(r[1]-arm[0][1]) for state in samples for arm in state for r in arm)
    route_delta = max(abs(s[1]-s[0]) for s in scores)
    # Warm walls exclude each route's first observation in each state.
    warm = [sum(r[3] for state in samples for r in state[k][1:]) for k in (0,1)]
    report = dict(version=1, rows_raw=raw, rows_ema=ema, warm_full_s=warm[0], warm_prefix_s=warm[1],
                  full_uses_ema=decision[0], prefix_uses_ema=decision[1], bytes=size,
                  max_route_delta=route_delta, max_repeat_delta=repeat_delta,
                  comparable=bool(size and route_delta<=1e-6 and repeat_delta<=1e-6 and decision[0]==decision[1]))
    return scores[0][0], scores[1][0], size, report
