"""Exact-shape, stage-local timing for the v1 compiler comparison."""
from collections import defaultdict
from statistics import mean, median

import torch
import torch.distributed as dist

ORDER = 'ABBABAAB'


def summarize(rows):
    groups = defaultdict(dict)
    for stage, t, b, step, arm, ms, gib in rows:
        key = (stage, t, b)
        if step in groups[key] or arm != ORDER[(step - 1) % 8]:
            raise ValueError('duplicate step or unexpected routing')
        groups[key][step] = (arm, ms, gib)
    result = []
    for (stage, t, b), obs in groups.items():
        cycles = []
        for first in range(9, max(obs)-6, 8):
            indices = range(first, first+8)
            if 25 in indices or not all(i in obs for i in indices):
                continue
            cycles.append([obs[i] for i in indices])
        item = dict(stage=stage, T=t, B=b, tokens_per_update=t*b, rows=len(obs), cycles=len(cycles))
        if cycles:
            def ms(c, arm):
                return mean(r[1] for r in c if r[0] == arm)
            item.update(median_ms={a:median(ms(c,a) for c in cycles) for a in 'AB'},
                        max_gib={a:max(g for c in cycles for arm,_,g in c if arm==a) for a in 'AB'},
                        median_A_over_B=median(ms(c,'A')/ms(c,'B') for c in cycles),
                        half_ratios=[median(ms(c[h:h+4],'A')/ms(c[h:h+4],'B') for c in cycles) for h in (0,4)])
        result.append(item)
    return result


def logits_gate(M, model, tok, arms, device):
    original = M._MLP_POST
    training = model.training
    try:
        wrapper = M._M(model, tok, device, 96).eval()
        with torch.inference_mode():
            ids = torch.arange(96, device=device)[None, :] + 4
            ids[0, 41] = tok.eos_id
            M._MLP_POST = M._mlp_and_sconv
            ref = wrapper.logits(ids)
            errors = []
            for arm in 'AB':
                M._MLP_POST = arms[arm]
                errors.append((wrapper.logits(ids)-ref).norm() / ref.norm().clamp_min(1e-12))
            e = torch.stack(errors)
            e = torch.where(torch.isfinite(e), e, torch.inf)
            if dist.is_initialized():
                dist.all_reduce(e, op=dist.ReduceOp.MAX)
            vals = e.tolist()
            if max(vals) > .003:
                raise ValueError(f'inference logits relative-L2 gate failed: {vals}')
            return vals
    finally:
        model.train(training)
        M._MLP_POST = original
