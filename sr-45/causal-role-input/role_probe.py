"""Report (never select on) the same-checkpoint effect of withholding role IDs."""
import math

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans


@torch.no_grad()
def probe(model, tok, parser, texts, T, device, rank, world):
    stats = torch.zeros(6, dtype=torch.float64, device=device)
    rope = M.rope_tables(T, model.c['rope_dim'], model.c['rope_theta'], device)
    W = model.lm_head.weight.to(torch.bfloat16 if device.type == 'cuda' else torch.float32)
    for d in range(rank, len(texts), world):
        text = texts[d]
        spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
        ids = np.asarray(tok.encode(text), dtype=np.int64)
        if len(ids) <= 1 or not spans:
            continue
        mask = model_output_mask(text, np.asarray(tok.token_offsets(text)), spans)
        prev = 0
        totals = torch.zeros(2, device=device, dtype=torch.float64)
        for lo in range(0, len(ids), max(1, T // 2)):
            hi = min(len(ids), lo + T)
            ix = np.flatnonzero(mask[lo + 1:hi]); ix = ix[ix + lo + 1 >= prev]; prev = hi
            if len(ix):
                window = ids[lo:hi]
                y = torch.from_numpy(window).to(device)
                roles = torch.from_numpy(parser.tag(window)).to(device)
                cu, _, pos, dk = M.doc_boundaries_and_pos(y[None], tok.eos_id)
                cos, sin = rope[0][pos], rope[1][pos]
                lp, sink = torch.log1p(pos.float()/16), ((~dk) | (y == model.c['eot_id']))
                ix_t = torch.from_numpy(ix).to(device)
                for arm, role in enumerate((roles, torch.zeros_like(roles))):
                    h = model.hidden(y, cos, sin, dk, cu, len(window), log_pos=lp, sink_local=sink, role_ids=role)
                    for chunk in ix_t.split(512):
                        totals[arm] += F.cross_entropy((h[chunk] @ W.T).float(), y[chunk+1], reduction='sum').double()
                stats[5] += len(ix)
            if hi == len(ids): break
        stats[:2] += totals
        stats[2] += span_bytes(text, spans)
        stats[3] += (totals[0] < totals[1]).double()
        stats[4] += 1
    if world > 1: dist.all_reduce(stats)
    if rank == 0:
        on, off, nbytes, wins, docs, npos = stats.tolist()
        scale = max(1, nbytes)*math.log(2)
        print('[role train-holdout]', dict(on_bpb=on/scale, off_bpb=off/scale, gain_bpb=(off-on)/scale,
              wins=int(wins), docs=int(docs), tokens=int(npos), bytes=int(nbytes)), flush=True)
