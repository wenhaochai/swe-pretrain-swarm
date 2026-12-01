"""Report-only backbone learning curve on fixed windows of reserved TRAIN docs."""
import math
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import model as M


def windows(toks, cats, offs, holdout, rank, world, length, max_docs=2):
    # Up to two docs per rank. Choose the middle of the scored tokens in each
    # doc, not an easy/hard example selected from this model's predictions.
    result = []
    for doc in list(holdout)[rank::world][:max_docs]:
        a, b = map(int, offs[doc]); labels = np.asarray(cats[a:b]); qi = np.flatnonzero((labels == 6) | (labels == 7))
        if not len(qi): continue
        start = max(0, min(len(labels)-length, int(qi[len(qi)//2])-length//2)); stop = min(len(labels), start+length)
        ix = qi[(qi > start) & (qi < stop)]-start
        if len(ix): result.append((np.asarray(toks[a+start:a+stop],dtype=np.int64), ix))
    return result


@torch.no_grad()
def probe(model, tok, examples, device, world):
    total = torch.zeros(3, dtype=torch.float64, device=device)
    W = None
    for ids, ix in examples:
        y = torch.from_numpy(ids).to(device); q = torch.from_numpy(ix).to(device)
        cu, _, pos, dk = M.doc_boundaries_and_pos(y[None], tok.eos_id)
        co, si = M.rope_tables(len(ids), model.c['rope_dim'],model.c['rope_theta'],device)
        h = model.hidden(y,co[pos],si[pos],dk,cu,len(ids),log_pos=torch.log1p(pos.float()/16),sink_local=(~dk)|(y==model.c['eot_id']))
        if W is None: W = model.lm_head.weight.to(h.dtype)
        for qq in q.split(256): total[0] += F.cross_entropy((h[qq-1]@W.T).float(),y[qq],reduction='sum').double()
        total[1] += int(tok.pb_lens[ids[ix]].sum()); total[2] += len(ix)
    if world>1: dist.all_reduce(total)
    nll, nbytes, n = total.tolist(); return round(nll/max(1,nbytes)/math.log(2),7), int(n), int(nbytes)
