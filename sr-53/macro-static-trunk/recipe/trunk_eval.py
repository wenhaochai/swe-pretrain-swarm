"""Distributed train-holdout trunk evaluator; no auxiliary prediction module."""
import math
import numpy as np
import torch
import torch.distributed as dist
import model as M


def balanced_docs(docs, offs, T, world):
    docs = list(docs)
    base = [docs[i::world] for i in range(world)]
    if len(docs) <= world or world == 1:
        return base
    # Potential rows in overlapping windows. No scan of token/category arrays.
    stride = max(1, T // 2)
    costs = []
    for d in docs:
        n = int(offs[d, 1]) - int(offs[d, 0])
        extra = (max(0, n - T) + stride - 1) // stride
        costs.append(n + extra * (T - stride))
    old_max = max(sum(costs[i::world]) for i in range(world))
    loads = [0] * world
    owners = [[] for _ in loads]
    for j in sorted(range(len(docs)), key=costs.__getitem__, reverse=True):
        i = min(range(world), key=loads.__getitem__)
        owners[i].append(j)
        loads[i] += costs[j]
    if max(loads) >= old_max:
        return base
    return [[docs[j] for j in sorted(group)] for group in owners]


@torch.no_grad()
def eval_trunk_bpb(model, ctok, toks, cats, offs, val_docs, rank: int, world: int) -> tuple[float, int]:
    """Exact distributed unseen-repo `tool_args` BPB (`cats in {6, 7}`)."""
    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    W = model.lm_head.weight

    my_docs = balanced_docs(val_docs, offs, T, world)[rank]
    W_dt = None
    tot_nll = torch.zeros((), device=device, dtype=torch.float64)
    tot_bytes = 0
    for doc in my_docs:
        slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        n = shi_ne - slo
        if n < 2:
            continue
        lo, prev_hi = 0, 0
        while True:
            hi = min(n, lo + T)
            cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
            score_from = max(1, prev_hi - lo)
            arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
            if np.any(arg_mask):
                q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                # Include the last target for gather, but skip causal suffixes beyond its tile.
                end = min(hi, lo + ((int(q_pos_np[-1]) + 2 + 127) // 128) * 128)
                ids_np = np.asarray(toks[slo + lo : slo + end], dtype=np.int64)
                ids = torch.from_numpy(ids_np).to(device)
                cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
                sl = (~dk) | (ids == eot_id) if (eot_id is not None and eot_id >= 0) else (~dk)
                h = model.hidden(
                    ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                    log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                    sink_local=sl,
                )
                q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                tgt = ids.index_select(0, q_ix + 1)
                if W_dt is None or W_dt.dtype != h.dtype:
                    W_dt = W.to(h.dtype)
                for c0 in range(0, len(q_ix), 512):
                    qc = q_ix[c0 : c0 + 512]
                    tc = tgt[c0 : c0 + 512]
                    logits = (h.index_select(0, qc) @ W_dt.t()).float()
                    lse = torch.logsumexp(logits, dim=-1)
                    nll = lse - logits.gather(1, tc[:, None])[:, 0]
                    tot_nll.add_(nll.sum())
                tot_bytes += int(pb_lens[ids_np[q_pos_np + 1]].sum())
            if hi >= n:
                break
            prev_hi = hi
            lo += S

    stats = torch.stack((tot_nll, tot_nll.new_tensor(float(tot_bytes))))
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    all_nll = float(stats[0].item())
    all_bytes = int(round(float(stats[1].item())))
    if all_bytes <= 0:
        return 99.0, 0
    return (all_nll / math.log(2.0)) / float(all_bytes), all_bytes
