"""Distributed train-holdout trunk evaluator; no auxiliary prediction module."""
import math
import numpy as np
import torch
import torch.distributed as dist
import model as M


def window_plan(toks, cats, offs, docs, T, eos_id, world):
    # Plans contain offsets, not a second copy of every selected query index.
    S = max(1, T // 2)
    windows = []
    base = [[] for _ in range(world)]
    loads = [0] * world
    for j, doc in enumerate(docs):
        lo, end = map(int, offs[doc])
        end -= int(end > lo and int(toks[end - 1]) == eos_id)
        prev = lo
        while lo + 1 < end:
            hi = min(end, lo + T)
            start = max(lo + 1, prev)
            c = cats[start:hi]
            mask = (c == 6) | (c == 7)
            if mask.any():
                last = hi - int(mask[::-1].argmax())
                cut = min(hi, lo + ((last - lo + 127) // 128) * 128)
                base[j % world].append(len(windows))
                loads[j % world] += cut - lo
                windows.append((lo, start, cut))
            if hi == end:
                break
            prev = hi
            lo += S
    if world > 1 and windows:
        groups = [[] for _ in range(world)]
        total = [0] * world
        for k in sorted(range(len(windows)), key=lambda i: windows[i][0]-windows[i][2]):
            r = min(range(world), key=total.__getitem__)
            groups[r].append(k)
            total[r] += windows[k][2] - windows[k][0]
        if max(total) < max(loads):
            base = [sorted(g) for g in groups]
    return [[windows[k] for k in group] for group in base]


@torch.no_grad()
def eval_trunk_bpb(model, ctok, toks, cats, offs, val_docs, rank: int, world: int) -> tuple[float, int]:
    """Exact distributed unseen-repo `tool_args` BPB (`cats in {6, 7}`)."""
    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    W = model.lm_head.weight

    windows = window_plan(toks, cats, offs, val_docs, T, eos_id, world)[rank]
    W_dt = None
    tot_nll = torch.zeros((), device=device, dtype=torch.float64)
    tot_bytes = 0
    for lo, start, end in windows:
        c = cats[start:end]
        q_pos_np = np.flatnonzero((c == 6) | (c == 7)) + (start - lo - 1)
        ids_np = np.asarray(toks[lo:end], dtype=np.int64)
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

    stats = torch.stack((tot_nll, tot_nll.new_tensor(float(tot_bytes))))
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    all_nll = float(stats[0].item())
    all_bytes = int(round(float(stats[1].item())))
    if all_bytes <= 0:
        return 99.0, 0
    return (all_nll / math.log(2.0)) / float(all_bytes), all_bytes
