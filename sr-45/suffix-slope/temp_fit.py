"""Fit-only selection of a tool-call inverse temperature on reserved TRAIN sessions."""
import math
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.functional import cross_entropy

from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
from online_temp import scales

# Order breaks exact ties in favor of the unmodified parent.
FIXED = tuple((f"fixed_{i/40:.3f}", i/40, False) for i in range(32, 49) if i != 40)
ARMS = (("identity", 1.0, False), *FIXED, ("adaptive_1.00", 1.0, True))


def reserve_ids(n, seed, fit, confirm, smoke_mode=False):
    """Disjoint random source IDs; leave at least 7/8 of even small corpora for parents."""
    cap = 4 if smoke_mode else 64
    fit = min(cap, max(0, fit))
    confirm = min(cap, max(0, confirm))
    k = min(n // 8, fit + confirm)
    if not fit or k < 1 + bool(confirm):
        return [], []
    nfit = min(fit, max(1, min(k - bool(confirm), round(k * fit / (fit + confirm)))))
    ids = np.random.default_rng((seed, 70937)).choice(n, size=k, replace=False).tolist()
    return ids[:nfit], ids[nfit:]


def _window(wrap, text, limit):
    """One bounded window containing complete argument spans; never count partial bytes."""
    calls = tool_call_spans(text, assistant_spans(text))
    args = tool_args_spans(text, calls)
    if not args:
        return None
    ids = wrap.tokenize(text)
    offsets = np.asarray(wrap.token_offsets(text), dtype=np.int64).reshape(-1, 2)
    if len(ids) < 2 or len(offsets) != len(ids):
        return None
    # Center the sample near the cumulative argument-byte midpoint rather
    # than measuring only the first (often exploratory) tool action. Prefer
    # calls close to the midpoint that leave room for their opener.
    ends = offsets[:, 1]
    starts = np.asarray([a for a, _ in calls])
    byte_counts = np.asarray([len(text[a:b].encode("utf-8")) for a, b in args])
    midpoint = byte_counts.sum() / 2
    byte_ends = np.cumsum(byte_counts)
    distance = np.maximum(0, np.maximum(midpoint - byte_ends, byte_ends - byte_counts - midpoint))
    for j in np.argsort(distance, kind="stable"):
        a, b = args[j]
        call_start = starts[np.searchsorted(starts, a, side="right") - 1]
        first = int(np.searchsorted(ends, call_start, side="right"))
        stop = int(np.searchsorted(ends, b, side="left")) + 1
        if stop - first <= limit:
            lo = max(0, stop - limit, min(first - limit // 2, len(ids) - limit))
            break
    else:
        return None
    hi = min(len(ids), lo + limit)
    offsets = offsets[lo:hi]
    # Limit byte totals to spans whose every corresponding target has a
    # prediction in this window (first token is context, not a target).
    spans = [(a, b) for a, b in args if offsets[0, 1] <= a < b <= offsets[-1, 1]]
    targets = np.flatnonzero(model_output_mask(text, offsets, spans))
    if not len(targets):
        return None
    assert targets[0] > 0
    return ids[lo:hi], targets, span_bytes(text, spans)


@torch.no_grad()
def _measure(wrap, docs, limit, device, rank, world, use_ddp):
    # Per-session sums allow paired comparisons without moving logits across ranks.
    stats = torch.zeros((len(docs), 3 + len(ARMS)), dtype=torch.float64, device=device)
    for i in range(rank, len(docs), world):
        example = _window(wrap, docs[i][1], limit)
        if example is None:
            continue
        token_ids, targets, nbytes = example
        ids = torch.as_tensor(token_ids, dtype=torch.long, device=device)
        logits = wrap.logits(ids[None])[0]  # already includes dyn/pointer/rendercopy
        q = torch.as_tensor(targets - 1, device=device)
        idx, adaptive = scales(ids, logits, wrap._enter_id, wrap._leave_id,
                               wrap.eot_id, wrap.eos_id, 1.0, True)
        active = torch.zeros_like(ids, dtype=torch.bool)
        active[idx] = True
        online = logits.new_ones(len(ids))
        online[idx] = adaptive
        stats[i, 0], stats[i, 1], stats[i, 2] = nbytes, len(q), active[q].sum()
        for rows in q.split(128):
            z = logits.index_select(0, rows)
            y = ids[rows + 1]
            for j, (_, beta, adapt) in enumerate(ARMS):
                if adapt:
                    arm = z * online[rows, None]
                elif beta != 1.0:
                    arm = z * torch.where(active[rows, None], beta, 1.0).to(z.dtype)
                else:
                    arm = z
                stats[i, 3+j] += cross_entropy(arm, y, reduction="none").sum(dtype=torch.float64)
        del logits
    if use_ddp and len(docs):
        dist.all_reduce(stats)
    raw = stats.cpu().numpy()
    totals = raw.sum(axis=0)
    denom = math.log(2) * totals[0]
    def bpb(nats, den):
        return float(nats / den) if den and np.isfinite(nats) else None
    return {
        "source_ids": [i for i, _ in docs], "scored_docs": int(np.count_nonzero(raw[:, 0])),
        "args_bytes": int(totals[0]), "args_tokens": int(totals[1]), "active_args_tokens": int(totals[2]),
        "bpb": {name: bpb(totals[3+j], denom) for j, (name, _, _) in enumerate(ARMS)},
        "per_doc": [{"source_id": doc[0], "args_bytes": int(row[0]), "args_tokens": int(row[1]),
                     "bpb": {name: bpb(row[3+j], math.log(2) * row[0])
                             for j, (name, _, _) in enumerate(ARMS)}} for doc, row in zip(docs, raw)],
    }


def fit_temperature(wrap, fit_docs, confirm_docs, seq_len, device, rank, world, use_ddp, smoke_mode=False):
    t0 = time.perf_counter()
    source_ids = [i for i, _ in fit_docs + confirm_docs]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("temperature reserve source IDs must be unique and disjoint")
    limit = min(seq_len, 1024 if smoke_mode else 4096)
    fit = _measure(wrap, fit_docs, limit, device, rank, world, use_ddp)
    finite = [a for a in ARMS if fit["bpb"][a[0]] is not None]
    eligible = finite if fit["active_args_tokens"] and fit["bpb"]["identity"] is not None else []
    chosen = min(eligible, key=lambda a: fit["bpb"][a[0]]) if eligible else ARMS[0]
    fixed = [a for a in eligible if not a[2]]
    fixed_name = min(fixed, key=lambda a: fit["bpb"][a[0]])[0] if fixed else "identity"
    name, beta, adaptive = chosen
    # Selection is now final: do not gate or retune based on confirmation.
    confirm = _measure(wrap, confirm_docs, limit, device, rank, world, use_ddp)
    for part in (fit, confirm):
        b = part["bpb"]
        part["gain_vs_identity_bpb"] = {k: b["identity"] - v if v is not None and b["identity"] is not None else None
                                        for k, v in b.items()}
        part["adaptive_gain_vs_fit_best_fixed_bpb"] = (b[fixed_name] - b["adaptive_1.00"]
            if b[fixed_name] is not None and b["adaptive_1.00"] is not None else None)
    return {"beta": beta, "adaptive": adaptive}, {
        "status": "fit" if eligible else "no_usable_fit_data", "selected": name,
        "fit_best_fixed": fixed_name, "window_tokens_limit": limit, "model_context_tokens": seq_len,
        "sampling": "one bounded window per source near its cumulative argument-byte midpoint; not full-session benchmark BPB",
        "fit": fit,
        "confirmation": confirm, "seconds": round(time.perf_counter() - t0, 3),
    }
