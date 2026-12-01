"""Bounded, train-only calibration of a frozen pointer. No evaluation-corpus reader."""
import math
import time

import numpy as np
import torch
import torch.distributed as dist

import model as M
from pointer import call_positions, shift_copy_logits

GRID = tuple(i / 4 for i in range(-8, 9))
MAX_DOCS = 16
MAX_WINDOW = 4096
MAX_QUERIES = 128
MIN_SESSIONS = 3
MIN_TARGETS = 96
MIN_STRATUM = 16


def calibration_folds(seen, excluded, prompts, sessions, seed):
    """Choose whole sessions before scoring; discard even approximate duplicates.

    `seen` is the union over trunk ranks; `excluded` also covers BPE candidates. Negative
    loader sentinel means its fallback packed a raw token range: fail closed.
    """
    if -1 in seen:
        return (), ()
    unused = np.ones(len(prompts), dtype=bool)
    for hashes in (prompts, sessions):
        _, inverse, counts = np.unique(hashes, return_inverse=True, return_counts=True)
        unused &= counts[inverse] == 1
    unused[list(seen | set(excluded))] = False
    docs = np.flatnonzero(unused)
    rng = np.random.default_rng((int(seed), 71983))  # no change to training RNGs
    docs = rng.permutation(docs)[:MAX_DOCS].tolist()
    return docs[::2], docs[1::2]


@torch.no_grad()
def _session(head, model, tok, toks, cats, offs, doc, rope):
    """One eval-aligned window per session; only in-call, tagged next tokens."""
    device = head.canon.device
    slo, shi = map(int, offs[doc])
    shi -= int(shi > slo and toks[shi - 1] == tok.eos_id)
    width = rope[0].size(0)
    arg = np.flatnonzero(np.isin(cats[slo + 1:shi], (6, 7)))  # query, not target offsets
    if not len(arg):
        return None
    # Use the overlapping window which owns the middle argument target.
    # Training and scoring both remain causal within this bounded context.
    stride = max(1, width // 2)
    k = int(arg[len(arg)//2]) + 1
    start = max(0, (k - width) // stride + 1) * stride
    end = min(shi - slo, start + width)
    ids = torch.from_numpy(np.asarray(toks[slo+start:slo+end], dtype=np.int64)).to(device)
    enter, leave, eot = map(tok.token_to_id, ('<tool_call>', '</tool_call>', '<|eot_id|>'))
    active = call_positions(ids, enter, leave, eot).cpu().numpy()
    ix = np.intersect1d(arg[(arg >= start) & (arg + 1 < end)] - start, active, assume_unique=True)
    if not len(ix):
        return None
    ix = ix[np.linspace(0, len(ix)-1, min(len(ix), MAX_QUERIES), dtype=np.int64)]
    cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], int(tok.eos_id))
    sl = (~dk) | (ids == eot) if eot is not None and eot >= 0 else ~dk
    hf, hm = model.hidden(ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                          log_pos=torch.log1p(pos.float()/16), sink_local=sl, return_mid=True)
    state = head.prepare(ids, hf, hm, eos_id=int(tok.eos_id), calibration_rows=True)
    weight = model.lm_head.weight.to(hf.dtype)
    chunks = []
    for q in torch.from_numpy(ix).to(device).split(32):
        y = ids[q+1]
        logits, probs, high = head(ids, q, (hf[q] @ weight.T).float(), state, y, calibration_rows=True)
        chunks.append(torch.cat((logits, probs, high[:, None]), 1).cpu())
    return torch.cat(chunks), int(tok.pb_lens[np.asarray(toks[slo+start+ix+1], dtype=np.int64)].sum())


def _nll(rows, g, r):
    # Same float32 gate and summation order as target-only forward, without
    # another trunk, retrieval, or vocabulary pass for any grid candidate.
    logits, probs, high = rows[:, :6], rows[:, 6:12], rows[:, 12].bool()
    gates = shift_copy_logits(logits, g, r, high).softmax(1)
    mix = gates[:, 0]*probs[:, 0] + sum(gates[:, i]*probs[:, i] for i in range(1, 6))
    return -mix.clamp_min(1e-36).log().double().sum().item()


def _eligible(parts):
    n = sum(len(rows) for rows, _ in parts)
    high = sum(int(rows[:, -1].sum()) for rows, _ in parts)
    counts = dict(sessions=len(parts), targets=n, high=high, bytes=sum(b for _, b in parts))
    ok = (len(parts) >= MIN_SESSIONS and n >= MIN_TARGETS and counts['bytes'] > 0
          and min(high, n-high) >= MIN_STRATUM)
    return ok, counts


def select(fit, confirm):
    """Lock g on all fit targets, then r on high-agreement fit targets only.

    Confirm once on the identical targets of the unchanged saved pointer. A
    strict pooled gain and a majority of improving sessions are both required.
    """
    fit_ok, f = _eligible(fit)
    conf_ok, c = _eligible(confirm)
    info = dict(status='insufficient', fit=f, confirm=c)
    if not (fit_ok and conf_ok):
        return None, info
    rows = torch.cat([a for a, _ in fit])
    if not torch.isfinite(rows).all():
        return None, dict(info, status="nonfinite")
    def best(cost):
        return min(GRID, key=lambda z: (cost(z) + 2*z*z, abs(z), z))
    g = best(lambda z: _nll(rows, z, 0.))
    high = rows[rows[:, -1].bool()]
    r = best(lambda z: _nll(high, g, z))
    diffs = [_nll(a, g, r) - _nll(a, 0., 0.) for a, _ in confirm]
    if not np.isfinite(diffs).all():
        return None, dict(info, status='nonfinite')
    delta = sum(diffs) / (math.log(2)*c['bytes'])
    wins = sum(d < 0 for d in diffs)
    accepted = delta < -1e-5 and wins > len(confirm)//2
    return ({"global": g, "residual": r} if accepted else None), dict(
        info, status='accepted' if accepted else 'no_paired_gain', delta_bpb=delta, wins=wins)


@torch.no_grad()
def calibrate(head, model, tok, toks, cats, offs, docs, rope, rank, world):
    t0 = time.perf_counter()
    parts = [[], []]
    rope = tuple(r[:MAX_WINDOW] for r in rope)
    # Stripe both folds across ranks. Only compact CPU rows, never states or
    # full-vocabulary distributions, are gathered. Order by session after gather.
    for fold, pool in enumerate(docs):
        for doc in pool[rank::world]:
            part = _session(head, model, tok, toks, cats, offs, doc, rope)
            if part is not None:
                parts[fold].append((doc, part))
    if world > 1:
        merged = [None] * world if rank == 0 else None
        dist.gather_object(parts, merged, dst=0)
    else:
        merged = [parts]
    decision = [None]
    if rank == 0:
        folds = [[p for _, p in sorted(item for shard in merged for item in shard[f])] for f in (0, 1)]
        decision[0] = select(*folds)
    if world > 1:
        dist.broadcast_object_list(decision, src=0)
    config, info = decision[0]
    head.configure_copy_shift(config)
    return config, dict(info, elapsed_s=round(time.perf_counter()-t0, 3))
