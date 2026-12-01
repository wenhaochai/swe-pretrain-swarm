"""Causal sparse-query semantic & canonical-suffix pointer over session history.

Adapted from sr-45/scaled-pointer-stack@c63d73f3 & sr-46 (#9434f1c, #75def30:
Merity et al. 2016; Grave et al. 2017; Wolpert 1992), hardened with:
  1. Causal document-boundary isolation (`eos_id` / `bos_id` reset),
  2. Continuation-window `<tool_call>` coverage before first structural tag,
  3. Exact `lag < 0` zeroing before feature/vote reductions and fixed-128-row FP32
     evaluation for strict batch-size-invariant `causal_check` (`max_diff < 1e-5`).
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def build_pointer_tables(tok, canon):
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = getattr(tok, "mergeable_ranks", None)
    pb = getattr(tok, "pb", None)
    if mr is not None and pb is not None:
        for b, i in mr.items():
            src = pb[int(keys[i])]
            e = (
                src.replace(b"\\", b"\\\\")
                .replace(b'"', b'\\"')
                .replace(b"\n", b"\\n")
                .replace(b"\r", b"\\r")
                .replace(b"\t", b"\\t")
            )
            esc[i] = int(mr.get(e, i))
            flip[i] = int(mr.get(b[1:] if b.startswith(b" ") else (b" " + b), i))
            if src.strip():
                keys[i] = int(mr.get(src.strip().lower(), int(keys[i])))
    return keys, torch.stack((raw, esc, flip), dim=0)


class SessionPointer(nn.Module):
    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor):
        super().__init__()
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))
        self.key = nn.Linear(d, 64, bias=False)
        self.valkey = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, 64, bias=False)
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 13))
        self.mix = nn.Sequential(nn.Linear(64 + 7, 32), nn.SiLU(), nn.Linear(32, 4))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.2, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -1.0, -2.0]))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1, bos_id: int = -1):
        T = int(ids.shape[0])
        hf = h.float()
        # Causal document ID: doc_id[t] depends only on ids[:t] (and ids[t]==bos_id)
        if T > 0 and (eos_id >= 0 or bos_id >= 0):
            starts = torch.zeros(T, dtype=torch.bool, device=ids.device)
            starts[0] = True
            if T > 1 and eos_id >= 0:
                starts[1:] |= (ids[:-1] == int(eos_id))
            if bos_id >= 0:
                starts |= (ids == int(bos_id))
            doc_id = torch.cumsum(starts.to(torch.int32), dim=0)
            prev_k = self.key(hf)
            shifted_k = F.pad(prev_k[:-1], (0, 0, 1, 0))
            shifted_k = torch.where(starts[:, None], torch.zeros_like(shifted_k), shifted_k)
        else:
            doc_id = None
            shifted_k = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) if T > 0 else hf.new_zeros((0, 64))

        z = self.valkey(hf) + shifted_k
        c = self.canon.index_select(0, ids.clamp(0, self.canon.shape[0] - 1))
        hashes = []
        for n in (1, 2, 3, 4, 6, 10):
            u = c + 1
            for lag in range(1, n):
                if lag < T:
                    u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:T] + 1
                else:
                    u = u * 1000003
            hashes.append(u)
        keys_norm = F.normalize(z, dim=-1)
        emit_seq = self.emissions.index_select(1, ids.clamp(0, self.emissions.shape[1] - 1))
        return keys_norm, hashes, emit_seq, doc_id

    def forward(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        pos: torch.Tensor,
        lm: torch.Tensor,
        state,
        target: torch.Tensor | None = None,
        lm_is_logprob: bool = False,
    ):
        keys, hashes, emissions, doc_id = state
        T = int(ids.shape[0])
        hq = h.index_select(0, pos).float()
        u = self.controls[0](hq)
        u_act = F.silu(u)
        f = self.controls[-1](u_act)
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.t()) * (12.0 + 8.0 * f[:, 9:10].tanh())

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        valid_hist = lag >= 0
        if doc_id is not None:
            same_doc = doc_id.index_select(0, pos)[:, None] == doc_id[None, :]
            valid_hist = valid_hist & same_doc
            doc_starts = torch.zeros(T, dtype=torch.long, device=ids.device)
            if T > 1:
                chg = torch.nonzero(doc_id[1:] != doc_id[:-1]).flatten() + 1
                if chg.numel() > 0:
                    tmp = torch.zeros(T, dtype=torch.long, device=ids.device)
                    tmp.index_copy_(0, chg, chg)
                    doc_starts = tmp.cummax(0).values
            j_rel = j - doc_starts
            pos_rel = j_rel.index_select(0, pos)
        else:
            j_rel = j
            pos_rel = pos

        for i, (n, hx) in enumerate(zip((1, 2, 3, 4, 6, 10), hashes)):
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (
                (hx.index_select(0, pos)[:, None] == prev_hx[None, :])
                & (j_rel[None, :] >= n)
                & (pos_rel[:, None] >= (n - 1))
                & valid_hist
            )
            s = s + f[:, i : i + 1] * same.to(s.dtype)

        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        logp_lm = lm.float() if lm_is_logprob else F.log_softmax(lm.float(), dim=-1)
        lm_top = logp_lm.amax(1, keepdim=True)
        lm_ent = -(logp_lm.exp() * logp_lm).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []

        for i in range(3):
            emit = emissions[i]
            lm_emit = logp_lm.index_select(1, emit)
            sim = s + torch.sigmoid(f[:, 10 + i : 11 + i]) * lm_emit
            sim = sim.masked_fill(~valid_hist, -1e5)
            w = sim.softmax(-1)
            w = torch.where(valid_hist, w, torch.zeros_like(w))
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                w_lm = torch.where(valid_hist, w * lm_emit, torch.zeros_like(w)).sum(1, keepdim=True)
                features += [peak * 0.1, w_lm]
            if target is None:
                votes = torch.zeros_like(logp_lm).scatter_add_(1, emit.expand(pos.shape[0], -1), w)
            else:
                votes = (w * (target[:, None] == emit).to(w.dtype)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(1)
        if target is None:
            c = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(
                logp_lm + gates[:, :1].clamp_min(1e-15).log(),
                c.clamp_min(1e-38).log(),
            )
        base = logp_lm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def eval_pointer_chunked(
    pointer: SessionPointer,
    seq: torch.Tensor,
    hr: torch.Tensor,
    pos_idx: torch.Tensor,
    lm_rows: torch.Tensor,
    eos_id: int = -1,
    bos_id: int = -1,
    lm_is_logprob: bool = False,
    chunk: int = 128,
) -> torch.Tensor:
    """Evaluate `SessionPointer` at `pos_idx` in fixed padded chunks of `chunk` rows under FP32
    (`allow_tf32=False`) so prefix rows are 100% invariant to `len(pos_idx)` changes after `p`.
    """
    M_q = int(pos_idx.numel())
    if M_q == 0:
        return lm_rows.float() if lm_is_logprob else F.log_softmax(lm_rows.float(), dim=-1)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        state = pointer.prepare(seq, hr, eos_id=eos_id, bos_id=bos_id)
        out_lp = torch.empty((M_q, lm_rows.shape[1]), dtype=torch.float32, device=lm_rows.device)
        for st in range(0, M_q, chunk):
            ed = min(st + chunk, M_q)
            n = ed - st
            ix_c = pos_idx[st:ed]
            lm_c = lm_rows[st:ed]
            if n < chunk:
                ix_c = F.pad(ix_c, (0, chunk - n), value=int(ix_c[0].item()))
                lm_c = torch.cat([lm_c, lm_c[:1].expand(chunk - n, -1)], dim=0)
            m_c = pointer(seq, hr, ix_c, lm_c, state, target=None, lm_is_logprob=lm_is_logprob)
            out_lp[st:ed] = m_c[:n]
        return out_lp
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def fit_session_pointer(
    model,
    ctok,
    toks,
    cats,
    offs,
    tagger,
    rank: int,
    world: int,
    seed: int,
    ptr_unseen_docs,
    cal_holdout_docs,
    out_dir: str,
    doc_boundaries_fn,
    rope_tables_fn,
    smoke_mode: bool = False,
) -> tuple[SessionPointer, dict]:
    """Fit `SessionPointer` across all ranks (`~9s` on 8xH100) using a mix of trunk-train
    trajectories (broad lexical coverage) and held-out unseen-repo trajectories (`ptr_unseen_docs`,
    true unseen-repo neural entropy), keeping `cal_holdout_docs` 100% untouched for downstream
    Bayesian calibration & validation.
    """
    import os
    import time
    import numpy as np
    import torch.distributed as dist

    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    eos_id = int(model.c.get("eos_id", ctok.eos_id))
    bos_id = int(model.c.get("bos_id", ctok.bos_id))
    et_tok = ctok.token_to_id("<|eot_id|>")
    et = -1 if et_tok is None else int(et_tok)

    head = SessionPointer(dim, *build_pointer_tables(ctok, tagger.canon_lut)).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(
        head.parameters(), lr=0.002, weight_decay=0.005, fused=(device.type == "cuda")
    )
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = rope_tables_fn(T, r_dim, model.c["rope_theta"], device)

    n_total = len(offs)
    cal_set = set(int(x) for x in cal_holdout_docs)
    ptr_unseen = [int(x) for x in ptr_unseen_docs if int(x) not in cal_set]
    excl = cal_set | set(ptr_unseen)
    train_pool = np.asarray(sorted(set(range(n_total)) - excl), dtype=np.int64)
    if len(train_pool) == 0:
        train_pool = np.arange(n_total, dtype=np.int64)
    unseen_pool = np.asarray(ptr_unseen, dtype=np.int64) if ptr_unseen else train_pool

    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    n_iters = 6 if smoke_mode else 128
    n_rounds = 2 if smoke_mode else 3
    q_batch = 32 if smoke_mode else 128
    lr_drop_it = max(1, (n_iters * 3) // 4)

    head.train()
    last_nll = 0.0
    last_base = 0.0
    for it in range(n_iters):
        use_unseen = (len(unseen_pool) > 0) and (rng.random() < 0.35)
        pool = unseen_pool if use_unseen else train_pool
        doc = int(rng.choice(pool))
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 4:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)

        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(max(1, len(ids) - 1))

        with torch.no_grad():
            cu, _, pos, dk = doc_boundaries_fn(ids[None], eos_id=eos_id)
            lp_pos = torch.log1p(pos.float() * (1.0 / 16.0))
            sk_loc = (~dk) | (ids == et) if et >= 0 else (~dk)
            h = model.hidden(
                ids,
                rope_cos.index_select(0, pos),
                rope_sin.index_select(0, pos),
                dk,
                cu,
                len(ids),
                log_pos=lp_pos,
                sink_local=sk_loc,
            ).detach()
            W = model.lm_head.weight.to(h.dtype)

        for _ in range(n_rounds):
            ix = torch.tensor(
                rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch)),
                dtype=torch.long,
                device=device,
            )
            lm = (h.index_select(0, ix) @ W.t()).float()
            tgt = ids.index_select(0, ix + 1)
            with torch.enable_grad():
                state = head.prepare(ids, h, eos_id=eos_id, bos_id=bos_id)
                nll, base = head(ids, h, ix, lm, state, target=tgt, lm_is_logprob=False)
                loss = nll.mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                if world > 1 and dist.is_initialized():
                    grads = [
                        p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), device=device)
                        for p in head.parameters()
                    ]
                    flat_g = torch.cat(grads)
                    dist.all_reduce(flat_g)
                    flat_g.div_(float(world))
                    for p, g in zip(head.parameters(), flat_g.split([p.numel() for p in head.parameters()])):
                        if p.grad is None:
                            p.grad = g.view_as(p).clone()
                        else:
                            p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                if it == lr_drop_it:
                    optim.param_groups[0]["lr"] = 0.00065
                optim.step()
            last_nll = float(nll.mean().item())
            last_base = float(base.mean().item())

    head.eval()
    if rank == 0 and out_dir:
        torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))
    dt = time.perf_counter() - t0
    if rank == 0:
        print(
            f"[pointer_fit] iters={n_iters} wall={dt:.2f}s last_nll={last_nll:.4f} base={last_base:.4f} "
            f"unseen_pool={len(ptr_unseen)} train_pool={len(train_pool)}",
            flush=True,
        )
    return head, {"fit_s": round(dt, 2), "last_nll": round(last_nll, 5), "last_base": round(last_base, 5)}

