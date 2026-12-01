"""Learned Semantic + N-Gram SessionPointer Head (adapted from sr-45/scaled-pointer-stack@c63d73f).

Strictly causal sparse-query copy head operating ONLY on `<tool_call>` positions over the full 32K session prefix.
Combines:
  - Semantic key/valkey/query dot product (`d=64`) from backbone hidden states (including TTT-adapted states!)
  - Prefix-only canonical n-gram hash matches (`n in (1, 2, 3, 4, 6, 10)`)
  - Learned log-recency decay (`-softplus(f) * 0.4 * log1p(lag)`)
  - Base-LM-logit-conditioned emission scoring across 3 emission tables (`raw`, `escaped`, `space-flipped`)
  - Exact log-space sentinel mixture (`torch.logaddexp`)
"""
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def build_pointer_tables(tok, canon_lut: np.ndarray):
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon_lut[:V], dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    pb = tok.pb
    for b, i in mr.items():
        if i >= V:
            continue
        src = pb[int(keys[i])]
        e = (
            src.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        esc[i] = mr.get(e, i)
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip), dim=0)


class SessionPointer(nn.Module):
    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor):
        super().__init__()
        self.d = int(d)
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())
        self.key = nn.Linear(self.d, 64, bias=False)
        self.valkey = nn.Linear(self.d, 64, bias=False)
        self.query = nn.Linear(self.d, 64, bias=False)
        self.controls = nn.Sequential(nn.Linear(self.d, 64), nn.SiLU(), nn.Linear(64, 13))
        self.mix = nn.Sequential(nn.Linear(64 + 7, 32), nn.SiLU(), nn.Linear(32, 4))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.2, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -1.0, -2.0]))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor):
        hf = h.float()
        z = self.valkey(hf) + F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        c = self.canon[ids]
        hashes = []
        L = len(c)
        for n in (1, 2, 3, 4, 6, 10):
            u = c + 1
            for lag in range(1, n):
                if lag < L:
                    u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:L] + 1
                else:
                    u = u * 1000003
            hashes.append(u)
        return F.normalize(z, dim=-1), hashes, self.emissions[:, ids]

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, emissions = state
        hq = h[pos].float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.T) * (12.0 + 8.0 * f[:, 9:10].tanh())
        j = torch.arange(len(ids), device=ids.device)
        lag = pos[:, None] - j[None, :]
        for i, (n, hx) in enumerate(zip((1, 2, 3, 4, 6, 10), hashes)):
            same = (hx[pos, None] == F.pad(hx[:-1], (1, 0))[None, :]) & (j >= n) & (pos[:, None] >= n - 1)
            s = s + f[:, i : i + 1] * same
        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [F.silu(u), lm_top, lm_ent]
        experts = []
        for i in range(3):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 10 + i : 11 + i]) * lm_lp[:, emit]
            sim = sim.masked_fill(lag < 0, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features += [peak * 0.1, (w * lm_lp[:, emit]).sum(1, keepdim=True)]
            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)
        gates = self.mix(torch.cat(features, dim=1)).softmax(1)
        if target is None:
            c = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    if enter is None or enter < 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_mask = ids == leave if (leave is not None and leave >= 0) else torch.zeros_like(ids, dtype=torch.bool)
    if eot is not None and eot >= 0:
        end_mask = end_mask | (ids == eot)
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end, as_tuple=False).flatten()


@torch.no_grad()
def apply_pointer_to_logits(
    ptr: SessionPointer,
    ids_1d: torch.Tensor,
    h_1d: torch.Tensor,
    logits_2d: torch.Tensor,
    enter_id: int,
    leave_id: int,
    eot_id: int,
    chunk_q: int = 256,
) -> torch.Tensor:
    """Strictly causal chunked inference of SessionPointer on `<tool_call>` positions."""
    pos = call_positions(ids_1d, enter_id, leave_id, eot_id)
    if pos.numel() == 0:
        return logits_2d
    out = logits_2d.clone()
    state = ptr.prepare(ids_1d, h_1d)
    for k in range(0, pos.numel(), chunk_q):
        p_sl = pos[k : k + chunk_q]
        out[p_sl] = ptr(ids_1d, h_1d, p_sl, out[p_sl], state)
    return out


def fit_session_pointer(
    model,
    ctok,
    toks,
    cats,
    offs: np.ndarray,
    canon_lut: np.ndarray,
    holdout_docs: list,
    rank: int,
    world: int,
    use_ddp: bool,
    seed: int,
    doc_boundaries_fn,
    rope_tables_fn,
    n_train_steps: int = 128,
    ptr_cal_docs: list = None,
):
    """2-Stage SessionPointer fit (~15s on 8xH100):
      Stage A (0..75%): all params on diverse train_docs (no key/valkey/query overfitting).
      Stage B (75..100%): freeze key/valkey/query, calibrate controls+mix on unseen `ptr_cal_docs`
        so sentinel mixture matches unseen dev `lm_top`/`lm_ent` even after 3-4 trunk epochs!
    Validated strictly on disjoint `holdout_docs`.
    """
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    canon, emissions = build_pointer_tables(ctok, canon_lut)
    ptr = SessionPointer(dim, canon, emissions).to(device)
    if use_ddp and world > 1:
        for p in ptr.parameters():
            dist.broadcast(p.data, src=0)

    proj_params = list(ptr.key.parameters()) + list(ptr.valkey.parameters()) + list(ptr.query.parameters())
    proj_ids = {id(p) for p in proj_params}
    cal_params = [p for p in ptr.parameters() if id(p) not in proj_ids]
    optim = torch.optim.AdamW(
        [{"params": proj_params, "lr": 2e-3}, {"params": cal_params, "lr": 2e-3}],
        weight_decay=5e-3,
        fused=(device.type == "cuda"),
    )
    r_dim = int(model.c["rope_dim"])
    rope_cos, rope_sin = rope_tables_fn(T, r_dim, float(model.c["rope_theta"]), device)
    rng = np.random.default_rng((int(seed), 4321, rank))
    ptr_cal_arr = np.asarray(
        [int(i) for i in (ptr_cal_docs or []) if int(offs[int(i), 1] - offs[int(i), 0]) >= 8],
        dtype=np.int64,
    )
    hold_set = set(int(x) for x in holdout_docs) | set(int(x) for x in ptr_cal_arr.tolist())
    val_docs = list(holdout_docs)[rank::world]
    train_docs = np.asarray(
        [i for i in range(len(offs)) if (i not in hold_set) and (int(offs[i, 1] - offs[i, 0]) >= 8)],
        dtype=np.int64,
    )
    if len(train_docs) == 0:
        train_docs = np.asarray([i for i in range(len(offs)) if int(offs[i, 1] - offs[i, 0]) >= 4], dtype=np.int64)

    stats = torch.zeros(4, dtype=torch.float64, device=device)
    eos_id = int(ctok.eos_id)
    W = model.lm_head.weight.detach()

    if len(train_docs) == 0:
        return ptr.eval(), {"fit_s": 0.0, "val_tokens": 0, "val_bytes": 0, "base_bpb": 0.0, "ptr_bpb": 0.0, "gain_bpb": 0.0, "enabled": False}

    cal_start = int(0.75 * n_train_steps)
    use_stage_b = len(ptr_cal_arr) > 0
    total_iters = int(n_train_steps) + len(val_docs)
    for it in range(total_iters):
        is_train = it < n_train_steps
        in_stage_b = is_train and use_stage_b and (it >= cal_start)
        if is_train:
            doc = int(rng.choice(ptr_cal_arr if in_stage_b else train_docs))
        else:
            doc = int(val_docs[it - n_train_steps])
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(0, hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 4:
            continue
        ids = torch.from_numpy(np.asarray(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.asarray(cats[lo + 1 : hi], dtype=np.uint8)
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(len(ids) - 1)
        with torch.no_grad():
            cu, mx, pos, dk = doc_boundaries_fn(ids[None], eos_id=eos_id)
            h = model.hidden(
                ids, rope_cos[pos], rope_sin[pos], dk, cu, max(1, mx),
                log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
            ).detach()
        W_dt = W.to(h.dtype)

        n_rnd = 3 if is_train else 5
        for _ in range(n_rnd):
            ix_np = rng.choice(qi, size=128, replace=(len(qi) < 128))
            ix = torch.from_numpy(ix_np).to(device=device, dtype=torch.long)
            lm = F.linear(h[ix], W_dt).float()
            tgt = ids[ix + 1]
            with torch.set_grad_enabled(is_train):
                state = ptr.prepare(ids, h)
                nll, base = ptr(ids, h, ix, lm, state, tgt)
            if is_train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if in_stage_b:
                    for p in proj_params:
                        if p.grad is not None:
                            p.grad.zero_()
                if use_ddp and world > 1:
                    grad_flat = torch.cat([p.grad.flatten() for p in ptr.parameters()])
                    dist.all_reduce(grad_flat, op=dist.ReduceOp.AVG)
                    off = 0
                    for p in ptr.parameters():
                        n = p.numel()
                        p.grad.copy_(grad_flat[off : off + n].view_as(p))
                        off += n
                torch.nn.utils.clip_grad_norm_(ptr.parameters(), 2.0)
                if it == cal_start:
                    optim.param_groups[0]["lr"] = 0.0 if use_stage_b else 6.5e-4
                    optim.param_groups[1]["lr"] = 6.5e-4
                optim.step()
            else:
                b_cnt = float(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                stats[0] += float(nll.sum().item())
                stats[1] += float(base.sum().item())
                stats[2] += float(nll.numel())
                stats[3] += b_cnt

    if use_ddp and world > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    nll_sum, base_sum, tok_cnt, byte_cnt = stats.tolist()
    ln2 = math.log(2.0)
    base_bpb = (base_sum / (max(1.0, byte_cnt) * ln2)) if byte_cnt > 0 else 0.0
    ptr_bpb = (nll_sum / (max(1.0, byte_cnt) * ln2)) if byte_cnt > 0 else 0.0
    gain_bpb = base_bpb - ptr_bpb
    info = {
        "fit_s": round(time.perf_counter() - t0, 2),
        "val_tokens": int(tok_cnt),
        "val_bytes": int(byte_cnt),
        "unseen_cal_docs": int(len(ptr_cal_arr)),
        "base_bpb": round(base_bpb, 6),
        "ptr_bpb": round(ptr_bpb, 6),
        "gain_bpb": round(gain_bpb, 6),
        "enabled": bool(gain_bpb > 0.0002),
    }
    return ptr.eval(), info
