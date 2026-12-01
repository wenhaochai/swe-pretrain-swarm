"""Sparse-query causal copy pointer head over earlier session tokens, conditioned on `(LM + MyersEdit-PAQ)`.

Builds on `sr-45/scaled-pointer-stack@336b80fc` (Merity et al. 2017 Pointer Sentinel; Grave et al. 2017 Neural Cache)
with strict document-boundary masking (`-1e9` exact FP32 zero underflow), PAQ-conditioned residual fitting,
deterministic collective counts across DDP ranks (`KNOWN_FAILURES.md` #2), and OOS holdout gating.
"""
import os
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F

import paq_kernels as PK


def tables(tok, canon=None):
    V = int(tok.vocab_size) if hasattr(tok, "vocab_size") else int(tok.get_vocab_size())
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone() if canon is not None else raw.clone()
    if hasattr(tok, "mergeable_ranks") and hasattr(tok, "pb"):
        mr = tok.mergeable_ranks
        for b, i in mr.items():
            if i < 0 or i >= V:
                continue
            src = tok.pb[int(keys[i])]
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
    return keys, torch.stack((raw, esc, flip))


class SessionPointer(nn.Module):
    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor):
        super().__init__()
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())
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

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, doc_keep: torch.Tensor = None):
        hf = h.float()
        T = ids.shape[0]
        prev_k = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) if T > 0 else torch.zeros_like(self.valkey(hf))
        if doc_keep is not None and T > 0:
            prev_k = prev_k * doc_keep.view(T, 1).to(prev_k.dtype)
            s_flat = (~doc_keep).clone()
            s_flat[0] = True
            pos_starts = torch.nonzero(s_flat).reshape(-1)
            seg_id = torch.cumsum(s_flat.to(torch.long), dim=0) - 1
            doc_pos = torch.arange(T, device=ids.device, dtype=torch.long) - pos_starts[seg_id]
        else:
            seg_id = None
            doc_pos = torch.arange(T, device=ids.device, dtype=torch.long)
        z = self.valkey(hf) + prev_k
        c = self.canon[ids]
        hashes = []
        for n in (1, 2, 3, 4, 6, 10):
            u = c + 1
            for lag in range(1, n):
                u = (
                    u * 1000003 + F.pad(c[:-lag], (lag, 0))[:T] + 1
                    if lag < T
                    else u * 1000003
                )
            hashes.append(u)
        return F.normalize(z, dim=-1).to(h.dtype), hashes, self.emissions[:, ids], seg_id, doc_pos

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, emissions, seg_id, doc_pos = state
        hq = h[pos].float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.float().T) * (12.0 + 8.0 * f[:, 9:10].tanh())
        j = torch.arange(len(ids), device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = (seg_id[pos, None] == seg_id[None, :]) if seg_id is not None else None
        dp_q = doc_pos[pos, None]
        dp_j = doc_pos[None, :]
        for i, (n, hx) in enumerate(zip((1, 2, 3, 4, 6, 10), hashes)):
            prev_hx = F.pad(hx[:-1], (1, 0)) if len(hx) > 0 else hx
            same = (hx[pos, None] == prev_hx[None, :]) & (dp_j >= n) & (dp_q >= n - 1)
            if same_doc is not None:
                same = same & same_doc
            s = s + f[:, i : i + 1] * same
        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        invalid = (lag < 0) if same_doc is None else ((lag < 0) | (~same_doc))

        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [F.silu(u), lm_top, lm_ent]
        experts = []
        for i in range(3):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 10 + i : 11 + i]) * lm[:, emit]
            # -1e9 underflows exp(-1e9) -> exact +0.0 in FP32 (0.0 causal leakage) while avoiding 0 * -inf NaN in bwd
            sim = sim.masked_fill(invalid, -1e9)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features += [peak * 0.1, (w * lm[:, emit]).sum(1, keepdim=True)]
            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)
        gates = self.mix(torch.cat(features, 1)).softmax(1)
        if target is None:
            c = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, doc_keep: torch.Tensor = None):
    if enter is None or enter < 0 or ids.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device, dtype=torch.long)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_cond = (ids == leave) if (leave is not None and leave >= 0) else torch.zeros_like(ids, dtype=torch.bool)
    if eot is not None and eot >= 0:
        end_cond = end_cond | (ids == eot)
    if doc_keep is not None:
        end_cond = end_cond | (~doc_keep)
    end = torch.where(end_cond, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()


def fit_session_pointer(
    model_mod, model, ctok, toks, cats, offs, canon_lut,
    rank: int, world: int, use_ddp: bool, seed: int, holdout, out_dir: str,
    steps: int = 128, paq_tbl=None,
):
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    canon_t, emit_t = tables(ctok, canon_lut)
    head = SessionPointer(dim, canon_t, emit_t).to(device)
    if use_ddp and world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(
        head.parameters(), lr=0.002, weight_decay=0.005, fused=(device.type == "cuda")
    )
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = model_mod.rope_tables(T, r_dim, model.c["rope_theta"], device)
    et_tok = ctok.token_to_id("<|eot_id|>")
    et = -1 if et_tok is None else int(et_tok)
    paq_ws = PK.PAQWorkspace(T, device) if (model.paq_gate is not None and paq_tbl is not None) else None

    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    holdout_sorted = sorted(int(x) for x in holdout if 0 <= int(x) < len(offs))
    train_docs = np.asarray(sorted(set(range(len(offs))) - set(holdout_sorted)), dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)

    n_train = max(0, int(steps))
    val_per_rank = (len(holdout_sorted) + world - 1) // world if world > 1 else len(holdout_sorted)
    lr_drop_it = max(1, (3 * n_train) // 4)
    stats = torch.zeros(4, dtype=torch.float64, device=device)

    for it in range(n_train + val_per_rank):
        is_train = it < n_train
        val_valid = True
        if is_train:
            doc = int(rng.choice(train_docs))
        else:
            v_idx = (it - n_train) * world + rank if world > 1 else (it - n_train)
            if v_idx < len(holdout_sorted):
                doc = holdout_sorted[v_idx]
            else:
                doc = int(train_docs[0])
                val_valid = False

        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if is_train and (hi - lo > T):
            lo += int(rng.integers(max(1, hi - lo - T + 1)))
        elif not is_train and (hi - lo > T):
            # Evaluate tail window on long holdout sessions where copy distance is richest
            lo = hi - T
        hi = min(hi, lo + T)
        if hi - lo < 2:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        if hi - lo < 2:
            continue

        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if not len(qi):
            qi = np.arange(len(ids) - 1)

        with torch.no_grad():
            cu, mx, pos, dk = model_mod.doc_boundaries_and_pos(ids[None], int(model.c.get("eos_id", 1)))
            sl = (~dk) | (ids == et) if et >= 0 else (~dk)
            h = model.hidden(
                ids, rope[0].index_select(0, pos), rope[1].index_select(0, pos),
                dk, cu, max(1, mx),
                log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                sink_local=sl, prefix_mixin=False,
            ).detach()
            if model.paq_gate is not None and paq_tbl is not None:
                c_ids, c_val, c_feats = PK.extract_paq_candidates(ids, cu, paq_tbl, ws=paq_ws)
                p_delta = model.paq_gate(h, c_feats, c_val).detach()
            else:
                c_ids = p_delta = None
            W = model.lm_head.weight.to(h.dtype)

        n_rnd = 3 if is_train else 5
        for _ in range(n_rnd):
            q_batch = min(128, max(1, len(qi))) if not is_train else 128
            ix = torch.tensor(rng.choice(qi, size=q_batch, replace=len(qi) < q_batch), device=device, dtype=torch.long)
            lm = (h[ix] @ W.T).float()
            if c_ids is not None:
                lm.scatter_add_(1, c_ids[ix], p_delta[ix].float())
            tgt = ids[ix + 1]
            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h, doc_keep=dk)
                nll, base = head(ids, h, ix, lm, state, tgt)
            if is_train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if use_ddp and world > 1:
                    grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                    dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                    for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                if it == lr_drop_it:
                    optim.param_groups[0]["lr"] = 0.00065
                optim.step()
            elif val_valid:
                b_cnt = (
                    float(ctok.pb_lens[tgt.cpu().numpy()].sum())
                    if hasattr(ctok, "pb_lens")
                    else float(tgt.numel())
                )
                stats += torch.tensor(
                    [float(nll.sum().item()), float(base.sum().item()), float(nll.numel()), b_cnt],
                    dtype=torch.float64, device=device,
                )

    if use_ddp and world > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    nll_sum, base_sum, tok_cnt, byte_cnt = [float(x) for x in stats.tolist()]
    ln2 = max(1e-9, byte_cnt * float(np.log(2.0)))
    ptr_bpb = nll_sum / ln2
    base_bpb = base_sum / ln2
    keep_ptr = (tok_cnt > 0.0) and (nll_sum + 1e-4 < base_sum)
    if rank == 0:
        print(
            f"[pointer] holdout OOS base_bpb={base_bpb:.5f} -> ptr_bpb={ptr_bpb:.5f} "
            f"(delta={ptr_bpb - base_bpb:+.5f}, toks={int(tok_cnt)}, keep={keep_ptr})",
            flush=True,
        )
        if keep_ptr and out_dir:
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))
    return head.eval() if keep_ptr else None
