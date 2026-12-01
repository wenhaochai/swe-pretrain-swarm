"""Doc-isolated, chunked 3-View Semantic + 6-Order Canonical N-Gram SessionPointer.

Builds on sr-45/scaled-pointer-stack (`pointer.py` / `fit_pointer.py`), adding:
  - Strict intra-doc `<eos>` isolation so multi-doc sequences (and `causal_check`) never leak across `<eos>`.
  - 512-query chunked inference to keep peak VRAM O(512 * T) even on 32K windows with dense `<tool_call>` spans.
  - Seamless composition on top of DynEval-adapted LM logits.
"""
import os
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F


def tables(tok, canon):
    """Build canonical key LUT and 3 emission views: (raw, json-escaped, leading-space-flipped)."""
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    for b, i in mr.items():
        if i >= V:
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
        st = src.strip()
        if st:
            keys[i] = mr.get(st.lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip), dim=0)


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1) -> torch.Tensor:
    """Strictly causal mask of positions inside an open `<tool_call>` block (reset on `</tool_call>`, `<|eot_id|>`, `<eos>`)."""
    if enter < 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, ids.shape[0] + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_mask = (ids == leave) if leave >= 0 else torch.zeros_like(ids, dtype=torch.bool)
    if eot >= 0:
        end_mask = end_mask | (ids == eot)
    if eos >= 0:
        end_mask = end_mask | (ids == eos)
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end, as_tuple=False).flatten()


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

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1):
        T = int(ids.shape[0])
        dev = ids.device
        hf = h.float()
        # Intra-doc IDs matching doc_boundaries_and_pos: new doc starts right after `<eos>`.
        if eos_id >= 0 and T > 1:
            is_new = torch.zeros(T, dtype=torch.bool, device=dev)
            is_new[1:] = ids[:-1] == eos_id
            doc_id = is_new.long().cumsum(0)
            # In-doc position for each token
            reset_pos = torch.where(is_new, torch.arange(T, device=dev), 0).cummax(0).values
            doc_pos = torch.arange(T, device=dev) - reset_pos
        else:
            doc_id = torch.zeros(T, dtype=torch.long, device=dev)
            doc_pos = torch.arange(T, device=dev)

        k_prev = F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        if eos_id >= 0 and T > 1:
            k_prev = k_prev.masked_fill(doc_pos[:, None] == 0, 0.0)
        z = F.normalize(self.valkey(hf) + k_prev, dim=-1)

        c = self.canon[ids]
        hashes = []
        for n in (1, 2, 3, 4, 6, 10):
            u = c + 1
            for lag in range(1, n):
                if lag < T:
                    shifted = F.pad(c[:-lag], (lag, 0))[:T] + 1
                    if eos_id >= 0:
                        shifted = torch.where(doc_pos >= lag, shifted, torch.zeros_like(shifted))
                    u = u * 1000003 + shifted
                else:
                    u = u * 1000003
            hashes.append(u)
        return z, hashes, self.emissions[:, ids], doc_id, doc_pos

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, emissions, doc_id, doc_pos = state
        T = int(ids.shape[0])
        hq = h[pos].float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.t()) * (12.0 + 8.0 * f[:, 9:10].tanh())

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        same_doc = doc_id[pos, None] == doc_id[None, :]
        valid_mask = (lag >= 0) & same_doc

        pos_dp = doc_pos[pos, None]
        j_dp = doc_pos[None, :]
        for i, (n, hx) in enumerate(zip((1, 2, 3, 4, 6, 10), hashes)):
            hx_prev = F.pad(hx[:-1], (1, 0))
            same = (hx[pos, None] == hx_prev[None, :]) & (j_dp >= n) & (pos_dp >= (n - 1)) & valid_mask
            s = s + f[:, i:i + 1] * same

        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [F.silu(u), lm_top, lm_ent]
        experts = []
        for i in range(3):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 10 + i:11 + i]) * lm_lp[:, emit]
            sim = sim.masked_fill(~valid_mask, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features.append(peak * 0.1)
                features.append((w * lm_lp[:, emit]).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(1)
        if target is None:
            c = sum(gates[:, i + 1:i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base

    @torch.no_grad()
    def apply_to_logits(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        logits: torch.Tensor,
        enter: int,
        leave: int,
        eot: int,
        eos: int = -1,
        chunk: int = 512,
    ) -> torch.Tensor:
        """Apply SessionPointer strictly causally at `<tool_call>` positions in chunks of `chunk`."""
        pos = call_positions(ids, enter, leave, eot, eos=eos)
        if pos.numel() == 0:
            return logits
        state = self.prepare(ids, h, eos_id=eos)
        out = logits.clone()
        for q0 in range(0, int(pos.numel()), chunk):
            p_sl = pos[q0:q0 + chunk]
            lm_sl = logits.index_select(0, p_sl)
            out[p_sl] = self(ids, h, p_sl, lm_sl, state, target=None)
        return out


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
    holdout,
    out_dir: str,
    n_steps: int = 160,
):
    """Fit 3-View SessionPointer via 8-GPU DDP on training docs, validating on unseen holdout docs."""
    from gate import validation_plan, keep_pointer
    import model as M

    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    eos_id = int(ctok.eos_id)
    et_tok = ctok.token_to_id("<|eot_id|>")
    et = -1 if et_tok is None else int(et_tok)

    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    use_ddp = dist.is_initialized() and world > 1
    if use_ddp:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=5e-3, fused=(device.type == "cuda"))
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), float(model.c["rope_theta"]), device)
    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    hold_list = list(holdout)
    hold_fit = [d for i, d in enumerate(hold_list) if (i % 5) != 0]
    hold_val_all = [d for i, d in enumerate(hold_list) if (i % 5) == 0]
    if not hold_val_all:
        hold_val_all = hold_list
    val = hold_val_all[rank::world]
    train_docs = np.asarray(sorted(set(range(len(offs))) - set(hold_list)), dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)

    plan = validation_plan(offs, cats, val, T, seed)

    def _run_doc(doc_id: int, bounds=None):
        lo, hi = int(offs[doc_id, 0]), int(offs[doc_id, 1])
        if bounds is not None:
            lo, hi = bounds
        elif hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 2:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1:hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(max(1, len(ids) - 1))
        with torch.no_grad():
            cu, _, pos_r, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            sink_r = (~dk) | (ids == et) if et >= 0 else (~dk)
            h = model.hidden(
                ids, rope[0].index_select(0, pos_r), rope[1].index_select(0, pos_r),
                dk, cu, int(ids.shape[0]),
                log_pos=torch.log1p(pos_r.float() * (1.0 / 16.0)),
                sink_local=sink_r,
            ).detach()
            W = model.lm_head.weight.to(h.dtype)
        return ids, qi, h, W

    def _eval_disjoint():
        st = torch.zeros(4, dtype=torch.float64, device=device)
        with torch.no_grad():
            for doc, lo, hi, pos in plan:
                ids, _, h, W = _run_doc(doc, (lo, hi))
                state = head.prepare(ids, h, eos_id=eos_id)
                ix = torch.tensor(pos, dtype=torch.long, device=device)
                lm = (h[ix] @ W.t()).float()
                tgt = ids[ix + 1]
                nll, base = head(ids, h, ix, lm, state, tgt)
                st[0] += nll.double().sum()
                st[1] += base.double().sum()
                st[2] += len(pos)
                st[3] += float(ctok.pb_lens[tgt.cpu().numpy()].sum())
        if use_ddp:
            dist.all_reduce(st, op=dist.ReduceOp.SUM)
        ln2 = float(np.log(2.0))
        vb = max(1.0, float(st[3].item()))
        return float(st[0].item()) / vb / ln2, float(st[1].item()) / vb / ln2, int(st[2].item()), int(st[3].item())

    # Stage 1: Full SessionPointer fit on training docs
    lr_drop_it = int(round(0.75 * n_steps))
    for it in range(n_steps):
        doc = int(rng.choice(train_docs))
        ids, qi, h, W = _run_doc(doc)
        for _ in range(3):
            k_q = min(128, max(1, len(qi)))
            ix = torch.tensor(rng.choice(qi, size=k_q, replace=(len(qi) < k_q)), dtype=torch.long, device=device)
            lm = (h[ix] @ W.t()).float()
            tgt = ids[ix + 1]
            state = head.prepare(ids, h, eos_id=eos_id)
            nll, base = head(ids, h, ix, lm, state, tgt)
            optim.zero_grad(set_to_none=True)
            nll.mean().backward()
            if use_ddp:
                grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                    p.grad.copy_(g.view_as(p))
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            if it == lr_drop_it:
                optim.param_groups[0]["lr"] = 6.5e-4
            optim.step()
        if (it % 40 == 0 or it == n_steps - 1) and rank == 0:
            print(f"[pointer] step={it}/{n_steps} nll={float(nll.mean()):.4f} base={float(base.mean()):.4f}", flush=True)

    ptr_bpb, base_bpb, val_toks, val_b = _eval_disjoint()

    # Stage 2: Wolpert (1992) Out-of-Sample Gate Calibration (`head.mix` only on unseen 80% holdout, gated on disjoint 20%)
    oos_used = False
    oos_bpb = ptr_bpb
    if len(hold_fit) >= 4:
        pre_mix = {k: v.detach().clone() for k, v in head.mix.state_dict().items()}
        for p in head.parameters():
            p.requires_grad_(False)
        for p in head.mix.parameters():
            p.requires_grad_(True)
        mix_params = list(head.mix.parameters())
        mix_opt = torch.optim.AdamW(mix_params, lr=5e-4, weight_decay=1e-2, fused=(device.type == "cuda"))
        n_oos = min(24, max(4, n_steps // 6))
        for _ in range(n_oos):
            doc = int(rng.choice(hold_fit))
            ids, qi, h, W = _run_doc(doc)
            with torch.no_grad():
                state_det = head.prepare(ids, h, eos_id=eos_id)
            for _ in range(3):
                k_q = min(128, max(1, len(qi)))
                ix = torch.tensor(rng.choice(qi, size=k_q, replace=(len(qi) < k_q)), dtype=torch.long, device=device)
                lm = (h[ix] @ W.t()).float()
                tgt = ids[ix + 1]
                nll, _ = head(ids, h, ix, lm, state_det, tgt)
                mix_opt.zero_grad(set_to_none=True)
                nll.mean().backward()
                if use_ddp:
                    grad = torch.cat([p.grad.flatten() for p in mix_params])
                    dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                    for p, g in zip(mix_params, grad.split([p.numel() for p in mix_params])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(mix_params, 1.0)
                mix_opt.step()
        oos_bpb, _, _, _ = _eval_disjoint()
        if oos_bpb < ptr_bpb - 1e-5:
            oos_used = True
            ptr_bpb = oos_bpb
        else:
            head.mix.load_state_dict(pre_mix)
        for p in head.parameters():
            p.requires_grad_(True)

    enabled = keep_pointer(base_bpb, ptr_bpb, val_b)
    info = {
        "enabled": enabled,
        "sampled_base_bpb": round(base_bpb, 6),
        "sampled_ptr_bpb": round(ptr_bpb, 6),
        "sampled_gain_bpb": round(base_bpb - ptr_bpb, 6),
        "oos_mix_calibrated": bool(oos_used),
        "oos_mix_bpb": round(oos_bpb, 6),
        "val_tokens": int(val_toks),
        "val_bytes": int(round(val_b)),
    }
    if rank == 0:
        print(f"[pointer] holdout sampled: {info}", flush=True)
        os.makedirs(out_dir, exist_ok=True)
        if enabled:
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))
    return (head.eval() if enabled else None), info
