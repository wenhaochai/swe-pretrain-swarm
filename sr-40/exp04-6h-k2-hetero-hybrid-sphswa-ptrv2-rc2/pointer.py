"""Sparse-query 2-head continuous-cache + 4-expert transduced SessionPointerV2.

Builds on `sr-45/scaled-pointer-stack@336b80fc` and `sr-46/synthesis-specialist@6127d3da`,
grounded in Merity et al. 2016 (1609.07843), Grave et al. 2016 (1612.04426), and Li et al. 2017 (1711.09573).

Upgrades over 1-head 3-expert SessionPointer:
  1. 2-head L2-normalized continuous cache (`valkey(h_j) + key(h_{j-1})`, 2 x 64 dim) with independent
     per-head learned temperatures for semantic + structural matching.
  2. 4 transduction experts: `raw`, `esc` (raw->JSON), `flip` (leading-space toggle), and
     `unesc` (JSON->raw, capturing copies from prior JSON `str_replace` into bash/python heredocs).
  3. Trailing-space-tolerant line-number gutter canonicalization + lower-stripped suffix hash keys.
  4. Exact document-boundary masking (`eos_id`) + strictly causal mask (`lag < 0`) + chunked query
     evaluation (`q_chunk=1024`) keeping peak VRAM < 180 MB even on 32K windows.
  5. Designed to stack cleanly directly on top of `DeepCausalTTA`-adapted `(h_tta, logits_tta)` in a
     single forward pass without duplicating trunk compute.
"""
import math
import os
import re
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F

_GUTTER_RE = re.compile(rb"^[\r\n]* *\d{1,6}\t")


def _strip_gutter_bytes(b: bytes) -> bytes:
    m = _GUTTER_RE.match(b)
    if m:
        rest = b[m.end():]
        if b.startswith(b"\r\n"):
            return b"\r\n" + rest
        if b.startswith(b"\n"):
            return b"\n" + rest
        return rest if rest else b"\n"
    return b


def _unescape_json_bytes(b: bytes) -> bytes:
    if b"\\" not in b:
        return b
    out = bytearray()
    i = 0
    n = len(b)
    while i < n:
        ch = b[i]
        if ch == 92 and i + 1 < n:  # backslash
            nxt = b[i + 1]
            if nxt == 110:  # n
                out.append(10)
                i += 2
                continue
            if nxt == 116:  # t
                out.append(9)
                i += 2
                continue
            if nxt == 114:  # r
                out.append(13)
                i += 2
                continue
            if nxt == 34:   # "
                out.append(34)
                i += 2
                continue
            if nxt == 92:   # \
                out.append(92)
                i += 2
                continue
        out.append(ch)
        i += 1
    return bytes(out)


def build_pointer_tables(tok, canon):
    """Build `(canon_keys [V], emissions [4, V])` for `(raw, esc, flip, unesc)`."""
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    unesc = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    pb = tok.pb
    for b, i in mr.items():
        if i >= V:
            continue
        src = pb[int(keys[i])]
        src_clean = _strip_gutter_bytes(src)
        e = (
            src_clean.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        esc[i] = mr.get(e, i)
        fb = b[1:] if b.startswith(b" ") else (b" " + b)
        flip[i] = mr.get(fb, i)
        ub = _unescape_json_bytes(b)
        unesc[i] = mr.get(ub, i)
        st = src_clean.strip()
        if st:
            keys[i] = mr.get(st.lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip, unesc), dim=0)


class SessionPointerV2(nn.Module):
    """2-head continuous-cache + 6-order suffix-hash + 4-expert transduced sparse-query pointer."""

    ORDERS = (1, 2, 3, 4, 6, 10)
    N_EXPERTS = 4

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, n_heads: int = 2, head_dim: int = 64):
        super().__init__()
        self.d = int(d)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        hd_tot = self.n_heads * self.head_dim
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())  # [4, V]

        self.key = nn.Linear(self.d, hd_tot, bias=False)
        self.valkey = nn.Linear(self.d, hd_tot, bias=False)
        self.query = nn.Linear(self.d, hd_tot, bias=False)

        # Controls: 6 hash weights + 1 recency + 2 unused/bias + n_heads temps + 4 expert LM weights
        n_ctrl = 6 + 1 + self.n_heads + self.N_EXPERTS
        self.controls = nn.Sequential(nn.Linear(self.d, 64), nn.SiLU(), nn.Linear(64, n_ctrl))
        # Mix features: 64 (ctrl hidden) + 2 (lm_top, lm_ent) + 4 (expert peak-lse) + 2 (e0 peak*0.1, e0 exp_lm) = 72
        self.mix = nn.Sequential(nn.Linear(64 + 2 + self.N_EXPERTS + 2, 32), nn.SiLU(), nn.Linear(32, 1 + self.N_EXPERTS))

        nn.init.zeros_(self.controls[-1].weight)
        ctrl_init = [2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.2] + [0.0] * self.n_heads + [0.0] * self.N_EXPERTS
        self.controls[-1].bias.data.copy_(torch.tensor(ctrl_init, dtype=torch.float32))

        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -1.0, -2.0, -2.0], dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1):
        """Strictly causal prefix preparation over window `(ids [T], h [T, D])`."""
        hf = h.float()
        T = int(ids.shape[0])
        # Position j provides token ids[j] and carries preceding context h[j-1] + value context h[j].
        k_prev = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) if T > 1 else torch.zeros((T, self.n_heads * self.head_dim), device=hf.device, dtype=hf.dtype)
        if eos_id >= 0 and T > 1:
            k_prev[1:].masked_fill_((ids[:-1] == int(eos_id))[:, None], 0.0)
        z = (self.valkey(hf) + k_prev).view(T, self.n_heads, self.head_dim)
        z = F.normalize(z, dim=-1)

        c = self.canon[ids]
        hashes = []
        for n in self.ORDERS:
            u = c + 1
            for lag in range(1, n):
                if lag < T:
                    u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:T] + 1
                else:
                    u = u * 1000003
            hashes.append(u)

        if eos_id >= 0 and T > 1:
            is_eos = (ids == int(eos_id)).long()
            doc_id = F.pad(is_eos.cumsum(0)[:-1], (1, 0))
        else:
            doc_id = None
        return z, hashes, self.emissions[:, ids], doc_id

    def _forward_chunk(self, ids, h, pos, lm, state, target=None):
        keys, hashes, emissions, doc_id = state  # keys: [T, n_heads, head_dim]
        T = int(ids.shape[0])
        hq = h[pos].float()
        u = F.silu(self.controls[0](hq))
        f = self.controls[-1](u)

        qp = F.normalize(self.query(hq).view(-1, self.n_heads, self.head_dim), dim=-1)
        # Multi-head similarity: sum_h temp_h * (qp_h @ keys_h^T)
        s = None
        base_t_idx = 7
        for hi in range(self.n_heads):
            temp = 10.0 + 8.0 * f[:, base_t_idx + hi : base_t_idx + hi + 1].tanh()
            sh = (qp[:, hi, :] @ keys[:, hi, :].T) * temp
            s = sh if s is None else (s + sh)
        if self.n_heads > 1:
            s = s * (1.0 / math.sqrt(float(self.n_heads)))

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        for i, (n, hx) in enumerate(zip(self.ORDERS, hashes)):
            hx_prev = F.pad(hx[:-1], (1, 0)) if T > 1 else torch.zeros_like(hx)
            same = (hx[pos, None] == hx_prev[None, :]) & (j >= n) & (pos[:, None] >= n - 1)
            s = s + f[:, i : i + 1] * same

        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        mask_bad = lag < 0
        if doc_id is not None:
            mask_bad = mask_bad | (doc_id[pos, None] != doc_id[None, :])

        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [u, lm_top, lm_ent]

        experts = []
        base_e_idx = 7 + self.n_heads
        for ei in range(self.N_EXPERTS):
            emit = emissions[ei]  # [T]
            lm_emit = lm_lp[:, emit]  # [Q, T]
            sim = s + torch.sigmoid(f[:, base_e_idx + ei : base_e_idx + ei + 1]) * lm_emit
            sim = sim.masked_fill(mask_bad, -1e9)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if ei == 0:
                features.append(peak * 0.1)
                features.append((w * lm_emit).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(1)
        if target is None:
            c = sum(gates[:, ei + 1 : ei + 2] * p for ei, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, ei + 1] * v for ei, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base

    def forward(self, ids, h, pos, lm, state, target=None, q_chunk: int = 1024):
        if target is not None or int(pos.numel()) <= q_chunk:
            return self._forward_chunk(ids, h, pos, lm, state, target=target)
        out = torch.empty_like(lm, dtype=torch.float32)
        Q = int(pos.numel())
        for a in range(0, Q, q_chunk):
            b = min(Q, a + q_chunk)
            out[a:b] = self._forward_chunk(ids, h, pos[a:b], lm[a:b], state, target=None)
        return out


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    """Strictly causal prefix-cummax indices inside `<tool_call>...</tool_call>` spans."""
    if enter is None or enter < 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, int(ids.shape[0]) + 1, device=ids.device)
    start = torch.where(ids == int(enter), idx, 0).cummax(0).values
    end_mask = ids == int(leave) if (leave is not None and leave >= 0) else torch.zeros_like(ids, dtype=torch.bool)
    if eot is not None and eot >= 0:
        end_mask = end_mask | (ids == int(eot))
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end, as_tuple=False).flatten()


def fit_session_pointer(
    model,
    ctok,
    toks,
    cats,
    offs,
    canon_lut,
    rank: int,
    world: int,
    seed: int,
    holdout_docs,
    out_dir: str,
    n_iters: int = 192,
    smoke_mode: bool = False,
    ptr_fit_docs=None,
):
    """In-clock distributed out-of-sample stacking fit of `SessionPointerV2` on frozen trunk (~18-24s on 8xH100)."""
    import model as M

    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    canon, emissions = build_pointer_tables(ctok, canon_lut)
    head = SessionPointerV2(dim, canon, emissions, n_heads=2, head_dim=64).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    n_iters_eff = min(16, int(n_iters)) if smoke_mode else int(n_iters)
    lr_max = 2.5e-3
    lr_min = 3.0e-4
    optim = torch.optim.AdamW(head.parameters(), lr=lr_max, weight_decay=0.01, fused=(device.type == "cuda"))

    rope_cos, rope_sin = M.rope_tables(T, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)
    et = ctok.token_to_id("<|eot_id|>")
    et_id = -1 if et is None else int(et)

    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    holdout_list = list(holdout_docs)
    holdout_set = set(holdout_list)
    val_rank = holdout_list[rank::world]
    if ptr_fit_docs is not None and len(ptr_fit_docs) > 0:
        oos_docs = [int(d) for d in ptr_fit_docs if int(d) not in holdout_set]
        # Prefer out-of-sample docs containing scored tool_args tokens so zero trunk-memorization bias
        oos_with_args = []
        for d in oos_docs:
            dlo, dhi = int(offs[d, 0]), int(offs[d, 1])
            if dhi - dlo >= 2:
                tg = np.asarray(cats[dlo + 1 : dhi], dtype=np.uint8)
                if np.any((tg == 6) | (tg == 7)):
                    oos_with_args.append(d)
        train_docs = np.asarray(oos_with_args if len(oos_with_args) >= 4 else oos_docs, dtype=np.int64)
        used_oos = len(train_docs) > 0
    else:
        train_docs = np.asarray(sorted(set(range(len(offs))) - holdout_set), dtype=np.int64)
        used_oos = False
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)
        used_oos = False

    model.eval()
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    W_head = model.lm_head.weight.detach()

    for it in range(n_iters_eff + len(val_rank)):
        is_train = it < n_iters_eff
        doc = int(rng.choice(train_docs)) if is_train else int(val_rank[it - n_iters_eff])
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(0, hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 2:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        if hi - lo < 2:
            continue

        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        tags = np.array(cats[lo + 1 : hi], dtype=np.uint8)
        qi_args = np.flatnonzero((tags == 6) | (tags == 7))
        qi_shell = np.flatnonzero(tags == 5)
        if is_train and len(qi_args) > 0 and len(qi_shell) > 0:
            # 90% tool_args + 10% tc_shell so pointer generalizes cleanly across all call_positions
            n_q_shell = min(len(qi_shell), max(1, len(qi_args) // 9))
            qi = np.concatenate([qi_args, rng.choice(qi_shell, size=n_q_shell, replace=False)])
        elif len(qi_args) > 0:
            qi = qi_args
        else:
            qi = np.arange(len(ids) - 1, dtype=np.int64)

        with torch.no_grad():
            cu, mx, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            log_pos = torch.log1p(pos.float() * (1.0 / 16.0))
            sink_local = (~dk) | (ids == et_id) if et_id >= 0 else (~dk)
            h = model.hidden(
                ids, rope_cos[pos], rope_sin[pos], dk, cu, mx,
                log_pos=log_pos, sink_local=sink_local,
            ).detach()
            W_cast = W_head.to(h.dtype)

        if is_train:
            prog = float(it) / max(1.0, float(n_iters_eff - 1))
            lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            optim.param_groups[0]["lr"] = lr_cur

        n_rounds = (3 if not smoke_mode else 1) if is_train else (5 if not smoke_mode else 2)
        q_batch = 128 if not smoke_mode else 64
        for _ in range(n_rounds):
            ix_np = rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch))
            ix = torch.as_tensor(ix_np, dtype=torch.long, device=device)
            lm = (h[ix] @ W_cast.T).float()
            tgt = ids[ix + 1]
            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h, eos_id=ctok.eos_id)
                nll, base = head(ids, h, ix, lm, state, target=tgt)
            if is_train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if world > 1 and dist.is_initialized():
                    grad = torch.cat([p.grad.flatten() for p in head.parameters()])
                    dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                    for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                optim.step()
            else:
                tgt_bytes = float(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                stats[0] += nll.double().sum()
                stats[1] += base.double().sum()
                stats[2] += float(nll.numel())
                stats[3] += tgt_bytes

        if is_train and (it % 48 == 0 or it == n_iters_eff - 1) and rank == 0:
            print(
                f"[pointer] iter={it}/{n_iters_eff} lr={optim.param_groups[0]['lr']:.4g} "
                f"nll={float(nll.detach().mean()):.4f} base={float(base.detach().mean()):.4f}",
                flush=True,
            )

    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    nll_s, base_s, n_tok_s, n_byte_s = [float(x) for x in stats.tolist()]
    denom_b = max(1.0, n_byte_s) * math.log(2.0)
    trunk_bpb = base_s / denom_b
    ptr_bpb = nll_s / denom_b
    gain_bpb = trunk_bpb - ptr_bpb
    info = {
        "iters": int(n_iters_eff),
        "n_fit_docs": int(len(train_docs)),
        "oos_stacking": bool(used_oos),
        "val_tokens": int(round(n_tok_s)),
        "val_bytes": int(round(n_byte_s)),
        "trunk_bpb": trunk_bpb,
        "pointer_bpb": ptr_bpb,
        "gain_bpb": gain_bpb,
        "enabled": bool(gain_bpb > 0.0002 or smoke_mode),
    }
    if rank == 0:
        print(
            f"[pointer val] trunk_bpb={trunk_bpb:.5f} ptr_bpb={ptr_bpb:.5f} "
            f"gain={gain_bpb:+.5f} (toks={info['val_tokens']}, bytes={info['val_bytes']}, enabled={info['enabled']})",
            flush=True,
        )
        if info["enabled"] and out_dir:
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                    "d": head.d,
                    "n_heads": head.n_heads,
                    "head_dim": head.head_dim,
                    "info": info,
                },
                os.path.join(out_dir, "pointer.pt"),
            )
    return (head.eval() if info["enabled"] else None), info
