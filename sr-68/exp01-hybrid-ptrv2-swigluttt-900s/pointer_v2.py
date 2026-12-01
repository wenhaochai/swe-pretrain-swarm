"""PointerV2: 4-Head Zone-Aware Dual-Hash SessionPointer over (raw, esc, flip, unesc) views.

Strictly causal, stateless, GPU-vectorized copy head applied at <tool_call> positions.
Upgrades sr-45/sr-46 SessionPointer with:
  1. 4 dedicated 64-dim attention heads (one per emission table: raw, esc, flip, unesc).
  2. Dual-granularity n-gram hashes: 6 canonical (1,2,3,4,6,10) + 4 exact raw (1,2,4,8).
  3. Strictly causal 5-zone source bias (other/user, <think>, <tool_call>, <tool_response>, initial/system).
  4. Richer 5-way confidence-gated mixture (base LM + 4 emission experts), trained on 256 docs/rank with cosine decay.
"""
import math
import os
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist


CANON_NGRAMS = (1, 2, 3, 4, 6, 10)
EXACT_NGRAMS = (1, 2, 4, 8)
N_HASHES = len(CANON_NGRAMS) + len(EXACT_NGRAMS)  # 10
N_VIEWS = 4  # raw, esc, flip, unesc
N_ZONES = 5  # 0:other/user, 1:think, 2:tool_call, 3:tool_response, 4:pre-first-eot(system)
CTRL_PER_HEAD = N_HASHES + 3 + N_ZONES  # 10 hashes + recency + temp + lm_boost + 5 zones = 18


def build_tables(tok, canon):
    """Build canonical key lookup + 4 emission tables (raw, esc, flip, unesc) from fitted tokenizer."""
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    unesc = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    for b, i in mr.items():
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
        u = (
            b.replace(b"\\n", b"\n")
            .replace(b"\\r", b"\r")
            .replace(b"\\t", b"\t")
            .replace(b'\\"', b'"')
            .replace(b"\\\\", b"\\")
        )
        unesc[i] = mr.get(u, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip, unesc))


def extract_special_ids(tok, eos_id: int, eot_id: int) -> dict:
    """Resolve special tag token IDs cleanly for both CopyTikTok and HF tokenizers."""
    def _tid(s):
        v = tok.token_to_id(s)
        return -1 if v is None else int(v)

    return {
        "eos": int(eos_id),
        "eot": int(eot_id) if eot_id >= 0 else _tid("<|eot_id|>"),
        "think_en": _tid("<think>"),
        "think_ex": _tid("</think>"),
        "call_en": _tid("<tool_call>"),
        "call_ex": _tid("</tool_call>"),
        "resp_en": _tid("<tool_response>"),
        "resp_ex": _tid("</tool_response>"),
    }


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    """Strictly causal <tool_call> token positions via cummax."""
    if enter < 0 or ids.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_mask = torch.zeros_like(ids, dtype=torch.bool)
    if leave >= 0:
        end_mask = end_mask | (ids == leave)
    if eot >= 0:
        end_mask = end_mask | (ids == eot)
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()


def causal_zone_ids(ids: torch.Tensor, sids: dict) -> torch.Tensor:
    """Strictly causal O(T) GPU zone classifier per position j in {0..4}.
    Depends ONLY on ids[:j+1]:
      0 = user / assistant reply / other
      1 = <think>
      2 = <tool_call>
      3 = <tool_response>
      4 = initial prefix before first <|eot_id|> (typically system prompt)
    """
    T = ids.shape[0]
    dev = ids.device
    if T == 0:
        return torch.empty(0, dtype=torch.long, device=dev)
    idx = torch.arange(1, T + 1, device=dev)
    eot = sids.get("eot", -1)
    eos = sids.get("eos", -1)
    rst = torch.zeros(T, dtype=torch.bool, device=dev)
    if eot >= 0:
        rst = rst | (ids == eot)
    if eos >= 0:
        rst = rst | (ids == eos)
    t_rst = torch.where(rst, idx, 0).cummax(0).values

    def _in_span(en_k: str, ex_k: str) -> torch.Tensor:
        en = sids.get(en_k, -1)
        ex = sids.get(ex_k, -1)
        if en < 0:
            return torch.zeros(T, dtype=torch.bool, device=dev)
        s = torch.where(ids == en, idx, 0).cummax(0).values
        em = rst | (ids == ex) if ex >= 0 else rst
        e = torch.where(em, idx, 0).cummax(0).values
        return s > e

    in_think = _in_span("think_en", "think_ex")
    in_call = _in_span("call_en", "call_ex")
    in_resp = _in_span("resp_en", "resp_ex")

    z = torch.zeros(T, dtype=torch.long, device=dev)
    z = torch.where(t_rst == 0, torch.full_like(z, 4), z)
    z = torch.where(in_think, torch.full_like(z, 1), z)
    z = torch.where(in_call, torch.full_like(z, 2), z)
    z = torch.where(in_resp, torch.full_like(z, 3), z)
    return z


def _prefix_hashes(seq: torch.Tensor, orders: tuple) -> list:
    """Prefix-only polynomial rolling hashes; wraparound is never read."""
    L = len(seq)
    out = []
    for n in orders:
        u = seq + 1
        for lag in range(1, n):
            if lag < L:
                u = u * 1000003 + F.pad(seq[:-lag], (lag, 0))[:L] + 1
            else:
                u = u * 1000003 + 1
        out.append(u)
    return out


class SessionPointerV2(nn.Module):
    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, head_dim: int = 64):
        super().__init__()
        self.head_dim = int(head_dim)
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())  # [4, V]
        h_tot = N_VIEWS * self.head_dim
        self.key = nn.Linear(d, h_tot, bias=False)
        self.valkey = nn.Linear(d, h_tot, bias=False)
        self.query = nn.Linear(d, h_tot, bias=False)
        self.ctrl_in = nn.Linear(d, 96)
        self.ctrl_out = nn.Linear(96, N_VIEWS * CTRL_PER_HEAD)
        # Features: silu(u)[96] + lm_top[1] + lm_ent[1] + 4 views * 3 stats[12] = 110
        self.mix = nn.Sequential(nn.Linear(96 + 2 + N_VIEWS * 3, 64), nn.SiLU(), nn.Linear(64, 1 + N_VIEWS))

        nn.init.zeros_(self.ctrl_out.weight)
        per_head_init = torch.tensor(
            [1.8, 1.4, 1.0, 1.0, 1.0, 1.0]  # 6 canonical n-gram weights
            + [0.6, 0.8, 0.8, 0.8]          # 4 exact n-gram weights
            + [0.2, 0.0, 0.0]               # recency, temp, lm_boost
            + [0.0, 0.0, 0.0, 0.0, 0.0],    # 5 zone biases
            dtype=torch.float32,
        )
        self.ctrl_out.bias.data.copy_(per_head_init.repeat(N_VIEWS))
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -0.8, -1.8, -1.8], dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, sids: dict):
        hf = h.float()
        T = len(ids)
        z = self.valkey(hf) + F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        z = F.normalize(z.view(T, N_VIEWS, self.head_dim), dim=-1).permute(1, 0, 2).contiguous()  # [4, T, hd]
        c = self.canon[ids]
        hashes = _prefix_hashes(c, CANON_NGRAMS) + _prefix_hashes(ids, EXACT_NGRAMS)
        orders = CANON_NGRAMS + EXACT_NGRAMS
        zones = causal_zone_ids(ids, sids)
        return z, hashes, orders, zones, self.emissions[:, ids]

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, orders, zones, emissions = state
        T = len(ids)
        Q = len(pos)
        dev = ids.device

        hq = h[pos].float()
        u = F.silu(self.ctrl_in(hq))  # [Q, 96]
        ctrl = self.ctrl_out(u).view(Q, N_VIEWS, CTRL_PER_HEAD)
        qp = F.normalize(self.query(hq).view(Q, N_VIEWS, self.head_dim), dim=-1)  # [Q, 4, hd]

        j = torch.arange(T, device=dev)
        lag = pos[:, None] - j[None, :]  # [Q, T]
        lag_log = torch.log1p(lag.clamp_min(0).float())
        future_mask = lag < 0

        # Precompute 10 binary n-gram match masks once across all 4 heads
        same_masks = []
        for n, hx in zip(orders, hashes):
            hx_prev = F.pad(hx[:-1], (1, 0)) if T > 1 else torch.zeros_like(hx)
            same = (hx[pos, None] == hx_prev[None, :]) & (j[None, :] >= n) & (pos[:, None] >= n - 1)
            same_masks.append(same)

        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [u, lm_top, lm_ent]
        experts = []

        for e in range(N_VIEWS):
            fe = ctrl[:, e, :]  # [Q, 18]
            temp = 12.0 + 8.0 * fe[:, N_HASHES + 1 : N_HASHES + 2].tanh()
            s = (qp[:, e, :] @ keys[e].T) * temp  # [Q, T]
            for k, same in enumerate(same_masks):
                s = s + fe[:, k : k + 1] * same
            s = s - F.softplus(fe[:, N_HASHES : N_HASHES + 1]) * 0.4 * lag_log
            zb = fe[:, N_HASHES + 3 :]  # [Q, 5]
            s = s + zb[:, zones]
            emit = emissions[e]  # [T]
            lm_emit = lm_lp[:, emit]  # [Q, T]
            s = s + torch.sigmoid(fe[:, N_HASHES + 2 : N_HASHES + 3]) * lm_emit
            s = s.masked_fill(future_mask, -1e5)

            w = s.softmax(-1)
            peak = s.amax(1, keepdim=True)
            lse = s.logsumexp(1, keepdim=True)
            features.append(peak - lse)
            features.append(peak * 0.1)
            features.append((w * lm_emit).sum(1, keepdim=True))

            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(Q, -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :])).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)  # [Q, 5]
        if target is None:
            c_mix = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c_mix.clamp_min(1e-38).log())
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def fit_pointer_v2(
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
    out: str,
    n_train_docs: int = 256,
    q_per_round: int = 256,
    rounds_train: int = 3,
    lr_peak: float = 2.0e-3,
    lr_min: float = 2.0e-4,
):
    """Train SessionPointerV2 post-trunk on frozen hidden states, strictly excluding `holdout`."""
    import model as M

    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = model.c["hidden"]
    T = model.c["seq_len"]
    sids = extract_special_ids(ctok, int(model.c.get("eos_id", M.EOS_ID)), int(model.c.get("eot_id", -1)))
    et = sids["eot"]

    keys, emissions = build_tables(ctok, tagger.canon_lut)
    head = SessionPointerV2(dim, keys, emissions).to(device)
    if world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(head.parameters(), lr=lr_peak, weight_decay=5e-3, fused=(device.type == "cuda"))
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    rng = np.random.default_rng((seed, 4321, rank))
    val = list(holdout)[rank::world]
    hold_set = set(holdout)
    train_docs = np.asarray([i for i in range(len(offs)) if i not in hold_set], dtype=np.int64)
    if len(train_docs) == 0:
        train_docs = np.arange(len(offs), dtype=np.int64)

    stats = torch.zeros(4, dtype=torch.float64, device=device)
    head.train()
    for it in range(n_train_docs + len(val)):
        is_train = it < n_train_docs
        if not is_train:
            head.eval()
        doc = int(rng.choice(train_docs)) if is_train else int(val[it - n_train_docs])
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 2:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(len(ids) - 1)

        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            sl = (~dk) | (ids == et) if et >= 0 else (~dk)
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                sink_local=sl,
            ).detach()
            W = model.lm_head.weight.to(h.dtype)

        if is_train:
            frac = float(it) / float(max(1, n_train_docs - 1))
            lr_cur = lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * frac))
            optim.param_groups[0]["lr"] = lr_cur

        n_rnd = rounds_train if is_train else 5
        for _ in range(n_rnd):
            qsz = q_per_round if is_train else min(len(qi), 256)
            ix = torch.tensor(rng.choice(qi, size=qsz, replace=(len(qi) < qsz)), dtype=torch.long, device=device)
            lm = (h[ix] @ W.T).float()
            tgt = ids[ix + 1]
            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h, sids)
                nll, base = head(ids, h, ix, lm, state, tgt)
            if is_train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if world > 1:
                    grads = [p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten() for p in head.parameters()]
                    grad = torch.cat(grads)
                    dist.all_reduce(grad)
                    grad.div_(world)
                    for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                        if p.grad is None:
                            p.grad = g.view_as(p).clone()
                        else:
                            p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                optim.step()
            else:
                b_sum = float(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                stats[0] += nll.double().sum()
                stats[1] += base.double().sum()
                stats[2] += float(nll.numel())
                stats[3] += b_sum

        if is_train and (it % 64 == 0 or it == n_train_docs - 1) and rank == 0:
            print(
                f"[pointer_v2] it={it}/{n_train_docs} lr={lr_cur:.5f} "
                f"nll={float(nll.detach().mean()):.4f} base={float(base.detach().mean()):.4f} "
                f"t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    if world > 1:
        dist.all_reduce(stats)
    info = {}
    if rank == 0:
        nll_s, base_s, ntok_s, nbyt_s = [float(x) for x in stats.tolist()]
        bpb_ptr = (nll_s / math.log(2.0)) / max(1.0, nbyt_s)
        bpb_base = (base_s / math.log(2.0)) / max(1.0, nbyt_s)
        info = {
            "fit_s": round(time.perf_counter() - t0, 2),
            "holdout_sampled_bpb_base": round(bpb_base, 6),
            "holdout_sampled_bpb_ptr": round(bpb_ptr, 6),
            "holdout_sampled_delta": round(bpb_ptr - bpb_base, 6),
            "holdout_tokens": int(ntok_s),
            "holdout_bytes": int(nbyt_s),
        }
        print(
            f"[pointer_v2 done] fit={info['fit_s']:.1f}s holdout_sampled: "
            f"base={bpb_base:.5f} -> ptr_v2={bpb_ptr:.5f} (delta={bpb_ptr-bpb_base:+.5f} BPB)",
            flush=True,
        )
        torch.save(head.state_dict(), os.path.join(out, "pointer_v2.pt"))
    return head.eval(), info
