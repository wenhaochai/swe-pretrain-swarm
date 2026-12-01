"""Strictly causal neural+lexical SessionPointer and integer-packed Span-Transduced RenderCopy heads.

Grounds in:
  - Merity et al. (2017), Pointer Sentinel Mixture Models (ICLR 2017)
  - Grave, Joulin & Usunier (2017), Improving Neural Language Models with a Continuous Cache (ICLR 2017)
  - Gu et al. (2016), Incorporating Copying Mechanism in Sequence-to-Sequence Learning (ACL 2016)
  - Knight & Graehl (1998) / Mohri (2002), Weighted FST / Escape & Gutter String Transduction
"""

from __future__ import annotations

import collections
import json
import math
import os
import re

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F

RC_K = 12
RC_NF = 14
_RE_GUTTER_STR = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
_RE_GUTTER_TOK = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def _escape_bytes(b: bytes) -> bytes:
    return (
        b.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def build_pointer_tables(tok, canon_lut) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds canonical key table `[V]` and 4-view emission table `[4, V]` (`raw, esc, space_flip, gutter_esc`)."""
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    gut = raw.clone()
    keys = torch.as_tensor(canon_lut, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    esc_nl_id = int(mr.get(b"\\n", -1))
    specials = set(tok.special_tokens.values())

    for b, idx in mr.items():
        i = int(idx)
        if i < 0 or i >= V or i in specials or not b:
            continue
        src = tok.pb[int(keys[i])]
        e = _escape_bytes(src)
        esc_id = int(mr.get(e, i))
        esc[i] = esc_id
        flip_b = b[1:] if b.startswith(b" ") else (b" " + b)
        flip[i] = int(mr.get(flip_b, i))
        if _RE_GUTTER_TOK.match(b) is not None and 0 <= esc_nl_id < V:
            gut[i] = esc_nl_id
        else:
            gut[i] = esc_id
        if src.strip():
            keys[i] = int(mr.get(src.strip().lower(), int(keys[i])))

    return keys, torch.stack((raw, esc, flip, gut), dim=0)


class MultiViewSessionPointer(nn.Module):
    """4-view (`raw`, `rfc8259_esc`, `space_flip`, `gutter_esc`) neural+lexical pointer-sentinel mixture head."""

    NGRAM_ORDERS = (1, 2, 3, 4, 6, 10)

    def __init__(self, d_model: int, canon: torch.Tensor, emissions: torch.Tensor):
        super().__init__()
        self.n_views = int(emissions.shape[0])  # 4
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())
        self.key = nn.Linear(d_model, 64, bias=False)
        self.valkey = nn.Linear(d_model, 64, bias=False)
        self.query = nn.Linear(d_model, 64, bias=False)
        # 6 n-gram weights + 1 recency + 1 temp + 4 per-view LM-agreement gates = 12 controls
        self.controls = nn.Sequential(nn.Linear(d_model, 64), nn.SiLU(), nn.Linear(64, 8 + self.n_views))
        # features: 64 (`silu(u)`) + 2 (`lm_top, lm_ent`) + n_views (`peak - lse`) + 2 (`peak0, agree0`)
        in_mix = 64 + 2 + self.n_views + 2
        self.mix = nn.Sequential(nn.Linear(in_mix, 32), nn.SiLU(), nn.Linear(32, 1 + self.n_views))
        nn.init.zeros_(self.controls[-1].weight)
        init_ctrl = [2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.2, 0.0] + [0.0] * self.n_views
        self.controls[-1].bias.data.copy_(torch.tensor(init_ctrl, dtype=torch.float32))
        nn.init.zeros_(self.mix[-1].weight)
        init_mix = [2.0, 0.0, -1.0, -2.0, -2.2][: 1 + self.n_views]
        self.mix[-1].bias.data.copy_(torch.tensor(init_mix, dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1):
        T = int(ids.numel())
        hf = h.float()
        # z[j] depends only on h[j] and h[j-1] (strictly <= j)
        z = self.valkey(hf) + F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        c = self.canon[ids]
        if eos_id >= 0 and T > 1:
            is_new_doc = F.pad((ids[:-1] == eos_id), (1, 0), value=True)
            doc_id = is_new_doc.to(torch.int32).cumsum(0)
            idx_t = torch.arange(T, device=ids.device, dtype=torch.long)
            doc_start = torch.where(is_new_doc, idx_t, torch.zeros_like(idx_t)).cummax(0).values
        else:
            doc_id = torch.zeros(T, device=ids.device, dtype=torch.int32)
            doc_start = torch.zeros(T, device=ids.device, dtype=torch.long)

        hashes = []
        for n in self.NGRAM_ORDERS:
            u = c + 1
            for lag in range(1, n):
                if lag < T:
                    u = u * 1000003 + F.pad(c[:-lag], (lag, 0)) + 1
                else:
                    u = u * 1000003
            hashes.append(u)
        keys_norm = F.normalize(z, dim=-1).to(h.dtype)
        return keys_norm, hashes, self.emissions[:, ids], doc_id, doc_start

    def forward(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        pos: torch.Tensor,
        lm_logits: torch.Tensor,
        state,
        target: torch.Tensor | None = None,
    ):
        keys_norm, hashes, emissions, doc_id, doc_start = state
        T = int(ids.numel())
        hq = h.index_select(0, pos).float()
        u = self.controls[0](hq)
        su = F.silu(u)
        f = self.controls[-1](su)
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys_norm.float().t()) * (12.0 + 8.0 * f[:, 7:8].tanh())

        j = torch.arange(T, device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = doc_id.index_select(0, pos)[:, None] == doc_id[None, :]
        valid_j = (lag >= 0) & same_doc

        ds_j = doc_start[None, :]
        ds_p = doc_start.index_select(0, pos)[:, None]
        j_rel = j[None, :] - ds_j
        p_rel = pos[:, None] - ds_p

        for idx_n, (n, hx) in enumerate(zip(self.NGRAM_ORDERS, hashes)):
            prev_hx = F.pad(hx[:-1], (1, 0))
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (j_rel >= n) & (p_rel >= n - 1) & valid_j
            s = s + f[:, idx_n : idx_n + 1] * same.to(s.dtype)

        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        lm = F.log_softmax(lm_logits.float(), dim=-1)
        lm_top = lm.amax(dim=1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(dim=1, keepdim=True)
        features = [su, lm_top, lm_ent]
        experts = []
        valid_f = valid_j.to(torch.float32)

        for v_i in range(self.n_views):
            emit = emissions[v_i]
            # Mask `emit` on invalid future positions so future token IDs are never even gathered meaningfully
            emit_safe = torch.where(valid_j, emit[None, :], torch.zeros_like(lag))
            lm_emit = lm.gather(1, emit_safe)
            sim = s + torch.sigmoid(f[:, 8 + v_i : 9 + v_i]) * lm_emit
            sim = sim.masked_fill(~valid_j, -1e9)
            w = sim.softmax(dim=-1) * valid_f
            w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            peak = sim.amax(dim=1, keepdim=True)
            lse_sim = sim.logsumexp(dim=1, keepdim=True)
            features.append(peak - lse_sim)
            if v_i == 0:
                features.append(peak * 0.1)
                features.append((w * lm_emit).sum(dim=1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit_safe, w)
            else:
                votes = (w * ((target[:, None] == emit_safe) & valid_j).to(torch.float32)).sum(dim=1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            c_mix = sum(gates[:, v_i + 1 : v_i + 2] * p for v_i, p in enumerate(experts))
            return torch.logaddexp(
                lm + gates[:, :1].clamp_min(1e-15).log(),
                c_mix.clamp_min(1e-38).log(),
            )
        base_nll = -lm.gather(1, target[:, None])[:, 0]
        p_tot = gates[:, 0] * (-base_nll).exp() + sum(gates[:, v_i + 1] * v for v_i, v in enumerate(experts))
        return -p_tot.clamp_min(1e-36).log(), base_nll


def tool_call_positions(ids: torch.Tensor, enter_id: int, leave_id: int, eot_id: int, eos_id: int = -1) -> torch.Tensor:
    """Strictly causal mask of token indices currently inside `<tool_call> ... </tool_call>`."""
    if enter_id < 0 or leave_id < 0 or ids.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, ids.numel() + 1, device=ids.device, dtype=torch.long)
    z = torch.zeros_like(idx)
    start = torch.where(ids == enter_id, idx, z).cummax(0).values
    end_cond = (ids == leave_id) | (ids == eot_id) if eot_id >= 0 else (ids == leave_id)
    if eos_id >= 0:
        end_cond = end_cond | (ids == eos_id)
    end = torch.where(end_cond, idx, z).cummax(0).values
    return torch.nonzero(start > end, as_tuple=False).flatten()


# ---------------------------------------------------------------------------
# Fast Integer-Packed Span-Transduced RenderCopy (`BonusNet`)
# ---------------------------------------------------------------------------

def rendercopy_candidates(ids, tok):
    """Strictly causal, stateless prefix retrieval over raw history & JSON-re-encoded completed spans.

    Packs 3-gram keys into single 45-bit Python ints `(a << 30) | (b << 15) | c` (zero tuple allocations)
    and exits immediately when no `<tool_call>` token occurs in `ids`.
    """
    starts = tok.special_tokens
    call = starts.get("<tool_call>", -1)
    if call < 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty((0, RC_K), dtype=np.int64),
            np.empty((0, RC_K, RC_NF), dtype=np.float32),
        )
    raw = ids if isinstance(ids, list) else list(map(int, ids))
    if call not in raw:
        return (
            np.empty(0, dtype=np.int64),
            np.empty((0, RC_K), dtype=np.int64),
            np.empty((0, RC_K, RC_NF), dtype=np.float32),
        )

    response = starts["<tool_response>"]
    endresp = starts["</tool_response>"]
    think = starts["<think>"]
    endthink = starts["</think>"]
    endcall = starts["</tool_call>"]
    eos_id = int(getattr(tok, "eos_id", -1))

    streams = [raw]
    closed = [-1]
    tables = [[{}, {}], [{}, {}]]

    def reset_tables():
        nonlocal streams, closed, tables
        streams = [raw]
        closed = [-1]
        tables = [[{}, {}], [{}, {}]]

    def add_pos(seqno: int, j: int, min_j: int = 0):
        s = streams[seqno]
        t1, t3 = tables[1 if seqno != 0 else 0]
        key1 = s[j - 1]
        q1 = t1.get(key1)
        if q1 is None:
            q1 = t1[key1] = collections.deque(maxlen=5)
        q1.append((seqno, j))
        if j - min_j >= 3:
            key3 = (s[j - 3] << 30) | (s[j - 2] << 15) | key1
            q3 = t3.get(key3)
            if q3 is None:
                q3 = t3[key3] = collections.deque(maxlen=28)
            q3.append((seqno, j))

    def render_span(lo: int, hi: int):
        if hi <= lo:
            return
        text = tok.decode(raw[lo:hi])
        stripped = _RE_GUTTER_STR.sub("", text)
        variants = (text, stripped) if stripped != text else (text,)
        for s_txt in variants:
            z = json.dumps(s_txt, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = tok.encode(z)
            if len(src) < 2:
                continue
            no = len(streams)
            streams.append(src)
            closed.append(hi)
            for j in range(1, len(src)):
                add_pos(no, j, 0)

    in_call = False
    lo_call = 0
    last_field = 0
    tail = b""
    doc_start = 0
    span_start = None
    pb = tok.pb
    log1p = math.log1p

    qpos = []
    cands = []
    feats = []

    for i, tid in enumerate(raw):
        if i > doc_start:
            add_pos(0, i, doc_start)
        if tid == eos_id:
            reset_tables()
            doc_start = i + 1
            in_call = False
            span_start = None
            tail = b""
            continue
        if tid == response or tid == think:
            span_start = i + 1
        elif tid == endresp or tid == endthink:
            render_span(doc_start if span_start is None else span_start, i)
            span_start = None
        elif tid == call:
            in_call = True
            lo_call = i
            last_field = 0
            tail = b""
        elif tid == endcall:
            in_call = False

        if not in_call:
            continue

        tail = (tail + pb[tid])[-48:]
        if b'"old_str":' in tail:
            last_field = 1
        elif b'"new_str":' in tail:
            last_field = 2
        elif b'"path":' in tail:
            last_field = 3
        elif b'"command":' in tail:
            last_field = 4
        elif b'"file_text":' in tail:
            last_field = 5

        has_k3 = (i - doc_start) >= 2
        key3_q = ((raw[i - 2] << 30) | (raw[i - 1] << 15) | tid) if has_k3 else -1
        best = {}
        max_back = i - doc_start + 1

        for role in (0, 1):
            t1, t3 = tables[role]
            q3 = t3.get(key3_q) if has_k3 else None
            q1 = t1.get(tid)
            if not q3 and not q1:
                continue
            seen = set()
            for q in (q3, q1):
                if not q:
                    continue
                for no, j in reversed(q):
                    if no == 0 and j <= doc_start:
                        continue
                    pair = (no << 20) | j
                    if pair in seen:
                        continue
                    seen.add(pair)
                    s = streams[no]
                    min_s = doc_start if no == 0 else 0
                    limit = min(120, max_back, j - min_s)
                    n = 1
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    nxt = s[j]
                    score = log1p(n) - 0.025 * log1p(age)
                    ent = best.get(nxt)
                    if ent is None:
                        if role == 0:
                            best[nxt] = [score, n, age, -9.0, 0, 0, 1, 0]
                        else:
                            best[nxt] = [-9.0, 0, 0, score, n, age, 0, 1]
                    else:
                        if role == 0:
                            ent[6] += 1
                            if score > ent[0]:
                                ent[0], ent[1], ent[2] = score, n, age
                        else:
                            ent[7] += 1
                            if score > ent[3]:
                                ent[3], ent[4], ent[5] = score, n, age

        if not best:
            continue

        ordered = sorted(best.items(), key=lambda kv: (kv[1][0] if kv[1][0] >= kv[1][3] else kv[1][3]), reverse=True)[:RC_K]
        ii = [0] * RC_K
        ff = np.zeros((RC_K, RC_NF), dtype=np.float32)
        f_len_best = log1p(len(best)) / 3.0
        f_pos_call = min(1.0, log1p(i - lo_call) / 6.0)
        for k_idx, (cand_tok, ent) in enumerate(ordered):
            ii[k_idx] = cand_tok
            ff[k_idx, 0] = 1.0
            ff[k_idx, 1] = log1p(ent[1])
            ff[k_idx, 2] = log1p(ent[4])
            ff[k_idx, 3] = log1p(ent[6])
            ff[k_idx, 4] = log1p(ent[7])
            ff[k_idx, 5] = log1p(ent[2]) * 0.1
            ff[k_idx, 6] = log1p(ent[5]) * 0.1
            ff[k_idx, 7] = f_len_best
            ff[k_idx, 8] = f_pos_call
            if 1 <= last_field <= 5:
                ff[k_idx, 8 + last_field] = 1.0
        qpos.append(i)
        cands.append(ii)
        feats.append(ff)

    if not qpos:
        return (
            np.empty(0, dtype=np.int64),
            np.empty((0, RC_K), dtype=np.int64),
            np.empty((0, RC_K, RC_NF), dtype=np.float32),
        )
    return (
        np.asarray(qpos, dtype=np.int64),
        np.asarray(cands, dtype=np.int64).reshape(-1, RC_K),
        np.asarray(feats, dtype=np.float32).reshape(-1, RC_K, RC_NF),
    )


class RenderCopyBonus(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(RC_NF + 2, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -4.0)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0, -80.0)


def enrich_rendercopy_features(logits: torch.Tensor, cands: torch.Tensor, feats: torch.Tensor):
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, cands) - lse
    max_gap = ((logits.max(dim=1, keepdim=True).values - lse) * (1.0 / 3.0))[:, None, :].expand(-1, RC_K, -1)
    ff = torch.cat([feats, (lp.clamp(min=-24.0) * (1.0 / 6.0))[:, :, None], max_gap], dim=2)
    return ff, lse, lp


def apply_rendercopy_bonus(ids_list, tok, logits_2d: torch.Tensor, bonus_net: RenderCopyBonus):
    pos, cc, ff = rendercopy_candidates(ids_list, tok)
    if len(pos) == 0:
        return logits_2d
    dev = logits_2d.device
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], device=dev, dtype=torch.long)
        c = torch.as_tensor(cc[sl], device=dev, dtype=torch.long)
        f = torch.as_tensor(ff[sl], device=dev, dtype=torch.float32)
        rows = logits_2d.index_select(0, z).float()
        f_enr, lse, lp = enrich_rendercopy_features(rows, c, f)
        b = bonus_net(f_enr)
        good = f[:, :, 0] != 0
        r_idx, k_idx = torch.where(good)
        if r_idx.numel() > 0:
            upd = lse[r_idx, 0] + torch.logaddexp(lp[r_idx, k_idx], b[r_idx, k_idx])
            logits_2d[z[r_idx], c[r_idx, k_idx]] = upd.to(logits_2d.dtype)
    return logits_2d


# ---------------------------------------------------------------------------
# Fast In-Run Fitting & Holdout Calibration (`<= ~14 s` total on 8xH100)
# ---------------------------------------------------------------------------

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
    holdout_indices,
    out_dir: str,
    n_train_iters: int = 128,
    ptr_fit_indices=None,
):
    """Post-trains `MultiViewSessionPointer` out-of-sample on `ptr_fit_indices` (Wolpert 1992) and saves `pointer.pt`."""
    import model as M_mod

    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    head = MultiViewSessionPointer(dim, *build_pointer_tables(ctok, canon_lut)).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    optim = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=5e-3, fused=(device.type == "cuda"))
    rope_helper = M_mod._M(model, ctok, device, T)
    eot_id = rope_helper.eot_id
    eos_id = int(ctok.eos_id)

    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    holdout_set = set(int(x) for x in holdout_indices)
    doc_lens = offs[:, 1] - offs[:, 0]
    if ptr_fit_indices is not None and len(ptr_fit_indices) > 0:
        all_docs = [int(i) for i in ptr_fit_indices if (int(i) not in holdout_set) and int(doc_lens[int(i)]) >= 4]
    else:
        all_docs = []
    if not all_docs:
        all_docs = [i for i in range(len(offs)) if (i not in holdout_set) and int(doc_lens[i]) >= 4]
    if not all_docs:
        all_docs = [i for i in range(len(offs)) if int(doc_lens[i]) >= 2]
    train_docs = np.asarray(all_docs, dtype=np.int64)
    val_docs = [i for i in sorted(holdout_set)[rank::world] if int(doc_lens[i]) >= 4]

    stats = torch.zeros(4, device=device, dtype=torch.float64)

    def _run_doc(doc: int, is_train: bool, it_idx: int = 0):
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(0, hi - lo - T + 1))
            hi = lo + T
        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7))
        if len(qi) == 0:
            qi = np.arange(len(ids) - 1)

        with torch.no_grad():
            cu, _, pos, dk = M_mod.doc_boundaries_and_pos(ids[None], eos_id=eos_id)
            cos_p, sin_p = rope_helper.compute_rope(ids[None], pos)
            log_pos = torch.log1p(pos.float() * (1.0 / 16.0))
            sink_local = (~dk) | (ids == eot_id) if eot_id >= 0 else (~dk)
            h = model.hidden(
                ids, cos_p, sin_p,
                dk, cu, max(1, len(ids)), log_pos=log_pos, sink_local=sink_local,
            ).detach()
            W = model.lm_head.weight.to(h.dtype)

        n_rounds = 3 if is_train else 4
        sample_sz = min(128, max(1, len(qi)))
        nll = base = None
        for _ in range(n_rounds):
            sel_np = rng.choice(qi, size=sample_sz, replace=(len(qi) < sample_sz))
            ix = torch.as_tensor(sel_np, device=device, dtype=torch.long)
            lm = (h.index_select(0, ix) @ W.t()).float()
            tgt = ids.index_select(0, ix + 1)
            with torch.set_grad_enabled(is_train):
                state = head.prepare(ids, h, eos_id=eos_id)
                nll, base = head(ids, h, ix, lm, state, target=tgt)
            if is_train:
                optim.zero_grad(set_to_none=True)
                nll.mean().backward()
                if world > 1 and dist.is_initialized():
                    flat_g = torch.cat([p.grad.flatten() for p in head.parameters()])
                    dist.all_reduce(flat_g)
                    flat_g.div_(world)
                    for p, g in zip(head.parameters(), flat_g.split([p.numel() for p in head.parameters()])):
                        p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                if it_idx == int(0.75 * n_train_iters):
                    optim.param_groups[0]["lr"] = 6.5e-4
                optim.step()
            else:
                n_bytes = float(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                stats[0] += nll.sum().double()
                stats[1] += base.sum().double()
                stats[2] += float(nll.numel())
                stats[3] += n_bytes
        if is_train and (it_idx % 32 == 0) and rank == 0 and nll is not None:
            print(f"[pointer] iter={it_idx}/{n_train_iters} nll={float(nll.detach().mean().item()):.4f} base={float(base.detach().mean().item()):.4f}", flush=True)

    if len(train_docs) > 0:
        for it in range(int(n_train_iters)):
            _run_doc(int(rng.choice(train_docs)), is_train=True, it_idx=it)
    for doc in val_docs:
        _run_doc(int(doc), is_train=False)

    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats)
    if rank == 0:
        b_cnt = max(1.0, float(stats[3].item()))
        ptr_bpb = float(stats[0].item()) / (b_cnt * math.log(2.0))
        base_bpb = float(stats[1].item()) / (b_cnt * math.log(2.0))
        print(
            f"[pointer holdout] ptr_bpb={ptr_bpb:.5f} base_bpb={base_bpb:.5f} gain={base_bpb - ptr_bpb:+.5f} "
            f"tokens={int(stats[2].item())}",
            flush=True,
        )
        tmp_pt = os.path.join(out_dir, f"pointer.pt.tmp.{os.getpid()}")
        final_pt = os.path.join(out_dir, "pointer.pt")
        torch.save(head.state_dict(), tmp_pt)
        os.replace(tmp_pt, final_pt)
    if world > 1 and dist.is_initialized():
        dist.barrier()
    return head.eval()


def calibrate_rendercopy_bonus(
    model,
    ctok,
    holdout_texts,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    pointer_head=None,
    dyn_cfg=None,
    head_fisher=None,
    smoke_mode: bool = False,
):
    """Calibrates `RenderCopyBonus` on singleton-repo holdout texts from `/data/train` on top of `(dyn_eval + pointer_head)`."""
    import model as M_mod
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes

    base_dyn = dict(dyn_cfg) if dyn_cfg else None
    if base_dyn is not None:
        base_dyn.pop("bonus", None)
    wrap = M_mod._M(model, ctok, device, seq_len, dyn_cfg=base_dyn, head_fisher=head_fisher)
    if pointer_head is not None:
        wrap.pointer = pointer_head

    samples = [[], []]
    totals = np.zeros((2, 2), dtype=np.float64)
    stride = max(1, seq_len // 2)

    with torch.no_grad():
        for d in range(rank, len(holdout_texts), world):
            txt = holdout_texts[d]
            ids = ctok.encode(txt)
            if len(ids) < 4:
                continue
            spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
            mask = model_output_mask(txt, np.asarray(ctok.token_offsets(txt), dtype=np.int64).reshape(-1, 2), spans)
            part = int(d % 5 == 0)
            totals[part, 1] += span_bytes(txt, spans)
            prev = 0
            for lo in range(0, len(ids), stride):
                hi = min(lo + seq_len, len(ids))
                y = ids[lo:hi]
                if len(y) < 2:
                    break
                idx = np.nonzero(mask[lo + 1 : hi])[0]
                idx = idx[idx + lo + 1 >= prev]
                prev = hi
                if len(idx) > 0:
                    y_t = torch.as_tensor(y, device=device, dtype=torch.long)
                    logits = wrap.logits(y_t[None])[0]
                    p, c, f = rendercopy_candidates(y, ctok)
                    if len(p) > 0:
                        sel = np.isin(p, idx)
                        p, c, f = p[sel], c[sel], f[sel]
                    for i in range(0, len(idx), 256):
                        z = torch.as_tensor(idx[i : i + 256], device=device, dtype=torch.long)
                        lg = logits.index_select(0, z).float()
                        totals[part, 0] += F.cross_entropy(lg, y_t.index_select(0, z + 1), reduction="sum").item()
                    for i in range(0, len(p), 512):
                        z = torch.as_tensor(p[i : i + 512], device=device, dtype=torch.long)
                        ck = torch.as_tensor(c[i : i + 512], device=device, dtype=torch.long)
                        fk = torch.as_tensor(f[i : i + 512], device=device, dtype=torch.float32)
                        lg = logits.index_select(0, z).float()
                        g, lse, _ = enrich_rendercopy_features(lg, ck, fk)
                        tgt = y_t.index_select(0, z + 1)[:, None]
                        ll = lg.gather(1, tgt) - lse
                        hit = (ck == tgt) & (fk[:, :, 0] != 0)
                        samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
                    del logits
                if hi == len(ids):
                    break

    def _flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v, dim=0) for v in zip(*rows))

    local = (_flatten(samples[0]), _flatten(samples[1]), totals)
    allparts = [None] * world
    if use_ddp and world > 1 and dist.is_initialized():
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    bonus_state = None
    info = {"status": "no_samples"}
    if rank == 0:
        tr_flat = _flatten([s[0] for s in allparts if s[0] is not None])
        va_flat = _flatten([s[1] for s in allparts if s[1] is not None])
        raw_tot = np.sum([s[2] for s in allparts], axis=0)
        if tr_flat is not None and len(tr_flat[0]) >= 8:
            if va_flat is None or len(va_flat[0]) == 0:
                va_flat = tr_flat
            data = tuple(v.to(device) for v in tr_flat)
            valid = tuple(v.to(device) for v in va_flat)
            net = RenderCopyBonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=7e-3)

            def _cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(dim=1)) - torch.log1p(
                    (torch.exp((b - ll).clamp(max=50.0)) * hit.to(torch.float32)).sum(dim=1)
                )

            n_steps = 80 if smoke_mode else 400
            bsz = min(512, len(data[0]))
            with torch.enable_grad():
                for _ in range(n_steps):
                    ind = torch.randint(len(data[0]), (bsz,), device=device)
                    loss = _cost(*(v.index_select(0, ind) for v in data)).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()

            with torch.no_grad():
                gain_nats = -sum(
                    _cost(*(v[i : i + 1024] for v in valid)).sum().item()
                    for i in range(0, len(valid[0]), 1024)
                )
            val_bytes = max(1.0, float(raw_tot[1, 1] if raw_tot[1, 1] > 0 else raw_tot[0, 1]))
            base_bpb = float(raw_tot[1, 0] if raw_tot[1, 1] > 0 else raw_tot[0, 0]) / (val_bytes * math.log(2.0))
            gain_bpb = gain_nats / (val_bytes * math.log(2.0))
            info = {
                "status": "calibrated",
                "val_pointer_baseline_bpb": round(base_bpb, 6),
                "val_rendercopy_gain_bpb": round(gain_bpb, 6),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(valid[0])),
            }
            print(f"[rendercopy] {info}", flush=True)
            if gain_nats > 0.0 or smoke_mode:
                bonus_state = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}

    if use_ddp and world > 1 and dist.is_initialized():
        obj_list = [(bonus_state, info)]
        dist.broadcast_object_list(obj_list, src=0)
        bonus_state, info = obj_list[0]
    return bonus_state, info
