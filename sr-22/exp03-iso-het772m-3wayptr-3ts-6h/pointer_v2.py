"""DualSessionPointer5V: Stacked Multi-Trunk (`[LN(h_0), LN(h_1), ...]`), 5-Head, 5-View
(`raw, unesc, esc1, esc2, flip`), 12-Hash (`8 canonical order-32 + 4 exact`), 5-Zone,
<eos>-Isolated Session Pointer.
"""
import math
import os
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16, 32)
EXACT_ORDERS = (1, 2, 4, 8)
ALL_ORDERS = CANON_ORDERS + EXACT_ORDERS
N_HASHES = len(ALL_ORDERS)  # 12
N_VIEWS = 5  # raw, unesc, esc1, esc2, flip
N_ZONES = 5  # 0:user/reply/cont, 1:think, 2:tool_call, 3:tool_response, 4:true-BOS system
CTRL_PER_HEAD = N_HASHES + 3 + N_ZONES  # 12 hashes + recency + temp + lm_boost + 5 zones = 20

_P1 = 1000003
_P2 = (_P1 * _P1) & ((1 << 63) - 1)
_P4 = (_P2 * _P2) & ((1 << 63) - 1)
_P6 = (_P4 * _P2) & ((1 << 63) - 1)
_P16 = (_P4 * _P4) & ((1 << 63) - 1)
_P16 = (_P16 * _P16) & ((1 << 63) - 1)


def _escape_once(b: bytes) -> bytes:
    return (
        b.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def build_tables(tok, canon):
    """Build prefix canonical hash LUT `keys[V]` and 5-view emission table `emissions[5, V]`."""
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    unesc = torch.as_tensor(canon, dtype=torch.long).clone()
    esc1 = raw.clone()
    esc2 = raw.clone()
    flip = raw.clone()
    keys = unesc.clone()
    mr = tok.mergeable_ranks
    for b, i in mr.items():
        c_id = int(unesc[i])
        src = tok.pb[c_id]
        e1 = _escape_once(src)
        e2 = _escape_once(e1)
        id_e1 = mr.get(e1, i)
        esc1[i] = id_e1
        esc2[i] = mr.get(e2, id_e1)
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), c_id)
    return keys, torch.stack((raw, unesc, esc1, esc2, flip))


def extract_special_ids(tok, eos_id: int = 128001, bos_id: int = 128000, eot_id: int = -1) -> dict:
    def _tid(s):
        v = tok.token_to_id(s)
        return -1 if v is None else int(v)

    bt = _tid("<|begin_of_text|>")
    return {
        "eos": int(eos_id),
        "bos": bt if bt >= 0 else int(bos_id),
        "eot": int(eot_id) if eot_id >= 0 else _tid("<|eot_id|>"),
        "think_en": _tid("<think>"),
        "think_ex": _tid("</think>"),
        "call_en": _tid("<tool_call>"),
        "call_ex": _tid("</tool_call>"),
        "resp_en": _tid("<tool_response>"),
        "resp_ex": _tid("</tool_response>"),
    }


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1) -> torch.Tensor:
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
    if eos >= 0:
        end_mask = end_mask | (ids == eos)
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()


def causal_zone_ids(ids: torch.Tensor, doc_starts: torch.Tensor, sids: dict) -> torch.Tensor:
    """Strictly causal O(T) GPU zone classifier per position j in {0..4}.
    Zone 4 (system) applies ONLY after a true `<|begin_of_text|>` document start before the first `<|eot_id|>`,
    so mid-session 32K continuation windows never misclassify their prefix as system prompt.
    """
    T = ids.shape[0]
    dev = ids.device
    if T == 0:
        return torch.empty(0, dtype=torch.long, device=dev)
    idx = torch.arange(1, T + 1, device=dev)
    eot = sids.get("eot", -1)
    eos = sids.get("eos", -1)
    bos = sids.get("bos", -1)

    rst = doc_starts.clone()
    if eot >= 0:
        rst = rst | (ids == eot)
    if eos >= 0:
        rst = rst | (ids == eos)

    # Track most recent turn/doc boundary excluding doc_starts itself for system detection
    turn_end = torch.zeros(T, dtype=torch.bool, device=dev)
    if eot >= 0:
        turn_end = turn_end | (ids == eot)
    if eos >= 0:
        turn_end = turn_end | (ids == eos)
    t_turn_end = torch.where(turn_end, idx, 0).cummax(0).values
    t_bos = torch.where(doc_starts & (ids == bos), idx, 0).cummax(0).values if bos >= 0 else torch.zeros_like(idx)
    is_sys = (t_bos > 0) & (t_bos > t_turn_end)

    def _in_span(en_k: str, ex_k: str) -> torch.Tensor:
        en = sids.get(en_k, -1)
        ex = sids.get(ex_k, -1)
        if en < 0:
            return torch.zeros(T, dtype=torch.bool, device=dev)
        s = torch.where(ids == en, idx, 0).cummax(0).values
        em = turn_end | doc_starts | ((ids == ex) if ex >= 0 else turn_end)
        e = torch.where(em, idx, 0).cummax(0).values
        return s > e

    in_think = _in_span("think_en", "think_ex")
    in_call = _in_span("call_en", "call_ex")
    in_resp = _in_span("resp_en", "resp_ex")

    z = torch.zeros(T, dtype=torch.long, device=dev)
    z = torch.where(is_sys, torch.full_like(z, 4), z)
    z = torch.where(in_think, torch.full_like(z, 1), z)
    z = torch.where(in_call, torch.full_like(z, 2), z)
    z = torch.where(in_resp, torch.full_like(z, 3), z)
    return z


def _shift_prefix(h: torch.Tensor, k: int) -> torch.Tensor:
    if k >= h.numel():
        return torch.zeros_like(h)
    return F.pad(h[:-k], (k, 0))


def _canon_doubling_hashes(c: torch.Tensor):
    """O(log N) prefix-only doubling hashes for orders (1, 2, 3, 4, 6, 10, 16, 32)."""
    h1 = c + 1
    h2 = h1 * _P1 + _shift_prefix(h1, 1)
    h3 = h2 * _P1 + _shift_prefix(h1, 2)
    h4 = h2 * _P2 + _shift_prefix(h2, 2)
    h6 = h4 * _P2 + _shift_prefix(h2, 4)
    h10 = h6 * _P4 + _shift_prefix(h4, 6)
    h16 = h10 * _P6 + _shift_prefix(h6, 10)
    h32 = h16 * _P16 + _shift_prefix(h16, 16)
    return (h1, h2, h3, h4, h6, h10, h16, h32)


def _exact_doubling_hashes(ids: torch.Tensor):
    """O(log N) prefix-only doubling hashes for exact token orders (1, 2, 4, 8)."""
    e1 = ids + 1
    e2 = e1 * _P1 + _shift_prefix(e1, 1)
    e4 = e2 * _P2 + _shift_prefix(e2, 2)
    e8 = e4 * _P4 + _shift_prefix(e4, 4)
    return (e1, e2, e4, e8)


def stack_member_hiddens(h_list) -> torch.Tensor:
    """Concatenate per-member static hidden states after unit-variance LayerNorm per member."""
    if len(h_list) == 1:
        h0 = h_list[0].float()
        return F.layer_norm(h0, (h0.shape[-1],))
    return torch.cat([F.layer_norm(h.float(), (h.shape[-1],)) for h in h_list], dim=-1)


class DualSessionPointer5V(nn.Module):
    def __init__(self, d_in: int, canon: torch.Tensor, emissions: torch.Tensor, head_dim: int = 64):
        super().__init__()
        self.d_in = int(d_in)
        self.head_dim = int(head_dim)
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())  # [5, V]
        h_tot = N_VIEWS * self.head_dim
        self.key = nn.Linear(self.d_in, h_tot, bias=False)
        self.valkey = nn.Linear(self.d_in, h_tot, bias=False)
        self.query = nn.Linear(self.d_in, h_tot, bias=False)
        self.ctrl_in = nn.Linear(self.d_in, 112)
        self.ctrl_out = nn.Linear(112, N_VIEWS * CTRL_PER_HEAD)
        # silu(u)[112] + lm_top[1] + lm_ent[1] + 5 views * 3 stats[15] = 129
        self.mix = nn.Sequential(
            nn.Linear(112 + 2 + N_VIEWS * 3, 64),
            nn.SiLU(),
            nn.Linear(64, 1 + N_VIEWS),
        )

        nn.init.zeros_(self.ctrl_out.weight)
        per_head_init = torch.tensor(
            [1.8, 1.4, 1.0, 1.0, 1.0, 1.0, 1.1, 1.3]  # 8 canonical n-gram weights (up to 32)
            + [0.5, 0.7, 0.8, 0.9]                     # 4 exact n-gram weights
            + [0.2, 0.0, 0.0]                          # recency, temp, lm_boost
            + [0.0, 0.0, 0.0, 0.0, 0.0],               # 5 zone biases
            dtype=torch.float32,
        )
        self.ctrl_out.bias.data.copy_(per_head_init.repeat(N_VIEWS))
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(
            torch.tensor([2.0, 0.0, -1.2, -0.8, -1.6, -1.8], dtype=torch.float32)
        )

    def prepare(self, ids: torch.Tensor, h_cat: torch.Tensor, sids: dict):
        hf = h_cat.float()
        T = len(ids)
        dev = ids.device
        eos_id = int(sids.get("eos", 128001))

        doc_starts = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 0:
            doc_starts[0] = True
        if T > 1:
            doc_starts[1:] = ids[:-1] == eos_id
        doc_id = torch.cumsum(doc_starts.to(torch.long), dim=0) - 1
        doc_origin_idx = torch.where(
            doc_starts, torch.arange(T, device=dev, dtype=torch.long), torch.zeros(T, device=dev, dtype=torch.long)
        ).cummax(0).values

        kh = self.key(hf)
        if T > 1:
            prev_kh = F.pad(kh[:-1], (0, 0, 1, 0))
            prev_kh = torch.where(doc_starts[:, None], torch.zeros_like(prev_kh), prev_kh)
        else:
            prev_kh = torch.zeros_like(kh)
        z = self.valkey(hf) + prev_kh
        z = F.normalize(z.view(T, N_VIEWS, self.head_dim), dim=-1).permute(1, 0, 2).contiguous()  # [5, T, hd]

        c = self.canon[ids]
        hashes = _canon_doubling_hashes(c) + _exact_doubling_hashes(ids)
        zones = causal_zone_ids(ids, doc_starts, sids)
        return z, hashes, zones, self.emissions[:, ids], doc_id, doc_origin_idx

    def forward(self, ids: torch.Tensor, h_cat: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, zones, emissions, doc_id, doc_origin_idx = state
        T = len(ids)
        Q = len(pos)
        dev = ids.device

        hq = h_cat[pos].float()
        u = F.silu(self.ctrl_in(hq))  # [Q, 112]
        ctrl = self.ctrl_out(u).view(Q, N_VIEWS, CTRL_PER_HEAD)
        qp = F.normalize(self.query(hq).view(Q, N_VIEWS, self.head_dim), dim=-1)  # [Q, 5, hd]

        j = torch.arange(T, device=dev)
        lag = pos[:, None] - j[None, :]  # [Q, T]
        lag_log = torch.log1p(lag.clamp_min(0).float())
        same_doc = doc_id[pos, None] == doc_id[None, :]
        invalid_mask = (lag < 0) | (~same_doc)

        j_span = j - doc_origin_idx  # tokens strictly within current document up to j
        q_span = pos - doc_origin_idx[pos]

        same_masks = []
        for n, hx in zip(ALL_ORDERS, hashes):
            hx_prev = F.pad(hx[:-1], (1, 0)) if T > 1 else torch.zeros_like(hx)
            same = (
                (hx[pos, None] == hx_prev[None, :])
                & same_doc
                & (j_span[None, :] >= n)
                & (q_span[:, None] >= n - 1)
            )
            same_masks.append(same)

        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [u, lm_top, lm_ent]
        experts = []

        for e in range(N_VIEWS):
            fe = ctrl[:, e, :]  # [Q, 20]
            temp = 12.0 + 8.0 * fe[:, N_HASHES + 1 : N_HASHES + 2].tanh()
            s = (qp[:, e, :] @ keys[e].T) * temp  # [Q, T]
            for k, same in enumerate(same_masks):
                s = s + fe[:, k : k + 1] * same
            s = s - F.softplus(fe[:, N_HASHES : N_HASHES + 1]) * 0.4 * lag_log
            zb = fe[:, N_HASHES + 3 :]  # [Q, 5]
            s = s + zb[:, zones]
            emit = emissions[e]
            lm_emit = lm_lp[:, emit].masked_fill(invalid_mask, 0.0)
            s = s + torch.sigmoid(fe[:, N_HASHES + 2 : N_HASHES + 3]) * lm_emit
            s = s.masked_fill(invalid_mask, -1e9)

            w = s.softmax(-1).masked_fill(invalid_mask, 0.0)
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

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)  # [Q, 6]
        if target is None:
            c_mix = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c_mix.clamp_min(1e-38).log())
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base
