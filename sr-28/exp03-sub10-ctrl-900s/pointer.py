"""Dual-Depth Multi-Head Multi-Scale Session Pointer Network (`exp02`).

Grounded in:
  - Pointer Sentinel Mixture Models (Merity et al., ICLR 2017; DIGEST_01.md §1.1)
  - Continuous Cache / kNN-LM (Grave et al., ICLR 2017; Khandelwal et al., ICLR 2020)
  - Scope-Aware Multi-Scale Lexical Copying (`sr-45/scaled-pointer-stack@336b80fc`,
    `sr-30/exp01@73dee159`, `sr-40/exp03@3277bc8a`)

Key design properties:
  1. Dual-Depth Conditioning (`[RMSNorm(h_final), RMSNorm(h_mid)]`): combines top-layer
     predictive representations (`L-1`) with sharp mid-network (`L//2 - 1`) syntactic/identifier
     states before top-half logit compression.
  2. 2-Head Normalized Continuous Key/Query Cache (`2 x 64 = 128d`) + 10-Order Suffix Match:
     - 7 canonical whitespace-invariant orders `(1, 2, 3, 4, 6, 10, 16)` that strip leading
       spaces AND carry rolling state across pure-whitespace/newline tokens.
     - 3 exact token orders `(1, 2, 4)` preserving verbatim indentation for code-patch blocks.
  3. 5 Dataset-Agnostic Lexical Emissions (`raw`, `esc`, `unesc`, `ws_toggle`, `quote_flip`)
     built purely from `tokenizer.json` byte strings.
  4. Strict `<eos>` Session Isolation & Bitwise Causality (`causal_check == 0.0`,
     `stateless_probe_check == 0.0`).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


CANON_ORDERS: Tuple[int, ...] = (1, 2, 3, 4, 6, 10, 16)
EXACT_ORDERS: Tuple[int, ...] = (1, 2, 4)
NUM_EMISSIONS: int = 5  # (raw, esc, unesc, ws_toggle, quote_flip)

_HASH_MASK: int = (1 << 61) - 1
_HASH_BASE_C: int = 1315423911 & _HASH_MASK
_HASH_BASE_E: int = 2654435761 & _HASH_MASK


def _json_escape_bytes(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 0x5C:       # \ -> \\
            out.extend(b"\\\\")
        elif ch == 0x22:     # " -> \"
            out.extend(b'\\"')
        elif ch == 0x0A:     # LF -> \n
            out.extend(b"\\n")
        elif ch == 0x0D:     # CR -> \r
            out.extend(b"\\r")
        elif ch == 0x09:     # TAB -> \t
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def _json_unescape_bytes(b: bytes) -> bytes:
    out = bytearray()
    i = 0
    n = len(b)
    while i < n:
        ch = b[i]
        if ch == 0x5C and i + 1 < n:
            nx = b[i + 1]
            if nx == 0x5C:
                out.append(0x5C)
                i += 2
                continue
            if nx == 0x22:
                out.append(0x22)
                i += 2
                continue
            if nx == 0x6E:
                out.append(0x0A)
                i += 2
                continue
            if nx == 0x72:
                out.append(0x0D)
                i += 2
                continue
            if nx == 0x74:
                out.append(0x09)
                i += 2
                continue
        out.append(ch)
        i += 1
    return bytes(out)


def _flip_quotes_bytes(b: bytes) -> bytes:
    if b"\"" not in b and b"'" not in b:
        return b
    out = bytearray(len(b))
    for i, ch in enumerate(b):
        if ch == 0x22:
            out[i] = 0x27
        elif ch == 0x27:
            out[i] = 0x22
        else:
            out[i] = ch
    return bytes(out)


def build_pointer_lexical_tables(
    vocab_bytes: Sequence[bytes],
    eos_id: int,
) -> Dict[str, torch.Tensor]:
    """Build dataset-agnostic canonical-token and 5-emission lookup tables from vocab bytes."""
    V = len(vocab_bytes)
    first_for_bytes: Dict[bytes, int] = {}
    for tid in range(V):
        if tid == eos_id:
            continue
        b = vocab_bytes[tid]
        if b and b not in first_for_bytes:
            first_for_bytes[b] = tid

    canon_lut = torch.zeros(V, dtype=torch.int64)
    canon_map: Dict[bytes, int] = {}
    next_cid = 1
    for tid in range(V):
        if tid == eos_id:
            canon_lut[tid] = -1
            continue
        b = vocab_bytes[tid]
        stripped = b.lstrip(b" \t\n\r")
        if not stripped:
            canon_lut[tid] = 0  # pure whitespace -> carried across in canonical stream
        else:
            cid = canon_map.get(stripped)
            if cid is None:
                cid = next_cid
                canon_map[stripped] = cid
                next_cid += 1
            canon_lut[tid] = cid

    emit_luts = torch.arange(V, dtype=torch.int64).unsqueeze(0).repeat(NUM_EMISSIONS, 1)

    for tid in range(V):
        if tid == eos_id:
            continue
        b = vocab_bytes[tid]
        if not b:
            continue

        # 1: JSON-escaped (`\"`, `\\`, `\n`, `\t`)
        eb = _json_escape_bytes(b)
        if eb != b:
            t_e = first_for_bytes.get(eb)
            if t_e is None:
                t_e = first_for_bytes.get(eb.lstrip(b" "))
            if t_e is not None:
                emit_luts[1, tid] = t_e

        # 2: JSON-unescaped
        ub = _json_unescape_bytes(b)
        if ub != b:
            t_u = first_for_bytes.get(ub)
            if t_u is None:
                t_u = first_for_bytes.get(ub.lstrip(b" "))
            if t_u is not None:
                emit_luts[2, tid] = t_u

        # 3: Leading-space toggle (`" foo"` <-> `"foo"`)
        if b[0:1] == b" " and len(b) > 1:
            t_w = first_for_bytes.get(b[1:])
            if t_w is None:
                t_w = first_for_bytes.get(b.lstrip(b" "))
        else:
            t_w = first_for_bytes.get(b" " + b)
        if t_w is not None:
            emit_luts[3, tid] = t_w

        # 4: Single/double quote flip (`'` <-> `"`)
        qb = _flip_quotes_bytes(b)
        if qb != b:
            t_q = first_for_bytes.get(qb)
            if t_q is None:
                t_q = first_for_bytes.get(qb.lstrip(b" "))
            if t_q is not None:
                emit_luts[4, tid] = t_q

    return {
        "canon_lut": canon_lut,   # (V,) int64: -1=<eos>, 0=pure_ws, >=1=canonical id
        "emit_luts": emit_luts,   # (5, V) int64
    }


def compute_session_hashes(
    ids: torch.Tensor,
    canon_lut: torch.Tensor,
    eos_id: int,
    canon_orders: Tuple[int, ...] = CANON_ORDERS,
    exact_orders: Tuple[int, ...] = EXACT_ORDERS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `<eos>`-isolated causal suffix hashes `(K_tot, T)` and `doc_id` `(T,)` on `ids.device`.

    - `ids`: `(T,)` int64 token IDs.
    - Returns `(all_hashes, doc_id)` where `all_hashes` has shape `(len(canon_orders) + len(exact_orders), T)`
      with strictly non-negative hashes `[0, 2^61)` at valid positions and unique negative sentinels at
      invalid positions (`< L - 1` or `<eos>`), guaranteeing zero false collisions and `causal_check == 0.0`.
    """
    device = ids.device
    T = int(ids.numel())
    n_c = len(canon_orders)
    n_e = len(exact_orders)
    if T == 0:
        return (
            torch.empty((n_c + n_e, 0), dtype=torch.int64, device=device),
            torch.empty((0,), dtype=torch.int64, device=device),
        )

    ids_i64 = ids.to(torch.int64)
    is_eos = (ids_i64 == int(eos_id))
    doc_id = torch.zeros(T, dtype=torch.int64, device=device)
    if T > 1:
        doc_id[1:] = torch.cumsum(is_eos[:-1].to(torch.int64), dim=0)

    pos_t = torch.arange(T, dtype=torch.int64, device=device)
    inv_base = -(pos_t + 1)  # unique negative sentinel per position `t`

    # 1. Canonical orders with whitespace carry-forward (`c_tok == 0` carried across)
    c_tok = canon_lut.to(device)[ids_i64]  # -1=<eos>, 0=ws, >=1=canon_id
    keep = (c_tok != 0)  # `<eos>` (-1) is kept so it acts as a hard barrier in compacted stream
    comp_tok = c_tok[keep]
    comp_doc = doc_id[keep]
    M = int(comp_tok.numel())

    canon_h = torch.empty((n_c, T), dtype=torch.int64, device=device)
    if M == 0:
        for i in range(n_c):
            canon_h[i] = inv_base - i * (T + 8)
    else:
        comp_idx = torch.cumsum(keep.to(torch.int64), dim=0) - 1  # causal: depends only on `ids[0..t]`
        idx_clamped = comp_idx.clamp(min=0)
        has_prev = (comp_idx >= 0) & (~is_eos)

        max_c = max(canon_orders)
        # Rolling polynomial powers mod 2^61 (using Python ints to avoid int64 overflow on constants)
        pows_c = [1]
        for _ in range(1, max_c):
            pows_c.append((pows_c[-1] * _HASH_BASE_C) & _HASH_MASK)

        pos_m = torch.arange(M, dtype=torch.int64, device=device)
        comp_pos_tok = comp_tok.clamp(min=0) + 7
        for i, L in enumerate(canon_orders):
            if M < L:
                canon_h[i] = inv_base - i * (T + 8)
                continue
            acc = torch.zeros(M, dtype=torch.int64, device=device)
            for r in range(L):
                shifted = torch.zeros(M, dtype=torch.int64, device=device)
                shifted[r:] = comp_pos_tok[: M - r]
                # Split 61-bit multiply into 30-bit chunks to prevent int64 signed overflow UB
                mul = pows_c[r]
                mul_lo = mul & 0x3FFFFFFF
                mul_hi = mul >> 30
                term = ((shifted * mul_lo) + (((shifted * mul_hi) & 0x7FFFFFFF) << 30)) & _HASH_MASK
                acc = (acc + term) & _HASH_MASK

            start_doc = torch.full((M,), -1, dtype=torch.int64, device=device)
            start_doc[L - 1 :] = comp_doc[: M - L + 1]
            valid_m = (pos_m >= (L - 1)) & (start_doc == comp_doc) & (comp_tok > 0)
            h_full = acc[idx_clamped]
            v_full = valid_m[idx_clamped] & has_prev
            canon_h[i] = torch.where(v_full, h_full, inv_base - i * (T + 8))

    # 2. Exact token orders (preserving leading space and newline/indentation tokens)
    exact_h = torch.empty((n_e, T), dtype=torch.int64, device=device)
    max_e = max(exact_orders)
    pows_e = [1]
    for _ in range(1, max_e):
        pows_e.append((pows_e[-1] * _HASH_BASE_E) & _HASH_MASK)
    ex_tok = ids_i64 + 11
    for j, L in enumerate(exact_orders):
        if T < L:
            exact_h[j] = inv_base - (n_c + j) * (T + 8)
            continue
        acc = torch.zeros(T, dtype=torch.int64, device=device)
        for r in range(L):
            shifted = torch.zeros(T, dtype=torch.int64, device=device)
            shifted[r:] = ex_tok[: T - r]
            mul = pows_e[r]
            mul_lo = mul & 0x3FFFFFFF
            mul_hi = mul >> 30
            term = ((shifted * mul_lo) + (((shifted * mul_hi) & 0x7FFFFFFF) << 30)) & _HASH_MASK
            acc = (acc + term) & _HASH_MASK
        start_doc = torch.full((T,), -1, dtype=torch.int64, device=device)
        start_doc[L - 1 :] = doc_id[: T - L + 1]
        valid_t = (pos_t >= (L - 1)) & (start_doc == doc_id) & (~is_eos)
        exact_h[j] = torch.where(valid_t, acc, inv_base - (n_c + j) * (T + 8))

    all_hashes = torch.cat([canon_h, exact_h], dim=0)
    return all_hashes, doc_id


class MultiScaleSessionPointer(nn.Module):
    """Dual-Depth 2-Head 10-Order 5-Emission Session Pointer."""

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        eos_id: int,
        canon_lut: Optional[torch.Tensor] = None,
        emit_luts: Optional[torch.Tensor] = None,
        use_mid: bool = True,
        n_heads: int = 2,
        d_head: int = 64,
        d_gate: int = 96,
        canon_orders: Tuple[int, ...] = CANON_ORDERS,
        exact_orders: Tuple[int, ...] = EXACT_ORDERS,
        q_chunk: int = 256,
        max_gate: float = 0.95,
        h_drop: float = 0.15,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.eos_id = int(eos_id)
        self.use_mid = bool(use_mid)
        self.d_in = int(d_model * 2 if use_mid else d_model)
        self.n_heads = int(n_heads)
        self.d_head = int(d_head)
        self.d_ptr = int(n_heads * d_head)
        self.d_gate = int(d_gate)
        self.canon_orders = tuple(int(x) for x in canon_orders)
        self.exact_orders = tuple(int(x) for x in exact_orders)
        self.n_orders = len(self.canon_orders) + len(self.exact_orders)
        self.q_chunk = int(q_chunk)
        self.max_gate = float(max_gate)
        self.h_drop = float(h_drop)

        self.idx_c4 = self.canon_orders.index(4) if 4 in self.canon_orders else 0
        self.idx_e2 = (len(self.canon_orders) + self.exact_orders.index(2)) if 2 in self.exact_orders else (len(self.canon_orders))

        if canon_lut is None:
            canon_lut = torch.zeros(self.vocab_size, dtype=torch.int64)
        if emit_luts is None:
            emit_luts = torch.arange(self.vocab_size, dtype=torch.int64).unsqueeze(0).repeat(NUM_EMISSIONS, 1)
        self.register_buffer("canon_lut", canon_lut.to(torch.int64), persistent=True)
        self.register_buffer("emit_luts", emit_luts.to(torch.int64), persistent=True)

        # Dual-depth projections
        self.q_proj = nn.Linear(self.d_in, self.d_ptr, bias=False)
        self.k_proj = nn.Linear(self.d_in, self.d_ptr, bias=False)
        self.gate_h_proj = nn.Linear(self.d_in, self.d_gate, bias=True)

        # Query-conditioned scoring weights: 2 continuous heads + 10 lexical orders + 2 recency scales
        self.head_weight_proj = nn.Linear(self.d_gate, self.n_heads, bias=True)
        self.order_weight_proj = nn.Linear(self.d_gate, self.n_orders, bias=True)
        self.recency_proj = nn.Linear(self.d_gate, 2, bias=True)
        self.emit_mode_proj = nn.Linear(self.d_gate, NUM_EMISSIONS, bias=True)

        # Gate MLP: [g_h (d_gate), 3 LM uncertainty scalars, 7 pointer confidence scalars] -> 1
        self.n_aux_feats = 10
        self.gate_mlp = nn.Sequential(
            nn.Linear(self.d_gate + self.n_aux_feats, self.d_gate, bias=True),
            nn.SiLU(),
            nn.Linear(self.d_gate, 1, bias=True),
        )

        self._init_parameters()

    def _init_parameters(self) -> None:
        nn.init.normal_(self.q_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.k_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.gate_h_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.gate_h_proj.bias)

        nn.init.zeros_(self.head_weight_proj.weight)
        # Softplus(2.5) ~ 2.58; scaled by 4.0 -> ~10.3 initial continuous cosine temperature
        nn.init.constant_(self.head_weight_proj.bias, 2.5)

        nn.init.zeros_(self.order_weight_proj.weight)
        init_ord: List[float] = []
        for L in self.canon_orders:
            init_ord.append(0.8 + 0.38 * math.log2(float(L) + 1.0))
        for L in self.exact_orders:
            init_ord.append(0.55 + 0.35 * math.log2(float(L) + 1.0))
        with torch.no_grad():
            self.order_weight_proj.bias.copy_(torch.tensor(init_ord, dtype=torch.float32))

        nn.init.zeros_(self.recency_proj.weight)
        with torch.no_grad():
            # [log-distance penalty (~0.18), short-range 128-tok recency bonus (~0.45)]
            self.recency_proj.bias.copy_(torch.tensor([-1.6, -0.55], dtype=torch.float32))

        nn.init.zeros_(self.emit_mode_proj.weight)
        with torch.no_grad():
            # Strongly favor raw verbatim copy initially, with non-zero gradients into esc/unesc/ws/quote
            self.emit_mode_proj.bias.copy_(torch.tensor([2.6, 0.2, -0.2, 0.4, -0.6], dtype=torch.float32))

        for m in self.gate_mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                nn.init.zeros_(m.bias)
        with torch.no_grad():
            # Start conservative (~0.075 gate) so 352M + 3TS trunk dominates until OOS evidence opens gate
            self.gate_mlp[-1].bias.fill_(-2.5)

    def get_config(self) -> dict:
        return {
            "arch": "multiscale_dual_depth_v2",
            "d_model": self.d_model,
            "vocab_size": self.vocab_size,
            "eos_id": self.eos_id,
            "use_mid": self.use_mid,
            "n_heads": self.n_heads,
            "d_head": self.d_head,
            "d_gate": self.d_gate,
            "canon_orders": list(self.canon_orders),
            "exact_orders": list(self.exact_orders),
            "q_chunk": self.q_chunk,
            "max_gate": self.max_gate,
        }

    def encode_dual_hidden(
        self,
        hf: torch.Tensor,
        hm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Normalize `hf` and `hm` independently so neither depth dominates gradient scale."""
        D = self.d_model
        hf_n = F.rms_norm(hf.float(), (D,), eps=1e-6)
        if self.use_mid:
            if hm is None:
                hm_n = hf_n
            else:
                hm_n = F.rms_norm(hm.float(), (D,), eps=1e-6)
            return torch.cat([hf_n, hm_n], dim=-1)
        return hf_n

    def _chunk_ptr_dist_and_gate(
        self,
        q_idx: torch.Tensor,            # (Qc,) int64 strictly increasing in [0, T)
        q_states: torch.Tensor,         # (Qc, H, Dh) normalized FP32
        k_prefix: torch.Tensor,         # (L_k, H, Dh) normalized FP32, where L_k = int(q_idx[-1])
        g_h: torch.Tensor,              # (Qc, d_gate) FP32
        lm_feats: torch.Tensor,         # (Qc, 3) FP32: [ent_norm, top1_p, margin]
        lm_top1_id: torch.Tensor,       # (Qc,) int64
        q_hashes: torch.Tensor,         # (K, Qc) int64
        k_hashes: torch.Tensor,         # (K, L_k) int64
        doc_id: torch.Tensor,           # (T,) int64
        doc_local_pos: torch.Tensor,    # (T,) int64 `<eos>`-reset local position
        src_not_eos: torch.Tensor,      # (T,) bool
        q_not_eos: torch.Tensor,        # (Qc,) bool
        next_emit_toks: torch.Tensor,   # (5, T) int64
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute `(p_ptr, gate)` of shapes `(Qc, V)` and `(Qc, 1)` for query positions `q_idx`."""
        device = q_states.device
        Qc = int(q_idx.numel())
        L_k = int(k_prefix.shape[0])
        V = self.vocab_size

        if Qc == 0:
            return (
                torch.zeros((0, V), dtype=torch.float32, device=device),
                torch.zeros((0, 1), dtype=torch.float32, device=device),
            )
        if L_k == 0:
            p_unif = torch.full((Qc, V), 1.0 / float(V), dtype=torch.float32, device=device)
            return p_unif, torch.zeros((Qc, 1), dtype=torch.float32, device=device)

        p_idx = torch.arange(L_k, dtype=torch.int64, device=device)
        valid_src = (
            (p_idx[None, :] < q_idx[:, None])
            & (doc_id[p_idx][None, :] == doc_id[q_idx][:, None])
            & src_not_eos[p_idx][None, :]
        )
        has_src = valid_src.any(dim=-1, keepdim=True) & q_not_eos[:, None]
        has_src_f = has_src.float()

        # 1. 2-Head continuous cache similarity: `(Qc, H, Dh) x (L_k, H, Dh) -> (Qc, L_k)`
        head_w = 4.0 * F.softplus(self.head_weight_proj(g_h))  # (Qc, H)
        q_scaled = q_states * head_w[:, :, None]
        scores = torch.einsum("qhd,khd->qk", q_scaled, k_prefix)

        # 2. Multi-timescale causal distance prior
        dist = (q_idx[:, None] - p_idx[None, :]).clamp(min=1).float()
        rec_w = F.softplus(self.recency_proj(g_h))  # (Qc, 2)
        scores = scores - rec_w[:, 0:1] * torch.log1p(dist) + rec_w[:, 1:2] * torch.exp(-dist * (1.0 / 128.0))

        # 3. 10-order lexical suffix bonuses (7 canonical + 3 exact)
        order_w = F.softplus(self.order_weight_proj(g_h))  # (Qc, K)
        # Shift query invalid negative sentinels so invalid query hashes never equal invalid prefix hashes
        q_h_safe = torch.where(q_hashes >= 0, q_hashes, q_hashes - (int(doc_id.numel()) * 32 + 1024))
        any_c4 = torch.zeros((Qc, 1), dtype=torch.float32, device=device)
        any_e2 = torch.zeros((Qc, 1), dtype=torch.float32, device=device)
        for ord_i in range(self.n_orders):
            eq = (q_h_safe[ord_i, :, None] == k_hashes[ord_i, None, :]) & valid_src
            if ord_i == self.idx_c4:
                any_c4 = eq.any(dim=-1, keepdim=True).float()
            elif ord_i == self.idx_e2:
                any_e2 = eq.any(dim=-1, keepdim=True).float()
            scores = scores + eq.float() * order_w[:, ord_i : ord_i + 1]

        scores_masked = torch.where(valid_src, scores, -1e9)
        max_score = scores_masked.max(dim=-1, keepdim=True).values * has_src_f
        attn = F.softmax(scores_masked, dim=-1) * has_src_f  # (Qc, L_k)

        # Pointer attention entropy over prefix positions
        ptr_ent = -(attn * torch.log(attn.clamp(min=1e-12))).sum(dim=-1, keepdim=True) * has_src_f

        # 4. 5-mode lexical scatter into vocabulary distribution `(Qc, V)`
        mode_probs = F.softmax(self.emit_mode_proj(g_h), dim=-1)  # (Qc, 5)
        p_ptr = torch.zeros((Qc, V), dtype=torch.float32, device=device)
        for m in range(NUM_EMISSIONS):
            # Bitwise-causal index guard: positions `j >= q` never even index `next_emit_toks`
            idx_m = torch.where(valid_src, next_emit_toks[m, :L_k][None, :], 0)
            p_ptr.scatter_add_(1, idx_m, attn * mode_probs[:, m : m + 1])

        ptr_top1_p = p_ptr.max(dim=-1, keepdim=True).values
        ptr_at_lm1 = p_ptr.gather(1, lm_top1_id.clamp(0, V - 1)[:, None])
        log_pos = torch.log1p(doc_local_pos[q_idx].float()[:, None]) * (1.0 / math.log1p(32768.0))

        aux = torch.cat(
            [
                lm_feats,                                    # (Qc, 3): ent_norm, lm_top1_p, lm_margin
                (max_score * (1.0 / 20.0)).clamp(-2.0, 4.0), # (Qc, 1)
                (ptr_ent * (1.0 / 10.0)).clamp(0.0, 1.5),    # (Qc, 1)
                ptr_top1_p,                                  # (Qc, 1)
                ptr_at_lm1,                                  # (Qc, 1)
                log_pos,                                     # (Qc, 1)
                any_c4,                                      # (Qc, 1)
                any_e2,                                      # (Qc, 1)
            ],
            dim=-1,
        )
        gate_in = torch.cat([g_h, aux], dim=-1)
        gate_raw = self.max_gate * torch.sigmoid(self.gate_mlp(gate_in))
        gate = gate_raw * has_src_f
        return p_ptr, gate

    def _prepare_seq_metadata(
        self,
        ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = ids.device
        T = int(ids.numel())
        ids_i64 = ids.to(torch.int64)
        all_hashes, doc_id = compute_session_hashes(
            ids_i64, self.canon_lut, self.eos_id, self.canon_orders, self.exact_orders
        )
        pos_t = torch.arange(T, dtype=torch.int64, device=device)
        is_prev_eos = torch.zeros(T, dtype=torch.bool, device=device)
        if T > 1:
            is_prev_eos[1:] = (ids_i64[:-1] == self.eos_id)
        doc_start = torch.cummax(torch.where(is_prev_eos, pos_t, 0), dim=0).values if T > 0 else pos_t
        doc_local_pos = pos_t - doc_start

        next_raw = torch.zeros(T, dtype=torch.int64, device=device)
        if T > 1:
            next_raw[:-1] = ids_i64[1:]
        is_eos = (ids_i64 == self.eos_id)
        src_not_eos = (~is_eos) & (next_raw != self.eos_id)
        if T > 0:
            src_not_eos[-1] = False
        emit_dev = self.emit_luts.to(device)
        next_emit_toks = emit_dev[:, next_raw]  # (5, T)
        return all_hashes, doc_id, doc_local_pos, src_not_eos, ~is_eos, next_emit_toks

    def forward_train_positions(
        self,
        x_in: torch.Tensor,             # (T, d_in) BF16 or FP32 pre-normalized dual hidden states
        ids: torch.Tensor,              # (T,) int64
        q_pos: torch.Tensor,            # (N_q,) int64 strictly increasing in [0, T - 1)
        base_logp_y: torch.Tensor,      # (N_q,) FP32 log p_base(y)
        lm_feats: torch.Tensor,         # (N_q, 3) FP32 [ent_norm, top1_p, margin]
        lm_top1_id: torch.Tensor,       # (N_q,) int64
        all_hashes: Optional[torch.Tensor] = None,
        doc_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return mixed log-probabilities `(N_q,)` at ground-truth targets `ids[q_pos + 1]`."""
        device = x_in.device
        N_q = int(q_pos.numel())
        if N_q == 0:
            return base_logp_y

        T = int(ids.numel())
        ids_i64 = ids.to(torch.int64)
        if all_hashes is None or doc_id is None:
            all_hashes, doc_id = compute_session_hashes(
                ids_i64, self.canon_lut, self.eos_id, self.canon_orders, self.exact_orders
            )
        pos_t = torch.arange(T, dtype=torch.int64, device=device)
        is_prev_eos = torch.zeros(T, dtype=torch.bool, device=device)
        if T > 1:
            is_prev_eos[1:] = (ids_i64[:-1] == self.eos_id)
        doc_start = torch.cummax(torch.where(is_prev_eos, pos_t, 0), dim=0).values if T > 0 else pos_t
        doc_local_pos = pos_t - doc_start

        next_raw = torch.zeros(T, dtype=torch.int64, device=device)
        if T > 1:
            next_raw[:-1] = ids_i64[1:]
        is_eos = (ids_i64 == self.eos_id)
        src_not_eos = (~is_eos) & (next_raw != self.eos_id)
        if T > 0:
            src_not_eos[-1] = False
        next_emit_toks = self.emit_luts.to(device)[:, next_raw]

        x_fp = x_in.float()
        if self.training and self.h_drop > 0.0:
            x_fp = F.dropout(x_fp, p=self.h_drop, training=True)
        max_q = int(q_pos[-1].item())
        # Only project keys up to `max_q` (since no query needs `j >= max_q`)!
        if max_q > 0:
            k_all = F.normalize(
                self.k_proj(x_fp[:max_q]).view(max_q, self.n_heads, self.d_head),
                dim=-1,
                eps=1e-6,
            )
        else:
            k_all = torch.empty((0, self.n_heads, self.d_head), dtype=torch.float32, device=device)

        x_q = x_fp[q_pos]
        q_all = F.normalize(
            self.q_proj(x_q).view(N_q, self.n_heads, self.d_head),
            dim=-1,
            eps=1e-6,
        )
        g_h_all = F.silu(self.gate_h_proj(x_q))
        targets = ids_i64[q_pos + 1]
        q_not_eos_all = ~is_eos[q_pos]

        out_logp = torch.empty(N_q, dtype=torch.float32, device=device)
        qc = max(32, self.q_chunk)
        for s in range(0, N_q, qc):
            e = min(N_q, s + qc)
            qp = q_pos[s:e]
            L_k = int(qp[-1].item())
            p_ptr, g = self._chunk_ptr_dist_and_gate(
                q_idx=qp,
                q_states=q_all[s:e],
                k_prefix=k_all[:L_k],
                g_h=g_h_all[s:e],
                lm_feats=lm_feats[s:e],
                lm_top1_id=lm_top1_id[s:e],
                q_hashes=all_hashes[:, qp],
                k_hashes=all_hashes[:, :L_k],
                doc_id=doc_id,
                doc_local_pos=doc_local_pos,
                src_not_eos=src_not_eos,
                q_not_eos=q_not_eos_all[s:e],
                next_emit_toks=next_emit_toks,
            )
            p_ptr_y = p_ptr.gather(1, targets[s:e, None]).squeeze(1)
            g_1d = g.squeeze(1)
            lp_base = base_logp_y[s:e]
            # Exact log((1 - g) * exp(lp_base) + g * p_ptr_y) in log-space for numerical stability
            lp_a = torch.log1p(-g_1d.clamp(max=1.0 - 1e-7)) + lp_base
            lp_b = torch.log(g_1d.clamp(min=1e-12)) + torch.log(p_ptr_y.clamp(min=1e-12))
            mixed_lp = torch.where(g_1d > 1e-9, torch.logaddexp(lp_a, lp_b), lp_base)
            out_logp[s:e] = mixed_lp

        return out_logp

    @torch.no_grad()
    def forward_1d(
        self,
        base_logits: torch.Tensor,      # (T, V) BF16 or FP32
        ids: torch.Tensor,              # (T,) int64
        hf: torch.Tensor,               # (T, D)
        hm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply `<eos>`-isolated causal session pointer to 1D sequence `base_logits` `(T, V)`."""
        T, V = base_logits.shape
        if T <= 1:
            return base_logits
        device = base_logits.device
        ids_i64 = ids.to(device=device, dtype=torch.int64)
        all_hashes, doc_id, doc_local_pos, src_not_eos, not_eos, next_emit_toks = self._prepare_seq_metadata(ids_i64)

        x_in = self.encode_dual_hidden(hf, hm)
        q_all = F.normalize(self.q_proj(x_in).view(T, self.n_heads, self.d_head), dim=-1, eps=1e-6)
        k_all = F.normalize(self.k_proj(x_in).view(T, self.n_heads, self.d_head), dim=-1, eps=1e-6)
        g_h_all = F.silu(self.gate_h_proj(x_in))

        out_logits = torch.empty((T, V), dtype=torch.float32, device=device)
        inv_log_v = 1.0 / math.log(float(V))
        qc = max(64, self.q_chunk)

        for s in range(0, T, qc):
            e = min(T, s + qc)
            logits_c = base_logits[s:e].float()
            base_logp = F.log_softmax(logits_c, dim=-1)
            if e <= 1:
                out_logits[s:e] = base_logp
                continue

            base_p = base_logp.exp()
            lm_ent = -(base_p * base_logp).sum(dim=-1, keepdim=True) * inv_log_v
            top2_vals, top2_idx = torch.topk(base_p, k=2, dim=-1)
            lm_top1_p = top2_vals[:, 0:1]
            lm_margin = top2_vals[:, 0:1] - top2_vals[:, 1:2]
            lm_feats = torch.cat([lm_ent, lm_top1_p, lm_margin], dim=-1)
            lm_top1_id = top2_idx[:, 0]

            qp = torch.arange(s, e, dtype=torch.int64, device=device)
            L_k = e - 1
            p_ptr, g = self._chunk_ptr_dist_and_gate(
                q_idx=qp,
                q_states=q_all[s:e],
                k_prefix=k_all[:L_k],
                g_h=g_h_all[s:e],
                lm_feats=lm_feats,
                lm_top1_id=lm_top1_id,
                q_hashes=all_hashes[:, s:e],
                k_hashes=all_hashes[:, :L_k],
                doc_id=doc_id,
                doc_local_pos=doc_local_pos,
                src_not_eos=src_not_eos,
                q_not_eos=not_eos[s:e],
                next_emit_toks=next_emit_toks,
            )
            lp_a = torch.log1p(-g.clamp(max=1.0 - 1e-7)) + base_logp
            lp_b = torch.log(g.clamp(min=1e-12)) + torch.log(p_ptr.clamp(min=1e-12))
            out_logits[s:e] = torch.where(g > 1e-9, torch.logaddexp(lp_a, lp_b), base_logp)

        return out_logits
