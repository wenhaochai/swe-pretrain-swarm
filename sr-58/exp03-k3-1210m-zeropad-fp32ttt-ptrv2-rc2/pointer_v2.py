"""SessionPointerV1 (sr-45 baseline) and Match-Aware Multi-Head 5-Emission SessionPointerV2.

Strictly causal nonparametric copy/continuous-cache heads over earlier tokens in a 32K session window.
Upgrades over sr-45/scaled-pointer-stack's 1-head 3-emission blind-gate SessionPointer:
  1. Multi-head (H=4 x 64d) semantic + canonical suffix-hash pointer with per-head order weights,
     recency decay, and LM-prior boost.
  2. 5 surface emission tables: (raw, esc, flip, unesc, dbl_esc) covering raw files, JSON str_replace,
     bash heredocs, and double-escaped python -c strings.
  3. CoCoLex-style match-aware sentinel gate conditioned on [h_normed[q], max_sim_h, gap_sim_h]
     where gap_sim = max_sim - logsumexp(sim) measures exact pointer match sharpness causally.
  4. Algebraic contraction of per-head/per-emission gates before vocab scatter_add (5 scatters instead of 20).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

ORDERS = (1, 2, 3, 4, 6, 10)
V2_CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
V2_EXACT_ORDERS = (1, 2, 4)
_E = {92: b"\\\\", 34: b'\\"', 10: b"\\n", 9: b"\\t", 13: b"\\r"}
_UNESC_MAP = {
    b"\\\\": b"\\",
    b'\\"': b'"',
    b"\\n": b"\n",
    b"\\t": b"\t",
    b"\\r": b"\r",
}


def _esc_bytes(b: bytes) -> bytes:
    return b"".join(_E.get(c, bytes([c])) for c in b)


def _unesc_bytes(b: bytes) -> bytes:
    out = bytearray()
    i = 0
    n = len(b)
    while i < n:
        if b[i] == 92 and i + 1 < n:
            pair = b[i : i + 2]
            rep = _UNESC_MAP.get(pair)
            if rep is not None:
                out.extend(rep)
                i += 2
                continue
        out.append(b[i])
        i += 1
    return bytes(out)


def _canon_base_tables(tok, n_emit: int = 5):
    """Build canonical surface table [V] and emission tables [n_emit, V] purely from tok."""
    import model as M

    V = tok.vocab_size
    _, _, canon_np, _ = M.build_transducer_conjugate_tables(tok, V)
    canon = torch.tensor(canon_np, dtype=torch.long)
    mr = tok.mergeable_ranks
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    unesc = raw.clone()
    dbl_esc = raw.clone()

    # Build byte table safely from mergeable_ranks (works even if tok.pb differs)
    pb = [b""] * V
    for b_seq, tid in mr.items():
        if 0 <= int(tid) < V:
            pb[int(tid)] = b_seq

    for i in range(V):
        c_id = int(canon[i].item())
        src = pb[c_id] if 0 <= c_id < V else b""
        raw_b = pb[i]
        if not src and not raw_b:
            continue
        if src:
            e1 = _esc_bytes(src)
            j = mr.get(e1)
            if j is not None and 0 <= int(j) < V:
                esc[i] = int(j)
            e2 = _esc_bytes(e1)
            j2 = mr.get(e2)
            if j2 is not None and 0 <= int(j2) < V:
                dbl_esc[i] = int(j2)
            elif j is not None and 0 <= int(j) < V:
                dbl_esc[i] = int(j)
            f_b = src[1:] if src.startswith(b" ") else b" " + src
            jf = mr.get(f_b)
            if jf is not None and 0 <= int(jf) < V:
                flip[i] = int(jf)
        if raw_b:
            u_b = _unesc_bytes(raw_b)
            ju = mr.get(u_b)
            if ju is not None and 0 <= int(ju) < V:
                unesc[i] = int(ju)
            elif 0 <= c_id < V:
                unesc[i] = c_id

    if n_emit == 3:
        return canon, torch.stack((raw, esc, flip), dim=0)
    return canon, torch.stack((raw, esc, flip, unesc, dbl_esc), dim=0)


def canon_and_emissions_v1(tok):
    return _canon_base_tables(tok, n_emit=3)


def canon_and_emissions_v2(tok):
    return _canon_base_tables(tok, n_emit=5)


def suffix_hashes(seq: torch.Tensor, canon: torch.Tensor, eos_id: int = -1):
    """Canonical polynomial rolling suffix hashes for ORDERS = (1, 2, 3, 4, 6, 10)."""
    x = canon[seq].to(torch.int64) + 1
    return _rolling_hashes(x, ORDERS, seq, eos_id)


def _rolling_hashes(x: torch.Tensor, orders, seq: torch.Tensor, eos_id: int = -1):
    """Strictly causal intra-document polynomial rolling hashes (zero cross-<eos> bleed)."""
    T = int(x.numel())
    p = 1000003
    if eos_id >= 0 and T > 0:
        is_eos = (seq == eos_id)
        doc_id = is_eos.to(torch.int64).cumsum(0)
        # pos_in_seg resets after each eos_id
        seg_start = torch.where(is_eos, torch.arange(T, device=seq.device) + 1, torch.zeros(T, dtype=torch.long, device=seq.device))
        seg_start = torch.cummax(seg_start, dim=0).values
        pos_in_seg = torch.arange(T, device=seq.device) - seg_start
    else:
        doc_id = None
        pos_in_seg = None
    out = []
    for o in orders:
        h = torch.zeros_like(x)
        for k in range(o):
            h = h * p
            if k:
                if k < T:
                    prev = x[:-k]
                    if pos_in_seg is not None:
                        same = pos_in_seg[k:] >= k
                        h[k:] = h[k:] + torch.where(same, prev, torch.zeros_like(prev))
                    else:
                        h[k:] = h[k:] + prev
            else:
                h = h + x
        out.append(h)
    return out


def suffix_hashes_v2(seq: torch.Tensor, canon: torch.Tensor, eos_id: int = -1):
    """7 canonical + 3 exact-case/indent rolling suffix hashes (10 scales total, <eos>-isolated)."""
    xc = canon[seq].to(torch.int64) + 1
    xe = seq.to(torch.int64) + 1
    return _rolling_hashes(xc, V2_CANON_ORDERS, seq, eos_id) + _rolling_hashes(xe, V2_EXACT_ORDERS, seq, eos_id)


def call_positions(
    seq: torch.Tensor, tc_open: int, tc_close: int, eot: int, include_last: bool = False
) -> torch.Tensor:
    """Strictly causal positions inside <tool_call> ... </tool_call>."""
    s = seq.tolist()
    n = len(s)
    in_c = False
    pos = []
    lim = n if include_last else max(0, n - 1)
    for i in range(lim):
        t = s[i]
        if t == tc_open:
            in_c = True
        elif t == tc_close or t == eot:
            in_c = False
        if in_c:
            pos.append(i)
    return torch.tensor(pos, dtype=torch.long, device=seq.device)


class SessionPointerV1(nn.Module):
    """Exact sr-45/scaled-pointer-stack 1-head 3-emission baseline pointer for controlled ablation."""

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor):
        super().__init__()
        self.key = nn.Linear(d, 64, bias=False)
        self.valkey = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, 64, bias=False)
        self.h_w = nn.Parameter(torch.linspace(0.2, 1.8, len(ORDERS)))
        self.lag_w = nn.Parameter(torch.tensor(0.2))
        self.lm_w = nn.Parameter(torch.zeros(1))
        self.mix = nn.Linear(d, 1 + emissions.shape[0])
        nn.init.zeros_(self.mix.weight)
        with torch.no_grad():
            self.mix.bias.copy_(torch.tensor([3.0] + [0.0] * emissions.shape[0]))
        self.register_buffer("canon", canon)
        self.register_buffer("emit", emissions)

    def forward_positions(
        self,
        h: torch.Tensor,
        seq: torch.Tensor,
        base_lp: torch.Tensor,
        q_idx: torch.Tensor,
        chunk: int = 256,
        base_lp_is_indexed: bool = False,
    ) -> torch.Tensor:
        V = base_lp.shape[-1]
        n = h.shape[0] - 1
        if q_idx.numel() == 0 or n <= 1:
            return base_lp.new_empty((0, V))
        k = self.key(h[:-1].float()) + self.valkey(h[1:].float())
        hs = suffix_hashes(seq, self.canon)
        emit_t = self.emit[:, seq]
        pos = torch.arange(n, device=h.device)[None, :]
        out = []
        hw = self.h_w
        lw = self.lag_w
        sig_lm = torch.sigmoid(self.lm_w)
        for s0 in range(0, q_idx.numel(), chunk):
            s1 = min(q_idx.numel(), s0 + chunk)
            qi = q_idx[s0:s1]
            m = qi.numel()
            q = self.query(h[qi].float())
            sim = (q @ k.T) * (1.0 / 8.0)
            for idx_o, h_o in enumerate(hs):
                sim = sim + hw[idx_o] * (h_o[qi][:, None] == h_o[:n][None, :]).float()
            lag = (qi[:, None] - pos).clamp(min=1).float().log()
            sim = sim - lw * lag
            lm = base_lp[s0:s1] if base_lp_is_indexed else base_lp[qi]
            lm_b = lm.gather(1, emit_t[0, 1:][None].expand(m, -1))
            sim = sim + sig_lm * lm_b
            sim = sim.masked_fill(pos >= (qi[:, None] - 1), -1e9)
            w = sim.softmax(-1)
            w = torch.where((qi > 1)[:, None], w, torch.zeros_like(w))
            g = self.mix(h[qi].float()).softmax(-1)
            p_ptr = torch.zeros_like(lm)
            for e in range(self.emit.shape[0]):
                p_ptr.scatter_add_(1, emit_t[e, 1:][None].expand(m, -1), g[:, e + 1 : e + 2] * w)
            out.append(torch.logaddexp(lm + g[:, 0:1].clamp(min=1e-7).log(), p_ptr.clamp(min=1e-30).log()))
        return torch.cat(out, dim=0)


class SessionPointerV2(nn.Module):
    """Match-Aware Multi-Head (H=4 x 64d), 5-Emission SessionPointerV2."""

    def __init__(
        self,
        d: int,
        canon: torch.Tensor,
        emissions: torch.Tensor,
        n_heads: int = 4,
        d_head: int = 64,
        gate_hidden: int = 128,
    ):
        super().__init__()
        self.d = int(d)
        self.n_heads = int(n_heads)
        self.d_head = int(d_head)
        self.n_emit = int(emissions.shape[0])
        self.gate_hidden = int(gate_hidden)
        hd_tot = self.n_heads * self.d_head

        self.key = nn.Linear(d, hd_tot, bias=False)
        self.valkey = nn.Linear(d, hd_tot, bias=False)
        self.query = nn.Linear(d, hd_tot, bias=False)
        for lin in (self.key, self.valkey, self.query):
            nn.init.normal_(lin.weight, std=1.0 / math.sqrt(d))

        # Diverse initial head priors across 7 canonical (1..16) + 3 exact-case/indent (1,2,4) orders
        n_ord = len(V2_CANON_ORDERS) + len(V2_EXACT_ORDERS)
        init_hw = torch.tensor(
            [
                [0.15, 0.35, 0.70, 1.15, 1.55, 1.95, 2.30, 0.20, 0.45, 0.90],
                [0.55, 0.95, 0.75, 0.40, 0.25, 0.15, 0.10, 0.50, 0.85, 0.60],
                [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.10, 0.15, 0.20],
                [0.25, 0.55, 0.85, 1.05, 1.30, 1.55, 1.80, 0.30, 0.65, 1.10],
            ],
            dtype=torch.float32,
        )
        if self.n_heads <= 4:
            init_hw = init_hw[: self.n_heads].clone()
        else:
            init_hw = torch.linspace(0.2, 1.8, n_ord).unsqueeze(0).repeat(self.n_heads, 1)
        self.h_w = nn.Parameter(init_hw)
        # Parameterize lag_w via softplus for strictly non-negative recency decay
        self.lag_raw = nn.Parameter(torch.full((self.n_heads,), -1.4))
        self.lm_w = nn.Parameter(torch.full((self.n_heads,), -0.5))

        # Match-aware + LM-confidence/agreement 2-layer sentinel gate:
        # [h_normed, max_sim*0.1, gap_sim*0.2, ptr_lm_agree*0.1, lm_max_lp*0.2, lm_ent*0.2]
        gate_in = d + 3 * self.n_heads + 2
        self.mix_in = nn.Linear(gate_in, self.gate_hidden)
        self.mix_out = nn.Linear(self.gate_hidden, 1 + self.n_heads * self.n_emit)
        nn.init.normal_(self.mix_in.weight, std=0.02)
        nn.init.zeros_(self.mix_in.bias)
        nn.init.zeros_(self.mix_out.weight)
        with torch.no_grad():
            b = torch.zeros(1 + self.n_heads * self.n_emit)
            b[0] = 2.6
            self.mix_out.bias.copy_(b)

        self.register_buffer("canon", canon)
        self.register_buffer("emit", emissions)

    def forward_positions(
        self,
        h: torch.Tensor,
        seq: torch.Tensor,
        base_lp: torch.Tensor,
        q_idx: torch.Tensor,
        chunk: int = 384,
        base_lp_is_indexed: bool = False,
        eos_id: int = -1,
    ) -> torch.Tensor:
        V = base_lp.shape[-1]
        n = h.shape[0] - 1
        if q_idx.numel() == 0 or n <= 1:
            return base_lp.new_empty((0, V))

        H = self.n_heads
        Dh = self.d_head
        E = self.n_emit
        scale = 1.0 / math.sqrt(float(Dh))

        hf = h.float()
        k = (self.key(hf[:-1]) + self.valkey(hf[1:])).view(n, H, Dh)
        hs = suffix_hashes_v2(seq, self.canon, eos_id=eos_id)
        emit_t = self.emit[:, seq]  # [E, T]
        emit_shift = emit_t[:, 1:]  # [E, n]
        pos = torch.arange(n, device=h.device)[None, :]  # [1, n]
        doc_id = (seq == eos_id).to(torch.int64).cumsum(0) if eos_id >= 0 else None
        key_doc = doc_id[1:] if doc_id is not None else None  # doc of emitted token j+1 (and key j must also match)
        key_doc0 = doc_id[:-1] if doc_id is not None else None

        hw = self.h_w  # [H, O]
        lw = F.softplus(self.lag_raw)  # [H]
        sig_lm = torch.sigmoid(self.lm_w)  # [H]

        out = []
        for s0 in range(0, q_idx.numel(), chunk):
            s1 = min(q_idx.numel(), s0 + chunk)
            qi = q_idx[s0:s1]
            m = qi.numel()
            hq = hf[qi]  # [m, D]
            q = self.query(hq).view(m, H, Dh)

            # Semantic dot product for all H heads: [H, m, n]
            sim = torch.einsum("mhd,nhd->hmn", q, k) * scale

            # Canonical + exact-case/indent suffix matches computed ONCE and shared across all H heads
            for idx_o, h_o in enumerate(hs):
                eq = (h_o[qi][:, None] == h_o[:n][None, :]).float()  # [m, n]
                sim = sim + hw[:, idx_o].view(H, 1, 1) * eq.unsqueeze(0)

            # Recency penalty
            lag = (qi[:, None] - pos).clamp(min=1).float().log()  # [m, n]
            sim = sim - lw.view(H, 1, 1) * lag.unsqueeze(0)

            # Base LM prior boost (computed once for raw emission, scaled per head)
            lm = base_lp[s0:s1] if base_lp_is_indexed else base_lp[qi]  # [m, V]
            lm_raw = lm.gather(1, emit_shift[0][None].expand(m, -1))  # [m, n]
            sim = sim + sig_lm.view(H, 1, 1) * lm_raw.unsqueeze(0)

            # Strict causal + intra-document (<eos>) mask: j <= q - 2 and same document
            mask = pos >= (qi[:, None] - 1)  # [m, n]
            if doc_id is not None:
                qd = doc_id[qi][:, None]
                mask = mask | (key_doc0[None, :] != qd) | (key_doc[None, :] != qd)
            sim = sim.masked_fill(mask.unsqueeze(0), -1e9)

            valid_q = (~mask).any(dim=-1) & (qi > 1)  # [m]
            max_sim = sim.max(dim=-1).values  # [H, m]
            lse_sim = torch.logsumexp(sim, dim=-1)  # [H, m]
            gap_sim = (max_sim - lse_sim).clamp(min=-15.0, max=0.0)
            max_sim_feat = torch.where(valid_q.unsqueeze(0), max_sim.clamp(-15.0, 25.0), torch.zeros_like(max_sim))
            gap_sim_feat = torch.where(valid_q.unsqueeze(0), gap_sim, torch.full_like(gap_sim, -10.0))

            w = sim.softmax(dim=-1)  # [H, m, n]
            w = torch.where(valid_q.view(1, m, 1), w, torch.zeros_like(w))

            # Post-LM-conditioned pointer-LM agreement feature: E_w[log p_LM(emit_0(j+1))] per head
            ptr_lm_agree = (w * lm_raw.clamp(min=-20.0).unsqueeze(0)).sum(dim=-1)  # [H, m]
            ptr_lm_feat = torch.where(valid_q.unsqueeze(0), ptr_lm_agree.clamp(-20.0, 0.0), torch.full_like(ptr_lm_agree, -10.0))

            # Parametric LM confidence (max log-prob and Shannon entropy)
            lm_max_lp = lm.max(dim=-1, keepdim=True).values.clamp(-15.0, 0.0)
            lm_ent = -(lm.exp() * lm.clamp(min=-25.0)).sum(dim=-1, keepdim=True).clamp(0.0, 12.0)

            # Match-aware + LM-confidence/agreement sentinel gate
            hq_norm = F.rms_norm(hq, (self.d,), eps=1e-6)
            gate_feat = torch.cat(
                (
                    hq_norm,
                    max_sim_feat.transpose(0, 1) * 0.1,
                    gap_sim_feat.transpose(0, 1) * 0.2,
                    ptr_lm_feat.transpose(0, 1) * 0.1,
                    lm_max_lp * 0.2,
                    lm_ent * 0.2,
                ),
                dim=-1,
            )
            g = self.mix_out(F.silu(self.mix_in(gate_feat))).softmax(dim=-1)  # [m, 1 + H*E]
            g0 = g[:, 0:1]
            g_he = g[:, 1:].view(m, H, E)

            # Algebraic contraction: [m, H, E] x [H, m, n] -> [E, m, n] (only E=5 scatter_adds!)
            w_e = torch.einsum("mhe,hmn->emn", g_he, w)

            p_ptr = torch.zeros_like(lm)
            for e in range(E):
                p_ptr.scatter_add_(1, emit_shift[e][None].expand(m, -1), w_e[e])

            out.append(torch.logaddexp(lm + g0.clamp(min=1e-7).log(), p_ptr.clamp(min=1e-30).log()))
        return torch.cat(out, dim=0)


def apply_pointer_to_logits(
    ptr: nn.Module,
    h: torch.Tensor,
    seq: torch.Tensor,
    logits: torch.Tensor,
    tc_open: int,
    tc_close: int,
    eot: int,
    chunk: int = 384,
    eos_id: int = -1,
) -> torch.Tensor:
    """Replace <tool_call> rows of `logits` with exact log-probabilities from `ptr` (only log_softmaxes q_idx!)."""
    q_idx = call_positions(seq, tc_open, tc_close, eot, include_last=True)
    if q_idx.numel() == 0 or seq.numel() <= 2:
        return logits
    base_lp_q = F.log_softmax(logits.index_select(0, q_idx).float(), dim=-1)
    if isinstance(ptr, SessionPointerV2):
        mixed_lp = ptr.forward_positions(h, seq, base_lp_q, q_idx, chunk=chunk, base_lp_is_indexed=True, eos_id=eos_id)
    else:
        mixed_lp = ptr.forward_positions(h, seq, base_lp_q, q_idx, chunk=chunk, base_lp_is_indexed=True)
    out = logits.float().clone()
    out[q_idx] = mixed_lp
    return out
