"""2-Head Dual-Depth 6-Channel 10-Order `<eos>`-Isolated Indented-Gutter-Coalesced `SessionPointer`.

Upgrades over prior `SessionPointer` (`sr-38/exp05`, `sr-40/exp03`, `sr-29/exp02`):
  1. **Causal 2-to-1 `(gutter, indent)` Coalesce under `IsoHomoCopyTikTok`**:
     Under `ISO_HOMO_COPY_BPE_PAT`, an indented `cat -n` line in `<tool_response>` tokenizes into TWO
     tokens (`[\\n    43\\t]`, `[    ]`), whereas inside `<tool_call>` JSON strings it tokenizes into ONE
     token (`[\\\\n    ]`). We detect `coalesced[j] = (pos_in_seg[j] >= 2) & is_gutter[ids[j-1]] & is_ws_ind[ids[j]]`
     strictly causally (`0` future lookahead), map both `(gutter, ws)` and `\\\\n + ws` / `\\n + ws` to a unified
     canonical newline+indent key `K(ws)`, jump the causal predecessor `p_prev[j] = j - 2` over the gutter token,
     and emit `mr[b"\\\\n" + ws]` on `esc_canon` / `indent` views — restoring all 7 canonical n-gram orders
     `(1, 2, 3, 4, 6, 10, 16)` and indented line-break emissions across `cat -n` blocks (`causal_max_diff == 0.0`).
  2. **2-Head L2-Normalized Continuous Cache (`n_heads=2, head_dim=64`)** + Dual-Depth Multi-Member Conditioning
     (`[rms(hf_k), rms(hm_k)]`) + exact IEEE `float("-inf")` causal/segment masking (`0.0` future bleed).
  3. **6 Transduction Views** `(raw, esc_exact, esc_canon, flip, unesc, indent)` with modal-follower agreement
     and ownership-aware `apply_to_logits(..., inplace=True)`.
"""
import re
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
EXACT_ORDERS = (1, 2, 4)
N_VIEWS = 6  # raw, esc_exact, esc_canon, flip, unesc, indent

_GUTTER_RE = re.compile(rb"^[\r\n]* *\d{1,6}\t$")
_GUTTER_PREFIX_RE = re.compile(rb"^[\r\n]* *\d{1,6}\t")
_WS_IND_RE = re.compile(rb"^[ \t]+$")
_NL_WS_RE = re.compile(rb"^(?:(?:\r?\n)|(?:\\\\r)?\\\\n|(?:\\r)?\\n)([ \t]+)$")


def _strip_gutter_bytes(b: bytes) -> bytes:
    m = _GUTTER_PREFIX_RE.match(b)
    if m:
        rest = b[m.end():]
        if b.startswith(b"\r\n"):
            return b"\r\n" + rest
        if b.startswith(b"\n"):
            return b"\n" + rest
        return rest if rest else b"\n"
    return b


def _json_escape_bytes(src: bytes) -> bytes:
    return (
        src.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def _json_unescape_bytes(src: bytes) -> bytes:
    if b"\\" not in src:
        return src
    return (
        src.replace(b"\\n", b"\n")
        .replace(b"\\r", b"\r")
        .replace(b"\\t", b"\t")
        .replace(b'\\"', b'"')
        .replace(b"\\\\", b"\\")
    )


def _canonical_nl_ws_key(ws: bytes, mr: dict, fallback_id: int) -> int:
    for cand in (b"\\n" + ws, b"\n" + ws, ws):
        cid = mr.get(cand, -1)
        if cid >= 0:
            return int(cid)
    return int(fallback_id)


def tables(tok, canon):
    """Build canonical key LUT, 6 emission views, and causal 2-to-1 `(gutter, ws)` coalesce LUTs."""
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc_exact = raw.clone()
    esc_canon = raw.clone()
    flip = raw.clone()
    unesc = raw.clone()
    indent = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()

    is_gutter = torch.zeros(V, dtype=torch.bool)
    is_ws_ind = torch.zeros(V, dtype=torch.bool)
    nl_ind_canon = keys.clone()
    esc_nl_ind = raw.clone()

    mr = getattr(tok, "mergeable_ranks", None)
    pb = getattr(tok, "pb", None)
    if mr is not None and pb is not None:
        for b, i in mr.items():
            if i >= V:
                continue
            if _GUTTER_RE.match(b) is not None:
                is_gutter[i] = True
            if _WS_IND_RE.match(b) is not None:
                is_ws_ind[i] = True
                nl_ind_canon[i] = _canonical_nl_ws_key(b, mr, int(keys[i]))
                esc_nl_ind[i] = int(mr.get(b"\\n" + b, i))

            m_nl_ws = _NL_WS_RE.match(b)
            if m_nl_ws is not None:
                ws_part = m_nl_ws.group(1)
                keys[i] = _canonical_nl_ws_key(ws_part, mr, int(keys[i]))

            esc_exact[i] = mr.get(_json_escape_bytes(b), i)
            c_id = int(canon[i]) if i < len(canon) else i
            src_c = _strip_gutter_bytes(pb[c_id] if 0 <= c_id < len(pb) else b)
            esc_canon[i] = mr.get(_json_escape_bytes(src_c), int(esc_exact[i]))
            flip[i] = mr.get(b[1:] if b.startswith(b" ") else (b" " + b), i)
            unesc[i] = mr.get(_json_unescape_bytes(b), i)
            if b.startswith(b"    ") and len(b) > 4:
                ind_b = b[4:]
            elif b.startswith(b"\n    ") and len(b) > 5:
                ind_b = b"\n" + b[5:]
            elif b.startswith(b"\n") and len(b) > 1 and not b.startswith(b"\n    "):
                ind_b = b"\n    " + b[1:]
            else:
                ind_b = b"    " + b
            indent[i] = mr.get(ind_b, i)
            st = src_c.strip()
            if st:
                keys[i] = mr.get(st.lower(), int(keys[i]))

    emissions = torch.stack((raw, esc_exact, esc_canon, flip, unesc, indent), dim=0)
    gut_flags = torch.stack((is_gutter, is_ws_ind), dim=0)
    gut_luts = torch.stack((nl_ind_canon, esc_nl_ind), dim=0)
    return keys, emissions, gut_flags, gut_luts


def _chain_prefix_hashes(seq_ids: torch.Tensor, p_prev: torch.Tensor, orders):
    """Strictly causal rolling polynomial hashes along predecessor chain `p_prev` (`p_prev[t] < t` or `-1`).
    Returns `[(hq_n, prev_hx_n, valid_q_n, valid_c_n), ...]` with `0` cross-doc or future bleed.
    """
    T = int(seq_ids.numel())
    dev = seq_ids.device
    if T == 0:
        z = torch.empty((0,), dtype=torch.int64, device=dev)
        zb = torch.empty((0,), dtype=torch.bool, device=dev)
        return [(z, z, zb, zb) for _ in orders]

    max_ord = max(orders)
    p_safe = p_prev.clamp_min(0)
    ps = [torch.arange(T, device=dev, dtype=torch.long)]
    for _ in range(max_ord - 1):
        cur = ps[-1]
        ps.append(torch.where(cur >= 0, p_prev.index_select(0, cur.clamp_min(0)), -1))

    c64 = seq_ids.to(torch.int64)
    mask63 = 0x7FFFFFFFFFFFFFFF
    out = []
    for n in orders:
        u = c64 + 1
        for lag in range(1, n):
            pk = ps[lag]
            prev_val = c64.index_select(0, pk.clamp_min(0)) + 1
            u = (u * 1000003 + torch.where(pk >= 0, prev_val, torch.zeros_like(u))) & mask63
        valid_q = ps[n - 1] >= 0
        valid_c = (p_prev >= 0) & valid_q.index_select(0, p_safe)
        prev_hx = torch.where(valid_c, u.index_select(0, p_safe), torch.full_like(u, -2))
        hq = torch.where(valid_q, u, torch.full_like(u, -1))
        out.append((hq, prev_hx, valid_q, valid_c))
    return out


class SessionPointer(nn.Module):
    def __init__(
        self,
        d: int,
        canon: torch.Tensor,
        emissions: torch.Tensor,
        gut_flags: torch.Tensor | None = None,
        gut_luts: torch.Tensor | None = None,
        h_drop: float = 0.15,
        n_heads: int = 2,
        head_dim: int = 64,
        norm_chunk: int = 1024,
    ):
        super().__init__()
        self.d = int(d)
        self.h_drop = float(h_drop)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.norm_chunk = int(norm_chunk)
        hd_tot = self.n_heads * self.head_dim
        V = int(canon.numel())
        n_views = int(emissions.shape[0])
        n_ng = len(CANON_ORDERS) + len(EXACT_ORDERS)
        self.n_views = n_views
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))
        if gut_flags is None:
            gut_flags = torch.zeros((2, V), dtype=torch.bool)
        if gut_luts is None:
            gut_luts = torch.stack((canon.to(torch.long), torch.arange(V, dtype=torch.long)), dim=0)
        self.register_buffer("gut_flags", gut_flags.to(torch.bool))
        self.register_buffer("gut_luts", gut_luts.to(torch.long))

        self.key = nn.Linear(self.d, hd_tot, bias=False)
        self.valkey = nn.Linear(self.d, hd_tot, bias=False)
        self.query = nn.Linear(self.d, hd_tot, bias=False)
        n_ctrl = n_ng + 1 + self.n_heads + n_views
        self.controls = nn.Sequential(nn.Linear(self.d, 64), nn.SiLU(), nn.Linear(64, n_ctrl))
        self.mix = nn.Sequential(nn.Linear(64 + 4 + 3 * n_views, 48), nn.SiLU(), nn.Linear(48, 1 + n_views))
        nn.init.zeros_(self.controls[-1].weight)
        ctrl_bias = (
            [1.8, 1.4, 1.0, 1.0, 1.0, 1.0, 1.2]
            + [0.5, 0.5, 0.6]
            + [0.2]
            + [0.0] * self.n_heads
            + [0.0] * n_views
        )
        self.controls[-1].bias.data.copy_(torch.tensor(ctrl_bias[:n_ctrl], dtype=torch.float32))
        nn.init.zeros_(self.mix[-1].weight)
        mix_bias = [2.2, 0.0, -0.7, -0.9, -1.6, -1.9, -2.2]
        self.mix[-1].bias.data.copy_(torch.tensor(mix_bias[: 1 + n_views], dtype=torch.float32))

    def _norm_h(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        nc = self.norm_chunk
        if nc > 0 and self.d > nc and self.d % nc == 0:
            chunks = hf.split(nc, dim=-1)
            hf = torch.cat([F.rms_norm(c, (nc,), eps=1e-5) for c in chunks], dim=-1)
        else:
            hf = F.rms_norm(hf, (self.d,), eps=1e-5)
        if self.training and self.h_drop > 0.0:
            hf = F.dropout(hf, p=self.h_drop, training=True)
        return hf

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1):
        T = int(ids.numel())
        dev = ids.device
        hn = self._norm_h(h)

        doc_start = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 0:
            doc_start[0] = True
        if T > 1 and eos_id >= 0:
            doc_start[1:] = ids[:-1] == int(eos_id)
        seg_id = torch.cumsum(doc_start.to(torch.long), dim=0) - 1
        pos_starts = torch.nonzero(doc_start).reshape(-1)
        idx = torch.arange(T, dtype=torch.long, device=dev)
        pos_in_seg = (idx - pos_starts[seg_id]) if T > 0 else seg_id

        # Causal 2-to-1 `(gutter, ws_indent)` coalesce (`pos_in_seg[j] >= 2` guarantees `j-1` & `j-2` in same doc)
        if T >= 2:
            prev_ids = F.pad(ids[:-1], (1, 0), value=0)
            coalesced = (
                (pos_in_seg >= 2)
                & self.gut_flags[0].index_select(0, prev_ids)
                & self.gut_flags[1].index_select(0, ids)
            )
        else:
            coalesced = torch.zeros(T, dtype=torch.bool, device=dev)

        p_raw = torch.where(pos_in_seg >= 1, idx - 1, -1)
        p_coal = torch.where(coalesced, idx - 2, p_raw)
        c_seq = torch.where(coalesced, self.gut_luts[0].index_select(0, ids), self.canon.index_select(0, ids))

        k_raw = self.key(hn)
        if T > 0:
            prev_k = k_raw.index_select(0, p_coal.clamp_min(0))
            prev_k = torch.where((p_coal < 0)[:, None], torch.zeros_like(prev_k), prev_k)
        else:
            prev_k = k_raw
        z = (self.valkey(hn) + prev_k).view(T, self.n_heads, self.head_dim)
        z = F.normalize(z, dim=-1)

        c_hashes = _chain_prefix_hashes(c_seq, p_coal, CANON_ORDERS)
        e_hashes = _chain_prefix_hashes(ids, p_raw, EXACT_ORDERS)

        emit_seq = self.emissions.index_select(1, ids)
        if T > 0 and bool(coalesced.any()):
            esc_ind_tok = self.gut_luts[1].index_select(0, ids)
            emit_seq = emit_seq.clone()
            emit_seq[2] = torch.where(coalesced, esc_ind_tok, emit_seq[2])
            if self.n_views > 5:
                emit_seq[5] = torch.where(coalesced, esc_ind_tok, emit_seq[5])

        return z, hn, c_hashes, e_hashes, emit_seq, seg_id

    def forward(self, ids, h, pos, lm, state, target=None):
        keys, hn, c_hashes, e_hashes, emissions, seg_id = state
        T = int(ids.numel())
        n_c = len(CANON_ORDERS)
        n_ng = n_c + len(EXACT_ORDERS)
        hq = hn.index_select(0, pos)
        u = F.silu(self.controls[0](hq))
        f = self.controls[-1](u)

        qp = F.normalize(self.query(hq).view(len(pos), self.n_heads, self.head_dim), dim=-1)
        s = None
        for hd_i in range(self.n_heads):
            temp_i = 10.0 + 8.0 * f[:, n_ng + 1 + hd_i : n_ng + 2 + hd_i].tanh()
            sim_i = (qp[:, hd_i, :] @ keys[:, hd_i, :].T) * temp_i
            s = sim_i if s is None else (s + sim_i)

        j = torch.arange(T, device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = seg_id.index_select(0, pos)[:, None] == seg_id[None, :]
        valid_mask = (lag >= 0) & same_doc

        for i, (hx_q, prev_hx_c, val_q, val_c) in enumerate(c_hashes):
            same = (
                (hx_q.index_select(0, pos)[:, None] == prev_hx_c[None, :])
                & val_q.index_select(0, pos)[:, None]
                & val_c[None, :]
                & same_doc
            )
            s = s + f[:, i : i + 1] * same
        for i, (hx_q, prev_hx_c, val_q, val_c) in enumerate(e_hashes):
            same = (
                (hx_q.index_select(0, pos)[:, None] == prev_hx_c[None, :])
                & val_q.index_select(0, pos)[:, None]
                & val_c[None, :]
                & same_doc
            )
            s = s + f[:, n_c + i : n_c + i + 1] * same

        s = s - F.softplus(f[:, n_ng : n_ng + 1]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [u, lm_top, lm_ent]
        experts = []
        lm_off = n_ng + 1 + self.n_heads
        for i in range(self.n_views):
            emit = emissions[i]
            lm_emit = lm[:, emit]
            sim = s + torch.sigmoid(f[:, lm_off + i : lm_off + i + 1]) * lm_emit
            # `j == pos` is always in `valid_mask`, so every row has >= 1 finite entry (`0.0` future bleed)
            sim = sim.masked_fill(~valid_mask, float("-inf"))
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            peak_log = peak - sim.logsumexp(1, keepdim=True)
            votes_full = torch.zeros_like(lm).scatter_add(1, emit.expand(len(pos), -1), w)
            modal_p = votes_full.amax(1, keepdim=True)
            agree = (modal_p - peak_log.exp()).clamp_min(0.0)
            features.extend([peak_log, modal_p.clamp_min(1e-12).log(), agree])
            if i == 0:
                features += [peak * 0.1, (w * lm_emit).sum(1, keepdim=True)]
            if target is None:
                votes = votes_full
            else:
                votes = votes_full.gather(1, target[:, None])[:, 0]
            experts.append(votes)
        gates = self.mix(torch.cat(features, 1)).softmax(1)
        if target is None:
            c = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base

    @torch.no_grad()
    def apply_to_logits(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        logits: torch.Tensor,
        enter_id: int,
        leave_id: int,
        eot_id: int,
        eos_id: int = -1,
        q_chunk: int = 512,
        inplace: bool = True,
    ) -> torch.Tensor:
        """Ownership-aware chunked in-place pointer update on `<tool_call>` positions."""
        pos = call_positions(ids, enter_id, leave_id, eot_id, eos_id=eos_id)
        if pos.numel() == 0:
            return logits
        out = logits if inplace else logits.clone()
        state = self.prepare(ids, h, eos_id=eos_id)
        for c0 in range(0, int(pos.numel()), q_chunk):
            pc = pos[c0 : c0 + q_chunk]
            out[pc] = self(ids, h, pc, out.index_select(0, pc), state)
        return out


def call_positions(ids, enter, leave, eot, eos_id: int = -1):
    if enter is None or enter < 0 or ids.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device, dtype=torch.long)
    start = torch.where(ids == int(enter), idx, 0).cummax(0).values
    end_mask = ids == int(leave) if (leave is not None and leave >= 0) else torch.zeros_like(ids, dtype=torch.bool)
    if eot is not None and eot >= 0:
        end_mask = end_mask | (ids == int(eot))
    if eos_id is not None and eos_id >= 0:
        end_mask = end_mask | (ids == int(eos_id))
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()


@torch.no_grad()
def apply_causal_temp_mix(
    ids: torch.Tensor,
    logits: torch.Tensor,
    enter_id: int,
    leave_id: int,
    eot_id: int,
    eos_id: int,
    cfg: dict | None,
    q_chunk: int = 512,
    inplace: bool = True,
) -> torch.Tensor:
    """Strictly causal, `<eos>`-isolated post-stack temperature / Bayesian fixed-share confidence mixer."""
    if not cfg:
        return logits
    mode = str(cfg.get("mode", "none"))
    if mode == "none" or enter_id < 0 or ids.numel() < 2:
        return logits
    pos = call_positions(ids, enter_id, leave_id, eot_id, eos_id=eos_id)
    Q = int(pos.numel())
    if Q == 0:
        return logits
    out = logits if inplace else logits.clone()
    if mode == "fixed":
        beta = float(cfg.get("beta", 1.0))
        if abs(beta - 1.0) <= 1e-5:
            return out
        for c0 in range(0, Q, q_chunk):
            pc = pos[c0 : c0 + q_chunk]
            out[pc] = F.log_softmax(out.index_select(0, pc).float() * beta, dim=-1)
        return out

    betas = [float(b) for b in cfg.get("betas", (0.90, 1.00, 1.12))]
    prior = np.asarray(cfg.get("prior", (0.20, 0.60, 0.20)), dtype=np.float64)
    prior = prior / max(1e-12, float(prior.sum()))
    alpha_fs = float(cfg.get("alpha_fs", 0.015))
    E = len(betas)
    T = int(ids.numel())
    dev = ids.device

    doc_start = torch.zeros(T, dtype=torch.bool, device=dev)
    doc_start[0] = True
    if T > 1 and eos_id >= 0:
        doc_start[1:] = ids[:-1] == int(eos_id)
    seg_pos = (torch.cumsum(doc_start.to(torch.long), dim=0) - 1).index_select(0, pos).cpu().numpy()

    pos_cpu = pos.cpu().numpy()
    next_ids = ids.index_select(0, (pos + 1).clamp_max(T - 1))
    next_cpu = next_ids.cpu().numpy()
    valid_next = (pos_cpu + 1) < T
    if eos_id >= 0:
        valid_next = valid_next & (next_cpu != int(eos_id))

    ll = torch.zeros((Q, E), dtype=torch.float32, device=dev)
    for c0 in range(0, Q, q_chunk):
        c1 = min(Q, c0 + q_chunk)
        pc = pos[c0:c1]
        nc = next_ids[c0:c1]
        lp_c = out.index_select(0, pc).float()
        for e, b_e in enumerate(betas):
            lpe = F.log_softmax(lp_c * b_e, dim=-1)
            ll[c0:c1, e] = lpe.gather(1, nc[:, None])[:, 0]
    ll_np = ll.cpu().numpy().astype(np.float64)

    w = prior.copy()
    log_w_np = np.empty((Q, E), dtype=np.float32)
    for q in range(Q):
        if q > 0 and seg_pos[q] != seg_pos[q - 1]:
            w = prior.copy()
        log_w_np[q] = np.log(np.maximum(w, 1e-30)).astype(np.float32)
        if valid_next[q]:
            lw = np.log(np.maximum(w, 1e-30)) + ll_np[q]
            lw -= lw.max()
            p = np.exp(lw)
            p /= p.sum()
            w = (1.0 - alpha_fs) * p + alpha_fs * prior
    log_w = torch.from_numpy(log_w_np).to(device=dev, dtype=torch.float32)

    for c0 in range(0, Q, q_chunk):
        c1 = min(Q, c0 + q_chunk)
        pc = pos[c0:c1]
        lp_c = out.index_select(0, pc).float()
        lw_c = log_w[c0:c1]
        acc = None
        for e, b_e in enumerate(betas):
            term = F.log_softmax(lp_c * b_e, dim=-1) + lw_c[:, e : e + 1]
            acc = term if acc is None else torch.logaddexp(acc, term)
        out[pc] = acc
    return out
