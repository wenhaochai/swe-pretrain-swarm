"""Multi-Layer Multi-View PoE Gapped-Suffix Pointer (`MLMVPointer`) over causal session prefixes.

Unifies:
  1. Dual-depth normalized representations (`h_mid` after global 32K layer `L//2 - 1` and `h_fin` after final norm)
     with fused `d_ptr=96` query-key + previous-token induction retrieval (`valkey(h_cat[j]) + key(h_cat[j-1])`),
     computed in pure FP32 (`causal_max_diff == 0.0`, zero BF16 ULP drift).
  2. Query-adaptive `controls(hq)` predicting retrieval weights across:
       - 7 canonicalized prefix orders `(1, 2, 3, 4, 6, 10, 16)`
       - 3 exact case/indent-sensitive raw-token prefix orders `(1, 2, 4)`
       - 4 `O(T)` 1-edit gapped canonical suffix alignments (`sub1`, `sub2`, `ins1`, `del1`)
       - log-lag recency slope & dynamic semantic cosine temperature.
  3. Per-channel LM-prior Product-of-Experts (PoE) attention bias (`sim = s + sigmoid(f_ch) * lm_lp[:, emit_ch]`),
     disambiguating repeated suffixes by trunk syntactic/lexical plausibility before softmax pooling.
  4. Six total-function surface emissions (`raw`, `to_json1`, `esc_canon`, `to_json2`, `unesc1`, `indent_shift`)
     with `cat -n` line-number gutter stripping (`\n    43\t -> \\n / \\\\n / \n`), mixed in probability space
     conditioned on per-channel peak concentration (`peak - logsumexp`), expected LM agreement, and LM entropy/margin.
"""
import json
import re
import torch
import torch.nn as nn
import torch.nn.functional as F

CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
RAW_EXACT_ORDERS = (1, 2, 4)
N_GAPPED = 4
N_EMISSIONS = 6  # (raw, to_json1, esc_canon, to_json2, unesc1, indent_shift)

_GUTTER_BYTES_RE = re.compile(rb"^(?:\r\n|[\r\n]) *[0-9]{1,6}\t$")


def _json_escape_once(b: bytes) -> bytes | None:
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return json.dumps(s, ensure_ascii=False)[1:-1].encode("utf-8")


def _json_escape_bytes_raw(src: bytes) -> bytes:
    return (
        src.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def _json_unescape_once(b: bytes) -> bytes | None:
    try:
        s = b.decode("utf-8")
        u = json.loads('"' + s + '"')
        if isinstance(u, str):
            return u.encode("utf-8")
    except Exception:
        return None
    return None


def _json_unescape_bytes_raw(src: bytes) -> bytes:
    if b"\\" not in src:
        return src
    return (
        src.replace(b"\\n", b"\n")
        .replace(b"\\r", b"\r")
        .replace(b"\\t", b"\t")
        .replace(b'\\"', b'"')
        .replace(b"\\\\", b"\\")
    )


def tables(tok, canon_lut=None):
    """Builds `(canon [V], emissions [6, V])` lookup tensors strictly from fitted `CopyTikTok` vocabulary."""
    V = int(getattr(tok, "vocab_size", 0) or tok.get_vocab_size())
    if canon_lut is not None:
        canon = torch.as_tensor(canon_lut, dtype=torch.long).clone()
    else:
        canon = torch.arange(V, dtype=torch.long)

    specials = set(getattr(tok, "special_tokens", {}).values())
    mr = getattr(tok, "mergeable_ranks", None) or {}
    pb = getattr(tok, "pb", None) or []

    raw = list(range(V))
    to_json1 = list(range(V))
    esc_canon = list(range(V))
    to_json2 = list(range(V))
    unesc1 = list(range(V))
    indent_shift = list(range(V))

    nl_id = mr.get(b"\n", -1)
    esc1_nl_id = mr.get(b"\\n", -1)
    esc2_nl_id = mr.get(b"\\\\n", -1)

    for i in range(min(V, len(pb))):
        piece = pb[i]
        if i in specials or not piece:
            continue

        c_id = int(canon[i].item()) if i < canon.numel() else i
        src_c = pb[c_id] if (0 <= c_id < len(pb) and c_id not in specials) else piece
        if src_c.strip():
            low_id = mr.get(src_c.strip().lower(), -1)
            if 0 <= low_id < V and low_id not in specials:
                canon[i] = int(low_id)

        # 1. `cat -n` newline+gutter token (`\n    43\t`) -> `\n` (unesc1), `\\n` (to_json1/esc_canon), `\\\\n` (to_json2)
        if _GUTTER_BYTES_RE.match(piece) is not None:
            if 0 <= esc1_nl_id < V and esc1_nl_id not in specials:
                to_json1[i] = int(esc1_nl_id)
                esc_canon[i] = int(esc1_nl_id)
                to_json2[i] = int(esc2_nl_id) if (0 <= esc2_nl_id < V and esc2_nl_id not in specials) else int(esc1_nl_id)
            if 0 <= nl_id < V and nl_id not in specials:
                unesc1[i] = int(nl_id)
            continue

        # 2. RFC-8259 + byte-level 1-step & 2-step JSON escaping
        e1 = _json_escape_once(piece)
        if e1 is None:
            e1 = _json_escape_bytes_raw(piece)
        if e1 != piece:
            j1 = mr.get(e1, -1)
            if 0 <= j1 < V and j1 not in specials:
                to_json1[i] = int(j1)
                esc_canon[i] = int(j1)
                to_json2[i] = int(j1)
            e2 = _json_escape_once(e1)
            if e2 is None:
                e2 = _json_escape_bytes_raw(e1)
            if e2 != e1:
                j2 = mr.get(e2, -1)
                if 0 <= j2 < V and j2 not in specials:
                    to_json2[i] = int(j2)

        # 3. Canonicalized piece 1-step JSON escape (handles leading-space/case variants copied into JSON strings)
        e_can = _json_escape_once(src_c)
        if e_can is None:
            e_can = _json_escape_bytes_raw(src_c)
        jc = mr.get(e_can, -1)
        if 0 <= jc < V and jc not in specials:
            esc_canon[i] = int(jc)

        # 4. 1-step JSON unescaping (`\\n -> \n`, `\" -> "`, `\\\\n -> \\n`)
        u1 = _json_unescape_once(piece)
        if u1 is None:
            u1 = _json_unescape_bytes_raw(piece)
        if u1 != piece:
            ju = mr.get(u1, -1)
            if 0 <= ju < V and ju not in specials:
                unesc1[i] = int(ju)

        # 5. Indentation shift (`\t -> 4 spaces`, `+4/-4` spaces) with leading-space flip fallback (` b <-> b`)
        shifted = -1
        if piece == b"\t":
            shifted = mr.get(b"    ", -1)
        elif piece == b"    ":
            shifted = mr.get(b"        ", -1)
        elif len(piece) >= 2 and piece == b" " * len(piece):
            shifted = mr.get(b" " * (len(piece) + 4), -1)
            if not (0 <= shifted < V and shifted not in specials) and len(piece) > 4:
                shifted = mr.get(b" " * (len(piece) - 4), -1)
        if not (0 <= shifted < V and shifted not in specials):
            fl = piece[1:] if piece.startswith(b" ") else (b" " + piece)
            shifted = mr.get(fl, -1)
        if 0 <= shifted < V and shifted not in specials:
            indent_shift[i] = int(shifted)

    em = torch.tensor([raw, to_json1, esc_canon, to_json2, unesc1, indent_shift], dtype=torch.long)
    return canon, em


def call_positions(seq: torch.Tensor, call_id: int, end_id: int, eot_id: int, eos_id: int = -1) -> torch.Tensor:
    """Zero-sync vectorized `<tool_call>...</tool_call>` span detector with `<|eot_id|>` and `<eos>` resets."""
    T = seq.numel()
    if T == 0 or call_id is None or call_id < 0:
        return torch.empty(0, dtype=torch.long, device=seq.device)
    idx = torch.arange(1, T + 1, device=seq.device, dtype=torch.long)
    is_open = seq == int(call_id)
    is_close = (seq == int(end_id)) if (end_id is not None and end_id >= 0) else torch.zeros_like(is_open)
    if eot_id is not None and eot_id >= 0:
        is_close = is_close | (seq == int(eot_id))
    if eos_id is not None and eos_id >= 0:
        is_close = is_close | (seq == int(eos_id))
    last_open = torch.where(is_open, idx, 0).cummax(0).values
    last_close = torch.where(is_close, idx, 0).cummax(0).values
    return torch.nonzero(last_open > last_close, as_tuple=False).reshape(-1)


def _prefix_hashes(seq_ids: torch.Tensor, orders, pos_in_seg: torch.Tensor):
    """Strictly causal intra-segment rolling polynomial hashes (`0` wraparound, `0` cross-doc bleed)."""
    T = int(seq_ids.numel())
    c = seq_ids.to(torch.int64)
    max_ord = max(orders)
    c_pad = F.pad(c + 1, (max_ord, 0), value=0)

    def c_at(lag: int) -> torch.Tensor:
        v = c_pad[max_ord - lag : max_ord - lag + T]
        return torch.where(pos_in_seg >= lag, v, torch.zeros_like(v))

    ord_set = set(orders)
    by_n = {}
    u = torch.zeros(T, dtype=torch.int64, device=seq_ids.device)
    for k in range(1, max_ord + 1):
        u = u * 1000003 + c_at(k - 1)
        if k in ord_set:
            by_n[k] = u
    return [by_n[n] for n in orders]


def _gapped_canon_hashes(c_ids: torch.Tensor, pos_in_seg: torch.Tensor):
    """Four `O(T)` 1-edit gapped canonical hashes strictly masked within segment boundaries."""
    T = int(c_ids.numel())
    c_pad = F.pad(c_ids.to(torch.int64) + 2, (5, 0), value=0)

    def x_at(lag: int) -> torch.Tensor:
        v = c_pad[5 - lag : 5 - lag + T]
        return torch.where(pos_in_seg >= lag, v, torch.zeros_like(v))

    P1 = 1315423911
    P2 = 2654435761
    P3 = 11400714819323198485 & ((1 << 62) - 1)
    x0, x1, x2, x3, x4 = x_at(0), x_at(1), x_at(2), x_at(3), x_at(4)
    g_sub1 = (x3 * P1 + x1) * P2 + x0                  # [t-3, *, t-1, t] (span 4)
    g_sub2 = ((x4 * P1 + x3) * P2 + x1) * P3 + x0      # [t-4, t-3, *, t-1, t] (span 5)
    g_3p1 = (x3 * P1 + x2) * P2 + x0                   # [t-3, t-2, *, t] (span 4)
    s_3gram = (x2 * P1 + x1) * P2 + x0                 # [t-2, t-1, t] (span 3)
    return g_sub1, g_sub2, g_3p1, s_3gram


class MLMVPointer(nn.Module):
    """Multi-Layer Multi-View PoE Gapped-Suffix Pointer (`SessionPointer` drop-in compatible)."""

    def __init__(self, hidden: int, canon: torch.Tensor, emissions: torch.Tensor, d_ptr: int = 96):
        super().__init__()
        self.hidden = int(hidden)
        self.d_ptr = int(d_ptr)
        n_em = int(emissions.shape[0])
        self.n_channels = n_em

        in_dim = 2 * self.hidden
        self.key = nn.Linear(in_dim, self.d_ptr, bias=False)
        self.valkey = nn.Linear(in_dim, self.d_ptr, bias=False)
        self.query = nn.Linear(in_dim, self.d_ptr, bias=False)

        # Controls: 7 canon + 3 raw_exact + 4 gapped + 1 recency + 1 temp + n_em channel LM-prior PoE gates
        n_ctrl = len(CANON_ORDERS) + len(RAW_EXACT_ORDERS) + N_GAPPED + 2 + n_em
        self.controls = nn.Sequential(
            nn.Linear(in_dim, self.d_ptr),
            nn.SiLU(),
            nn.Linear(self.d_ptr, n_ctrl),
        )

        # Mix features: u_hid (d_ptr) + (lm_top, lm_gap, lm_ent) (3) + ch0_peak (1) + n_em * (conc + exp_lm) (2 * n_em)
        n_feat = self.d_ptr + 4 + 2 * n_em
        self.mix = nn.Sequential(
            nn.Linear(n_feat, 64),
            nn.SiLU(),
            nn.Linear(64, 1 + n_em),
        )

        nn.init.zeros_(self.controls[-1].weight)
        ctrl_init = (
            [1.8, 1.4, 1.1, 1.0, 1.0, 1.0, 1.2]   # 7 canonical prefix orders
            + [0.5, 0.5, 0.6]                     # 3 raw exact prefix orders
            + [0.7, 0.7, 0.5, 0.5]                # 4 gapped 1-edit canonical orders
            + [0.2, 0.0]                          # log-lag recency slope, cosine temperature
            + [0.0] * n_em                        # per-channel LM-prior PoE gates
        )
        assert len(ctrl_init) == n_ctrl
        with torch.no_grad():
            self.controls[-1].bias.copy_(torch.tensor(ctrl_init, dtype=torch.float32))

        nn.init.zeros_(self.mix[-1].weight)
        default_ch_bias = [0.0, -0.8, -1.0, -2.2, -1.8, -2.2][:n_em]
        if len(default_ch_bias) < n_em:
            default_ch_bias = default_ch_bias + [-2.0] * (n_em - len(default_ch_bias))
        with torch.no_grad():
            self.mix[-1].bias.copy_(torch.tensor([2.2] + default_ch_bias, dtype=torch.float32))

        self.register_buffer("canon", canon.to(torch.long).clone())
        self.register_buffer("emissions", emissions.to(torch.long).clone())

    def _fuse_states(self, h_fin: torch.Tensor, h_mid: torch.Tensor | None = None) -> torch.Tensor:
        hf = F.rms_norm(h_fin.float(), (self.hidden,), eps=1e-5)
        hm = F.rms_norm(h_mid.float(), (self.hidden,), eps=1e-5) if h_mid is not None else hf
        return torch.cat((hf, hm), dim=-1)

    def precompute_seq(self, seq: torch.Tensor, eos_id: int = -1) -> dict:
        """Parameter-free `<eos>`-isolated suffix/gapped hash & emission precomputation (reusable across fit steps)."""
        T = int(seq.numel())
        dev = seq.device
        doc_start = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 0:
            doc_start[0] = True
        if T > 1 and eos_id is not None and eos_id >= 0:
            doc_start[1:] = seq[:-1] == int(eos_id)

        if T > 0:
            seg_id = torch.cumsum(doc_start.to(torch.long), dim=0) - 1
            pos_starts = torch.nonzero(doc_start, as_tuple=False).reshape(-1)
            pos_in_seg = torch.arange(T, dtype=torch.long, device=dev) - pos_starts[seg_id]
        else:
            seg_id = torch.empty(0, dtype=torch.long, device=dev)
            pos_in_seg = seg_id

        c_ids = self.canon[seq]
        c_hashes = _prefix_hashes(c_ids, CANON_ORDERS, pos_in_seg)
        e_hashes = _prefix_hashes(seq, RAW_EXACT_ORDERS, pos_in_seg)
        g_hashes = _gapped_canon_hashes(c_ids, pos_in_seg)

        # Pre-shift `prev_*` by 1 so candidate `j` (`emit[j]`) directly indexes the prefix ending at `j - 1`
        c_prev = [F.pad(hx[:-1], (1, 0)) if T > 0 else hx for hx in c_hashes]
        e_prev = [F.pad(hx[:-1], (1, 0)) if T > 0 else hx for hx in e_hashes]
        g_prev = tuple(F.pad(gx[:-1], (1, 0)) if T > 0 else gx for gx in g_hashes)
        emit_seq = self.emissions[:, seq]
        return {
            "doc_start": doc_start,
            "seg_id": seg_id,
            "pos_in_seg": pos_in_seg,
            "c_hashes": c_hashes,
            "c_prev": c_prev,
            "e_hashes": e_hashes,
            "e_prev": e_prev,
            "g_hashes": g_hashes,
            "g_prev": g_prev,
            "emit_seq": emit_seq,
        }

    def prepare(
        self,
        seq: torch.Tensor,
        h_fin: torch.Tensor,
        h_mid: torch.Tensor | None = None,
        eos_id: int = -1,
        seq_cache: dict | None = None,
        h_cat: torch.Tensor | None = None,
    ) -> dict:
        T = int(seq.numel())
        if seq_cache is None:
            seq_cache = self.precompute_seq(seq, eos_id=eos_id)
        if h_cat is None:
            h_cat = self._fuse_states(h_fin, h_mid)

        w_dt = self.key.weight.dtype
        hc_w = h_cat.to(w_dt)
        k_cur = self.key(hc_w).float()
        vk_cur = self.valkey(hc_w).float()
        if T > 0:
            prev_k = F.pad(k_cur[:-1], (0, 0, 1, 0))
            prev_k = torch.where(seq_cache["doc_start"][:, None], torch.zeros_like(prev_k), prev_k)
        else:
            prev_k = k_cur
        # Pure FP32 normalized keys guarantee bit-exact prefix invariance (`causal_max_diff == 0.0`)
        keys = F.normalize(vk_cur + prev_k, dim=-1)
        return {
            "keys": keys,
            "h_cat": h_cat,
            "seq_cache": seq_cache,
        }

    def forward(
        self,
        seq: torch.Tensor,
        h_fin: torch.Tensor,
        pos: torch.Tensor,
        lm_logits: torch.Tensor,
        state: dict | None = None,
        target: torch.Tensor | None = None,
    ):
        T = int(seq.numel())
        lm_lp = F.log_softmax(lm_logits.float(), dim=-1)
        if T < 1 or pos.numel() == 0:
            if target is not None:
                z0 = lm_lp.new_zeros((pos.numel(),))
                return z0, z0
            return lm_lp
        if state is None:
            state = self.prepare(seq, h_fin)

        keys = state["keys"]
        h_cat = state["h_cat"]
        sc = state["seq_cache"]
        seg_id = sc["seg_id"]
        pos_in_seg = sc["pos_in_seg"]
        emit_seq = sc["emit_seq"]

        B_q = int(pos.numel())
        w_dt = self.query.weight.dtype
        hq = h_cat.index_select(0, pos)
        hq_w = hq.to(w_dt)
        u_hid = F.silu(self.controls[0](hq_w)).float()
        f = self.controls[-1](u_hid.to(w_dt)).float()

        qp = F.normalize(self.query(hq_w).float(), dim=-1)
        n_c = len(CANON_ORDERS)
        n_e = len(RAW_EXACT_ORDERS)
        idx_rec = n_c + n_e + N_GAPPED          # 14
        idx_temp = idx_rec + 1                  # 15
        idx_ch0 = idx_temp + 1                  # 16

        temp = 14.0 + 8.0 * f[:, idx_temp : idx_temp + 1].tanh()
        s = (qp @ keys.t()) * temp

        j = torch.arange(T, device=seq.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = seg_id.index_select(0, pos)[:, None] == seg_id[None, :]
        valid_mask = (lag >= 0) & same_doc
        has_valid = valid_mask.any(dim=-1, keepdim=True)

        pos_seg_q = pos_in_seg.index_select(0, pos)[:, None]
        pos_seg_j = pos_in_seg[None, :]

        # 1. 7 canonical prefix orders
        for r, (n, hx, prev_hx) in enumerate(zip(CANON_ORDERS, sc["c_hashes"], sc["c_prev"])):
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (pos_seg_j >= n) & (pos_seg_q >= n - 1) & same_doc
            s = s + f[:, r : r + 1] * same

        # 2. 3 exact case/indent raw-token prefix orders
        for r, (n, hx, prev_hx) in enumerate(zip(RAW_EXACT_ORDERS, sc["e_hashes"], sc["e_prev"])):
            c_idx = n_c + r
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (pos_seg_j >= n) & (pos_seg_q >= n - 1) & same_doc
            s = s + f[:, c_idx : c_idx + 1] * same

        # 3. 4 O(T) 1-edit gapped canonical alignments (`sub1`, `sub2`, `ins1`, `del1`)
        g_sub1, g_sub2, g_3p1, s_3gram = sc["g_hashes"]
        p_sub1, p_sub2, p_3p1, p_3gram = sc["g_prev"]
        g0 = n_c + n_e
        m_sub1 = (g_sub1.index_select(0, pos)[:, None] == p_sub1[None, :]) & (pos_seg_q >= 3) & (pos_seg_j >= 4) & same_doc
        s = s + f[:, g0 : g0 + 1] * m_sub1
        m_sub2 = (g_sub2.index_select(0, pos)[:, None] == p_sub2[None, :]) & (pos_seg_q >= 4) & (pos_seg_j >= 5) & same_doc
        s = s + f[:, g0 + 1 : g0 + 2] * m_sub2
        m_ins1 = (g_3p1.index_select(0, pos)[:, None] == p_3gram[None, :]) & (pos_seg_q >= 3) & (pos_seg_j >= 3) & same_doc
        s = s + f[:, g0 + 2 : g0 + 3] * m_ins1
        m_del1 = (s_3gram.index_select(0, pos)[:, None] == p_3p1[None, :]) & (pos_seg_q >= 2) & (pos_seg_j >= 4) & same_doc
        s = s + f[:, g0 + 3 : g0 + 4] * m_del1

        # 4. Log-lag recency decay
        s = s - F.softplus(f[:, idx_rec : idx_rec + 1]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        # 5. Trunk LM uncertainty features + per-channel PoE attention (`sim = s + sigmoid(f_ch) * lm_emit`)
        top2 = torch.topk(lm_lp, k=min(2, lm_lp.shape[-1]), dim=-1).values
        lm_top = top2[:, :1].clamp(min=-16.0)
        lm_gap = (top2[:, :1] - top2[:, -1:]).clamp(0.0, 16.0)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(dim=1, keepdim=True)

        features = [u_hid, lm_top, lm_gap, lm_ent]
        experts = []

        for ch in range(self.n_channels):
            emit = emit_seq[ch]
            lm_emit = lm_lp[:, emit]
            sim = s + torch.sigmoid(f[:, idx_ch0 + ch : idx_ch0 + ch + 1]) * lm_emit
            sim = sim.masked_fill(~valid_mask, -1e9)
            w = sim.softmax(dim=-1)
            w = torch.where(has_valid, w, torch.zeros_like(w))

            peak = sim.amax(dim=1, keepdim=True)
            conc = torch.where(has_valid, peak - sim.logsumexp(dim=1, keepdim=True), torch.zeros_like(peak))
            exp_lm = (w * lm_emit).sum(dim=1, keepdim=True).clamp(min=-20.0) * 0.1
            if ch == 0:
                features.append(peak.clamp(-10.0, 40.0) * 0.05 * has_valid.float())
            features.append(conc)
            features.append(exp_lm)

            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(B_q, T), w)
            else:
                votes = (w * (target[:, None] == emit[None, :])).sum(dim=1)
            experts.append(votes)

        mix_in = torch.cat(features, dim=1).to(w_dt)
        gates = self.mix(mix_in).float().softmax(dim=1)

        if target is None:
            c_prob = sum(gates[:, ch + 1 : ch + 2] * votes for ch, votes in enumerate(experts))
            out = torch.logaddexp(
                lm_lp + gates[:, :1].clamp_min(1e-15).log(),
                c_prob.clamp_min(1e-38).log(),
            )
            return torch.where(has_valid, out, lm_lp)

        base_lp = lm_lp.gather(1, target[:, None])[:, 0]
        p_mix = gates[:, 0] * base_lp.exp() + sum(gates[:, ch + 1] * v for ch, v in enumerate(experts))
        has_v1 = has_valid.squeeze(-1)
        ptr_nll = torch.where(has_v1, -p_mix.clamp_min(1e-36).log(), -base_lp)
        return ptr_nll, -base_lp


SessionPointer = MLMVPointer
