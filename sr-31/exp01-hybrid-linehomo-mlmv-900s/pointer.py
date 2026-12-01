"""Multi-Layer Multi-View Gapped-Suffix Pointer (`MLMVPointer`) over causal session prefixes.

Combines:
  1. Two-depth normalized semantic retrieval (`h_mid` after global 32K layer `L//2 - 1` and `h_fin` after final norm)
     plus kNN-LM / induction-head prefix-context retrieval (`h_fin[pos]` vs `h_fin[j - 1]`).
  2. Seven exact canonical suffix orders `(1, 2, 3, 4, 6, 10, 16)` computed with strictly causal left-padded rolling hashes
     (zero `torch.roll` tail wrap-around and strict `<eos>` document isolation).
  3. Four `O(T)` 1-edit gapped canonical suffix alignments (`sub1`, `sub2`, `ins1`, `del1`) for edited/re-indented copies.
  4. Five total-function surface emissions (`raw`, `to_json1`, `to_json2`, `unesc1`, `indent_shift`) mixed on the exact
     probability simplex via linear-expectation feature pooling + LM-uncertainty-conditioned 2-layer SiLU gating.
"""
import json
import re
import torch
import torch.nn as nn
import torch.nn.functional as F

EXACT_ORDERS = (1, 2, 3, 4, 6, 10, 16)
MAX_SPAN = 16
N_EMISSIONS = 5
N_PAIR_FEATS = 4 + len(EXACT_ORDERS) + 4  # (sim_fin, sim_mid, sim_ctx, recency) + 7 exact + 4 gapped = 15

_GUTTER_BYTES_RE = re.compile(rb"^(?:\r\n|[\r\n]) *[0-9]{1,6}\t$")


def _json_escape_once(b: bytes) -> bytes | None:
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return json.dumps(s, ensure_ascii=False)[1:-1].encode("utf-8")


def _json_unescape_once(b: bytes) -> bytes | None:
    try:
        s = b.decode("utf-8")
        u = json.loads('"' + s + '"')
        if isinstance(u, str):
            return u.encode("utf-8")
    except Exception:
        return None
    return None


def tables(tok, canon_lut):
    """Builds `(canon [V], emissions [5, V])` lookup tensors strictly from fitted `CopyTikTok` vocabulary."""
    V = int(tok.vocab_size)
    canon = torch.as_tensor(canon_lut, dtype=torch.long)
    specials = set(tok.special_tokens.values())
    mr = tok.mergeable_ranks

    raw = list(range(V))
    to_json1 = list(range(V))
    to_json2 = list(range(V))
    unesc1 = list(range(V))
    indent_shift = list(range(V))

    nl_id = mr.get(b"\n", -1)
    esc1_nl_id = mr.get(b"\\n", -1)
    esc2_nl_id = mr.get(b"\\\\n", -1)

    for i, piece in enumerate(tok.pb):
        if i >= V or i in specials or not piece:
            continue

        # 1. `cat -n` newline+gutter token (`\n    43\t`) -> `\n` (unesc1), `\\n` (to_json1), `\\\\n` (to_json2)
        if _GUTTER_BYTES_RE.match(piece) is not None:
            if 0 <= esc1_nl_id < V and esc1_nl_id not in specials:
                to_json1[i] = int(esc1_nl_id)
                to_json2[i] = int(esc2_nl_id) if (0 <= esc2_nl_id < V and esc2_nl_id not in specials) else int(esc1_nl_id)
            if 0 <= nl_id < V and nl_id not in specials:
                unesc1[i] = int(nl_id)
            continue

        # 2. General RFC-8259 1-step & 2-step escaping
        e1 = _json_escape_once(piece)
        if e1 is not None and e1 != piece:
            j1 = mr.get(e1, -1)
            if 0 <= j1 < V and j1 not in specials:
                to_json1[i] = int(j1)
                to_json2[i] = int(j1)
            e2 = _json_escape_once(e1)
            if e2 is not None and e2 != e1:
                j2 = mr.get(e2, -1)
                if 0 <= j2 < V and j2 not in specials:
                    to_json2[i] = int(j2)

        # 3. 1-step JSON unescaping (`\\n -> \n`, `\" -> "`, `\\\\n -> \\n`)
        u1 = _json_unescape_once(piece)
        if u1 is not None and u1 != piece:
            ju = mr.get(u1, -1)
            if 0 <= ju < V and ju not in specials:
                unesc1[i] = int(ju)

        # 4. Indentation shift (`N spaces -> (N+4) spaces` or `(N-4) spaces`, `\t <-> 4 spaces`)
        if piece == b"\t":
            sp4 = mr.get(b"    ", -1)
            if 0 <= sp4 < V and sp4 not in specials:
                indent_shift[i] = int(sp4)
        elif piece == b"    ":
            sp8 = mr.get(b"        ", -1)
            if 0 <= sp8 < V and sp8 not in specials:
                indent_shift[i] = int(sp8)
        elif len(piece) >= 2 and piece == b" " * len(piece):
            cand = mr.get(b" " * (len(piece) + 4), -1)
            if not (0 <= cand < V and cand not in specials) and len(piece) > 4:
                cand = mr.get(b" " * (len(piece) - 4), -1)
            if 0 <= cand < V and cand not in specials:
                indent_shift[i] = int(cand)

    em = torch.tensor([raw, to_json1, to_json2, unesc1, indent_shift], dtype=torch.long)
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


class MLMVPointer(nn.Module):
    """Multi-Layer Multi-View Gapped-Suffix Pointer (`SessionPointer` drop-in compatible)."""

    def __init__(self, hidden: int, canon: torch.Tensor, emissions: torch.Tensor, proj_dim: int = 48, ctx_dim: int = 32):
        super().__init__()
        self.hidden = int(hidden)
        self.proj_dim = int(proj_dim)
        self.ctx_dim = int(ctx_dim)

        self.q_fin = nn.Linear(hidden, proj_dim, bias=False)
        self.k_fin = nn.Linear(hidden, proj_dim, bias=False)
        self.q_mid = nn.Linear(hidden, proj_dim, bias=False)
        self.k_mid = nn.Linear(hidden, proj_dim, bias=False)
        self.q_ctx = nn.Linear(hidden, proj_dim, bias=False)
        self.k_ctx = nn.Linear(hidden, proj_dim, bias=False)
        self.ctx_proj = nn.Linear(hidden, ctx_dim, bias=False)

        # Initial retrieval logit weights: [sim_fin, sim_mid, sim_ctx, recency] + 7 exact orders + 4 gapped orders
        init_w = [
            4.5, 3.0, 3.0, -0.25,
            0.8, 1.8, 2.4, 2.2, 2.0, 1.8, 1.6,
            1.2, 1.2, 0.9, 0.9,
        ]
        assert len(init_w) == N_PAIR_FEATS
        self.score_w = nn.Parameter(torch.tensor(init_w, dtype=torch.float32))

        # Gate MLP takes: [expected_pair_feats (15), max_score_scaled (1), attn_top1 (1), lm_top1_lp (1), lm_gap (1), ctx_proj (32)]
        gate_in = N_PAIR_FEATS + 4 + ctx_dim
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in, 64),
            nn.SiLU(),
            nn.Linear(64, N_EMISSIONS),
        )
        nn.init.zeros_(self.gate_mlp[-1].weight)
        with torch.no_grad():
            self.gate_mlp[-1].bias.copy_(torch.tensor([0.0, -1.2, -2.6, -2.4, -2.8], dtype=torch.float32))

        self.total_head = nn.Sequential(
            nn.Linear(gate_in, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.total_head[-1].weight)
        nn.init.constant_(self.total_head[-1].bias, -2.5)

        self.register_buffer("canon", canon.long().clone())
        self.register_buffer("emissions", emissions.long().clone())

    def prepare(self, seq: torch.Tensor, h_fin: torch.Tensor, h_mid: torch.Tensor | None = None, eos_id: int = -1) -> dict:
        T = seq.numel()
        if h_mid is None:
            h_mid = h_fin
        D = h_fin.shape[-1]
        w_dt = self.q_fin.weight.dtype
        nf = F.rms_norm(h_fin.float(), (D,)).to(w_dt)
        nm = F.rms_norm(h_mid.float(), (D,)).to(w_dt)

        qf = F.normalize(self.q_fin(nf).float(), dim=-1)
        kf = F.normalize(self.k_fin(nf).float(), dim=-1)
        qm = F.normalize(self.q_mid(nm).float(), dim=-1)
        km = F.normalize(self.k_mid(nm).float(), dim=-1)
        qc = F.normalize(self.q_ctx(nf).float(), dim=-1)
        kc = F.normalize(self.k_ctx(nf).float(), dim=-1)
        ctx_h = self.ctx_proj(nf).float()

        # Document segmentation & strictly-causal left-padded canonical token stream (never wraps sequence tail!)
        if eos_id is not None and eos_id >= 0 and T > 1:
            starts = torch.zeros(T, dtype=torch.bool, device=seq.device)
            starts[0] = True
            starts[1:] = seq[:-1] == int(eos_id)
            has_multi_doc = bool(starts[1:].any().item())
        else:
            starts = None
            has_multi_doc = False

        if has_multi_doc:
            pos_starts = torch.nonzero(starts, as_tuple=False).reshape(-1)
            doc_id = torch.cumsum(starts.to(torch.int32), dim=0) - 1
            pos_in_doc = torch.arange(T, device=seq.device, dtype=torch.long) - pos_starts[doc_id.long()]
        else:
            doc_id = None
            pos_in_doc = torch.arange(T, device=seq.device, dtype=torch.long)

        x = self.canon[seq] + 2  # strictly >= 2; left-pad sentinel is 0
        x_pad = F.pad(x, (MAX_SPAN, 0), value=0)

        def x_at(d: int) -> torch.Tensor:
            return x_pad[MAX_SPAN - d : MAX_SPAN - d + T]

        # Exact canonical rolling hashes at orders (1, 2, 3, 4, 6, 10, 16)
        P1 = 1315423911
        P2 = 2654435761
        P3 = 11400714819323198485 & ((1 << 62) - 1)
        h_cur = torch.zeros(T, dtype=torch.int64, device=seq.device)
        exact_set = set(EXACT_ORDERS)
        exact_hashes = {}
        for k in range(1, MAX_SPAN + 1):
            h_cur = h_cur * P1 + x_at(k - 1) + 1
            if k in exact_set:
                exact_hashes[k] = h_cur
        hx_exact = [exact_hashes[k] for k in EXACT_ORDERS]

        # Four O(T) 1-edit gapped canonical suffix hashes
        x0, x1, x2, x3, x4 = x_at(0), x_at(1), x_at(2), x_at(3), x_at(4)
        g_sub1 = (x3 * P1 + x1) * P2 + x0                  # [t-3, *, t-1, t] (span 4)
        g_sub2 = ((x4 * P1 + x3) * P2 + x1) * P3 + x0      # [t-4, t-3, *, t-1, t] (span 5)
        g_3p1 = (x3 * P1 + x2) * P2 + x0                   # [t-3, t-2, *, t] (span 4)
        s_3gram = (x2 * P1 + x1) * P2 + x0                 # [t-2, t-1, t] (span 3)

        return {
            "qf": qf, "kf": kf,
            "qm": qm, "km": km,
            "qc": qc, "kc": kc,
            "ctx_h": ctx_h,
            "hx_exact": hx_exact,
            "g_sub1": g_sub1,
            "g_sub2": g_sub2,
            "g_3p1": g_3p1,
            "s_3gram": s_3gram,
            "doc_id": doc_id,
            "pos_in_doc": pos_in_doc,
        }

    def forward(self, seq: torch.Tensor, h_fin: torch.Tensor, pos: torch.Tensor, lm_logits: torch.Tensor, state: dict | None = None) -> torch.Tensor:
        T = seq.numel()
        lm_f = lm_logits.float()
        if T < 2 or pos.numel() == 0:
            return F.log_softmax(lm_f, dim=-1)
        if state is None:
            state = self.prepare(seq, h_fin)

        B_q = pos.numel()
        N_src = T - 1  # j_next in 1 .. T-1; prefix match ends at m = j_next - 1 in 0 .. T-2

        sim_fin = state["qf"][pos] @ state["kf"][1:].t()
        sim_mid = state["qm"][pos] @ state["km"][1:].t()
        sim_ctx = state["qc"][pos] @ state["kc"][:-1].t()

        j_next = torch.arange(1, T, device=seq.device)
        lag = pos[:, None] - j_next[None, :]
        valid_src = lag >= 0

        doc_id = state["doc_id"]
        if doc_id is not None:
            q_doc = doc_id[pos, None]
            valid_src = valid_src & (q_doc == doc_id[None, :-1]) & (q_doc == doc_id[None, 1:])

        rec = torch.log1p(lag.clamp_min(0).float()) * 0.1
        pos_in_doc = state["pos_in_doc"]
        q_pdoc = pos_in_doc[pos, None]
        s_pdoc = pos_in_doc[None, :-1]

        sw = self.score_w
        score = (
            sw[0] * sim_fin
            + sw[1] * sim_mid
            + sw[2] * sim_ctx
            + sw[3] * rec
        )

        # Accumulate exact & gapped suffix match indicators in-place without allocating [B_q, T-1, 15]
        match_masks = []
        hx_exact = state["hx_exact"]
        for r, k_ord in enumerate(EXACT_ORDERS):
            hk = hx_exact[r]
            mk = (hk[pos, None] == hk[None, :-1]) & (q_pdoc >= (k_ord - 1)) & (s_pdoc >= (k_ord - 1))
            mf = mk.float()
            score = score + sw[4 + r] * mf
            match_masks.append(mf)

        g_sub1 = state["g_sub1"]
        m_sub1 = ((g_sub1[pos, None] == g_sub1[None, :-1]) & (q_pdoc >= 3) & (s_pdoc >= 3)).float()
        score = score + sw[11] * m_sub1
        match_masks.append(m_sub1)

        g_sub2 = state["g_sub2"]
        m_sub2 = ((g_sub2[pos, None] == g_sub2[None, :-1]) & (q_pdoc >= 4) & (s_pdoc >= 4)).float()
        score = score + sw[12] * m_sub2
        match_masks.append(m_sub2)

        g_3p1 = state["g_3p1"]
        s_3gram = state["s_3gram"]
        m_ins1 = ((g_3p1[pos, None] == s_3gram[None, :-1]) & (q_pdoc >= 3) & (s_pdoc >= 2)).float()
        score = score + sw[13] * m_ins1
        match_masks.append(m_ins1)

        m_del1 = ((s_3gram[pos, None] == g_3p1[None, :-1]) & (q_pdoc >= 2) & (s_pdoc >= 3)).float()
        score = score + sw[14] * m_del1
        match_masks.append(m_del1)

        has_valid = valid_src.any(dim=-1, keepdim=True)
        score_masked = score.masked_fill(~valid_src, -1e9)
        attn = torch.softmax(score_masked, dim=-1)
        attn = torch.where(has_valid, attn, torch.zeros_like(attn))

        # Exact expected pair features under attention [B_q, 15]
        exp_feats = [
            (attn * sim_fin).sum(dim=-1),
            (attn * sim_mid).sum(dim=-1),
            (attn * sim_ctx).sum(dim=-1),
            (attn * rec).sum(dim=-1),
        ]
        for mf in match_masks:
            exp_feats.append((attn * mf).sum(dim=-1))
        exp_stack = torch.stack(exp_feats, dim=-1)  # [B_q, 15]

        max_sc = (score_masked.max(dim=-1, keepdim=True).values.clamp(-10.0, 40.0) * 0.05) * has_valid.float()
        attn_top1 = attn.max(dim=-1, keepdim=True).values

        lm_lp = F.log_softmax(lm_f, dim=-1)
        top2_lp = torch.topk(lm_lp, k=min(2, lm_lp.shape[-1]), dim=-1).values
        lm_top1 = (top2_lp[:, :1].clamp(min=-16.0)) * 0.25
        lm_gap = ((top2_lp[:, :1] - top2_lp[:, -1:]).clamp(0.0, 16.0)) * 0.25

        gate_in = torch.cat([exp_stack, max_sc, attn_top1, lm_top1, lm_gap, state["ctx_h"][pos]], dim=-1)
        view_w = torch.softmax(self.gate_mlp(gate_in), dim=-1)  # [B_q, 5]
        total_gate = torch.sigmoid(self.total_head(gate_in)) * has_valid.float()  # [B_q, 1]

        V = lm_lp.shape[-1]
        src_toks = seq[1:]
        ptr = lm_lp.new_zeros((B_q, V))
        for m in range(N_EMISSIONS):
            mass_m = lm_lp.new_zeros((B_q, V))
            idx_m = self.emissions[m, src_toks].expand(B_q, N_src)
            mass_m.scatter_add_(1, idx_m, attn)
            ptr = ptr + view_w[:, m : m + 1] * mass_m

        out = torch.logaddexp(
            torch.log((1.0 - total_gate).clamp_min(1e-7)) + lm_lp,
            torch.log(total_gate.clamp_min(1e-7)) + torch.log(ptr.clamp_min(1e-12)),
        )
        return torch.where(has_valid, out, lm_lp)


SessionPointer = MLMVPointer
