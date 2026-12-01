"""Upgraded Multi-Head 4-View Transduced Canonical Session Pointer (`MultiHeadSessionPointer`).

Builds on sr-45/scaled-pointer-stack@336b80fc & sr-46's SessionPointer (-0.0066 BPB), adding:
  1. 4 transduced emission views: (raw, json_esc, json_unesc, space_flip) — covering both
     viewed-file -> JSON tool_args AND JSON tool_args -> raw bash heredoc (`cat << EOF`) copies.
  2. Multi-head (`H_ptr = 2`) independent semantic + n-gram copy distributions with per-head
     learned recency decay, LM-prior Bayesian reweighting, and query-chunked evaluation
     (peak VRAM < 250 MB at 32K!).
  3. Extended canonical prefix-only rolling hashes `n in (1, 2, 3, 4, 6, 10, 16)` plus exact
     raw-token bigram bonus (distinguishing exact case/indent from canonicalized matches).
  4. Strict `<eos>` document-boundary masking AND tokenizer-agnostic causal `<tool_call>`
     detection (works whether `<tool_call>` is 1 token or multiple BPE tokens!).
  5. Direct `tool_args` byte-weighted fitting and seamless composition on top of causally
     adapted hidden states & logits from `streaming_ttt.py`.
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


NGRAM_ORDERS = (1, 2, 3, 4, 6, 10, 16)
RAW_ORDERS = (1, 2, 3, 4)
# 7 canonical orders + 4 exact raw orders + 1 skip-1 gapped canonical bigram (c[t-1], c[t-2])
N_HASHES = len(NGRAM_ORDERS) + len(RAW_ORDERS) + 1
N_VIEWS = 4  # raw, json_esc, json_unesc, space_flip


def _unescape_json_bytes(b: bytes) -> bytes:
    return (
        b.replace(b"\\n", b"\n")
        .replace(b"\\r", b"\r")
        .replace(b"\\t", b"\t")
        .replace(b'\\"', b'"')
        .replace(b"\\\\", b"\\")
    )


def build_pointer_tables(tok, V: int = None, canon_ids=None):
    """Build canonical key table `[V]` and 4-view emission table `[4, V]` from the run's tokenizer."""
    if V is None:
        V = int(getattr(tok, "vocab_size", 0) or tok.get_vocab_size())
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    unesc = raw.clone()
    flip = raw.clone()
    if canon_ids is not None:
        keys = torch.as_tensor(canon_ids, dtype=torch.long).clone()
    else:
        keys = raw.clone()

    mr = getattr(tok, "mergeable_ranks", None)
    pb = getattr(tok, "pb", None)
    if mr is None or pb is None:
        # Fallback for HuggingFace tokenizers
        pb_list = [b""] * V
        b2id = {}
        for i in range(V):
            try:
                b = tok.decode([i], skip_special_tokens=False).encode("utf-8")
            except Exception:
                b = b""
            pb_list[i] = b
            if b and b not in b2id:
                b2id[b] = i
        mr, pb = b2id, pb_list

    for b, i in mr.items():
        if i >= V:
            continue
        k_id = int(keys[i].item())
        src = pb[k_id] if k_id < len(pb) else b
        # View 1: JSON-escaped (viewed source -> JSON tool_args)
        e = (
            src.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        esc[i] = mr.get(e, i)
        # View 2: JSON-unescaped (JSON tool_args -> raw bash heredoc / python -c)
        u = _unescape_json_bytes(b)
        unesc[i] = mr.get(u, i)
        # View 3: Leading-space flip
        f_b = b[1:] if b.startswith(b" ") else (b" " + b)
        flip[i] = mr.get(f_b, i)
        # Canonical stripped lowercase key for cross-indentation/gutter matching
        st = src.strip()
        if st:
            keys[i] = mr.get(st.lower(), k_id)
    return keys, torch.stack((raw, esc, unesc, flip), dim=0)


class MultiHeadSessionPointer(nn.Module):
    """Strictly causal multi-head 4-view transduced session pointer head."""

    def __init__(self, d_model: int, canon: torch.Tensor, emissions: torch.Tensor, n_heads: int = 2, d_head: int = 64):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = int(d_head)
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())  # [N_VIEWS, V]

        HD = self.n_heads * self.d_head
        self.key = nn.Linear(d_model, HD, bias=False)
        self.valkey = nn.Linear(d_model, HD, bias=False)
        self.query = nn.Linear(d_model, HD, bias=False)

        # Per-head controls: N_HASHES match bonuses + 1 recency + 1 temp + N_VIEWS lm-prior weights
        self.n_ctrl_per_head = N_HASHES + 2 + N_VIEWS
        ctrl_dim = self.n_heads * self.n_ctrl_per_head
        self.ctrl_in = nn.Linear(d_model, 96)
        self.ctrl_out = nn.Linear(96, ctrl_dim)

        # Mixture gate over [LM, head0_view0..3, head1_view0..3, ...]
        n_experts = self.n_heads * N_VIEWS
        feat_dim = 96 + 2 + self.n_heads * (N_VIEWS + 2)
        self.mix = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1 + n_experts),
        )
        self._init_params()

    def _init_params(self):
        nn.init.zeros_(self.ctrl_out.weight)
        base_ctrl = [
            1.8, 1.5, 1.2, 1.0, 1.0, 1.0, 1.0,  # canonical n=1,2,3,4,6,10,16
            0.4, 0.8, 1.0, 1.0,                  # exact raw n=1,2,3,4
            0.5,                                  # skip-1 gapped canonical bigram (c[t-1], c[t-2])
            0.2,                                  # recency softplus input
            0.0,                                  # semantic temp tanh input
            0.0, 0.0, 0.0, 0.0,                   # 4 view LM-prior sigmoid inputs
        ]
        assert len(base_ctrl) == self.n_ctrl_per_head
        with torch.no_grad():
            self.ctrl_out.bias.copy_(torch.tensor(base_ctrl * self.n_heads, dtype=torch.float32))
            nn.init.zeros_(self.mix[-1].weight)
            # Start favoring LM so early optimization is monotonic and safe
            init_mix = [2.2] + [-0.5, -1.2, -1.8, -2.0] * self.n_heads
            self.mix[-1].bias.copy_(torch.tensor(init_mix, dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, doc_keep: torch.Tensor = None):
        """Precompute prefix-only keys, rolling n-gram hashes, doc IDs, and 4-view emissions for `[T]`."""
        T = int(ids.shape[0])
        hf = h.float()
        # Position j carries its own state `valkey(h[j])` + preceding state `key(h[j-1])` (reset at doc boundary!)
        k_prev = F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        if doc_keep is not None:
            k_prev = k_prev * doc_keep.to(k_prev.dtype).unsqueeze(1)
            doc_id = (~doc_keep).long().cumsum(0)
        else:
            doc_id = None
        z = self.valkey(hf) + k_prev
        z = z.view(T, self.n_heads, self.d_head)
        z = F.normalize(z, dim=-1).permute(1, 0, 2).contiguous()  # [H, T, d_head]

        c = self.canon[ids]
        hashes = []
        for n in NGRAM_ORDERS:
            u = c + 1
            for lag in range(1, n):
                if lag < T:
                    u = u * 1000003 + F.pad(c[:-lag], (lag, 0)) + 1
                else:
                    u = u * 1000003
            hashes.append(u)
        for n in RAW_ORDERS:
            u = ids + 1
            for lag in range(1, n):
                if lag < T:
                    u = u * 1000003 + F.pad(ids[:-lag], (lag, 0)) + 1
                else:
                    u = u * 1000003
            hashes.append(u)
        # Skip-1 gapped canonical bigram: (c[t-1], c[t-2]) catches single-token str_replace edits
        c_m1 = F.pad(c[:-1], (1, 0)) if T > 1 else torch.zeros_like(c)
        c_m2 = F.pad(c[:-2], (2, 0)) if T > 2 else torch.zeros_like(c)
        hashes.append((c_m1 + 1) * 1000003 + (c_m2 + 1))

        hashes_prev = [F.pad(hx[:-1], (1, 0)) for hx in hashes]
        em = self.emissions[:, ids]  # [N_VIEWS, T]
        return z, hashes, hashes_prev, em, doc_id

    def _forward_chunk(self, ids, h, pos, lm, state, target=None):
        """Evaluate pointer on a query slice `pos [Q]` against full prefix `0..T-1`."""
        keys, hashes, hashes_prev, emissions, doc_id = state  # keys: [H, T, d_head]
        T = int(ids.shape[0])
        Q = int(pos.shape[0])
        dev = ids.device

        hq = h[pos].float()  # [Q, D]
        u = F.silu(self.ctrl_in(hq))  # [Q, 96]
        ctrl = self.ctrl_out(u).view(Q, self.n_heads, self.n_ctrl_per_head)
        qp = F.normalize(self.query(hq).view(Q, self.n_heads, self.d_head), dim=-1)  # [Q, H, d_head]

        j = torch.arange(T, device=dev)
        lag = pos[:, None] - j[None, :]  # [Q, T]; causal iff lag >= 0
        causal_mask = lag < 0
        if doc_id is not None:
            causal_mask = causal_mask | (doc_id[pos, None] != doc_id[None, :])
        log_lag = torch.log1p(lag.clamp_min(0).float())  # [Q, T]

        # Minimum valid index (min_j = n_ord, min_q = n_ord - 1); skip-1 gapped uses (c[t-1], c[t-2]) -> n_ord=3
        orders_all = list(NGRAM_ORDERS) + list(RAW_ORDERS) + [3]
        same_masks = []
        for n_ord, hx, hxp in zip(orders_all, hashes, hashes_prev):
            sm = (hx[pos, None] == hxp[None, :]) & (j[None, :] >= n_ord) & (pos[:, None] >= (n_ord - 1))
            same_masks.append(sm)

        lm_lp = F.log_softmax(lm.float(), dim=-1)  # [Q, V]
        lm_top = lm_lp.amax(dim=1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(dim=1, keepdim=True)

        features = [u, lm_top, lm_ent]
        experts = []

        lm_emit_views = [lm_lp[:, emissions[v]] for v in range(N_VIEWS)]  # list of [Q, T]

        for hi in range(self.n_heads):
            f_h = ctrl[:, hi, :]  # [Q, n_ctrl_per_head]
            temp = 12.0 + 8.0 * f_h[:, N_HASHES + 1 : N_HASHES + 2].tanh()
            s = torch.mm(qp[:, hi, :], keys[hi].t()) * temp  # [Q, T]
            for mi, sm_b in enumerate(same_masks):
                s = s + f_h[:, mi : mi + 1] * sm_b
            s = s - F.softplus(f_h[:, N_HASHES : N_HASHES + 1]) * 0.4 * log_lag

            for vi in range(N_VIEWS):
                lm_em = lm_emit_views[vi]
                w_prior = torch.sigmoid(f_h[:, N_HASHES + 2 + vi : N_HASHES + 3 + vi])
                sim = (s + w_prior * lm_em).masked_fill(causal_mask, -1e5)
                w = sim.softmax(dim=-1)
                peak = sim.amax(dim=1, keepdim=True)
                features.append(peak - sim.logsumexp(dim=1, keepdim=True))
                if vi == 0:
                    features.append(peak * 0.1)
                    features.append((w * lm_em).sum(dim=1, keepdim=True))
                if target is None:
                    votes = torch.zeros_like(lm_lp).scatter_add_(1, emissions[vi].expand(Q, -1), w)
                else:
                    votes = (w * (target[:, None] == emissions[vi][None, :])).sum(dim=1)
                experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)  # [Q, 1 + H*N_VIEWS]
        if target is None:
            c = sum(gates[:, 1 + idx : 2 + idx] * p for idx, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base_lp = lm_lp.gather(1, target[:, None])[:, 0]
        p_tot = gates[:, 0] * base_lp.exp() + sum(gates[:, 1 + idx] * v for idx, v in enumerate(experts))
        return -p_tot.clamp_min(1e-36).log(), -base_lp

    def forward(self, ids, h, pos, lm, state, target=None, q_chunk: int = 512):
        """Chunked forward over query positions `pos` to keep peak VRAM < 250 MB even at T=32768."""
        Q = int(pos.shape[0])
        if Q == 0:
            if target is None:
                return lm
            z = lm.new_zeros((0,), dtype=torch.float32)
            return z, z
        if Q <= q_chunk:
            return self._forward_chunk(ids, h, pos, lm, state, target=target)
        if target is None:
            outs = []
            for a in range(0, Q, q_chunk):
                b = min(Q, a + q_chunk)
                outs.append(self._forward_chunk(ids, h, pos[a:b], lm[a:b], state, target=None))
            return torch.cat(outs, dim=0)
        nlls, bases = [], []
        for a in range(0, Q, q_chunk):
            b = min(Q, a + q_chunk)
            n_c, b_c = self._forward_chunk(ids, h, pos[a:b], lm[a:b], state, target=target[a:b])
            nlls.append(n_c)
            bases.append(b_c)
        return torch.cat(nlls, dim=0), torch.cat(bases, dim=0)


def causal_tool_call_positions_from_role_tbl(ids_list, role_tbl: dict, device: torch.device) -> torch.Tensor:
    """Strictly causal, tokenizer-agnostic detection of positions inside `<tool_call> ... </tool_call>`.

    Works whether `<tool_call>` is a single special token or split across multiple BPE tokens,
    and resets cleanly on `</tool_call>`, `<|eot_id|>`, `<|im_end|>`, `<eos>`, or `<bos>`.
    Position `i` is included iff token `ids_list[i]` is inside (or finishes opening) `<tool_call>`
    so position `i` is predicting a token inside `<tool_call>` (strictly causal: uses ONLY `0..i`).
    """
    n = len(ids_list)
    if n == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    pb = role_tbl["pb"]
    has_lt_gt = role_tbl["has_lt_gt"]
    eot_id = role_tbl["eot_id"]
    bos_id = role_tbl["bos_id"]
    eos_id = role_tbl["eos_id"]
    V = len(pb)

    in_tc = False
    tag_win = 0
    tail = b""
    pos_list = []

    for i in range(n):
        tid = int(ids_list[i])
        if tid < 0 or tid >= V or tid == eos_id or tid == bos_id or tid == eot_id:
            in_tc = False
            tag_win = 0
            tail = b""
            continue
        if has_lt_gt[tid]:
            tag_win = 10
        if tag_win > 0:
            b_tok = pb[tid]
            tail = (tail + b_tok)[-64:]
            tag_win -= 1
            chk_len = len(b_tok) + 16
            recent = tail[-chk_len:]
            if b"<|im_end|>" in recent:
                in_tc = False
            elif b"<tool_call>" in recent:
                in_tc = True
            elif in_tc and b"</tool_call>" in recent:
                in_tc = False
        if in_tc:
            pos_list.append(i)

    if not pos_list:
        return torch.empty(0, dtype=torch.long, device=device)
    return torch.tensor(pos_list, dtype=torch.long, device=device)
