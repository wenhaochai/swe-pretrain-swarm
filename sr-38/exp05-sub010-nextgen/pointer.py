"""2-Head Dual-Depth 6-Channel 10-Order `<eos>`-Isolated Sparse-Query Causal `SessionPointer`.

Upgrades over exp04 `SessionPointer`:
  1. 2-head L2-normalized continuous cache (`n_heads=2, head_dim=64`) with independent per-head learned
     temperatures so one head can specialize in mid-layer lexical induction (`h_mid`) and the other in
     final-layer semantic/argument-slot matching (`h_final`) (building on `sr-40/exp03`, `-0.00404` holdout BPB).
  2. Dual-depth multi-member representation (`h = [rms(hf_0), rms(hm_0), ..., rms(hf_{K-1}), rms(hm_{K-1})]`)
     with per-chunk RMSNorm + `h_drop=0.15` during training.
  3. 6 transduction views: `(raw, esc_exact, esc_canon, flip, unesc, indent)` across 7 canonical orders
     `(1, 2, 3, 4, 6, 10, 16)` + 3 exact-case orders `(1, 2, 4)` with strict `<eos>` segment isolation
     in both `prepare()` and `call_positions()`.
  4. Chunked ownership-aware `apply_to_logits(..., inplace=True)` (`sr-45/owned-logits`) eliminating
     redundant `4 GiB` `(32K, 32K)` FP32 tensor copies during dev scoring.
"""
import re
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
EXACT_ORDERS = (1, 2, 4)
N_VIEWS = 6  # raw, esc_exact, esc_canon, flip, unesc, indent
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


def tables(tok, canon):
    """Build canonical key LUT and 6 emission views: `(raw, esc_exact, esc_canon, flip, unesc, indent)`."""
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc_exact = raw.clone()
    esc_canon = raw.clone()
    flip = raw.clone()
    unesc = raw.clone()
    indent = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    pb = tok.pb
    for b, i in mr.items():
        if i >= V:
            continue
        esc_exact[i] = mr.get(_json_escape_bytes(b), i)
        c_id = int(keys[i])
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
            keys[i] = mr.get(st.lower(), c_id)
    return keys, torch.stack((raw, esc_exact, esc_canon, flip, unesc, indent), dim=0)


def _prefix_hashes(seq_ids: torch.Tensor, orders, pos_in_seg: torch.Tensor):
    """Strictly causal intra-segment rolling polynomial hashes (`0` wraparound, `0` cross-doc bleed)."""
    L = int(seq_ids.numel())
    c = seq_ids.to(torch.int64)
    out = []
    for n in orders:
        u = c + 1
        for lag in range(1, n):
            if lag < L:
                prev = F.pad(c[:-lag], (lag, 0))
                same_seg = pos_in_seg >= lag
                u = u * 1000003 + torch.where(same_seg, prev + 1, torch.zeros_like(u))
            else:
                u = u * 1000003
        out.append(u)
    return out


class SessionPointer(nn.Module):
    def __init__(
        self,
        d: int,
        canon: torch.Tensor,
        emissions: torch.Tensor,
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
        n_views = int(emissions.shape[0])
        n_ng = len(CANON_ORDERS) + len(EXACT_ORDERS)
        self.n_views = n_views
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))
        self.key = nn.Linear(self.d, hd_tot, bias=False)
        self.valkey = nn.Linear(self.d, hd_tot, bias=False)
        self.query = nn.Linear(self.d, hd_tot, bias=False)
        # Controls: 7 canon + 3 exact ngram boosts + 1 recency + n_heads semantic temps + n_views LM-prior couplings
        n_ctrl = n_ng + 1 + self.n_heads + n_views
        self.controls = nn.Sequential(nn.Linear(self.d, 64), nn.SiLU(), nn.Linear(64, n_ctrl))
        # Mix features: 64(u) + 2(lm_top, lm_ent) + 3*n_views(peak_log, modal_log, agree) + 2(peak0, w*lm0)
        self.mix = nn.Sequential(nn.Linear(64 + 4 + 3 * n_views, 48), nn.SiLU(), nn.Linear(48, 1 + n_views))
        nn.init.zeros_(self.controls[-1].weight)
        ctrl_bias = (
            [1.8, 1.4, 1.0, 1.0, 1.0, 1.0, 1.2]   # 7 canonical prefix orders
            + [0.5, 0.5, 0.6]                      # 3 exact-case prefix orders
            + [0.2]                                # recency slope
            + [0.0] * self.n_heads                 # per-head semantic cosine temps
            + [0.0] * n_views                      # per-view LM-prior couplings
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
        pos_in_seg = torch.arange(T, dtype=torch.long, device=dev) - pos_starts[seg_id] if T > 0 else seg_id

        k_raw = self.key(hn)
        prev_k = F.pad(k_raw[:-1], (0, 0, 1, 0)) if T > 0 else k_raw
        if T > 0:
            prev_k = torch.where(doc_start[:, None], torch.zeros_like(prev_k), prev_k)
        z = (self.valkey(hn) + prev_k).view(T, self.n_heads, self.head_dim)
        z = F.normalize(z, dim=-1)

        c_hashes = _prefix_hashes(self.canon[ids], CANON_ORDERS, pos_in_seg)
        e_hashes = _prefix_hashes(ids, EXACT_ORDERS, pos_in_seg)
        return z, hn, c_hashes, e_hashes, self.emissions[:, ids], seg_id, pos_in_seg

    def forward(self, ids, h, pos, lm, state, target=None):
        keys, hn, c_hashes, e_hashes, emissions, seg_id, pos_in_seg = state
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
        pos_seg_q = pos_in_seg.index_select(0, pos)[:, None]
        pos_seg_j = pos_in_seg[None, :]

        for i, (n, hx) in enumerate(zip(CANON_ORDERS, c_hashes)):
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (pos_seg_j >= n) & (pos_seg_q >= n - 1) & same_doc
            s = s + f[:, i : i + 1] * same
        for i, (n, hx) in enumerate(zip(EXACT_ORDERS, e_hashes)):
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (pos_seg_j >= n) & (pos_seg_q >= n - 1) & same_doc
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
            sim = sim.masked_fill(~valid_mask, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            peak_log = peak - sim.logsumexp(1, keepdim=True)
            # Token-level multi-occurrence emission agreement (zero extra inference cost!)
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
    """Strictly causal, `<eos>`-isolated post-stack temperature / Bayesian fixed-share confidence mixer
    (Herbster & Warmuth 1998; `sr-45` `#0632df6`; `sr-54` `#3f06546`). Operates only on `<tool_call>`
    positions with zero extra trunk forward passes and exact `0.0` causality & `<eos>` bleed.
    """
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
    valid_next = (pos_cpu + 1) < T
    next_ids = ids.index_select(0, (pos + 1).clamp_max(T - 1))

    # Pass 1: gather scalar log-likelihoods ll[Q, E] for observed next tokens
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

    # Strictly causal sequential Bayesian fixed-share posterior (updated strictly AFTER scoring q)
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

    # Pass 2: chunked exact log-space mixture written back in-place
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

