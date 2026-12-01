"""Multi-Scale Dual-Depth SessionPointer (`MultiScaleSessionPointer`):
Sparse-query intra-document copy head conditioned on both U-Net midpoint lexical states (`h_mid`)
and final predictive states (`h_final`), combining:
  - 7 canonicalized prefix orders (1, 2, 3, 4, 6, 10, 16) + 3 exact-case/indent prefix orders (1, 2, 4)
  - 5 deterministic transduction channels (`raw`, `esc_exact`, `esc_canon`, `unesc`, `flip`)
  - Strict document-boundary isolation (`eos_id`) & exact prefix causality (`max_diff == 0.0`).
Adapted from sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s@31f35179 for stacked OOF + TTT + RenderCopy.
"""
import re
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
EXACT_ORDERS = (1, 2, 4)
_GUT_RE = re.compile(rb"^\n? {0,8}[0-9]{1,7}\t$")


def _json_escape_bytes(src: bytes) -> bytes:
    return (
        src.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


_UNESC = dict(zip(b'\\"nrt', b'\\"\n\r\t'))


def _json_unescape_bytes(src: bytes) -> bytes:
    """Single-pass JSON escape decoder (fixes chained-replace double-backslash bug, cf. sr-46@2b6302a)."""
    if b"\\" not in src:
        return src
    out = bytearray()
    i = 0
    n = len(src)
    while i < n:
        b = src[i]
        if b == 92 and i + 1 < n:
            c = src[i + 1]
            if c in _UNESC:
                out.append(_UNESC[c])
                i += 2
                continue
        out.append(b)
        i += 1
    return bytes(out)


def tables(tok, canon=None):
    V = int(getattr(tok, "vocab_size", 0) or tok.get_vocab_size())
    raw = torch.arange(V, dtype=torch.long)
    esc_exact = raw.clone()
    esc_canon = raw.clone()
    unesc = raw.clone()
    flip = raw.clone()
    if canon is not None:
        keys = torch.as_tensor(canon, dtype=torch.long).clone()
    else:
        keys = raw.clone()

    mr = getattr(tok, "mergeable_ranks", None)
    pb = getattr(tok, "pb", None)
    if mr is not None and pb is not None:
        for b, i in mr.items():
            e_raw = _json_escape_bytes(b)
            esc_exact[i] = mr.get(e_raw, i)

            c_id = int(keys[i]) if i < len(keys) else i
            src_c = pb[c_id] if 0 <= c_id < len(pb) else b
            if _GUT_RE.match(b):
                src_c = b"\n"
            e_can = _json_escape_bytes(src_c)
            esc_canon[i] = mr.get(e_can, esc_exact[i].item())

            u_raw = _json_unescape_bytes(b)
            unesc[i] = mr.get(u_raw, i)

            fl = b[1:] if b.startswith(b" ") else (b" " + b)
            flip[i] = mr.get(fl, i)

            if src_c.strip():
                keys[i] = mr.get(src_c.strip().lower(), c_id)

    emissions = torch.stack((raw, esc_exact, esc_canon, unesc, flip), dim=0)
    return keys, emissions


def _prefix_hashes(seq_ids: torch.Tensor, orders, pos_in_seg: torch.Tensor):
    """Strictly causal intra-segment rolling polynomial hashes (`0` wraparound, `0` cross-doc bleed)."""
    T = int(seq_ids.numel())
    c = seq_ids.to(torch.int64)
    out = []
    for n in orders:
        u = c + 1
        for lag in range(1, n):
            if lag < T:
                prev = F.pad(c[:-lag], (lag, 0))
                same_seg = pos_in_seg >= lag
                u = u * 1000003 + torch.where(same_seg, prev + 1, torch.zeros_like(u))
            else:
                u = u * 1000003
        out.append(u)
    return out


class MultiScaleSessionPointer(nn.Module):
    N_CHANNELS = 5

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, d_ptr: int = 96):
        super().__init__()
        self.d = int(d)
        self.d_ptr = int(d_ptr)
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))

        in_dim = 2 * self.d
        self.key = nn.Linear(in_dim, d_ptr, bias=False)
        self.valkey = nn.Linear(in_dim, d_ptr, bias=False)
        self.query = nn.Linear(in_dim, d_ptr, bias=False)

        n_ctrl = len(CANON_ORDERS) + len(EXACT_ORDERS) + 2 + self.N_CHANNELS  # 7 + 3 + 2 + 5 = 17
        self.controls = nn.Sequential(
            nn.Linear(in_dim, d_ptr),
            nn.SiLU(),
            nn.Linear(d_ptr, n_ctrl),
        )
        n_feat = d_ptr + 2 + self.N_CHANNELS + 3  # d_ptr + (lm_top, lm_ent) + 5 peaks + 3 summary stats
        self.mix = nn.Sequential(
            nn.Linear(n_feat, 48),
            nn.SiLU(),
            nn.Linear(48, 1 + self.N_CHANNELS),
        )

        nn.init.zeros_(self.controls[-1].weight)
        ctrl_bias = torch.tensor(
            [1.8, 1.4, 1.0, 1.0, 1.0, 1.0, 1.2,   # 7 canonical prefix orders (1,2,3,4,6,10,16)
             0.5, 0.5, 0.6,                         # 3 exact prefix orders (1,2,4)
             0.2,                                   # log-lag recency slope
             0.0,                                   # semantic cosine temperature
             0.0, 0.0, 0.0, 0.0, 0.0],              # 5 channel LM-prior gates
            dtype=torch.float32,
        )
        self.controls[-1].bias.data.copy_(ctrl_bias)

        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.2, 0.0, -0.8, -0.8, -1.8, -2.0], dtype=torch.float32))

    def _fuse_states(self, h_final: torch.Tensor, h_mid: torch.Tensor = None) -> torch.Tensor:
        hf = F.rms_norm(h_final.float(), (self.d,), eps=1e-5)
        if h_mid is None:
            hm = hf
        else:
            hm = F.rms_norm(h_mid.float(), (self.d,), eps=1e-5)
        return torch.cat((hf, hm), dim=-1)

    def prepare(self, ids: torch.Tensor, h_final: torch.Tensor, h_mid: torch.Tensor = None, eos_id: int = -1):
        T = int(ids.numel())
        dev = ids.device
        h_cat = self._fuse_states(h_final, h_mid)

        doc_start = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 0:
            doc_start[0] = True
        if T > 1 and eos_id >= 0:
            doc_start[1:] = ids[:-1] == int(eos_id)

        seg_id = torch.cumsum(doc_start.to(torch.long), dim=0) - 1
        pos_starts = torch.nonzero(doc_start).reshape(-1)
        pos_in_seg = torch.arange(T, dtype=torch.long, device=dev) - pos_starts[seg_id] if T > 0 else seg_id

        prev_k = F.pad(self.key(h_cat)[:-1], (0, 0, 1, 0)) if T > 0 else self.key(h_cat)
        if T > 0:
            prev_k = torch.where(doc_start[:, None], torch.zeros_like(prev_k), prev_k)
        z = F.normalize(self.valkey(h_cat) + prev_k, dim=-1).to(h_final.dtype)

        c_ids = self.canon[ids]
        c_hashes = _prefix_hashes(c_ids, CANON_ORDERS, pos_in_seg)
        e_hashes = _prefix_hashes(ids, EXACT_ORDERS, pos_in_seg)
        emit_seq = self.emissions[:, ids]
        return z, h_cat, c_hashes, e_hashes, emit_seq, seg_id, pos_in_seg

    def forward(self, ids: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target: torch.Tensor = None):
        if target is None and int(pos.numel()) > 512:
            out_chunks = []
            n_q = int(pos.numel())
            for q0 in range(0, n_q, 512):
                q1 = min(n_q, q0 + 512)
                out_chunks.append(self.forward(ids, pos[q0:q1], lm[q0:q1], state, target=None))
            return torch.cat(out_chunks, dim=0)
        keys, h_cat, c_hashes, e_hashes, emissions, seg_id, pos_in_seg = state
        T = int(ids.numel())
        hq = h_cat.index_select(0, pos)
        u_hid = F.silu(self.controls[0](hq))
        f = self.controls[-1](u_hid)

        qp = F.normalize(self.query(hq), dim=-1)
        temp = 14.0 + 8.0 * f[:, 11:12].tanh()
        s = (qp @ keys.float().t()) * temp

        j = torch.arange(T, device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = seg_id.index_select(0, pos)[:, None] == seg_id[None, :]
        valid_mask = (lag >= 0) & same_doc

        pos_seg_q = pos_in_seg.index_select(0, pos)[:, None]
        pos_seg_j = pos_in_seg[None, :]

        n_c = len(CANON_ORDERS)
        for idx_o, (n, hx) in enumerate(zip(CANON_ORDERS, c_hashes)):
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (pos_seg_j >= n) & (pos_seg_q >= n - 1) & same_doc
            s = s + f[:, idx_o : idx_o + 1] * same

        n_e = len(EXACT_ORDERS)
        for idx_e, (n, hx) in enumerate(zip(EXACT_ORDERS, e_hashes)):
            c_idx = n_c + idx_e
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (pos_seg_j >= n) & (pos_seg_q >= n - 1) & same_doc
            s = s + f[:, c_idx : c_idx + 1] * same

        s = s - F.softplus(f[:, 10:11]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(dim=1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(dim=1, keepdim=True)
        features = [u_hid, lm_top, lm_ent]
        experts = []

        for ch in range(self.N_CHANNELS):
            emit = emissions[ch]
            lm_emit = lm[:, emit]
            sim = s + torch.sigmoid(f[:, 12 + ch : 13 + ch]) * lm_emit
            sim = sim.masked_fill(~valid_mask, -1e5)
            w = sim.softmax(dim=-1)
            peak = sim.amax(dim=1, keepdim=True)
            features.append(peak - sim.logsumexp(dim=1, keepdim=True))
            if ch == 0:
                features.append(peak * 0.1)
                features.append((w * lm_emit).sum(dim=1, keepdim=True))
            elif ch == 2:
                features.append((w * lm_emit).sum(dim=1, keepdim=True))

            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :])).sum(dim=1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            c_prob = sum(gates[:, ch + 1 : ch + 2] * p for ch, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c_prob.clamp_min(1e-38).log())

        base = lm.gather(1, target[:, None])[:, 0]
        p_mix = gates[:, 0] * base.exp() + sum(gates[:, ch + 1] * v for ch, v in enumerate(experts))
        return -p_mix.clamp_min(1e-36).log(), -base


# Alias for backward compatibility
SessionPointer = MultiScaleSessionPointer


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1) -> torch.Tensor:
    if enter is None or enter < 0 or ids.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device, dtype=torch.long)
    start = torch.where(ids == int(enter), idx, 0).cummax(0).values
    end_mask = ids == int(leave) if (leave is not None and leave >= 0) else torch.zeros_like(ids, dtype=torch.bool)
    if eot is not None and eot >= 0:
        end_mask = end_mask | (ids == int(eot))
    if eos is not None and eos >= 0:
        end_mask = end_mask | (ids == int(eos))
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
    (Herbster & Warmuth 1998; Guo et al. 2017; `sr-45` `#0632df6`, `sr-38` `6e02f47`).
    Operates only on `<tool_call>` positions with zero extra trunk passes, zero 4 GiB clones,
    and exact `0.0` causality & `<eos>` isolation.
    """
    if not cfg:
        return logits
    mode = str(cfg.get("mode", "none"))
    if mode == "none" or enter_id is None or enter_id < 0 or ids.numel() < 2:
        return logits
    if ids.device != logits.device:
        ids = ids.to(logits.device)
    pos = call_positions(ids, enter_id, leave_id, eot_id, eos=eos_id)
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
    if T > 1 and eos_id is not None and eos_id >= 0:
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
