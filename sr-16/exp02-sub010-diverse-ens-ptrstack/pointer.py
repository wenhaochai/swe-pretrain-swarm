"""Dual-View Multi-Scale 10-Order 6-Expert Canonical + Exact Session Pointer (`SessionPointerV2`).

Synthesizes `sr-45/scaled-pointer-stack@c63d73f` (`pointer.py`), `sr-30/exp01@31f35179` (`MultiScaleSessionPointer`),
and Wolpert Out-of-Sample (`OOS`) stacking (`DIGEST_01`):
  1. 7 canonicalized rolling prefix hash orders `(1, 2, 3, 4, 6, 10, 16)` + 3 exact-case/indent rolling prefix hash
     orders `(1, 2, 4)` with strict intra-segment boundary reset (`0` cross-document hash bleed).
  2. 6 deterministic bijective/homomorphic transduction channels (`raw`, `esc_exact`, `esc_canon`, `unesc`, `flip`,
     `dbl_esc`) covering raw code, single/double-escaped JSON string literals, JSON-unescaped tool outputs -> code,
     and space-boundary flips.
  3. Per-member RMS-normalized dual-trunk hidden concatenation (`concat_pointer_views`) for 2-model architecturally
     diverse ensembles (backwards-compatible with 1-model hidden states).
  4. Wolpert Out-of-Sample (`OOS`) gate calibration mode (`set_oos_calibration_mode`) + strict `<eos>` document
     isolation (`causal_max_diff == 0.0` across packed trajectories).
"""
import torch
from torch import nn
import torch.nn.functional as F

CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
EXACT_ORDERS = (1, 2, 4)


def _json_esc_bytes(b: bytes) -> bytes:
    return (
        b.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def _json_unesc_bytes(b: bytes) -> bytes:
    if b"\\" not in b:
        return b
    return (
        b.replace(b"\\n", b"\n")
        .replace(b"\\r", b"\r")
        .replace(b"\\t", b"\t")
        .replace(b'\\"', b'"')
        .replace(b"\\\\", b"\\")
    )


def tables(tok, canon):
    V = int(getattr(tok, "vocab_size", len(canon)))
    raw = torch.arange(V, dtype=torch.long)
    esc_exact = raw.clone()
    esc_canon = raw.clone()
    unesc = raw.clone()
    flip = raw.clone()
    dbl_esc = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = getattr(tok, "mergeable_ranks", None)
    pb = getattr(tok, "pb", None)
    if mr is not None and pb is not None:
        for b, i in mr.items():
            if i >= V:
                continue
            e_raw = _json_esc_bytes(b)
            esc_exact[i] = mr.get(e_raw, i)

            c_id = int(keys[i]) if i < len(keys) else i
            src_c = pb[c_id] if 0 <= c_id < len(pb) else b
            e_can = _json_esc_bytes(src_c)
            esc_canon[i] = mr.get(e_can, int(esc_exact[i]))

            e2 = _json_esc_bytes(e_can)
            dbl_esc[i] = mr.get(e2, int(esc_canon[i]))

            u_raw = _json_unesc_bytes(b)
            unesc[i] = mr.get(u_raw, i)

            flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
            if src_c.strip():
                keys[i] = mr.get(src_c.strip().lower(), c_id)
    return keys, torch.stack((raw, esc_exact, esc_canon, unesc, flip, dbl_esc))


def concat_pointer_views(h_or_list) -> torch.Tensor:
    """Normalizes each member's `h0` (`[T, D]`) to unit RMS before concatenating for `SessionPointer`."""
    if isinstance(h_or_list, (list, tuple)):
        if len(h_or_list) == 1:
            h0 = h_or_list[0]
            return F.rms_norm(h0.float(), (h0.shape[-1],), eps=1e-5).to(h0.dtype)
        parts = [F.rms_norm(h.float(), (h.shape[-1],), eps=1e-5) for h in h_or_list]
        return torch.cat(parts, dim=-1).to(h_or_list[0].dtype)
    return F.rms_norm(h_or_list.float(), (h_or_list.shape[-1],), eps=1e-5).to(h_or_list.dtype)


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


class SessionPointer(nn.Module):
    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, d_proj: int = 96):
        super().__init__()
        self.d_in = int(d)
        self.d_proj = int(d_proj)
        self.n_experts = int(emissions.shape[0])
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))

        n_c = len(CANON_ORDERS)
        n_e = len(EXACT_ORDERS)
        # Controls: 7 canon orders + 3 exact orders + 1 recency + 1 cosine temp + `n_experts` LM-prior gates
        n_ctrl = n_c + n_e + 2 + self.n_experts
        # Mix features: `d_proj` + (lm_top, lm_ent) + `n_experts` peak margins + 3 summary stats
        n_feat = self.d_proj + 2 + self.n_experts + 3

        self.key = nn.Linear(self.d_in, self.d_proj, bias=False)
        self.valkey = nn.Linear(self.d_in, self.d_proj, bias=False)
        self.query = nn.Linear(self.d_in, self.d_proj, bias=False)
        self.controls = nn.Sequential(nn.Linear(self.d_in, self.d_proj), nn.SiLU(), nn.Linear(self.d_proj, n_ctrl))
        self.mix = nn.Sequential(nn.Linear(n_feat, 48), nn.SiLU(), nn.Linear(48, 1 + self.n_experts))

        nn.init.zeros_(self.controls[-1].weight)
        ctrl_bias = (
            [1.8, 1.4, 1.0, 1.0, 1.0, 1.0, 1.2]   # 7 canonical prefix orders (1,2,3,4,6,10,16)
            + [0.5, 0.5, 0.6]                      # 3 exact prefix orders (1,2,4)
            + [0.2, 0.0]                           # log-lag recency slope + semantic cosine temperature
            + [0.0] * self.n_experts               # per-expert LM-prior gates
        )
        self.controls[-1].bias.data.copy_(torch.tensor(ctrl_bias, dtype=torch.float32))

        nn.init.zeros_(self.mix[-1].weight)
        default_mix = [2.2, 0.0, -0.8, -0.8, -1.8, -2.0, -2.5]
        if len(default_mix) < 1 + self.n_experts:
            default_mix = default_mix + [-2.5] * (1 + self.n_experts - len(default_mix))
        self.mix[-1].bias.data.copy_(torch.tensor(default_mix[: 1 + self.n_experts], dtype=torch.float32))

    def set_oos_calibration_mode(self, oos_only: bool):
        """When `oos_only=True`, freezes representations (`key`, `valkey`, `query`, `controls[0]`) and tunes
        only `controls[-1]` and `mix` on held-out unseen repositories (`DIGEST_01` / Wolpert stacking).
        """
        for p in self.parameters():
            p.requires_grad_(not oos_only)
        if oos_only:
            for p in self.controls[-1].parameters():
                p.requires_grad_(True)
            for p in self.mix.parameters():
                p.requires_grad_(True)

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1):
        T = int(len(ids))
        dev = ids.device
        hf = h.float()

        doc_start_mask = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 0:
            doc_start_mask[0] = True
        if T > 1 and eos_id is not None and int(eos_id) >= 0:
            doc_start_mask[1:] = ids[:-1] == int(eos_id)

        doc_id = torch.cumsum(doc_start_mask.to(torch.long), dim=0) - 1
        pos_starts = torch.nonzero(doc_start_mask).reshape(-1)
        pos_in_seg = torch.arange(T, dtype=torch.long, device=dev) - pos_starts[doc_id] if T > 0 else doc_id

        k_all = self.key(hf)
        if T > 1:
            prev_k = F.pad(k_all[:-1], (0, 0, 1, 0))
            prev_k = torch.where(doc_start_mask[:, None], torch.zeros_like(prev_k), prev_k)
        else:
            prev_k = torch.zeros_like(k_all)
        z = F.normalize(self.valkey(hf) + prev_k, dim=-1).to(h.dtype)

        c_ids = self.canon[ids]
        c_hashes = _prefix_hashes(c_ids, CANON_ORDERS, pos_in_seg)
        e_hashes = _prefix_hashes(ids, EXACT_ORDERS, pos_in_seg)
        return z, c_hashes, e_hashes, self.emissions[:, ids], doc_id, pos_in_seg

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, c_hashes, e_hashes, emissions, doc_id, pos_in_seg = state
        T = int(len(ids))
        hq = h.index_select(0, pos).float()
        u_hid = F.silu(self.controls[0](hq))
        f = self.controls[-1](u_hid)

        n_c = len(CANON_ORDERS)
        n_e = len(EXACT_ORDERS)
        rec_col = n_c + n_e
        temp_col = rec_col + 1
        prior_col0 = temp_col + 1

        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.float().T) * (14.0 + 8.0 * f[:, temp_col : temp_col + 1].tanh())

        j = torch.arange(T, device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = doc_id.index_select(0, pos)[:, None] == doc_id[None, :]
        pos_seg_q = pos_in_seg.index_select(0, pos)[:, None]
        pos_seg_j = pos_in_seg[None, :]

        for idx_o, (n, hx) in enumerate(zip(CANON_ORDERS, c_hashes)):
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (
                (hx.index_select(0, pos)[:, None] == prev_hx[None, :])
                & same_doc
                & (pos_seg_j >= n)
                & (pos_seg_q >= n - 1)
            )
            s = s + f[:, idx_o : idx_o + 1] * same

        for idx_e, (n, hx) in enumerate(zip(EXACT_ORDERS, e_hashes)):
            c_idx = n_c + idx_e
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (
                (hx.index_select(0, pos)[:, None] == prev_hx[None, :])
                & same_doc
                & (pos_seg_j >= n)
                & (pos_seg_q >= n - 1)
            )
            s = s + f[:, c_idx : c_idx + 1] * same

        s = s - F.softplus(f[:, rec_col : rec_col + 1]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [u_hid, lm_top, lm_ent]
        invalid = (lag < 0) | (~same_doc)
        experts = []
        ch_sec = min(2, self.n_experts - 1)
        for i in range(self.n_experts):
            emit = emissions[i]
            lm_emit = lm[:, emit]
            sim = s + torch.sigmoid(f[:, prior_col0 + i : prior_col0 + i + 1]) * lm_emit
            sim = sim.masked_fill(invalid, -1e9)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features.append(peak * 0.1)
                features.append((w * lm_emit).sum(1, keepdim=True))
            if i == ch_sec:
                features.append((w * lm_emit).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :])).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, 1)).softmax(1)
        if target is None:
            c_prob = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c_prob.clamp_min(1e-38).log())
        base = lm.gather(1, target[:, None])[:, 0]
        p_mix = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p_mix.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter, leave, eot, eos: int = -1):
    if enter is None or int(enter) < 0 or ids.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device, dtype=torch.long)
    start = torch.where(ids == int(enter), idx, 0).cummax(0).values
    end_mask = torch.zeros_like(ids, dtype=torch.bool)
    if leave is not None and int(leave) >= 0:
        end_mask = end_mask | (ids == int(leave))
    if eot is not None and int(eot) >= 0:
        end_mask = end_mask | (ids == int(eot))
    if eos is not None and int(eos) >= 0:
        end_mask = end_mask | (ids == int(eos))
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
