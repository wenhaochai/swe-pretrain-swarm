"""Multi-Scale Dual-Depth SessionPointer (`MultiScaleSessionPointer`):
Sparse-query intra-document copy head conditioned on both U-Net midpoint lexical states (`h_mid`)
and final predictive states (`h_final`), combining:
  - 7 canonicalized prefix orders (1, 2, 3, 4, 6, 10, 16) + 3 exact-case/indent prefix orders (1, 2, 4)
  - 5 deterministic transduction channels (`raw`, `esc_exact`, `esc_canon`, `unesc`, `flip`)
  - Strict document-boundary isolation (`eos_id`) & exact prefix causality (`max_diff == 0.0`).
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
EXACT_ORDERS = (1, 2, 4)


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


def _prefix_hashes(seq_ids: torch.Tensor, orders, seg_starts: torch.Tensor, pos_in_seg: torch.Tensor):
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


def _raw_groups(emit):
    # Stable source order within each emitted id, including repeated successors.
    perm = emit.argsort(stable=True)
    tokens, counts = torch.unique_consecutive(emit[perm], return_counts=True)
    return perm, tokens, counts


def _grouped_votes(w, groups):
    perm, tokens, counts = groups
    # Each segment sums in fixed order; no racing CUDA float atomic adds at
    # the agreement threshold. One compact Q x unique table, no Q x vocab.
    grouped = torch.segment_reduce(w.T.index_select(0, perm), 'sum', lengths=counts,
                                   axis=0, unsafe=True).T
    return tokens, grouped


def _agreement(w, raw_votes):
    return raw_votes.amax(1) - w.amax(1) >= 0.10


def shift_copy_logits(logits, global_shift, residual, high):
    if not (global_shift or residual):
        return logits
    shift = global_shift + residual * high[:, None] if residual else global_shift
    return torch.cat((logits[:, :1], logits[:, 1:] + shift), dim=1)


class MultiScaleSessionPointer(nn.Module):
    N_CHANNELS = 5

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, d_ptr: int = 96):
        super().__init__()
        self.configure_copy_shift()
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

    def configure_copy_shift(self, config=None):
        # Plain scalars: legacy strict state_dicts, optimizer and RNG unchanged.
        g, r = (0., 0.) if config is None else (float(config['global']), float(config['residual']))
        if not all(math.isfinite(x) and abs(x) <= 2. for x in (g, r)):
            raise ValueError('invalid pointer calibration')
        self.global_shift, self.residual = g, r

    def _fuse_states(self, h_final: torch.Tensor, h_mid: torch.Tensor = None) -> torch.Tensor:
        hf = F.rms_norm(h_final.float(), (self.d,), eps=1e-5)
        if h_mid is None:
            hm = hf
        else:
            hm = F.rms_norm(h_mid.float(), (self.d,), eps=1e-5)
        return torch.cat((hf, hm), dim=-1)

    def prepare(self, ids: torch.Tensor, h_final: torch.Tensor, h_mid: torch.Tensor = None, eos_id: int = -1,
                *, calibration_rows=False):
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
        c_hashes = _prefix_hashes(c_ids, CANON_ORDERS, pos_starts, pos_in_seg)
        e_hashes = _prefix_hashes(ids, EXACT_ORDERS, pos_starts, pos_in_seg)
        emit_seq = self.emissions[:, ids]
        state = (z, h_cat, c_hashes, e_hashes, emit_seq, seg_id, pos_in_seg)
        if self.residual or calibration_rows:
            return state + (_raw_groups(emit_seq[0]),)
        return state

    def forward(self, ids: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target: torch.Tensor = None, *, calibration_rows=False):
        keys, h_cat, c_hashes, e_hashes, emissions, seg_id, pos_in_seg = state[:7]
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
        high = None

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

            need_high = ch == 0 and (self.residual or calibration_rows)
            if need_high:
                groups = state[7] if len(state) > 7 else _raw_groups(emit)
                tokens, raw = _grouped_votes(w, groups)
                high = _agreement(w, raw)
                if target is None:
                    # Already have the emitted raw votes. Unique destinations:
                    # one write, no duplicate vocabulary scatter-add for high.
                    votes = torch.zeros_like(lm).index_copy_(1, tokens, raw)
                else:
                    votes = (w * (target[:, None] == emit[None, :])).sum(dim=1)
            elif target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :])).sum(dim=1)
            experts.append(votes)

        logits = self.mix(torch.cat(features, dim=1))
        if calibration_rows:
            if target is None or self.global_shift or self.residual:
                raise ValueError('collect calibration rows only from an unchanged target-only pointer')
            base_prob = lm.gather(1, target[:, None]).flatten().exp()
            return logits, torch.stack([base_prob, *experts], dim=1), high
        gates = shift_copy_logits(logits, self.global_shift, self.residual, high).softmax(dim=1)
        if target is None:
            c_prob = sum(gates[:, ch + 1 : ch + 2] * p for ch, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c_prob.clamp_min(1e-38).log())

        base = lm.gather(1, target[:, None])[:, 0]
        p_mix = gates[:, 0] * base.exp() + sum(gates[:, ch + 1] * v for ch, v in enumerate(experts))
        return -p_mix.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    if enter is None or enter < 0 or ids.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device, dtype=torch.long)
    start = torch.where(ids == int(enter), idx, 0).cummax(0).values
    end_mask = ids == int(leave) if (leave is not None and leave >= 0) else torch.zeros_like(ids, dtype=torch.bool)
    if eot is not None and eot >= 0:
        end_mask = end_mask | (ids == int(eot))
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
