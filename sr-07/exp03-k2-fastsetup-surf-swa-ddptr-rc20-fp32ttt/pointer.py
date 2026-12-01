"""Dual-Depth (<eos>-isolated) 5-view 12-hash sparse-query SessionPointerV3 conditioned on the vocabulary LM.

Synthesizes verified improvements across the swarm:
1. Dual-depth hidden fusion `cat(rms_norm(h_final), rms_norm(h_mid))` (`2 * d`, sr-30/exp01 -0.00540 BPB),
   decoupling mid-network lexical/syntactic identity (`layer L//2 - 1`) from final next-token prediction.
2. 7 contiguous canonical suffix hashes (1, 2, 3, 4, 6, 10, 16) + 3 exact token-ID suffix hashes (1, 2, 4)
   + 2 1-skip gapped post-edit canonical hashes (g2, g3), all strictly bounded within intra-segment `seg_pos`.
3. 5 emission views with single-pass JSON unescape: raw, esc, flip, unesc, double_esc.
4. All 4 `<eos>` isolation invariants (`k_prev * dk`, intra-segment `seg_pos`, `same_seg` mask, and
   `call_positions(..., eos)` closing `<tool_call>` at `<eos>`), plus Dropout(0.10) regularization during fitting.
"""
import torch
from torch import nn
import torch.nn.functional as F


def _json_unescape_bytes(b: bytes) -> bytes:
    """Single-pass left-to-right JSON string unescape on raw UTF-8 bytes."""
    if b"\\" not in b:
        return b
    out = bytearray()
    i = 0
    n = len(b)
    while i < n:
        ch = b[i]
        if ch == 92 and i + 1 < n:  # '\\'
            nxt = b[i + 1]
            if nxt == 110:      # 'n'
                out.append(10)
                i += 2
                continue
            elif nxt == 116:    # 't'
                out.append(9)
                i += 2
                continue
            elif nxt == 114:    # 'r'
                out.append(13)
                i += 2
                continue
            elif nxt == 34:     # '"'
                out.append(34)
                i += 2
                continue
            elif nxt == 92:     # '\\'
                out.append(92)
                i += 2
                continue
        out.append(ch)
        i += 1
    return bytes(out)


def tables(tok, canon):
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    unesc = raw.clone()
    double_esc = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    for b, i in mr.items():
        if i >= V:
            continue
        src = tok.pb[int(keys[i])]
        e = (
            src.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        esc[i] = mr.get(e, i)
        e2 = e.replace(b"\\", b"\\\\").replace(b'"', b'\\"')
        double_esc[i] = mr.get(e2, int(esc[i]))
        u = _json_unescape_bytes(src)
        unesc[i] = mr.get(u, i)
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip, unesc, double_esc))


class SessionPointer(nn.Module):
    N_VIEWS = 5
    CONTIG_NS = (1, 2, 3, 4, 6, 10, 16)
    EXACT_NS = (1, 2, 4)

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, key_dim: int = 96, dropout: float = 0.10):
        super().__init__()
        self.d = int(d)
        self.key_dim = int(key_dim)
        in_dim = 2 * self.d
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())
        self.key = nn.Linear(in_dim, self.key_dim, bias=False)
        self.valkey = nn.Linear(in_dim, self.key_dim, bias=False)
        self.query = nn.Linear(in_dim, self.key_dim, bias=False)

        # 7 contig canon + 3 exact + 2 gapped (g2, g3) + 2 recency (log, sqrt) + 1 temp + 5 view LM-prior gates = 20
        self.controls = nn.Sequential(
            nn.Linear(in_dim, 96),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(96, 20),
        )
        # features: 96 (u_act) + 2 (lm_top, lm_ent) + 5 (peak-lse per view) + 3 (v0 peak, v0 exp_lm, v1 exp_lm) = 106
        self.mix = nn.Sequential(
            nn.Linear(96 + 10, 48),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(48, 1 + self.N_VIEWS),
        )
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([
                1.9, 1.5, 1.0, 1.0, 1.0, 1.0, 1.1,   # 7 contiguous canonical n=(1,2,3,4,6,10,16)
                0.5, 0.5, 0.6,                        # 3 exact token-ID n=(1,2,4)
                0.4, 0.6,                             # 2 1-skip gapped g2, g3
                0.2, -2.0,                            # log-lag, sqrt-lag (softplus)
                0.0,                                  # semantic temperature
                0.0, 0.0, 0.0, 0.0, 0.0,              # 5 view LM-prior gates
            ], dtype=torch.float32)
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -0.9, -1.8, -1.9, -2.4], dtype=torch.float32))

    def _fuse_states(self, h_final: torch.Tensor, h_mid: torch.Tensor = None) -> torch.Tensor:
        hf = F.rms_norm(h_final.float(), (self.d,), eps=1e-5)
        hm = hf if h_mid is None else F.rms_norm(h_mid.float(), (self.d,), eps=1e-5)
        return torch.cat((hf, hm), dim=-1)

    @staticmethod
    def _build_rolling_hashes(seq: torch.Tensor, orders, T: int):
        out = []
        for n in orders:
            u = seq + 1
            for lag in range(1, n):
                if lag < T:
                    u = u * 1000003 + F.pad(seq[:-lag], (lag, 0)) + 1
                else:
                    u = u * 1000003
            out.append(u)
        return out

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1, h_mid: torch.Tensor = None):
        T = len(ids)
        h_cat = self._fuse_states(h, h_mid)
        idx_t = torch.arange(T, device=ids.device, dtype=torch.long)
        if eos_id >= 0 and T > 1:
            is_start = torch.zeros(T, dtype=torch.bool, device=ids.device)
            is_start[1:] = ids[:-1] == int(eos_id)
            seg_id = torch.cumsum(is_start.to(torch.long), dim=0)
            seg_start = torch.where(is_start, idx_t, 0).cummax(0).values
            seg_pos = idx_t - seg_start
            dk = (~is_start).to(h_cat.dtype).unsqueeze(-1)
        else:
            seg_id = torch.zeros(T, dtype=torch.long, device=ids.device)
            seg_pos = idx_t
            dk = None

        k_prev = (
            F.pad(self.key(h_cat)[:-1], (0, 0, 1, 0))
            if T > 1
            else torch.zeros((T, self.key_dim), device=ids.device, dtype=h_cat.dtype)
        )
        if dk is not None:
            k_prev = k_prev * dk
        keys = F.normalize(self.valkey(h_cat) + k_prev, dim=-1)

        c = self.canon[ids]
        c_hashes = self._build_rolling_hashes(c, self.CONTIG_NS, T)
        e_hashes = self._build_rolling_hashes(ids, self.EXACT_NS, T)

        c1 = F.pad(c[:-1], (1, 0)) if T > 1 else torch.zeros_like(c)
        c2 = F.pad(c[:-2], (2, 0)) if T > 2 else torch.zeros_like(c)
        c3 = F.pad(c[:-3], (3, 0)) if T > 3 else torch.zeros_like(c)
        g2 = (c1 + 1) * 1000003 + (c2 + 1)
        g3 = g2 * 1000003 + (c3 + 1)
        hashes = c_hashes + e_hashes + [g2, g3]
        hashes_prev = [F.pad(hx[:-1], (1, 0)) if T > 1 else torch.zeros_like(hx) for hx in hashes]
        return keys, h_cat, hashes, hashes_prev, self.emissions[:, ids], seg_id, seg_pos

    def _forward_chunk(self, ids, pos, lm, state, target=None):
        keys, h_cat, hashes, hashes_prev, emissions, seg_id, seg_pos = state
        T = len(ids)
        Q = len(pos)
        hq = h_cat.index_select(0, pos)
        u_act = self.controls[2](self.controls[1](self.controls[0](hq)))
        f = self.controls[3](u_act)

        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.T) * (13.0 + 8.0 * f[:, 14:15].tanh())

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        same_seg = seg_id[pos, None] == seg_id[None, :]
        sp_q = seg_pos[pos, None]
        sp_k = seg_pos[None, :]

        # 7 contiguous canonical hashes (indices 0..6)
        n_c = len(self.CONTIG_NS)
        for i, n in enumerate(self.CONTIG_NS):
            same = (hashes[i][pos, None] == hashes_prev[i][None, :]) & (sp_k >= n) & (sp_q >= n - 1) & same_seg
            s = s + f[:, i:i + 1] * same

        # 3 exact token-ID hashes (indices 7..9)
        n_e = len(self.EXACT_NS)
        for i, n in enumerate(self.EXACT_NS):
            idx = n_c + i
            same = (hashes[idx][pos, None] == hashes_prev[idx][None, :]) & (sp_k >= n) & (sp_q >= n - 1) & same_seg
            s = s + f[:, idx:idx + 1] * same

        # 2 1-skip gapped canonical hashes g2 (idx 10, min_j=3, min_p=2) and g3 (idx 11, min_j=4, min_p=3)
        g_base = n_c + n_e
        for g_off, (min_j, min_p) in enumerate(((3, 2), (4, 3))):
            idx = g_base + g_off
            same_g = (hashes[idx][pos, None] == hashes_prev[idx][None, :]) & (sp_k >= min_j) & (sp_q >= min_p) & same_seg
            s = s + f[:, idx:idx + 1] * same_g

        lag_pos = lag.clamp_min(0).float()
        s = s - F.softplus(f[:, 12:13]) * 0.4 * torch.log1p(lag_pos)
        s = s - F.softplus(f[:, 13:14]) * (1.0 / 181.0) * torch.sqrt(lag_pos)

        invalid = (lag < 0) | (~same_seg)
        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []

        for i in range(self.N_VIEWS):
            emit = emissions[i]
            lm_e = lm_lp[:, emit]
            sim = s + torch.sigmoid(f[:, 15 + i:16 + i]) * lm_e
            sim = sim.masked_fill(invalid, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features.append(peak * 0.1)
                features.append((w * lm_e).sum(1, keepdim=True))
            elif i == 1:
                features.append((w * lm_e).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(Q, -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, 1)).softmax(1)
        if target is None:
            c_prob = sum(gates[:, i + 1:i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c_prob.clamp_min(1e-38).log())
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base

    def forward(self, ids, h, pos, lm, state, target=None, q_chunk: int = 512):
        Q = len(pos)
        if Q == 0:
            if target is None:
                return lm.float()
            z = torch.zeros(0, device=ids.device, dtype=torch.float32)
            return z, z
        if target is not None or Q <= q_chunk:
            return self._forward_chunk(ids, pos, lm, state, target=target)
        outs = []
        for a in range(0, Q, q_chunk):
            b = min(a + q_chunk, Q)
            outs.append(self._forward_chunk(ids, pos[a:b], lm[a:b], state, target=None))
        return torch.cat(outs, dim=0)


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1):
    if enter is None or enter < 0 or ids.numel() == 0:
        return torch.zeros(0, device=ids.device, dtype=torch.long)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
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
