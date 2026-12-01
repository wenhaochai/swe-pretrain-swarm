"""Dual-pass sparse-query session pointer with whitespace-invariant lexical hashes and causal gutter-indent emission."""
import re
import torch
from torch import nn
import torch.nn.functional as F

_RE_GUTTER_BYTES = re.compile(rb"^(?:\r?\n)?[ ]{0,8}\d{1,6}\t$")


def tables(tok, canon):
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    nl_indent_esc = raw.clone()
    is_ws = torch.zeros(V, dtype=torch.bool)
    is_gutter = torch.zeros(V, dtype=torch.bool)
    is_indent = torch.zeros(V, dtype=torch.bool)
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    for b, i in mr.items():
        src = tok.pb[int(keys[i])]
        e = (
            src.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        esc_id = mr.get(e, i)
        esc[i] = esc_id
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
        else:
            is_ws[i] = True
        if _RE_GUTTER_BYTES.match(b) is not None:
            is_gutter[i] = True
        if len(b) > 0 and all(ch in (9, 32) for ch in b):
            is_indent[i] = True
            e_comb = b"\\n" + b.replace(b"\t", b"\\t")
            nl_indent_esc[i] = mr.get(e_comb, esc_id)
    return keys, torch.stack((raw, esc, flip)), is_ws, is_gutter, is_indent, nl_indent_esc


class DualPassSessionPointer(nn.Module):
    def __init__(self, d_in: int, canon, emissions, is_ws, is_gutter, is_indent, nl_indent_esc):
        super().__init__()
        self.d_in = int(d_in)
        self.register_buffer("canon", canon)
        self.register_buffer("emissions", emissions)
        self.register_buffer("is_ws", is_ws)
        self.register_buffer("is_gutter", is_gutter)
        self.register_buffer("is_indent", is_indent)
        self.register_buffer("nl_indent_esc", nl_indent_esc)
        self.key = nn.Linear(self.d_in, 64, bias=False)
        self.valkey = nn.Linear(self.d_in, 64, bias=False)
        self.query = nn.Linear(self.d_in, 64, bias=False)
        # 15 controls: 6 raw hash orders + 3 lexical ws-invariant orders + 1 recency + 1 qk temp + 4 emission LM gates
        self.controls = nn.Sequential(nn.Linear(self.d_in, 64), nn.SiLU(), nn.Linear(64, 15))
        self.mix = nn.Sequential(nn.Linear(64 + 8, 32), nn.SiLU(), nn.Linear(32, 5))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.6, 0.8, 1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -1.0, -2.0, -2.0]))

    def prepare(self, ids: torch.Tensor, h_cat: torch.Tensor):
        hf = h_cat.float()
        T = len(ids)
        # Position j provides ids[j] and carries preceding context state j-1.
        z = self.valkey(hf) + F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        c = self.canon[ids]
        hashes = []
        for n in (1, 2, 3, 4, 6, 10):
            u = c + 1
            for lag in range(1, n):
                u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:T] + 1 if lag < T else u * 1000003
            hashes.append(u)

        # Prefix-only whitespace-invariant lexical rolling hashes (orders 2, 4, 8):
        nw = ~self.is_ws[ids]
        nw_pos = torch.nonzero(nw).flatten()
        lex_hashes = []
        if len(nw_pos) > 0:
            c_nw = c[nw_pos]
            M_nw = len(c_nw)
            idx_map = torch.cumsum(nw.long(), dim=0) - 1
            clamped = idx_map.clamp_min(0)
            ws_bit = self.is_ws[ids].long()
            for n_lex in (2, 4, 8):
                u_l = c_nw + 1
                for lag_l in range(1, n_lex):
                    u_l = u_l * 1000003 + F.pad(c_nw[:-lag_l], (lag_l, 0))[:M_nw] + 1 if lag_l < M_nw else u_l * 1000003
                valid_l = idx_map >= (n_lex - 1)
                lh = torch.where(valid_l, (u_l[clamped] * 2 + ws_bit) | 1, torch.zeros_like(idx_map))
                lex_hashes.append(lh)
        else:
            for _ in (2, 4, 8):
                lex_hashes.append(torch.zeros(T, dtype=torch.long, device=ids.device))

        em3 = self.emissions[:, ids]
        em_g = em3[1].clone()
        if T > 1:
            g_pair = self.is_gutter[ids[:-1]] & self.is_indent[ids[1:]]
            em_g[:-1] = torch.where(g_pair, self.nl_indent_esc[ids[1:]], em_g[:-1])
        emissions_seq = torch.cat((em3, em_g[None, :]), dim=0)
        return F.normalize(z, dim=-1).to(hf.dtype), hashes, lex_hashes, emissions_seq

    def forward(self, ids: torch.Tensor, h_cat: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, lex_hashes, emissions = state
        hq = h_cat[pos].float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.float().T) * (12.0 + 8.0 * f[:, 10:11].tanh())
        j = torch.arange(len(ids), device=ids.device)
        lag = pos[:, None] - j[None, :]

        for i, (n, hx) in enumerate(zip((1, 2, 3, 4, 6, 10), hashes)):
            same = (hx[pos, None] == F.pad(hx[:-1], (1, 0))[None, :]) & (j >= n) & (pos[:, None] >= n - 1)
            s = s + f[:, i:i + 1] * same

        for k_l, lx in enumerate(lex_hashes):
            lq = lx[pos, None]
            lp = F.pad(lx[:-1], (1, 0))[None, :]
            same_l = (lq == lp) & (lq != 0) & (j >= 1)
            s = s + f[:, 6 + k_l:7 + k_l] * same_l

        s = s - F.softplus(f[:, 9:10]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [F.silu(u), lm_top, lm_ent]
        experts = []

        for i in range(4):
            min_lag = 1 if i == 3 else 0
            valid_j = lag >= min_lag
            any_v = valid_j.any(dim=1, keepdim=True)
            any_v_f = any_v.to(s.dtype)
            emit = emissions[i]
            emit_masked = torch.where(valid_j, emit[None, :], torch.zeros_like(lag))
            lm_emit = torch.where(valid_j, lm.gather(1, emit_masked), torch.zeros_like(s))
            sim_raw = s + torch.sigmoid(f[:, 11 + i:12 + i]) * lm_emit
            sim = torch.where(valid_j, sim_raw, torch.full_like(s, float("-inf")))
            sim_safe = torch.where(any_v, sim, torch.zeros_like(s))
            w = sim_safe.softmax(-1) * valid_j.to(s.dtype)
            peak = sim_safe.amax(1, keepdim=True) * any_v_f
            lse = sim_safe.logsumexp(1, keepdim=True) * any_v_f
            features.append(peak - lse)
            if i == 0:
                features += [peak * 0.1, (w * lm_emit).sum(1, keepdim=True) * any_v_f]
            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit_masked, w)
            else:
                votes = (w * (target[:, None] == emit_masked)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, 1)).softmax(1)
        if target is None:
            c_mix = sum(gates[:, i + 1:i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c_mix.clamp_min(1e-38).log())
        base = lm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1) -> torch.Tensor:
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    is_end = (ids == leave) | (ids == eot)
    if eos >= 0:
        is_end = is_end | (ids == eos)
    end = torch.where(is_end, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
