"""Strictly causal 5-View Isomorphic SessionPointer over all earlier tokens in a window.

Extends sparse-query learned canonical context pointers (#9434f1c, #75def30; Merity et al. 2016;
Gu et al. 2016; Jacobs et al. 1991) with our 4-View Isomorphic Bash/JSON Transducer algebra
(#1d7ba8f; Mohri et al. 2002):
  0: raw          — verbatim token identity
  1: any_to_json1 — idempotent cat-n-stripped 1st-order RFC-8259 JSON string view (str_replace/create)
  2: any_to_bash2 — idempotent cat-n-stripped 2nd-order bash-in-JSON view (python -c / sed / grep)
  3: canon_raw    — unescaped canonical raw token view (JSON call -> heredoc / raw script)
  4: space_flip   — leading-space BPE boundary toggle
"""

import torch
from torch import nn
import torch.nn.functional as F

from np_fixedshare import build_four_view_transducer_tables


def build_pointer_tables(tok, vocab_size: int | None = None):
    V = int(vocab_size if vocab_size is not None else tok.vocab_size)
    canon_np, json1_np, bash2_np, _, _, _ = build_four_view_transducer_tables(tok, V)

    raw = torch.arange(V, dtype=torch.long)
    json1 = torch.from_numpy(json1_np).to(torch.long)
    bash2 = torch.from_numpy(bash2_np).to(torch.long)
    canon_raw = torch.from_numpy(canon_np).to(torch.long)
    flip = raw.clone()
    keys = canon_raw.clone()

    mr = getattr(tok, "mergeable_ranks", None)
    pb = getattr(tok, "pb", None)
    if mr is not None and pb is not None:
        limit = min(V, len(pb))
        for i in range(limit):
            b = pb[i]
            if not b:
                continue
            flip[i] = mr.get(b[1:] if b.startswith(b" ") else (b" " + b), i)
            src = pb[int(canon_np[i])]
            if src.strip():
                keys[i] = mr.get(src.strip().lower(), int(canon_np[i]))
    emissions = torch.stack((raw, json1, bash2, canon_raw, flip), dim=0)  # [5, V]
    return keys, emissions


class FiveViewSessionPointer(nn.Module):
    N_VIEWS = 5
    ORDERS = (1, 2, 3, 4, 6, 10)

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor):
        super().__init__()
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))
        self.key = nn.Linear(d, 64, bias=False)
        self.valkey = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, 64, bias=False)
        # 6 hash weights + 1 recency decay + 1 temp scale + 5 view-LM priors = 13 controls
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 13))
        # Features: 64 (silu(u)) + 2 (lm_top, lm_ent) + 5 (per-view margin) + 2 (raw peak, raw prior) = 73
        self.mix = nn.Sequential(nn.Linear(64 + 9, 40), nn.SiLU(), nn.Linear(40, 1 + self.N_VIEWS))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.2, 0.0, -0.8, -1.4, -1.6, -2.0]))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1, bos_id: int = -1):
        T = int(ids.numel())
        hf = h.float()
        # Position j emits token ids[j] and summarizes causal prefix h[j] + h[j-1].
        z = self.valkey(hf) + F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        c = self.canon[ids]
        hashes = []
        for n in self.ORDERS:
            u = c + 1
            for lag in range(1, n):
                if lag < T:
                    u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:T] + 1
                else:
                    u = u * 1000003
            hashes.append(u)
        # Prefix-only document segment ID so packed segments never leak across EOS/BOS.
        if T > 1 and (eos_id >= 0 or bos_id >= 0):
            bnd = torch.zeros(T, dtype=torch.int32, device=ids.device)
            if eos_id >= 0:
                bnd[1:] |= (ids[:-1] == eos_id).to(torch.int32)
            if bos_id >= 0:
                bnd[1:] |= (ids[1:] == bos_id).to(torch.int32)
            seg_id = torch.cumsum(bnd, dim=0)
        else:
            seg_id = torch.zeros(T, dtype=torch.int32, device=ids.device)
        return F.normalize(z, dim=-1).to(h.dtype), hashes, self.emissions[:, ids], seg_id

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, emissions, seg_id = state
        T = int(ids.numel())
        Q = int(pos.numel())
        hq = h.index_select(0, pos).float()
        u = self.controls[0](hq)
        u_act = F.silu(u)
        f = self.controls[-1](u_act)
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.float().t()) * (12.0 + 8.0 * f[:, 7:8].tanh())

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        same_seg = seg_id.index_select(0, pos)[:, None] == seg_id[None, :]
        valid_src = (lag >= 0) & same_seg  # Note: j == pos[q] always has lag == 0 and same_seg == True!

        for i, (n, hx) in enumerate(zip(self.ORDERS, hashes)):
            prev_hx = F.pad(hx[:-1], (1, 0))
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (j[None, :] >= n) & (pos[:, None] >= n - 1) & same_seg
            s = s + f[:, i : i + 1] * same

        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm_lprobs = F.log_softmax(lm.float(), dim=-1)
        lm_safe = lm_lprobs.clamp_min(-80.0)
        lm_top = lm_lprobs.amax(1, keepdim=True)
        lm_ent = -(lm_lprobs.exp() * lm_safe).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []

        for v_i in range(self.N_VIEWS):
            emit_1d = emissions[v_i]  # [T]
            # Mask future token IDs BEFORE indexing lm_safe so future columns never touch query rows.
            emit_q = torch.where(valid_src, emit_1d[None, :], 0)  # [Q, T]
            lm_on_emit = lm_safe.gather(1, emit_q)  # [Q, T]
            sim = s + torch.sigmoid(f[:, 8 + v_i : 9 + v_i]) * lm_on_emit
            sim = sim.masked_fill(~valid_src, float("-inf"))
            peak = sim.amax(1, keepdim=True)
            lse = sim.logsumexp(1, keepdim=True)
            w = torch.exp(sim - lse)
            features.append(peak - lse)
            if v_i == 0:
                features.append(peak * 0.1)
                features.append((w * lm_on_emit).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm_lprobs).scatter_add_(1, emit_q, w)
            else:
                votes = (w * (target[:, None] == emit_q)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            c_prob = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(
                lm_lprobs + gates[:, :1].clamp_min(1e-15).log(),
                c_prob.clamp_min(1e-38).log(),
            )
        base = lm_lprobs.gather(1, target[:, None])[:, 0]
        p_tot = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p_tot.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1, bos: int = -1) -> torch.Tensor:
    if enter < 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, int(ids.numel()) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_mask = torch.zeros_like(ids, dtype=torch.bool)
    if leave >= 0:
        end_mask |= ids == leave
    if eot >= 0:
        end_mask |= ids == eot
    if eos >= 0:
        end_mask |= ids == eos
    if bos >= 0:
        # Reset at any mid-sequence BOS boundary (index 0 BOS precedes any <tool_call>).
        bos_m = ids == bos
        if bos_m.numel() > 0:
            bos_m = bos_m.clone()
            bos_m[0] = False
        end_mask |= bos_m
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end, as_tuple=False).flatten()
