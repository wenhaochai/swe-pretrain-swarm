"""4-Channel Transducer SessionPointer with `<eos>` Causal Document Isolation & Out-of-Sample LM Verification.

Builds on `sr-45/scaled-pointer-stack@c63d73f` and `sr-46/synthesis-specialist@6127d3da` (`Merity et al. 2017`
Pointer Sentinel Mixture Models; `Jacobs et al. 1991` Adaptive Mixtures of Local Experts; `Wolpert 1992` Stacked
Generalization) with three upgrades:
  1. 4 orthogonal surface transducer emissions (`same_view`, `conj_esc_or_raw`, `space_flip`, `double_esc` for
     `execute_bash` nested Python/sed/grep strings — fixing single-escaped antecedent redundancy).
  2. Strict `<eos>` causal document boundary isolation (`doc_id` + `doc_pos` prefix hashing + `prev_is_eos` key zeroing)
     so packed multi-doc sequences never leak keys, hashes, or attention mass across `<eos>`.
  3. Seamless composition downstream of `CausalShiftedMTP` hidden states AND `3TS DynEval` adapted vocabulary logits.
"""
import torch
from torch import nn
import torch.nn.functional as F


def _escape_bytes(b: bytes) -> bytes:
    return (
        b.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def tables(tok, canon):
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    conj_esc = raw.clone()
    flip = raw.clone()
    esc2 = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = getattr(tok, "mergeable_ranks", None)
    if mr is not None:
        specials = set(getattr(tok, "special_tokens", {}).values())
        for b, i in mr.items():
            if i < 0 or i >= V or i in specials or not b:
                continue
            can_i = int(keys[i])
            src = tok.pb[can_i]
            e1 = _escape_bytes(src)
            e1_id = int(mr.get(e1, i))
            # Channel 1: raw/gutter -> single-escaped; already-escaped -> canonical raw!
            if e1_id != i:
                conj_esc[i] = e1_id
            elif can_i != i:
                conj_esc[i] = can_i
            # Channel 2: leading-space flip (both surface and escaped fallback)
            b_flip = b[1:] if b.startswith(b" ") else (b" " + b)
            flip_id = mr.get(b_flip, None)
            if flip_id is None and src != b:
                s_flip = src[1:] if src.startswith(b" ") else (b" " + src)
                flip_id = mr.get(_escape_bytes(s_flip), None)
            if flip_id is not None and 0 <= int(flip_id) < V:
                flip[i] = int(flip_id)
            # Channel 3: double-escaped (`\n -> \\n`, `" -> \\"`) for `execute_bash` nested code strings
            e2 = _escape_bytes(e1)
            e2_id = mr.get(e2, None)
            if e2_id is not None and 0 <= int(e2_id) < V:
                esc2[i] = int(e2_id)
            else:
                esc2[i] = e1_id
            if src.strip():
                keys[i] = int(mr.get(src.strip().lower(), can_i))
    return keys, torch.stack((raw, conj_esc, flip, esc2))


class SessionPointer(nn.Module):
    N_ORDERS = (1, 2, 3, 4, 6, 10)

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, eos_id: int = -1):
        super().__init__()
        n_em = int(emissions.shape[0])
        self.n_em = n_em
        self.eos_id = int(eos_id)
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())
        self.key = nn.Linear(d, 64, bias=False)
        self.valkey = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, 64, bias=False)
        # 6 hash weights + 1 recency + 2 reserved + 1 temp + n_em LM-verification gates = 10 + n_em
        n_ctrl = 10 + n_em
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, n_ctrl))
        # 64 silu(u) + 2 (lm_top, lm_ent) + n_em sharpness + 2 (ch0 peak, ch0 expected lm) = 68 + n_em
        n_feat = 68 + n_em
        self.mix = nn.Sequential(nn.Linear(n_feat, 32), nn.SiLU(), nn.Linear(32, 1 + n_em))
        nn.init.zeros_(self.controls[-1].weight)
        ctrl_b = [2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.2, 0.1, 0.1, 0.0] + [0.0] * n_em
        self.controls[-1].bias.data.copy_(torch.tensor(ctrl_b, dtype=torch.float32))
        nn.init.zeros_(self.mix[-1].weight)
        mix_b = [2.0, 0.0, -1.0, -2.0, -2.5][: 1 + n_em]
        self.mix[-1].bias.data.copy_(torch.tensor(mix_b, dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor):
        T = ids.numel()
        hf = h.float()
        if T > 1:
            k_prev = F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
            if self.eos_id >= 0:
                prev_eos = F.pad(ids[:-1] == self.eos_id, (1, 0), value=False)
                k_prev = k_prev.masked_fill(prev_eos[:, None], 0.0)
                doc_id = prev_eos.to(torch.int32).cumsum(0)
            else:
                doc_id = torch.zeros(T, dtype=torch.int32, device=ids.device)
        else:
            k_prev = torch.zeros_like(self.valkey(hf))
            doc_id = torch.zeros(T, dtype=torch.int32, device=ids.device)

        # Causal position within current document (`doc_pos[t] = t - doc_start[t]`)
        idx = torch.arange(T, device=ids.device, dtype=torch.long)
        if self.eos_id >= 0 and T > 1:
            doc_starts = torch.where(
                F.pad(ids[:-1] == self.eos_id, (1, 0), value=True),
                idx,
                torch.zeros_like(idx),
            ).cummax(0).values
            doc_pos = idx - doc_starts
        else:
            doc_pos = idx

        z = self.valkey(hf) + k_prev
        c = self.canon[ids]
        hashes = []
        for n in self.N_ORDERS:
            u = c + 1
            for lag in range(1, n):
                if lag < T:
                    u = u * 1000003 + F.pad(c[:-lag], (lag, 0)) + 1
                else:
                    u = u * 1000003
            hashes.append(u)
        return F.normalize(z, dim=-1).to(h.dtype), hashes, self.emissions[:, ids], doc_id, doc_pos

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, emissions, doc_id, doc_pos = state
        hq = h[pos].float()
        u = self.controls[0](hq)
        u_act = F.silu(u)
        f = self.controls[-1](u_act)
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.float().T) * (12.0 + 8.0 * f[:, 9:10].tanh())

        lag = pos[:, None] - torch.arange(len(ids), device=ids.device)[None, :]
        same_doc = doc_id[pos, None] == doc_id[None, :]
        q_dpos = doc_pos[pos, None]
        j_dpos = doc_pos[None, :]

        for i, (n, hx) in enumerate(zip(self.N_ORDERS, hashes)):
            same = (
                same_doc
                & (hx[pos, None] == F.pad(hx[:-1], (1, 0))[None, :])
                & (j_dpos >= n)
                & (q_dpos >= n - 1)
            )
            s = s + f[:, i : i + 1] * same

        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        invalid = (lag < 0) | (~same_doc)

        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []
        for i in range(self.n_em):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 10 + i : 11 + i]) * lm[:, emit]
            sim = sim.masked_fill(invalid, -1e5)
            w = sim.softmax(-1)
            # Zero rows where every candidate is invalid (never happens since j == pos is valid & same_doc, but guard!)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features += [peak * 0.1, (w * lm[:, emit]).sum(1, keepdim=True)]
            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, 1)).softmax(1)
        if target is None:
            c = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter, leave, eot: int, eos: int = -1) -> torch.Tensor:
    if enter is None or leave is None:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == int(enter), idx, 0).cummax(0).values
    end_m = (ids == int(leave)) | (ids == int(eot))
    if eos is not None and int(eos) >= 0:
        end_m = end_m | (ids == int(eos))
    end = torch.where(end_m, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
