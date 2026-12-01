"""SessionPointer-V2: 2-head, 4-view, causal field-conditioned sparse-query copy head."""
import torch
from torch import nn
import torch.nn.functional as F


def _unescape_json_bytes(b: bytes) -> bytes:
    """Invert common RFC-8259 escapes inside a single BPE token (\\n->\n, \\t->\t, \\r->\r, \\"->", \\\\->\\)."""
    if b'\\' not in b:
        return b
    out = bytearray()
    i = 0
    n = len(b)
    while i < n:
        ch = b[i]
        if ch == 92 and i + 1 < n:  # '\\'
            nx = b[i + 1]
            if nx == 110:  # n
                out.append(10)
                i += 2
                continue
            if nx == 116:  # t
                out.append(9)
                i += 2
                continue
            if nx == 114:  # r
                out.append(13)
                i += 2
                continue
            if nx == 34:  # "
                out.append(34)
                i += 2
                continue
            if nx == 92:  # \
                out.append(92)
                i += 2
                continue
        out.append(ch)
        i += 1
    return bytes(out)


def tables(tok, canon):
    """Build canonical key lookup and 4-view emission table (raw, esc, deesc, flip)."""
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    deesc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    for b, i in mr.items():
        # When reproducing a viewed file inside JSON, line-number gutters collapse to '\n'.
        src = tok.pb[int(keys[i])]
        e = (
            src.replace(b'\\', b'\\\\')
            .replace(b'"', b'\\"')
            .replace(b'\n', b'\\n')
            .replace(b'\r', b'\\r')
            .replace(b'\t', b'\\t')
        )
        esc[i] = mr.get(e, i)
        d = _unescape_json_bytes(b)
        deesc[i] = mr.get(d, i)
        flip[i] = mr.get(b[1:] if b.startswith(b' ') else b' ' + b, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, deesc, flip))


_FIELD_KEYS = (
    (1, b'"old_str":'),
    (2, b'"new_str":'),
    (3, b'"path":'),
    (4, b'"command":'),
    (5, b'"file_text":'),
)


def extract_field_ids(ids_list, pb, en_id: int, ex_id: int, eot_id: int) -> torch.Tensor:
    """Strictly causal per-position JSON tool_args field id in {0..5}.

    Position i depends ONLY on ids_list[0..i] (never peeks at i+1).
    0=none/other, 1=old_str, 2=new_str, 3=path, 4=command, 5=file_text.
    """
    n = len(ids_list)
    out = [0] * n
    in_call = False
    cur = 0
    tail = b""
    for i, tid in enumerate(ids_list):
        if tid == en_id:
            in_call = True
            cur = 0
            tail = b""
        elif tid == ex_id or tid == eot_id:
            in_call = False
            cur = 0
            tail = b""
        elif in_call:
            if 0 <= tid < len(pb):
                tail = (tail + pb[tid])[-48:]
            for fid, key in _FIELD_KEYS:
                if key in tail:
                    cur = fid
        out[i] = cur
    return torch.tensor(out, dtype=torch.long)


class SessionPointer(nn.Module):
    """2-head, 4-view (raw/esc/deesc/flip), causal field-conditioned sparse-query copy head."""

    N_HEADS = 2
    HEAD_DIM = 64
    N_VIEWS = 4
    N_FIELDS = 6

    def __init__(self, d, canon, emissions):
        super().__init__()
        H = self.N_HEADS
        K = self.HEAD_DIM
        E = int(emissions.shape[0])
        self.n_views = E
        self.register_buffer('canon', canon)
        self.register_buffer('emissions', emissions)
        self.key = nn.Linear(d, H * K, bias=False)
        self.valkey = nn.Linear(d, H * K, bias=False)
        self.query = nn.Linear(d, H * K, bias=False)
        # Per-head controls: 6 ngram weights + 1 decay + 1 temp + E lm-guide biases = 8 + E
        ctrl_per_head = 8 + E
        self.ctrl_per_head = ctrl_per_head
        self.controls = nn.Sequential(
            nn.Linear(d + self.N_FIELDS, 96),
            nn.SiLU(),
            nn.Linear(96, H * ctrl_per_head),
        )
        # Mix features: 96 (ctrl hidden) + 6 (field onehot) + 2 (lm_top, lm_ent)
        # + H * (E peak-lse + 2 raw stats)
        n_experts = H * E
        mix_in = 96 + self.N_FIELDS + 2 + H * (E + 2)
        self.mix = nn.Sequential(
            nn.Linear(mix_in, 48),
            nn.SiLU(),
            nn.Linear(48, 1 + n_experts),
        )
        nn.init.zeros_(self.controls[-1].weight)
        # Head 0: verbatim long-range copy; Head 1: short-range/semantic/identifier copy
        b0 = [2.0, 1.6, 1.2, 1.0, 1.0, 1.0, 0.15, 0.0] + [0.0] * E
        b1 = [1.2, 0.8, 0.5, 0.3, 0.2, 0.1, 0.55, 0.35] + [0.3] * E
        self.controls[-1].bias.data.copy_(torch.tensor(b0 + b1, dtype=torch.float32))
        nn.init.zeros_(self.mix[-1].weight)
        # LM base starts dominant (+2.2); raw/esc slightly favored over deesc/flip
        mix_b = [2.2]
        for h_i in range(H):
            if E == 4:
                mix_b += [0.0, -0.8, -1.8, -1.8] if h_i == 0 else [-0.6, -1.2, -2.0, -2.0]
            else:
                mix_b += [0.0] + [-1.2] * (E - 1)
        self.mix[-1].bias.data.copy_(torch.tensor(mix_b, dtype=torch.float32))

    def prepare(self, ids, h):
        h = h.float()
        H, K = self.N_HEADS, self.HEAD_DIM
        z = self.valkey(h) + F.pad(self.key(h)[:-1], (0, 0, 1, 0))
        z = F.normalize(z.view(-1, H, K), dim=-1)
        c = self.canon[ids]
        hashes = []
        for n in (1, 2, 3, 4, 6, 10):
            u = c + 1
            for lag in range(1, n):
                if lag < len(c):
                    u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:len(c)] + 1
                else:
                    u = u * 1000003
            hashes.append(u)
        return z, hashes, self.emissions[:, ids]

    def forward(self, ids, h, pos, lm, state, target=None, field_ids=None):
        keys, hashes, emissions = state
        H, K, E = self.N_HEADS, self.HEAD_DIM, self.n_views
        hq = h[pos].float()
        if field_ids is not None:
            f_oh = F.one_hot(field_ids[pos].clamp(0, self.N_FIELDS - 1), num_classes=self.N_FIELDS).float()
        else:
            f_oh = torch.zeros((len(pos), self.N_FIELDS), dtype=torch.float32, device=hq.device)
        u_hid = F.silu(self.controls[0](torch.cat((hq, f_oh), dim=-1)))
        f_all = self.controls[-1](u_hid).view(len(pos), H, self.ctrl_per_head)
        qp = F.normalize(self.query(hq).view(len(pos), H, K), dim=-1)

        T = len(ids)
        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        log_lag = torch.log1p(lag.clamp_min(0).float())

        # Compute 6 canonical n-gram match masks ONCE and share across heads
        sames = []
        for n, hx in zip((1, 2, 3, 4, 6, 10), hashes):
            same = (hx[pos, None] == F.pad(hx[:-1], (1, 0))[None, :]) & (j >= n) & (pos[:, None] >= n - 1)
            sames.append(same)

        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [u_hid, f_oh, lm_top, lm_ent]
        experts = []

        # Pre-gather lm[:, emit] per view once (shared across heads!)
        lm_views = [lm[:, emissions[e]] for e in range(E)]

        for h_i in range(H):
            fh = f_all[:, h_i, :]
            s = (qp[:, h_i, :] @ keys[:, h_i, :].T) * (12.0 + 8.0 * fh[:, 7:8].tanh())
            for k_i, same in enumerate(sames):
                s = s + fh[:, k_i:k_i + 1] * same
            s = s - F.softplus(fh[:, 6:7]) * 0.4 * log_lag
            for e in range(E):
                emit = emissions[e]
                lm_e = lm_views[e]
                sim = s + torch.sigmoid(fh[:, 8 + e:9 + e]) * lm_e
                sim = sim.masked_fill(lag < 0, -1e5)
                w = sim.softmax(-1)
                peak = sim.amax(1, keepdim=True)
                features.append(peak - sim.logsumexp(1, keepdim=True))
                if e == 0:
                    features += [peak * 0.1, (w * lm_e).sum(1, keepdim=True)]
                if target is None:
                    votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(len(pos), -1), w)
                else:
                    votes = (w * (target[:, None] == emit)).sum(1)
                experts.append(votes)

        gates = self.mix(torch.cat(features, 1)).softmax(1)
        if target is None:
            c = sum(gates[:, i + 1:i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids, enter, leave, eot):
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end = torch.where((ids == leave) | (ids == eot), idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
