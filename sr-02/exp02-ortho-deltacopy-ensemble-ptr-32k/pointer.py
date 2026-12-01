"""5-View, 5-Zone, <eos>-Isolated Sparse-Query Session Pointer conditioned on single or dual-trunk hidden states."""
import torch
from torch import nn
import torch.nn.functional as F

CANON_LENS = (1, 2, 3, 4, 6, 10, 16)
EXACT_LENS = (1, 2, 5)
N_HASH = len(CANON_LENS) + len(EXACT_LENS)  # 10
N_VIEWS = 5  # raw, esc_exact, unesc, esc_canon, flip
N_ZONES = 5  # 0:other/sys, 1:user, 2:think, 3:tool_call, 4:tool_response
D_QK = 96


def _json_esc_bytes(b: bytes) -> bytes:
    return (
        b.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def _json_unesc_bytes(b: bytes) -> bytes:
    # Order matters: unescape 2-byte escapes without double-unescaping `\\n`
    placeholder = b"\x00"
    if placeholder in b:
        return b
    return (
        b.replace(b"\\\\", placeholder)
        .replace(b'\\"', b'"')
        .replace(b"\\n", b"\n")
        .replace(b"\\r", b"\r")
        .replace(b"\\t", b"\t")
        .replace(placeholder, b"\\")
    )


def tables(tok, canon):
    """Builds `(keys, emissions)` for 5 complementary deterministic copy views:
      0: `raw`       — verbatim token `b`
      1: `esc_exact` — JSON-escaped exact token `b` (`\n -> \\n`, AND already-escaped `\\n -> \\\\n`)
      2: `unesc`     — JSON-unescaped token `b` (`\\n -> \n`, `\\" -> "`)
      3: `esc_canon` — gutter-stripped canonical `src_c` then JSON-escaped (`\n  42\t -> \n -> \\n`)
      4: `flip`      — leading-space toggle (`" foo"` <-> `"foo"`)
    """
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    esc_exact = raw.clone()
    unesc = raw.clone()
    esc_canon = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    pb = tok.pb
    for b, i in mr.items():
        e_raw = _json_esc_bytes(b)
        esc_exact[i] = mr.get(e_raw, i)

        c_id = int(keys[i]) if i < len(keys) else i
        src_c = pb[c_id] if 0 <= c_id < len(pb) else b
        e_can = _json_esc_bytes(src_c)
        if e_can == e_raw:
            e_can = _json_esc_bytes(e_raw)
        esc_canon[i] = mr.get(e_can, int(esc_exact[i]))

        u1 = _json_unesc_bytes(b)
        unesc[i] = mr.get(u1, i)

        fl = b[1:] if b.startswith(b" ") else (b" " + b)
        flip[i] = mr.get(fl, i)

        if src_c.strip():
            keys[i] = mr.get(src_c.strip().lower(), c_id)
    emissions = torch.stack((raw, esc_exact, unesc, esc_canon, flip), dim=0)
    return keys, emissions


def build_zone_ids(tok) -> dict:
    def _tid(s: str) -> int:
        v = tok.token_to_id(s)
        return -1 if v is None else int(v)

    u_ids = tok.encode("user")
    return {
        "eos": int(tok.eos_id),
        "eot": _tid("<|eot_id|>"),
        "sh": _tid("<|start_header_id|>"),
        "eh": _tid("<|end_header_id|>"),
        "tc_enter": _tid("<tool_call>"),
        "tc_leave": _tid("</tool_call>"),
        "tr_enter": _tid("<tool_response>"),
        "tr_leave": _tid("</tool_response>"),
        "th_enter": _tid("<think>"),
        "th_leave": _tid("</think>"),
        "user_tok0": int(u_ids[0]) if len(u_ids) == 1 else -1,
    }


def compute_source_zones(ids: torch.Tensor, zids: dict) -> torch.Tensor:
    """Strictly causal vectorized source-zone tagging (`0..4`) with exact `<eos>` reset."""
    T = ids.numel()
    dev = ids.device
    zones = torch.zeros(T, dtype=torch.long, device=dev)
    if T == 0:
        return zones
    idx = torch.arange(1, T + 1, dtype=torch.long, device=dev)
    eos = zids["eos"]
    eot = zids["eot"]
    eos_m = ids == eos
    eot_m = (ids == eot) if eot >= 0 else torch.zeros_like(eos_m)
    turn_end = eos_m | eot_m

    # Zone 1: user message body (`<|start_header_id|> user <|end_header_id|> ... <|eot_id|>`)
    sh, eh, u0 = zids["sh"], zids["eh"], zids["user_tok0"]
    if sh >= 0 and eh >= 0 and u0 >= 0 and T >= 3:
        u_hdr = torch.zeros(T, dtype=torch.bool, device=dev)
        u_hdr[2:] = (ids[:-2] == sh) & (ids[1:-1] == u0) & (ids[2:] == eh)
        u_open = torch.where(u_hdr, idx, 0).cummax(0).values
        u_close = torch.where(turn_end | (ids == sh), idx, 0).cummax(0).values
        zones = torch.where(u_open > u_close, 1, zones)

    # Zone 2: `<think> ... </think>`
    th_en, th_ex = zids["th_enter"], zids["th_leave"]
    if th_en >= 0 and th_ex >= 0:
        th_open = torch.where(ids == th_en, idx, 0).cummax(0).values
        th_close = torch.where(turn_end | (ids == th_ex), idx, 0).cummax(0).values
        zones = torch.where(th_open > th_close, 2, zones)

    # Zone 3: `<tool_call> ... </tool_call>`
    tc_en, tc_ex = zids["tc_enter"], zids["tc_leave"]
    if tc_en >= 0 and tc_ex >= 0:
        tc_open = torch.where(ids == tc_en, idx, 0).cummax(0).values
        tc_close = torch.where(turn_end | (ids == tc_ex), idx, 0).cummax(0).values
        zones = torch.where(tc_open > tc_close, 3, zones)

    # Zone 4: `<tool_response> ... </tool_response>`
    tr_en, tr_ex = zids["tr_enter"], zids["tr_leave"]
    if tr_en >= 0 and tr_ex >= 0:
        tr_open = torch.where(ids == tr_en, idx, 0).cummax(0).values
        tr_close = torch.where(turn_end | (ids == tr_ex), idx, 0).cummax(0).values
        zones = torch.where(tr_open > tr_close, 4, zones)

    return zones


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1) -> torch.Tensor:
    if enter < 0 or leave < 0 or ids.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_m = (ids == leave) | (ids == eot)
    if eos >= 0:
        end_m = end_m | (ids == eos)
    end = torch.where(end_m, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()


def concat_member_hidden(h_list, eps: float = 1e-6) -> torch.Tensor:
    """Concatenates RMS-normalized hidden states across 1 or more trunks so scales match."""
    if len(h_list) == 1:
        h0 = h_list[0]
        return F.rms_norm(h0.float(), (h0.shape[-1],), eps=eps).to(h0.dtype)
    parts = [F.rms_norm(h.float(), (h.shape[-1],), eps=eps) for h in h_list]
    return torch.cat(parts, dim=-1).to(h_list[0].dtype)


class DualSessionPointer5V(nn.Module):
    """5-view, 5-zone, <eos>-isolated sparse-query session copy mixture head."""

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, zone_ids: dict):
        super().__init__()
        self.d = int(d)
        self.zone_ids = dict(zone_ids)
        self.register_buffer("canon", canon)
        self.register_buffer("emissions", emissions)
        self.key = nn.Linear(self.d, D_QK, bias=False)
        self.valkey = nn.Linear(self.d, D_QK, bias=False)
        self.query = nn.Linear(self.d, D_QK, bias=False)
        # 22 controls: 10 hash weights + 1 recency + 1 temp + 5 view LM weights + 5 source-zone biases
        n_ctrl = N_HASH + 2 + N_VIEWS + N_ZONES  # 22
        self.controls = nn.Sequential(nn.Linear(self.d, 64), nn.SiLU(), nn.Linear(64, n_ctrl))
        # Mix features: 64 silu(u) + lm_top(1) + lm_ent(1) + 5*(peak-lse) + raw_peak(1) + raw_lm_agree(1) = 73
        self.mix = nn.Sequential(nn.Linear(64 + 9, 40), nn.SiLU(), nn.Linear(40, 1 + N_VIEWS))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([
                2.0, 1.5, 1.1, 1.0, 1.0, 1.0, 0.9,  # 7 canonical prefix hashes (1,2,3,4,6,10,16)
                0.5, 0.8, 1.1,                       # 3 exact prefix hashes (1,2,5)
                0.2,                                 # recency decay (idx 10)
                0.0,                                 # attention temperature (idx 11)
                0.0, 0.0, 0.0, 0.0, 0.0,             # 5 view LM-prior sigmoid logits (idx 12..16)
                0.0, 0.15, 0.05, -0.15, 0.35,        # 5 zone biases (idx 17..21)
            ])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.2, 0.0, -1.0, -1.8, -2.2, -2.0]))

    def gate_parameters(self):
        """Low-dimensional mixture + control output parameters (~3.8K params) for Stage-2 Wolpert OOF fine-tuning."""
        return list(self.mix.parameters()) + list(self.controls[-1].parameters())

    def prepare(self, ids: torch.Tensor, h: torch.Tensor):
        T = ids.numel()
        dev = ids.device
        hf = h.float()
        eos_id = int(self.zone_ids["eos"])

        new_doc = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 1:
            new_doc[1:] = ids[:-1] == eos_id
        new_doc_0 = new_doc.clone()
        if T > 0:
            new_doc_0[0] = True
        doc_id = torch.cumsum(new_doc.to(torch.int32), dim=0)
        starts = torch.nonzero(new_doc_0).reshape(-1)
        doc_pos = (
            torch.arange(T, dtype=torch.long, device=dev) - starts[doc_id.long()]
            if T > 0
            else torch.empty(0, dtype=torch.long, device=dev)
        )

        k_prev = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) if T > 0 else self.key(hf)
        if T > 1:
            k_prev = k_prev.masked_fill(new_doc[:, None], 0.0)
        z = self.valkey(hf) + k_prev

        c = self.canon[ids]
        hashes = []
        for n in CANON_LENS:
            u = c + 1
            for lag in range(1, n):
                u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:T] + 1 if lag < T else u * 1000003
            hashes.append((n, u))
        for n in EXACT_LENS:
            u = ids + 1
            for lag in range(1, n):
                u = u * 1000033 + F.pad(ids[:-lag], (lag, 0))[:T] + 1 if lag < T else u * 1000033
            hashes.append((n, u))

        src_zones = compute_source_zones(ids, self.zone_ids)
        return F.normalize(z, dim=-1), hashes, self.emissions[:, ids], doc_id, doc_pos, src_zones

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, emissions, doc_id, doc_pos, src_zones = state
        hq = h[pos].float()
        u = self.controls[0](hq)
        u_act = F.silu(u)
        f = self.controls[-1](u_act)
        qp = F.normalize(self.query(hq), dim=-1)
        i_rec = N_HASH
        i_tmp = N_HASH + 1
        i_v0 = N_HASH + 2
        i_z0 = N_HASH + 2 + N_VIEWS
        s = (qp @ keys.float().T) * (12.0 + 8.0 * f[:, i_tmp:i_tmp + 1].tanh())

        j = torch.arange(len(ids), device=ids.device)
        lag = pos[:, None] - j[None, :]
        same_doc = (doc_id[pos, None] == doc_id[None, :]) & (ids[None, :] != int(self.zone_ids["eos"]))
        q_dpos = doc_pos[pos, None]
        j_dpos = doc_pos[None, :]

        for i, (n, hx) in enumerate(hashes):
            prev_hx = F.pad(hx[:-1], (1, 0))
            same = (hx[pos, None] == prev_hx[None, :]) & same_doc & (j_dpos >= n) & (q_dpos >= n - 1)
            s = s + f[:, i:i + 1] * same

        s = s - F.softplus(f[:, i_rec:i_rec + 1]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        zone_b = f[:, i_z0:i_z0 + N_ZONES].gather(1, src_zones[None, :].expand(len(pos), -1))
        s = s + zone_b

        valid_src = (lag >= 0) & same_doc
        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []
        for i in range(N_VIEWS):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, i_v0 + i:i_v0 + i + 1]) * lm[:, emit]
            sim = sim.masked_fill(~valid_src, -1e5)
            w = sim.softmax(-1) * valid_src.float()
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
            c_prob = sum(gates[:, i + 1:i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c_prob.clamp_min(1e-38).log())
        base = lm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


# Backwards-compatible alias
SessionPointer = DualSessionPointer5V
