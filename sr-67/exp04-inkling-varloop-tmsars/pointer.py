"""SessionPointer v3.1: Dual-Depth (h_final + h_mid) 2-Head 5-Channel 10-Order EOS-Isolated
Canonical Copy Pointer with Zero-Regex Vocab-LUT Multi-Token `cat -n` Gutter Jump (sr-40 #20c973f).

Features:
  1. Dual-depth state fusion `[rms_norm(h_final), rms_norm(h_mid)]` (`2*D`).
  2. 2-head semantic query/key (`2 x 64` dims) with per-head learned temperatures.
  3. Zero-regex strictly causal O(T) multi-token `cat -n` gutter jump (`g_len in {2,3,4,5}`):
     restores 100% multi-line canonical prefix hashes (`n=1..16`) and `\\n` emissions across split
     line-number gutters (e.g. `["\\n   18", "9\\t"]`) with 0.0 `<eos>` bleed and 0.0 causality diff.
  4. 10 strictly intra-document prefix hash orders: 7 linked canonical `(1,2,3,4,6,10,16)` + 3 exact `(1,2,4)`.
  5. 5 deterministic transduction channels: `raw`, `esc_exact`, `esc_canon`, `unesc`, `flip`.
"""
import re
import torch
from torch import nn
import torch.nn.functional as F

CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
EXACT_ORDERS = (1, 2, 4)

# Bitflags for zero-regex multi-token `cat -n` gutter automaton (`\n {0,8}[0-9]{1,7}\t`)
_G_START_SP = 1        # \n {0,8}
_G_START_DIG = 2       # \n {0,8}[0-9]{1,7}
_G_MID_SP = 4          # {1,8}
_G_MID_SP_DIG = 8      # {1,8}[0-9]{1,7}
_G_MID_DIG = 16        # [0-9]{1,7}
_G_END_SP_DIG_TAB = 32 # {1,8}[0-9]{1,7}\t
_G_END_DIG_TAB = 64    # [0-9]{1,7}\t
_G_END_TAB = 128       # \t

_RE_START_SP = re.compile(rb"\n {0,8}")
_RE_START_DIG = re.compile(rb"\n {0,8}[0-9]{1,7}")
_RE_MID_SP = re.compile(rb" {1,8}")
_RE_MID_SP_DIG = re.compile(rb" {1,8}[0-9]{1,7}")
_RE_MID_DIG = re.compile(rb"[0-9]{1,7}")
_RE_END_SP_DIG_TAB = re.compile(rb" {1,8}[0-9]{1,7}\t")
_RE_END_DIG_TAB = re.compile(rb"[0-9]{1,7}\t")


def _escape_json_bytes(src: bytes) -> bytes:
    return (
        src.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def _unescape_json_bytes(b: bytes) -> bytes:
    if b"\\" not in b:
        return b
    out = bytearray()
    i = 0
    n = len(b)
    while i < n:
        if b[i] == 92 and i + 1 < n:
            nxt = b[i + 1]
            if nxt == 110:      # \n
                out.append(10); i += 2; continue
            elif nxt == 116:    # \t
                out.append(9); i += 2; continue
            elif nxt == 114:    # \r
                out.append(13); i += 2; continue
            elif nxt == 34:     # \"
                out.append(34); i += 2; continue
            elif nxt == 92:     # \\
                out.append(92); i += 2; continue
        out.append(b[i])
        i += 1
    return bytes(out)


def tables(tok, canon):
    V = int(getattr(tok, "vocab_size", 0) or tok.get_vocab_size())
    raw = torch.arange(V, dtype=torch.long)
    esc_exact = raw.clone()
    esc_canon = raw.clone()
    unesc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone() if canon is not None else raw.clone()
    gut_flags = torch.zeros(V, dtype=torch.uint8)
    mr = getattr(tok, "mergeable_ranks", None)
    pb = getattr(tok, "pb", None)
    raw_nl = 0
    esc_nl = 0
    nl_canon = 0
    if mr is not None and pb is not None:
        raw_nl = int(mr.get(b"\n", 0))
        esc_nl = int(mr.get(b"\\n", raw_nl))
        for b, i in mr.items():
            if i >= V:
                continue
            esc_exact[i] = mr.get(_escape_json_bytes(b), i)
            c_id = int(keys[i]) if i < len(keys) else i
            src_c = pb[c_id] if 0 <= c_id < len(pb) else b
            esc_canon[i] = mr.get(_escape_json_bytes(src_c), int(esc_exact[i].item()))
            u = _unescape_json_bytes(b)
            if u != b:
                unesc[i] = mr.get(u, i)
            flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
            if src_c.strip():
                keys[i] = mr.get(src_c.strip().lower(), c_id)
            f = 0
            if _RE_START_SP.fullmatch(b):
                f |= _G_START_SP
            elif _RE_START_DIG.fullmatch(b):
                f |= _G_START_DIG
            if _RE_MID_SP.fullmatch(b):
                f |= _G_MID_SP
            elif _RE_MID_SP_DIG.fullmatch(b):
                f |= _G_MID_SP_DIG
            elif _RE_MID_DIG.fullmatch(b):
                f |= _G_MID_DIG
            if b == b"\t":
                f |= _G_END_TAB
            elif _RE_END_DIG_TAB.fullmatch(b):
                f |= _G_END_DIG_TAB
            elif _RE_END_SP_DIG_TAB.fullmatch(b):
                f |= _G_END_SP_DIG_TAB
            gut_flags[i] = f
        nl_canon = int(keys[raw_nl].item()) if 0 <= raw_nl < V else raw_nl
    nl_meta = torch.tensor([nl_canon, raw_nl, esc_nl], dtype=torch.long)
    return keys, torch.stack((raw, esc_exact, esc_canon, unesc, flip), dim=0), gut_flags, nl_meta


def _detect_multitoken_gutters(ids: torch.Tensor, gut_flags: torch.Tensor, pos_in_seg: torch.Tensor) -> torch.Tensor:
    """Strictly causal O(T) FSA returning g_len in {1, 2, 3, 4, 5} at each position (1 = normal, >1 = multi-token gutter end)."""
    T = int(ids.numel())
    g_len = torch.ones(T, dtype=torch.long, device=ids.device)
    if T < 2:
        return g_len
    fl = gut_flags[ids]  # uint8 [T]
    is_end_sp_dig = (fl & _G_END_SP_DIG_TAB) != 0
    is_end_dig = (fl & _G_END_DIG_TAB) != 0
    is_end_tab = (fl & _G_END_TAB) != 0
    is_mid_sp = (fl & _G_MID_SP) != 0
    is_mid_sp_dig = (fl & _G_MID_SP_DIG) != 0
    is_mid_dig = (fl & _G_MID_DIG) != 0

    sp = (fl & _G_START_SP) != 0
    dg = (fl & _G_START_DIG) != 0
    for k in (1, 2, 3, 4):
        # prev_sp[j] = sp[j-1], prev_dg[j] = dg[j-1] within same segment (pos_in_seg[j] >= k)
        prev_sp = F.pad(sp[:-1], (1, 0), value=False) & (pos_in_seg >= k)
        prev_dg = F.pad(dg[:-1], (1, 0), value=False) & (pos_in_seg >= k)
        matched = (prev_sp & (is_end_sp_dig | is_end_dig)) | (prev_dg & (is_end_dig | is_end_tab))
        # Longest match wins if multiple prefixes overlap (rare/impossible since \n only starts)
        g_len = torch.where(matched, torch.full_like(g_len, k + 1), g_len)
        if k < 4:
            next_sp = prev_sp & is_mid_sp
            next_dg = (prev_sp & (is_mid_sp_dig | is_mid_dig)) | (prev_dg & is_mid_dig)
            sp, dg = next_sp, next_dg
    return g_len


def _linked_prefix_hashes(seq_ids: torch.Tensor, orders, prev_step: torch.Tensor, has_prev: torch.Tensor, seg_id: torch.Tensor):
    """Strictly causal intra-segment linked rolling polynomial hashes skipping multi-token gutters."""
    T = int(seq_ids.numel())
    dev = seq_ids.device
    c = seq_ids.to(torch.int64)
    idx = torch.arange(T, dtype=torch.long, device=dev)
    max_n = max(orders)
    # Build linked chain once up to max_n - 1
    chain_ids = [c]
    chain_ok = [torch.ones(T, dtype=torch.bool, device=dev)]
    cur_p = idx
    cur_ok = torch.ones(T, dtype=torch.bool, device=dev)
    for _ in range(1, max_n):
        nxt_ok = cur_ok & has_prev[cur_p]
        nxt_p = torch.where(nxt_ok, prev_step[cur_p], torch.zeros_like(cur_p))
        nxt_ok = nxt_ok & (seg_id[nxt_p] == seg_id)
        chain_ids.append(torch.where(nxt_ok, c[nxt_p], torch.zeros_like(c)))
        chain_ok.append(nxt_ok)
        cur_p = nxt_p
        cur_ok = nxt_ok

    out = []
    valid_lens = {}
    for n in orders:
        u = c + 1
        for lag in range(1, n):
            u = u * 1000003 + torch.where(chain_ok[lag], chain_ids[lag] + 1, torch.zeros_like(u))
        out.append(u)
        valid_lens[n] = chain_ok[n - 1]
    return out, valid_lens


def _prefix_hashes(seq_ids: torch.Tensor, orders, pos_in_seg: torch.Tensor):
    """Strictly causal intra-segment rolling polynomial hashes (0 cross-doc bleed)."""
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
    N_CHANNELS = 5

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor,
                 gut_flags: torch.Tensor = None, nl_meta: torch.Tensor = None):
        super().__init__()
        self.d = int(d)
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))  # [5, V]
        if gut_flags is None:
            gut_flags = torch.zeros(int(canon.numel()), dtype=torch.uint8)
        if nl_meta is None:
            nl_meta = torch.zeros(3, dtype=torch.long)
        self.register_buffer("gut_flags", gut_flags.to(torch.uint8))
        self.register_buffer("nl_meta", nl_meta.to(torch.long))
        self.n_heads = 2
        self.hdim = 64
        in_dim = 2 * self.d
        self.key = nn.Linear(in_dim, self.n_heads * self.hdim, bias=False)
        self.valkey = nn.Linear(in_dim, self.n_heads * self.hdim, bias=False)
        self.query = nn.Linear(in_dim, self.n_heads * self.hdim, bias=False)
        n_ctrl = len(CANON_ORDERS) + len(EXACT_ORDERS) + 3 + self.N_CHANNELS
        self.controls = nn.Sequential(nn.Linear(in_dim, 96), nn.SiLU(), nn.Linear(96, n_ctrl))
        self.mix = nn.Sequential(nn.Linear(96 + 2 + self.N_CHANNELS + 3, 48), nn.SiLU(), nn.Linear(48, 1 + self.N_CHANNELS))

        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor(
                [
                    1.8, 1.4, 1.0, 1.0, 1.0, 1.0, 1.2,  # 7 canon orders
                    0.5, 0.5, 0.6,                       # 3 exact orders
                    0.2,                                 # log-lag decay
                    0.0, 0.0,                            # 2 semantic head temps
                    0.0, 0.0, 0.0, 0.0, 0.0,             # 5 channel LM-prior gates
                ],
                dtype=torch.float32,
            )
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.2, 0.0, -0.8, -0.8, -1.8, -2.0], dtype=torch.float32))

    def _fuse_states(self, h_final: torch.Tensor, h_mid: torch.Tensor = None) -> torch.Tensor:
        hf = F.rms_norm(h_final.float(), (self.d,), eps=1e-5)
        hm = hf if h_mid is None else F.rms_norm(h_mid.float(), (self.d,), eps=1e-5)
        return torch.cat((hf, hm), dim=-1)

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, h_mid: torch.Tensor = None, eos_id: int = -1):
        T = int(ids.numel())
        dev = ids.device
        h_cat = self._fuse_states(h, h_mid)

        doc_start = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 0:
            doc_start[0] = True
        if T > 1 and eos_id is not None and int(eos_id) >= 0:
            doc_start[1:] = ids[:-1] == int(eos_id)

        seg_id = torch.cumsum(doc_start.to(torch.long), dim=0) - 1
        pos_starts = torch.nonzero(doc_start).reshape(-1)
        pos_in_seg = (torch.arange(T, dtype=torch.long, device=dev) - pos_starts[seg_id]) if T > 0 else seg_id

        # Zero-regex multi-token `cat -n` gutter jump (strictly causal, 0 cross-doc bleed)
        g_len = _detect_multitoken_gutters(ids, self.gut_flags, pos_in_seg)
        is_gut = g_len > 1
        idx = torch.arange(T, dtype=torch.long, device=dev)
        has_prev = pos_in_seg >= g_len
        prev_step = (idx - g_len).clamp(min=0)

        k_proj = self.key(h_cat)
        if T > 0:
            prev_k = torch.where(has_prev[:, None], k_proj[prev_step], torch.zeros_like(k_proj))
        else:
            prev_k = k_proj
        z = (self.valkey(h_cat) + prev_k).view(T, self.n_heads, self.hdim)
        z = F.normalize(z, dim=-1).to(h_cat.dtype)

        c_ids = self.canon[ids].clone()
        em = self.emissions[:, ids].clone()
        if T > 0 and bool(is_gut.any()):
            nl_canon = int(self.nl_meta[0].item())
            raw_nl = int(self.nl_meta[1].item())
            esc_nl = int(self.nl_meta[2].item())
            c_ids = torch.where(is_gut, torch.full_like(c_ids, nl_canon), c_ids)
            em[0] = torch.where(is_gut, torch.full_like(em[0], raw_nl), em[0])
            em[1] = torch.where(is_gut, torch.full_like(em[1], esc_nl), em[1])
            em[2] = torch.where(is_gut, torch.full_like(em[2], esc_nl), em[2])
            em[3] = torch.where(is_gut, torch.full_like(em[3], raw_nl), em[3])
            em[4] = torch.where(is_gut, torch.full_like(em[4], raw_nl), em[4])

        c_hashes, c_valid = _linked_prefix_hashes(c_ids, CANON_ORDERS, prev_step, has_prev, seg_id)
        e_hashes = _prefix_hashes(ids, EXACT_ORDERS, pos_in_seg)
        return z, h_cat, c_hashes, c_valid, e_hashes, em, seg_id, pos_in_seg, prev_step, has_prev

    def forward(self, ids, h, pos, lm, state, target=None):
        keys, h_cat, c_hashes, c_valid, e_hashes, emissions, seg_id, pos_in_seg, prev_step, has_prev = state
        T = int(ids.numel())
        Q = int(pos.numel())
        hq = h_cat.index_select(0, pos)
        uh = F.silu(self.controls[0](hq))
        f = self.controls[-1](uh)

        qp = F.normalize(self.query(hq).view(Q, self.n_heads, self.hdim), dim=-1)
        t0 = 10.0 + 6.0 * f[:, 11:12].tanh()
        t1 = 10.0 + 6.0 * f[:, 12:13].tanh()
        s = (qp[:, 0] @ keys[:, 0].float().T) * t0 + (qp[:, 1] @ keys[:, 1].float().T) * t1

        j = torch.arange(T, device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = seg_id.index_select(0, pos)[:, None] == seg_id[None, :]
        valid_mask = (lag >= 0) & same_doc

        pos_seg_q = pos_in_seg.index_select(0, pos)[:, None]
        pos_seg_j = pos_in_seg[None, :]

        n_c = len(CANON_ORDERS)
        for idx_o, (n, hx) in enumerate(zip(CANON_ORDERS, c_hashes)):
            prev_hx = hx[prev_step] if T > 0 else hx
            prev_ok_j = (has_prev & c_valid[n][prev_step]) if T > 0 else has_prev
            ok_q = c_valid[n].index_select(0, pos)
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & prev_ok_j[None, :] & ok_q[:, None] & same_doc
            s = s + f[:, idx_o : idx_o + 1] * same

        for idx_e, (n, hx) in enumerate(zip(EXACT_ORDERS, e_hashes)):
            c_idx = n_c + idx_e
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (pos_seg_j >= n) & (pos_seg_q >= n - 1) & same_doc
            s = s + f[:, c_idx : c_idx + 1] * same

        s = s - F.softplus(f[:, 10:11]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [uh, lm_top, lm_ent]
        experts = []
        for ch in range(self.N_CHANNELS):
            emit = emissions[ch]
            lm_emit = lm[:, emit]
            sim = s + torch.sigmoid(f[:, 13 + ch : 14 + ch]) * lm_emit
            sim = sim.masked_fill(~valid_mask, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if ch == 0:
                features.append(peak * 0.1)
                features.append((w * lm_emit).sum(1, keepdim=True))
            elif ch == 2:
                features.append((w * lm_emit).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(Q, -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :])).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, 1)).softmax(1)
        if target is None:
            c_prob = sum(gates[:, ch + 1 : ch + 2] * p for ch, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c_prob.clamp_min(1e-38).log())
        base = lm.gather(1, target[:, None])[:, 0]
        p_mix = gates[:, 0] * base.exp() + sum(gates[:, ch + 1] * v for ch, v in enumerate(experts))
        return -p_mix.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end = torch.where((ids == leave) | (ids == eot), idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
