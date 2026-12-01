"""Multi-Head Source-Zone-Aware Bijective SessionPointerV2 + 4-Order Intra-Doc Suffix Prior (`sr-09/exp02`).

Upgrades over `sr-45/scaled-pointer-stack` (`pointer.py`) and `sr-46/synthesis-specialist` (`suffix_prior.py`):
  1. Non-mutating Dual Canonical Maps (`surf_can` preserving indentation & case + `lex_can` stripped/lowercased)
     and 4 deterministic surface-byte emissions (`raw`, `json_esc` handling both `cat -n` gutter strip and
     double-escaped strings in `python -c` / heredocs, single-pass `json_unesc`, and `space_flip`).
  2. Strict intra-document `<eos>` isolation (`doc_id` salt / masking) in BOTH `target_odds_v2` and
     `SessionPointerV2`, preventing cross-session suffix collisions in packed batches and multi-doc eval.
  3. 2-Head (`2 x 64 = 128`-dim) 2-hop contextual pointer (`valkey(h_j) + key_p1(h_{j-1}) + key_p2(h_{j-2})`)
     with 8 prefix hash orders (`lex: 1,2,4,8` + `surf: 2,4,8,16`), 5-zone causal source-role bias
     (`sys, user, think, tool_call, tool_response`; addressing `Gumaan 2026` failed-call over-copying),
     `float('-inf')` future/cross-doc masking (`causal_max_diff == 0.0`), and chunked query execution (`<=134 MB`).
"""
import re
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

_RE_GUTTER_BYTES = re.compile(rb"^[\r\n]+ *[0-9]{1,6}\t$")
_DOC_PRIME = 7046029254386353131  # odd 63-bit multiplier for intra-batch doc_id isolation


def rfc8259_escape_bytes(b: bytes) -> bytes:
    out = bytearray()
    for c in b:
        if c == 0x5C:
            out.extend(b"\\\\")
        elif c == 0x22:
            out.extend(b'\\"')
        elif c == 0x0A:
            out.extend(b"\\n")
        elif c == 0x0D:
            out.extend(b"\\r")
        elif c == 0x09:
            out.extend(b"\\t")
        elif c == 0x08:
            out.extend(b"\\b")
        elif c == 0x0C:
            out.extend(b"\\f")
        elif c < 0x20:
            out.extend(f"\\u{c:04x}".encode("ascii"))
        else:
            out.append(c)
    return bytes(out)


def rfc8259_unescape_bytes(b: bytes) -> bytes:
    """Single-pass 1-level RFC-8259 unescaper (`\\\\n` -> `\\n`, `\\n` -> `\n` without chained-replace corruption)."""
    n = len(b)
    if n < 2 or 0x5C not in b:
        return b
    out = bytearray()
    i = 0
    while i < n:
        c = b[i]
        if c == 0x5C and i + 1 < n:
            nxt = b[i + 1]
            if nxt == 0x5C:
                out.append(0x5C)
                i += 2
                continue
            if nxt == 0x22:
                out.append(0x22)
                i += 2
                continue
            if nxt == 0x6E:  # 'n'
                out.append(0x0A)
                i += 2
                continue
            if nxt == 0x72:  # 'r'
                out.append(0x0D)
                i += 2
                continue
            if nxt == 0x74:  # 't'
                out.append(0x09)
                i += 2
                continue
            if nxt == 0x62:  # 'b'
                out.append(0x08)
                i += 2
                continue
            if nxt == 0x66:  # 'f'
                out.append(0x0C)
                i += 2
                continue
        out.append(c)
        i += 1
    return bytes(out)


def build_pointer_tables(tok, canon_lut):
    """Builds `(surf_can [V], lex_can [V], emissions [4, V])` without in-place mutation."""
    surf_can = torch.as_tensor(canon_lut, dtype=torch.long).clone()
    V = int(surf_can.numel())
    if hasattr(tok, "mergeable_ranks") and hasattr(tok, "pb"):
        mr = tok.mergeable_ranks
        pb = list(tok.pb[:V])
        specials_set = set(getattr(tok, "special_tokens", {}).values())
    else:
        pb = [(tok.id_to_token(i) or "").encode("utf-8", errors="ignore") for i in range(V)]
        mr = {pb[i]: i for i in range(V) if pb[i]}
        specials_set = set()

    lex_can = surf_can.clone()
    raw = torch.arange(V, dtype=torch.long)
    json_esc = raw.clone()
    json_unesc = raw.clone()
    space_flip = raw.clone()

    for i in range(V):
        if i in specials_set:
            continue
        b_raw = pb[i] if i < len(pb) else b""
        if not b_raw:
            continue
        c_idx = int(surf_can[i].item())
        b_surf = pb[c_idx] if (0 <= c_idx < len(pb)) else b_raw

        stripped = b_surf.strip()
        if stripped:
            lex_can[i] = int(mr.get(stripped.lower(), c_idx))

        # Emission 1 (`json_esc`): gutter -> `\n` -> `\\n`, raw `\n    ` -> `\\n    `, raw `\\n` -> `\\\\n` (double-esc!)
        b_clean = b"\n" if (_RE_GUTTER_BYTES.match(b_raw) is not None) else b_raw
        e1 = rfc8259_escape_bytes(b_clean)
        cand_esc = mr.get(e1, -1)
        if cand_esc < 0 or cand_esc >= V or cand_esc in specials_set:
            e_surf = rfc8259_escape_bytes(b_surf)
            cand_esc = mr.get(e_surf, i)
        if 0 <= cand_esc < V and cand_esc not in specials_set:
            json_esc[i] = int(cand_esc)

        # Emission 2 (`json_unesc`): `\\n    ` -> `\n    `, `\\\\n` -> `\\n`, `\"` -> `"`
        u1 = rfc8259_unescape_bytes(b_raw)
        if u1 != b_raw:
            cand_un = mr.get(u1, -1)
            if 0 <= cand_un < V and cand_un not in specials_set:
                json_unesc[i] = int(cand_un)

        # Emission 3 (`space_flip`): toggle leading `' '`
        b_flp = b_raw[1:] if b_raw.startswith(b" ") else (b" " + b_raw)
        cand_flp = mr.get(b_flp, -1)
        if 0 <= cand_flp < V and cand_flp not in specials_set:
            space_flip[i] = int(cand_flp)

    emissions = torch.stack((raw, json_esc, json_unesc, space_flip), dim=0)
    return surf_can, lex_can, emissions


@torch.no_grad()
def target_odds_v2(
    ids_2d: torch.Tensor,
    tgt_flat: torch.Tensor,
    pos_ids_flat: torch.Tensor,
    surf_can: torch.Tensor,
    lex_can: torch.Tensor,
    emissions: torch.Tensor,
) -> torch.Tensor:
    """4-order intra-document stop-gradient suffix copy odds (`k=2` lexical + `k=4,8,16` surface-exact)."""
    B, N = ids_2d.shape
    if N < 3:
        return torch.zeros_like(tgt_flat, dtype=torch.float32)
    dev = ids_2d.device
    pos = pos_ids_flat.view(B, N)
    tgt = tgt_flat.view(B, N)
    doc_id = torch.cumsum((pos == 0).to(torch.int64), dim=1) - 1
    doc_salt = (doc_id + 1) * _DOC_PRIME

    c_lex = lex_can.index_select(0, ids_2d.reshape(-1)).view(B, N)
    c_surf = surf_can.index_select(0, ids_2d.reshape(-1)).view(B, N)
    esc = emissions[1]
    unesc = emissions[2]
    flp = emissions[3]

    odds = torch.zeros((B, N), device=dev, dtype=torch.float32)
    uniq_base = -(torch.arange(B * N, device=dev, dtype=torch.int64).view(B, N) + 1)

    orders = (
        (2, c_lex, (1.5, 0.45)),
        (4, c_surf, (6.0, 2.2)),
        (8, c_surf, (16.0, 6.5)),
        (16, c_surf, (28.0, 12.0)),
    )
    for k, seq_c, priors in orders:
        if N <= k:
            continue
        h = seq_c + 1
        for lag in range(1, k):
            prev = F.pad(seq_c[:, :-lag], (lag, 0))
            h = h * 1000003 + prev + 1
        h = (h ^ doc_salt) & 0x3FFFFFFFFFFFFFFF
        valid_pos = (pos >= (k - 1)) & (torch.arange(N, device=dev)[None, :] < (N - 1))
        key = torch.where(valid_pos, h, uniq_base)
        order = torch.argsort(key, dim=1, stable=True)
        ks = key.gather(1, order)
        for step, w_p in zip((1, 2), priors):
            if N <= step:
                continue
            same = (ks[:, step:] == ks[:, :-step]) & (ks[:, step:] >= 0)
            src_idx = order[:, :-step]
            dst_idx = order[:, step:]
            same = same & (src_idx < (N - 1)) & (src_idx < dst_idx)
            nxt = ids_2d.gather(1, (src_idx + 1).clamp_max(N - 1))
            y = tgt.gather(1, dst_idx)
            hit = (
                (y == nxt)
                | (y == esc.index_select(0, nxt.reshape(-1)).view_as(nxt))
                | (y == unesc.index_select(0, nxt.reshape(-1)).view_as(nxt))
                | (y == flp.index_select(0, nxt.reshape(-1)).view_as(nxt))
            )
            odds.scatter_add_(1, dst_idx, (same & hit).to(torch.float32) * float(w_p))
    return odds.reshape(-1)


def compute_causal_zones(ids_list, role_tbl: dict) -> np.ndarray:
    """Zero-lookahead causal source-zone tagger (`0:sys/other, 1:user, 2:think, 3:tool_call, 4:tool_response`)."""
    n = len(ids_list)
    zones = np.zeros(n, dtype=np.int64)
    if n == 0:
        return zones
    pb = role_tbl["pb"]
    has_lt_gt = role_tbl["has_lt_gt"]
    eh_id = role_tbl["eh_id"]
    eot_id = role_tbl["eot_id"]
    bos_id = role_tbl["bos_id"]
    eos_id = role_tbl["eos_id"]
    V = len(pb)

    role = 0  # 0:unknown, 1:assistant, 2:user, 3:system, 4:tool
    sub = 0   # 0:none, 1:think, 2:tool_call, 3:tool_response
    in_hdr = False
    tag_win = 0
    tail = b""

    for i in range(n):
        tid = int(ids_list[i])
        if tid < 0 or tid >= V or tid == eos_id or tid == bos_id:
            if tid == eos_id or tid == bos_id:
                role = 0
                sub = 0
                in_hdr = False
                tag_win = 0
                tail = b""
            zones[i] = 0
            continue

        if has_lt_gt[tid] or in_hdr:
            tag_win = 10 if has_lt_gt[tid] else max(tag_win, 4)
        if tag_win > 0:
            b_tok = pb[tid]
            tail = (tail + b_tok)[-64:]
            tag_win -= 1
            if tail.endswith(b"<|start_header_id|>"):
                in_hdr = True
            elif tid == eot_id or tail.endswith(b"<|im_end|>"):
                role = 0
                sub = 0
                in_hdr = False
            elif tid == eh_id:
                in_hdr = False
                if tail.endswith(b"assistant<|end_header_id|>"):
                    role = 1
                    sub = 0
                elif tail.endswith(b"user<|end_header_id|>"):
                    role = 2
                    sub = 0
                elif tail.endswith(b"system<|end_header_id|>"):
                    role = 3
                    sub = 0
                else:
                    role = 4
                    sub = 0
            elif not in_hdr:
                recent = tail[-(len(b_tok) + 16):]
                if b"<|im_start|>system" in recent:
                    role, sub = 3, 0
                elif b"<|im_start|>assistant" in recent:
                    role, sub = 1, 0
                elif b"<|im_start|>user" in recent:
                    role, sub = 2, 0
                elif b"<|im_start|>tool" in recent:
                    role, sub = 4, 0
                elif b"<think>" in recent:
                    sub = 1
                elif sub == 1 and b"</think>" in recent:
                    sub = 0
                elif b"<tool_call>" in recent:
                    sub = 2
                elif sub == 2 and b"</tool_call>" in recent:
                    sub = 0
                elif b"<tool_response>" in recent:
                    sub = 3
                elif sub == 3 and b"</tool_response>" in recent:
                    sub = 0

        if sub == 2:
            zones[i] = 3
        elif sub == 3 or role == 4:
            zones[i] = 4
        elif sub == 1:
            zones[i] = 2
        elif role == 2:
            zones[i] = 1
        else:
            zones[i] = 0
    return zones


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1) -> torch.Tensor:
    """Strictly causal `<tool_call>` query selector: membership of index `t` depends ONLY on `ids[:t+1]`."""
    if ids.numel() == 0 or enter < 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_mask = (ids == leave) | (ids == eot)
    if eos >= 0:
        end_mask = end_mask | (ids == eos)
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()


class SessionPointerV2(nn.Module):
    """2-Head 4-Emission Source-Zone-Aware Intra-Doc Session Pointer conditioned on post-TTA trunk logits."""

    LEX_ORDERS = (1, 2, 4, 8)
    SURF_ORDERS = (1, 2, 4, 8, 16)
    N_HASH = 9
    N_EMIT = 4
    N_ZONES = 5

    def __init__(self, d: int, surf_can: torch.Tensor, lex_can: torch.Tensor, emissions: torch.Tensor):
        super().__init__()
        self.register_buffer("surf_can", surf_can.to(torch.long))
        self.register_buffer("lex_can", lex_can.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))

        self.valkey = nn.Linear(d, 128, bias=False)
        self.key_p1 = nn.Linear(d, 128, bias=False)
        self.key_p2 = nn.Linear(d, 128, bias=False)
        self.query = nn.Linear(d, 128, bias=False)

        # Controls layout (21 scalars):
        #   [0..8]   : 9 hash match bonuses (lex 1,2,4,8; surf 1,2,4,8,16)
        #   [9]      : log-recency slope
        #   [10..11] : head 0 and head 1 temperature scales
        #   [12..15] : 4 emission LM-agreement weights
        #   [16..20] : 5 source-zone biases (sys, user, think, tool_call, tool_response)
        self.controls = nn.Sequential(nn.Linear(d, 96), nn.SiLU(), nn.Linear(96, 21))
        # Mix features: 96 (u) + 2 (lm_top, lm_ent) + 4*2 (peak_margin, lm_agree per emit) + 1 (peak0) = 107 -> 5 gates
        self.mix = nn.Sequential(nn.Linear(96 + 11, 48), nn.SiLU(), nn.Linear(48, 1 + self.N_EMIT))

        nn.init.zeros_(self.controls[-1].weight)
        init_ctrl = torch.tensor([
            1.4, 1.3, 1.0, 0.9,         # lex 1, 2, 4, 8
            0.8, 1.2, 1.2, 1.1, 1.0,    # surf 1, 2, 4, 8, 16
            0.2,                        # recency
            0.1, 0.1,                   # head0, head1 temp
            0.0, 0.0, 0.0, 0.0,         # 4 emission LM agreement gates
            -0.3, 0.0, 0.15, -0.05, 0.25,  # zones: sys(-), user, think(+), tool_call(-), tool_resp(+)
        ])
        self.controls[-1].bias.data.copy_(init_ctrl)
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.2, 0.0, -0.6, -1.6, -2.0]))

    @staticmethod
    def _prefix_hashes(seq_c: torch.Tensor, doc_pos: torch.Tensor, orders):
        T = seq_c.numel()
        out = []
        for n in orders:
            u = seq_c + 1
            for lag in range(1, n):
                if lag < T:
                    prev = F.pad(seq_c[:-lag], (lag, 0))
                    u = u * 1000003 + prev + 1
                else:
                    u = u * 1000003
            # Mask positions where fewer than `n` tokens exist in current document
            u = torch.where(doc_pos >= (n - 1), u, -(torch.arange(T, device=seq_c.device, dtype=torch.int64) + 1))
            out.append(u)
        return out

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, zone_ids: torch.Tensor, eos_id: int):
        T = ids.numel()
        dev = ids.device
        starts = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 0:
            starts[0] = True
        if T > 1:
            starts[1:] = ids[:-1] == int(eos_id)
        doc_keep = ~starts
        pos_starts = torch.nonzero(starts).reshape(-1)
        seg_id = torch.cumsum(starts.to(torch.long), dim=0) - 1
        doc_pos = torch.arange(T, dtype=torch.long, device=dev) - pos_starts[seg_id] if T > 0 else seg_id

        hf = h.float()
        h_p1 = torch.where(doc_keep[:, None], F.pad(hf[:-1], (0, 0, 1, 0)), torch.zeros_like(hf)) if T > 0 else hf
        dk2 = doc_keep & (F.pad(doc_keep[:-1], (1, 0), value=False) if T > 0 else doc_keep)
        h_p2 = torch.where(dk2[:, None], F.pad(hf[:-2], (0, 0, 2, 0)), torch.zeros_like(hf)) if T > 1 else torch.zeros_like(hf)

        z = (self.valkey(hf) + self.key_p1(h_p1) + self.key_p2(h_p2)).view(T, 2, 64)
        keys = F.normalize(z, dim=-1).to(h.dtype)

        c_lex = self.lex_can.index_select(0, ids)
        c_surf = self.surf_can.index_select(0, ids)
        hashes = self._prefix_hashes(c_lex, doc_pos, self.LEX_ORDERS) + self._prefix_hashes(c_surf, doc_pos, self.SURF_ORDERS)
        hashes_prev = [F.pad(hx[:-1], (1, 0), value=-999999999) if T > 0 else hx for hx in hashes]
        emit_seq = self.emissions.index_select(1, ids)
        return keys, hashes, hashes_prev, emit_seq, seg_id, doc_pos, zone_ids.to(device=dev, dtype=torch.long)

    def _forward_chunk(self, ids, h, pos, lm, state, target=None):
        keys, hashes, hashes_prev, emissions, doc_id, doc_pos, zone_ids = state
        T = ids.numel()
        Q = pos.numel()
        hq = h.index_select(0, pos).float()
        u_hid = F.silu(self.controls[0](hq))
        f = self.controls[-1](u_hid)

        qp = F.normalize(self.query(hq).view(Q, 2, 64), dim=-1)
        kf = keys.float()
        s0 = torch.mm(qp[:, 0, :], kf[:, 0, :].t()) * (11.0 + 7.0 * f[:, 10:11].tanh())
        s1 = torch.mm(qp[:, 1, :], kf[:, 1, :].t()) * (11.0 + 7.0 * f[:, 11:12].tanh())
        s = 0.5 * (s0 + s1)

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        same_doc = doc_id.index_select(0, pos)[:, None] == doc_id[None, :]
        valid_src = (lag >= 0) & same_doc

        all_orders = self.LEX_ORDERS + self.SURF_ORDERS
        q_dpos = doc_pos.index_select(0, pos)[:, None]
        j_dpos = doc_pos[None, :]
        for idx_h, (n, hx, hxp) in enumerate(zip(all_orders, hashes, hashes_prev)):
            same = (
                (hx.index_select(0, pos)[:, None] == hxp[None, :])
                & (j_dpos >= n)
                & (q_dpos >= (n - 1))
                & valid_src
            )
            s = s + f[:, idx_h : idx_h + 1] * same.to(torch.float32)

        # Source-zone role bias (`sys, user, think, tool_call, tool_response`) + log-recency decay
        z_bias = f[:, 16:21].gather(1, zone_ids[None, :].expand(Q, -1))
        s = s + z_bias - F.softplus(f[:, 9:10]) * 0.4 * torch.log1p(lag.clamp_min(0).to(torch.float32))

        lm_logp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_logp.amax(dim=1, keepdim=True)
        lm_ent = -(lm_logp.exp() * lm_logp).sum(dim=1, keepdim=True)
        features = [u_hid, lm_top, lm_ent]
        experts = []

        for e_idx in range(self.N_EMIT):
            emit = emissions[e_idx]
            lm_e = lm_logp.index_select(1, emit)
            sim = s + torch.sigmoid(f[:, 12 + e_idx : 13 + e_idx]) * lm_e
            # Guaranteed valid_src[q, pos[q]] == True (`lag == 0` & `same_doc == True`), so `-inf` never NaNs!
            sim = sim.masked_fill(~valid_src, float("-inf"))
            w = torch.softmax(sim, dim=-1)
            peak = sim.amax(dim=1, keepdim=True)
            lse = sim.logsumexp(dim=1, keepdim=True)
            features.append(peak - lse)
            features.append((w * lm_e).sum(dim=1, keepdim=True))
            if e_idx == 0:
                features.append(peak * 0.1)
            if target is None:
                votes = torch.zeros_like(lm_logp).scatter_add_(1, emit[None, :].expand(Q, -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :]).to(torch.float32)).sum(dim=1)
            experts.append(votes)

        gates = torch.softmax(self.mix(torch.cat(features, dim=1)), dim=1)
        if target is None:
            copy_p = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(
                lm_logp + gates[:, :1].clamp_min(1e-15).log(),
                copy_p.clamp_min(1e-38).log(),
            )
        base = lm_logp.gather(1, target[:, None])[:, 0]
        p_mix = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p_mix.clamp_min(1e-36).log(), -base

    def forward(self, ids, h, pos, lm, state, target=None, q_chunk: int = 1024):
        Q = pos.numel()
        if Q == 0:
            if target is None:
                return lm.float()
            z = torch.empty(0, dtype=torch.float32, device=ids.device)
            return z, z
        if Q <= q_chunk:
            return self._forward_chunk(ids, h, pos, lm, state, target=target)
        if target is None:
            outs = []
            for a in range(0, Q, q_chunk):
                b = min(a + q_chunk, Q)
                outs.append(self._forward_chunk(ids, h, pos[a:b], lm[a:b], state, target=None))
            return torch.cat(outs, dim=0)
        nlls, bases = [], []
        for a in range(0, Q, q_chunk):
            b = min(a + q_chunk, Q)
            nl, bs = self._forward_chunk(ids, h, pos[a:b], lm[a:b], state, target=target[a:b])
            nlls.append(nl)
            bases.append(bs)
        return torch.cat(nlls, dim=0), torch.cat(bases, dim=0)
