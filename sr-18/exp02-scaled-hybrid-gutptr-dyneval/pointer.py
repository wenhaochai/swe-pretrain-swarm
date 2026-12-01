"""Causal `<tool_response>` Gutter-Compacted 4-Way Symmetric SessionPointer (`orders 1,2,3,4,6,10,16`).

Builds on `sr-45/scaled-pointer-stack/pointer.py` (`Merity et al. 2016`, `Liu et al. 2024 Infini-gram`,
`Santosh et al. 2025 CoCoLex`, `DIGEST_01.md` §1) with three verified upgrades:
  1. Strictly prefix-causal left-to-right `<tool_response>` `cat -n` split-gutter compaction (`prev_idx`, `eff_id`):
     collapses multi-token `>3`-digit gutters (`\\n  ` + `1043` + `\\t    `) to `\\n    ` at the closing tab token
     with zero lookahead (`causal_max_diff == 0.0` at every token index).
  2. 4-way symmetric emission experts `(raw_no_gutter, json_esc, space_toggle, json_unesc)` so copying works both
     `tool_response -> JSON tool_call` (`esc`) and `JSON tool_response/tool_call -> raw heredoc/python` (`unesc`).
  3. Extended 7-order canonical suffix fingerprints `(1, 2, 3, 4, 6, 10, 16)` across compacted line boundaries.
"""
import re
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ORDERS = (1, 2, 3, 4, 6, 10, 16)
_RE_SINGLE_GUTTER = re.compile(rb"^([\r\n]+)? *[0-9]{1,7}\t([\t ]*)$")
_RE_NL_SPACES = re.compile(rb"^[\r\n]+ *$")
_RE_PURE_SPACES = re.compile(rb"^ +$")
_RE_PURE_DIGITS = re.compile(rb"^[0-9]{1,7}$")
_RE_SP_DIGITS = re.compile(rb"^ +[0-9]{1,7}$")
_RE_TAB_INDENT = re.compile(rb"^\t([\t ]*)$")
_RE_DIG_TAB_INDENT = re.compile(rb"^ *[0-9]{1,7}\t([\t ]*)$")


def _rfc8259_unescape_once(b: bytes) -> bytes:
    if b"\\" not in b:
        return b
    out = bytearray()
    i = 0
    n = len(b)
    while i < n:
        ch = b[i]
        if ch == 92 and i + 1 < n:
            nx = b[i + 1]
            if nx == 110:     # \n
                out.append(10)
                i += 2
                continue
            if nx == 116:     # \t
                out.append(9)
                i += 2
                continue
            if nx == 114:     # \r
                out.append(13)
                i += 2
                continue
            if nx == 34:      # \"
                out.append(34)
                i += 2
                continue
            if nx == 92:      # \\
                out.append(92)
                i += 2
                continue
            if nx == 39:      # \'
                out.append(39)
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
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    specials = set(tok.special_tokens.values())
    nl_id = mr.get(b"\n", -1)

    gutter_meta = torch.zeros((4, V), dtype=torch.long)
    gutter_meta[2].fill_(-1)
    gutter_meta[3].fill_(-1)
    tr_open = tok.special_tokens.get("<tool_response>", -1)
    tr_close = tok.special_tokens.get("</tool_response>", -1)
    eot_id = tok.special_tokens.get("<|eot_id|>", -1)
    if V >= 3:
        gutter_meta[3, 0] = int(tr_open)
        gutter_meta[3, 1] = int(tr_close)
        gutter_meta[3, 2] = int(eot_id)

    for b, i in mr.items():
        if i in specials or i < 0 or i >= V:
            continue
        # Single-token `cat -n` gutters (`\n    43\t    `) strip to `\n    ` for raw emission & canonical keys.
        mg = _RE_SINGLE_GUTTER.match(b)
        if mg is not None:
            has_nl, indent = mg.group(1), mg.group(2)
            stripped = (b"\n" if has_nl else b"") + indent
            raw_tid = mr.get(stripped, nl_id if (has_nl and nl_id >= 0) else i)
            raw[i] = int(raw_tid)
            src = stripped if stripped else tok.pb[int(keys[i])]
        else:
            src = tok.pb[int(keys[i])]

        e = (
            src.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        esc[i] = mr.get(e, int(raw[i]))
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, int(raw[i]))
        u_b = _rfc8259_unescape_once(b)
        if u_b != b:
            unesc[i] = mr.get(u_b, int(raw[i]))
        else:
            unesc[i] = int(raw[i])

        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
        elif mg is not None and raw[i] != i:
            keys[i] = int(keys[int(raw[i])])

        # Split-gutter automaton lookup flags (active strictly inside `<tool_response>...</tool_response>`).
        if _RE_NL_SPACES.match(b) is not None:
            gutter_meta[0, i] = 1
        elif _RE_PURE_SPACES.match(b) is not None:
            gutter_meta[0, i] = 2
        if _RE_PURE_DIGITS.match(b) is not None:
            gutter_meta[1, i] = 1
        elif _RE_SP_DIGITS.match(b) is not None:
            gutter_meta[1, i] = 2
        mt = _RE_TAB_INDENT.match(b)
        if mt is not None:
            nl_ind = b"\n" + mt.group(1)
            tid_nl = mr.get(nl_ind, nl_id)
            if tid_nl is not None and tid_nl >= 0:
                gutter_meta[2, i] = int(tid_nl)
        else:
            mdt = _RE_DIG_TAB_INDENT.match(b)
            if mdt is not None:
                gutter_meta[1, i] = 3
                nl_ind = b"\n" + mdt.group(1)
                tid_nl = mr.get(nl_ind, nl_id)
                if tid_nl is not None and tid_nl >= 0:
                    gutter_meta[2, i] = int(tid_nl)

    emissions = torch.stack((raw, esc, flip, unesc), dim=0)
    return keys, emissions, gutter_meta


def _compact_split_gutters_causal(ids: torch.Tensor, gutter_meta: torch.Tensor):
    """Strictly prefix-causal (`0`-lookahead) `<tool_response>` split `cat -n` gutter compaction.

    For every token `j`, `(eff_id[j], prev_idx[j])` depends ONLY on `ids[0 .. j]`:
      - Outside `<tool_response>` or when no split gutter closes at `j`: `eff_id[j] = ids[j]`, `prev_idx[j] = j - 1`.
      - When `\\n *` + `1..7` digit tokens + `\\t[ \\t]*` closes at `j` inside `<tool_response>`:
        `eff_id[j] = id("\\n" + post_tab_indent)` and `prev_idx[j] = g_anchor` (the token immediately before `\\n *`).
    """
    N = int(ids.numel())
    dev = ids.device
    if N == 0 or gutter_meta is None or gutter_meta.shape[1] < 3:
        prev = torch.arange(N, device=dev, dtype=torch.long) - 1
        return ids, prev

    tr_open = int(gutter_meta[3, 0].item())
    tr_close = int(gutter_meta[3, 1].item())
    eot_id = int(gutter_meta[3, 2].item())
    if tr_open < 0:
        prev = torch.arange(N, device=dev, dtype=torch.long) - 1
        return ids, prev

    idx1 = torch.arange(1, N + 1, device=dev, dtype=torch.long)
    tr_start = torch.where(ids == tr_open, idx1, 0).cummax(0).values
    end_cond = (ids == tr_close) | (ids == eot_id) if eot_id >= 0 else (ids == tr_close)
    tr_end = torch.where(end_cond, idx1, 0).cummax(0).values
    in_tr = tr_start > tr_end

    tab_map = gutter_meta[2].index_select(0, ids)
    if not bool((in_tr & (tab_map >= 0)).any().item()):
        prev = torch.arange(N, device=dev, dtype=torch.long) - 1
        return ids, prev

    ids_np = ids.detach().cpu().numpy()
    in_tr_np = in_tr.detach().cpu().numpy()
    nl_sp_np = gutter_meta[0].index_select(0, ids).detach().cpu().numpy()
    dig_np = gutter_meta[1].index_select(0, ids).detach().cpu().numpy()
    tab_np = tab_map.detach().cpu().numpy()

    eff_np = ids_np.copy()
    prev_np = np.arange(N, dtype=np.int64) - 1

    state = 0
    anchor = -1
    dig_cnt = 0
    sp_seen = 0
    tr_indices = np.flatnonzero(in_tr_np)
    last_j = -2
    for j in tr_indices:
        j = int(j)
        if j != last_j + 1:
            state = 0
            anchor = -1
            dig_cnt = 0
            sp_seen = 0
        last_j = j

        ns = int(nl_sp_np[j])
        dg = int(dig_np[j])
        tb = int(tab_np[j])

        if ns == 1:
            state = 1
            anchor = j - 1
            dig_cnt = 0
            sp_seen = 0
        elif state == 1 and ns == 2 and sp_seen == 0:
            sp_seen = 1
        elif state in (1, 2) and dg == 3 and tb >= 0:
            eff_np[j] = tb
            prev_np[j] = anchor
            state = 0
            dig_cnt = 0
            sp_seen = 0
        elif state == 1 and dg in (1, 2):
            state = 2
            dig_cnt = 1
        elif state == 2 and dg == 1 and dig_cnt < 7:
            dig_cnt += 1
        elif state == 2 and tb >= 0:
            eff_np[j] = tb
            prev_np[j] = anchor
            state = 0
            dig_cnt = 0
            sp_seen = 0
        else:
            state = 0
            dig_cnt = 0
            sp_seen = 0

    return (
        torch.from_numpy(eff_np).to(device=dev, dtype=torch.long),
        torch.from_numpy(prev_np).to(device=dev, dtype=torch.long),
    )


class SessionPointer(nn.Module):
    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, gutter_meta: torch.Tensor = None):
        super().__init__()
        n_views = int(emissions.shape[0])
        n_ord = len(ORDERS)
        if gutter_meta is None:
            gutter_meta = torch.zeros((4, int(canon.numel())), dtype=torch.long)
            gutter_meta[2].fill_(-1)
            gutter_meta[3].fill_(-1)
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())
        self.register_buffer("gutter_meta", gutter_meta.long())
        self.n_views = n_views
        self.key = nn.Linear(d, 64, bias=False)
        self.valkey = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, 64, bias=False)
        # Controls: 7 suffix orders + 1 recency + 1 cosine temp + n_views LM-prior couplings = 9 + n_views
        n_ctrl = n_ord + 2 + n_views
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, n_ctrl))
        # Mix features: 64 (silu(u)) + 2 (lm_top, lm_ent) + n_views (margins) + 2 (peak0, exp_lm0) = 68 + n_views
        self.mix = nn.Sequential(nn.Linear(68 + n_views, 32), nn.SiLU(), nn.Linear(32, 1 + n_views))
        nn.init.zeros_(self.controls[-1].weight)
        ctrl_bias = [2.0, 1.5, 1.1, 1.0, 1.0, 1.0, 0.9, 0.2, 0.0] + [0.1, 0.1, 0.0, 0.0][:n_views]
        self.controls[-1].bias.data.copy_(torch.tensor(ctrl_bias, dtype=torch.float32))
        nn.init.zeros_(self.mix[-1].weight)
        mix_bias = [2.0] + [0.0, -0.8, -1.8, -1.8][:n_views]
        self.mix[-1].bias.data.copy_(torch.tensor(mix_bias, dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor):
        hf = h.float()
        N = int(ids.numel())
        eff_id, prev_idx = _compact_split_gutters_causal(ids, self.gutter_meta)

        kh = self.key(hf)
        prev_clamped = prev_idx.clamp(min=0)
        has_prev = (prev_idx >= 0).unsqueeze(-1)
        z = self.valkey(hf) + torch.where(has_prev, kh.index_select(0, prev_clamped), torch.zeros_like(kh))

        c = self.canon.index_select(0, eff_id)
        max_n = max(ORDERS)
        # Precompute chain hops `p_hop[lag]` and valid chain depth ending at each token `t`.
        depth = torch.ones(N, device=ids.device, dtype=torch.long)
        cur_p = prev_idx
        c_hops = []
        for _ in range(1, max_n):
            valid_p = cur_p >= 0
            safe_p = cur_p.clamp(min=0)
            c_hops.append((valid_p, c.index_select(0, safe_p)))
            depth = depth + valid_p.long()
            cur_p = torch.where(valid_p, prev_idx.index_select(0, safe_p), -1)

        prev_safe = prev_idx.clamp(min=0)
        has_prev_1d = prev_idx >= 0
        depth_prev = torch.where(has_prev_1d, depth.index_select(0, prev_safe), torch.zeros_like(depth))

        hashes = []
        hashes_prev = []
        for n in ORDERS:
            u = c + 1
            for lag in range(1, n):
                vp, cp = c_hops[lag - 1]
                u = u * 1000003 + torch.where(vp, cp + 1, torch.zeros_like(u))
            u_prev = torch.where(has_prev_1d, u.index_select(0, prev_safe), torch.zeros_like(u))
            hashes.append(u)
            hashes_prev.append(u_prev)

        emit_seq = self.emissions.index_select(1, eff_id)
        return F.normalize(z, dim=-1).to(h.dtype), hashes, hashes_prev, depth, depth_prev, emit_seq

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, hashes_prev, depth, depth_prev, emissions = state
        hq = h.index_select(0, pos).float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))
        qp = F.normalize(self.query(hq), dim=-1)
        n_ord = len(ORDERS)
        s = (qp @ keys.float().T) * (12.0 + 8.0 * f[:, n_ord + 1 : n_ord + 2].tanh())
        j = torch.arange(len(ids), device=ids.device)
        lag = pos[:, None] - j[None, :]
        d_pos = depth.index_select(0, pos)[:, None]
        d_prev_j = depth_prev[None, :]
        for i, (n, hx, hxp) in enumerate(zip(ORDERS, hashes, hashes_prev)):
            same = (hx.index_select(0, pos)[:, None] == hxp[None, :]) & (d_prev_j >= n) & (d_pos >= n)
            s = s + f[:, i : i + 1] * same
        s = s - F.softplus(f[:, n_ord : n_ord + 1]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [F.silu(u), lm_top, lm_ent]
        experts = []
        for i in range(self.n_views):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, n_ord + 2 + i : n_ord + 3 + i]) * lm[:, emit]
            sim = sim.masked_fill(lag < 0, -1e5)
            w = sim.softmax(-1)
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


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int):
    if enter is None or enter < 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_cond = (ids == leave) if (eot is None or eot < 0) else ((ids == leave) | (ids == eot))
    end = torch.where(end_cond, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
