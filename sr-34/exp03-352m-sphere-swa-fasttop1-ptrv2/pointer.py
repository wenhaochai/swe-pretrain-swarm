"""EOS-isolated 4-view Zone-Aware Dual-Hash SessionPointerV2 stacked on DynEval logits + hidden states.

Upgrades over v1:
  - Strict `<eos>` document boundary isolation across keys, dual n-gram hashes, source zones, and attention mask.
  - Strictly causal 5-zone source classifier (`sys/other`, `user`, `think`, `tool_call`, `tool_response`) via pure
    prefix `cummax` so the pointer distinguishes `<tool_response>` file contents & `<user>` issue paths from prior
    `<tool_call>` attempts or `<system>` boilerplate (Gumaan 2026, *Feedback That Backfires*).
  - Dual-granularity rolling n-gram hashes: canonical (`n=1,2,3,4,6,10`) + exact literal surface (`n=1,2,4,8`).
  - Widened semantic key/query projection (`d_qk=96`) and per-view recency / exact-raw / LM-prior calibration
    across all 4 emissions (`raw`, `esc`, `flip`, `unesc`).
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def _rfc8259_unescape_bytes(b: bytes) -> bytes:
    """Invert single-level RFC-8259 string escapes (`\\n -> \n`, `\\" -> "`, `\\t -> \t`, `\\\\ -> \\`)."""
    if b"\\" not in b:
        return b
    out = bytearray()
    i = 0
    n = len(b)
    while i < n:
        ch = b[i]
        if ch == 92 and i + 1 < n:  # '\\'
            nxt = b[i + 1]
            if nxt == 92:      # \\ -> \
                out.append(92); i += 2; continue
            elif nxt == 34:    # \" -> "
                out.append(34); i += 2; continue
            elif nxt == 110:   # \n -> LF
                out.append(10); i += 2; continue
            elif nxt == 114:   # \r -> CR
                out.append(13); i += 2; continue
            elif nxt == 116:   # \t -> TAB
                out.append(9); i += 2; continue
        out.append(ch)
        i += 1
    return bytes(out)


def _tid(tok, s: str) -> int:
    if hasattr(tok, "token_to_id"):
        v = tok.token_to_id(s)
        if v is not None:
            return int(v)
    return -1


def build_pointer_tables(tok, canon_lut):
    """Build canonical key LUT, 4 emission remapping tables `(raw, esc, flip, unesc)`, and special zone token IDs."""
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    unesc = raw.clone()
    keys = torch.as_tensor(canon_lut, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    specials = set(getattr(tok, "special_tokens", {}).values())
    for b, i in mr.items():
        if i < 0 or i >= V or i in specials:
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
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
        u = src if src != b else _rfc8259_unescape_bytes(b)
        unesc[i] = mr.get(u, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))

    user_tok = int(mr.get(b"user", -1))
    zone_toks = torch.tensor(
        [
            _tid(tok, "<tool_call>"),
            _tid(tok, "</tool_call>"),
            _tid(tok, "<tool_response>"),
            _tid(tok, "</tool_response>"),
            _tid(tok, "<think>"),
            _tid(tok, "</think>"),
            _tid(tok, "<|start_header_id|>"),
            _tid(tok, "<|end_header_id|>"),
            _tid(tok, "<|eot_id|>"),
            user_tok,
        ],
        dtype=torch.long,
    )
    return keys, torch.stack((raw, esc, flip, unesc), dim=0), zone_toks


def compute_source_zones(ids: torch.Tensor, zone_toks: torch.Tensor, eos_id: int = -1) -> torch.Tensor:
    """Pure prefix-causal 5-zone source tagger: `0=sys/other, 1=user, 2=think, 3=tool_call, 4=tool_response`."""
    T = int(ids.shape[0])
    device = ids.device
    if T == 0:
        return torch.empty(0, dtype=torch.long, device=device)

    zt = zone_toks.tolist()
    tc_in, tc_out, tr_in, tr_out, th_in, th_out, sh_id, _eh_id, eot_id, user_id = zt
    idx = torch.arange(1, T + 1, device=device, dtype=torch.long)
    z0 = torch.zeros_like(idx)

    rst_doc = (ids == eos_id) if eos_id >= 0 else torch.zeros(T, dtype=torch.bool, device=device)
    rst_turn = rst_doc | (ids == eot_id) if eot_id >= 0 else rst_doc

    zone = torch.zeros(T, dtype=torch.long, device=device)

    # Zone 1: user turn (`<|start_header_id|>user ... <|eot_id|>`)
    if sh_id >= 0 and user_id >= 0 and T > 1:
        prev_sh = F.pad(ids[:-1] == sh_id, (1, 0), value=False)
        is_u_hdr = prev_sh & (ids == user_id) & (~rst_doc)
        s_u = torch.where(is_u_hdr, idx, z0).cummax(0).values
        e_u = torch.where(rst_turn | (ids == sh_id), idx, z0).cummax(0).values
        zone = torch.where(s_u > e_u, torch.ones_like(zone), zone)

    # Zone 2: `<think> ... </think>`
    if th_in >= 0:
        s_th = torch.where(ids == th_in, idx, z0).cummax(0).values
        e_m = rst_turn | (ids == th_out) if th_out >= 0 else rst_turn
        e_th = torch.where(e_m, idx, z0).cummax(0).values
        zone = torch.where(s_th > e_th, torch.full_like(zone, 2), zone)

    # Zone 3: `<tool_call> ... </tool_call>`
    if tc_in >= 0:
        s_tc = torch.where(ids == tc_in, idx, z0).cummax(0).values
        e_m = rst_turn | (ids == tc_out) if tc_out >= 0 else rst_turn
        e_tc = torch.where(e_m, idx, z0).cummax(0).values
        zone = torch.where(s_tc > e_tc, torch.full_like(zone, 3), zone)

    # Zone 4: `<tool_response> ... </tool_response>`
    if tr_in >= 0:
        s_tr = torch.where(ids == tr_in, idx, z0).cummax(0).values
        e_m = rst_turn | (ids == tr_out) if tr_out >= 0 else rst_turn
        e_tr = torch.where(e_m, idx, z0).cummax(0).values
        zone = torch.where(s_tr > e_tr, torch.full_like(zone, 4), zone)

    return zone


class SessionPointer(nn.Module):
    CANON_ORDERS = (1, 2, 3, 4, 6, 10)
    RAW_ORDERS = (1, 2, 4, 8)
    N_ZONES = 5
    D_QK = 96

    def __init__(
        self,
        d: int,
        canon: torch.Tensor,
        emissions: torch.Tensor,
        zone_toks: torch.Tensor | None = None,
    ):
        super().__init__()
        self.d = int(d)
        self.n_emit = int(emissions.shape[0])
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))
        if zone_toks is None:
            zone_toks = torch.full((10,), -1, dtype=torch.long)
        self.register_buffer("zone_toks", zone_toks.to(torch.long))

        n_c = len(self.CANON_ORDERS)
        n_r = len(self.RAW_ORDERS)
        ctrl_out = n_c + n_r + self.N_ZONES + 1 + 3 * self.n_emit
        self.key = nn.Linear(d, self.D_QK, bias=False)
        self.valkey = nn.Linear(d, self.D_QK, bias=False)
        self.query = nn.Linear(d, self.D_QK, bias=False)
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, ctrl_out))
        # Mix features: u_act (64) + lm_top (1) + lm_ent (1) + n_emit*(margin + peak) + 2*(raw & esc expected lm)
        mix_in = 64 + 4 + 2 * self.n_emit
        self.mix = nn.Sequential(nn.Linear(mix_in, 48), nn.SiLU(), nn.Linear(48, 1 + self.n_emit))

        nn.init.zeros_(self.controls[-1].weight)
        ctrl_bias = (
            [1.8, 1.4, 1.0, 1.0, 1.0, 1.0]        # canon n-grams (6)
            + [0.6, 0.5, 0.4, 0.4]                 # raw exact n-grams (4)
            + [0.0, 0.25, 0.0, -0.15, 0.35]        # 5 zone biases: sys, user, think, tool_call, tool_response
            + [0.0]                                # semantic temp
            + [0.2] * self.n_emit                  # per-view recency slope
            + [0.0] * self.n_emit                  # per-view lm_emit gate
            + [0.0] * self.n_emit                  # per-view exact-raw bonus
        )
        self.controls[-1].bias.data.copy_(torch.tensor(ctrl_bias, dtype=torch.float32))

        nn.init.zeros_(self.mix[-1].weight)
        mix_bias = [2.0, 0.0, -1.0, -2.0] + [-2.0] * max(0, self.n_emit - 3)
        self.mix[-1].bias.data.copy_(torch.tensor(mix_bias[: 1 + self.n_emit], dtype=torch.float32))

    @staticmethod
    def _rolling_hashes(seq: torch.Tensor, orders: tuple[int, ...]):
        T = int(seq.shape[0])
        hashes = []
        for n in orders:
            u = seq + 1
            for lag in range(1, n):
                if lag < T:
                    u = u * 1000003 + F.pad(seq[:-lag], (lag, 0))[:T] + 1
                else:
                    u = u * 1000003
            hashes.append(u)
        return hashes

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1):
        T = int(ids.shape[0])
        device = ids.device
        h_f = h.float()
        if eos_id >= 0 and T > 1:
            doc_id = F.pad((ids[:-1] == eos_id).to(torch.long).cumsum(0), (1, 0))
            same_prev = F.pad(doc_id[1:] == doc_id[:-1], (1, 0), value=False)
        else:
            doc_id = torch.zeros(T, dtype=torch.long, device=device)
            same_prev = torch.ones(T, dtype=torch.bool, device=device)
            if T > 0:
                same_prev[0] = False

        idx = torch.arange(T, device=device, dtype=torch.long)
        doc_start = torch.where(~same_prev, idx, torch.zeros_like(idx)).cummax(0).values
        doc_pos = idx - doc_start

        prev_k = (
            F.pad(self.key(h_f)[:-1], (0, 0, 1, 0))
            if T > 1
            else torch.zeros((T, self.D_QK), dtype=torch.float32, device=device)
        )
        prev_k = prev_k * same_prev.unsqueeze(-1).float()
        z = self.valkey(h_f) + prev_k

        c_hashes = self._rolling_hashes(self.canon[ids], self.CANON_ORDERS)
        r_hashes = self._rolling_hashes(ids, self.RAW_ORDERS)
        zone_id = compute_source_zones(ids, self.zone_toks, eos_id=eos_id)
        return F.normalize(z, dim=-1), c_hashes, r_hashes, self.emissions[:, ids], doc_id, doc_pos, zone_id

    def forward(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        pos: torch.Tensor,
        lm: torch.Tensor,
        state,
        target: torch.Tensor | None = None,
    ):
        keys, c_hashes, r_hashes, emissions, doc_id, doc_pos, zone_id = state
        T = int(ids.shape[0])
        n_c = len(self.CANON_ORDERS)
        n_r = len(self.RAW_ORDERS)
        hq = h[pos].float()
        u = self.controls[0](hq)
        u_act = F.silu(u)
        f = self.controls[-1](u_act)

        o_r = n_c
        o_z = o_r + n_r
        o_t = o_z + self.N_ZONES
        o_rec = o_t + 1
        o_lm = o_rec + self.n_emit
        o_rb = o_lm + self.n_emit

        qp = F.normalize(self.query(hq), dim=-1)
        s_base = (qp @ keys.T) * (12.0 + 8.0 * f[:, o_t : o_t + 1].tanh())

        # Strictly causal 5-zone source bias
        s_base = s_base + f[:, o_z : o_z + self.N_ZONES][:, zone_id]

        j = torch.arange(T, device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = doc_id[pos, None] == doc_id[None, :]
        valid = (lag >= 0) & same_doc
        log1p_lag = torch.log1p(lag.clamp_min(0).float())

        for i, (n, hx) in enumerate(zip(self.CANON_ORDERS, c_hashes)):
            hx_prev = F.pad(hx[:-1], (1, 0)) if T > 1 else torch.zeros_like(hx)
            same = (
                (hx[pos, None] == hx_prev[None, :])
                & (doc_pos[None, :] >= n)
                & (doc_pos[pos, None] >= n - 1)
                & same_doc
            )
            s_base = s_base + f[:, i : i + 1] * same

        s_raw = torch.zeros_like(s_base)
        for k, (n, hx) in enumerate(zip(self.RAW_ORDERS, r_hashes)):
            hx_prev = F.pad(hx[:-1], (1, 0)) if T > 1 else torch.zeros_like(hx)
            same = (
                (hx[pos, None] == hx_prev[None, :])
                & (doc_pos[None, :] >= n)
                & (doc_pos[pos, None] >= n - 1)
                & same_doc
            )
            s_raw = s_raw + f[:, o_r + k : o_r + k + 1] * same

        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []

        for i in range(self.n_emit):
            emit = emissions[i]
            lm_emit = lm_lp[:, emit]
            rec_i = F.softplus(f[:, o_rec + i : o_rec + i + 1]) * 0.4
            rb_scale = 1.0 + 0.5 * f[:, o_rb + i : o_rb + i + 1].tanh()
            sim = s_base + rb_scale * s_raw - rec_i * log1p_lag + torch.sigmoid(f[:, o_lm + i : o_lm + i + 1]) * lm_emit
            sim = sim.masked_fill(~valid, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            features.append(peak * 0.1)
            if i < 2:
                features.append((w * lm_emit).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :])).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            c = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(
                lm_lp + gates[:, :1].clamp_min(1e-15).log(),
                c.clamp_min(1e-38).log(),
            )
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(
    ids: torch.Tensor,
    enter: int,
    leave: int,
    eot: int,
    eos_id: int = -1,
) -> torch.Tensor:
    """Prefix-causal indices inside `<tool_call> ... </tool_call>` spans, closed by leave/eot/eos."""
    if enter < 0 or ids.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, ids.numel() + 1, device=ids.device, dtype=torch.long)
    start = torch.where(ids == enter, idx, torch.zeros_like(idx)).cummax(0).values
    end_mask = torch.zeros_like(ids, dtype=torch.bool)
    if leave >= 0:
        end_mask = end_mask | (ids == leave)
    if eot >= 0:
        end_mask = end_mask | (ids == eot)
    if eos_id >= 0:
        end_mask = end_mask | (ids == eos_id)
    end = torch.where(end_mask, idx, torch.zeros_like(idx)).cummax(0).values
    return torch.nonzero(start > end, as_tuple=False).flatten()


def apply_session_pointer_inplace(
    pointer: SessionPointer,
    ids_1d: torch.Tensor,
    h_2d: torch.Tensor,
    logits_2d: torch.Tensor,
    enter: int,
    leave: int,
    eot: int,
    eos_id: int = -1,
    chunk_q: int = 128,
) -> torch.Tensor:
    """Apply SessionPointer strictly causally to `<tool_call>` positions of `logits_2d` in-place."""
    all_ix = call_positions(ids_1d, enter, leave, eot, eos_id=eos_id)
    if all_ix.numel() == 0:
        return logits_2d
    state = pointer.prepare(ids_1d, h_2d, eos_id=eos_id)
    for ix in all_ix.split(int(chunk_q)):
        n = int(ix.numel())
        if n == 0:
            continue
        if n < chunk_q:
            ix_pad = F.pad(ix, (0, chunk_q - n), value=0)
            out_m = pointer(ids_1d, h_2d, ix_pad, logits_2d[ix_pad], state)
            logits_2d[ix] = out_m[:n].to(logits_2d.dtype)
        else:
            out_m = pointer(ids_1d, h_2d, ix, logits_2d[ix], state)
            logits_2d[ix] = out_m.to(logits_2d.dtype)
    return logits_2d
