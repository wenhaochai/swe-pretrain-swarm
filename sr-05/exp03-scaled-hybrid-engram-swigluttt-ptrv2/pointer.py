"""SessionPointerV2: Causal `<eos>`-isolated 4-head neural-lexical pointer over session history
with raw / RFC-8259-escaped / space-flipped / unescape-or-escflip emissions, canonical + exact +
skip-1 gapped n-gram matches, and causal source-zone biases.
"""
import torch
from torch import nn
import torch.nn.functional as F


def _rfc8259_escape(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 92:
            out.extend(b"\\\\")
        elif ch == 34:
            out.extend(b'\\"')
        elif ch == 10:
            out.extend(b"\\n")
        elif ch == 13:
            out.extend(b"\\r")
        elif ch == 9:
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def tables(tok, canon):
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    dual = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    specials = set(tok.special_tokens.values())
    for b, i in mr.items():
        if i < 0 or i >= V or i in specials:
            continue
        c_idx = int(keys[i])
        src = tok.pb[c_idx]
        e = _rfc8259_escape(src)
        esc[i] = int(mr.get(e, i))
        fl = b[1:] if b.startswith(b" ") else (b" " + b)
        flip[i] = int(mr.get(fl, i))
        # View 3 (`dual`): unescape if token contains backslash (`c_idx != i`), else escaped space-flip!
        if (92 in b) and (c_idx != i):
            dual[i] = c_idx
        else:
            fl_src = src[1:] if src.startswith(b" ") else (b" " + src)
            e_fl = _rfc8259_escape(fl_src)
            dual[i] = int(mr.get(e_fl, int(esc[i])))
        st = src.strip()
        if st:
            keys[i] = int(mr.get(st.lower(), c_idx))

    sp = tok.special_tokens
    user_id = int(mr.get(b"user", -1))
    zone_meta = torch.tensor(
        [
            int(sp.get("<|end_header_id|>", -1)),
            user_id,
            int(sp.get("<tool_response>", -1)),
            int(sp.get("</tool_response>", -1)),
            int(sp.get("<think>", -1)),
            int(sp.get("</think>", -1)),
            int(sp.get("<tool_call>", -1)),
            int(sp.get("</tool_call>", -1)),
            int(sp.get("<|eot_id|>", -1)),
            int(sp.get("<|im_start|>", -1)),
            int(sp.get("<|im_end|>", -1)),
            int(tok.eos_id),
        ],
        dtype=torch.long,
    )
    return keys, torch.stack((raw, esc, flip, dual), dim=0), zone_meta


class SessionPointer(nn.Module):
    NGRAM_ORDERS = (1, 2, 3, 4, 6, 10)
    EXACT_ORDERS = (1, 2, 4)
    NUM_EMIT = 4
    CHUNK_Q = 1024

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, zone_meta: torch.Tensor = None):
        super().__init__()
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))
        if zone_meta is None:
            zone_meta = torch.full((12,), -1, dtype=torch.long)
        self.register_buffer("zone_meta", zone_meta.to(torch.long))
        self.key = nn.Linear(d, 64, bias=False)
        self.valkey = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, 64, bias=False)
        # 21 controls:
        #   0..5:   6 canonical n-gram match weights
        #   6..8:   3 exact surface n-gram match weights
        #   9:      1 skip-1 gapped canonical match weight
        #   10:     1 recency log-lag slope
        #   11:     1 neural dot temperature
        #   12..15: 4 per-emission-head LM log-prob weights
        #   16..20: 5 causal source-zone biases (other, user, tool_response, think, tool_call)
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 21))
        self.mix = nn.Sequential(nn.Linear(64 + 8, 32), nn.SiLU(), nn.Linear(32, 1 + self.NUM_EMIT))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([
                2.0, 1.5, 1.0, 1.0, 1.0, 1.0,   # canon n-grams
                0.5, 0.5, 0.5,                  # exact n-grams
                0.4,                            # skip-1 gapped canonical
                0.2,                            # recency slope
                0.0,                            # dot temp
                0.0, 0.0, 0.0, 0.0,             # 4 lm_emit weights
                0.0, 0.0, 0.1, 0.05, 0.0,       # 5 causal source zones
            ])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.2, 0.0, -0.8, -1.6, -2.0]))

    def _compute_causal_zones(self, ids: torch.Tensor, dk: torch.Tensor) -> torch.Tensor:
        T = int(ids.shape[0])
        dev = ids.device
        zones = torch.zeros(T, dtype=torch.long, device=dev)
        if T == 0:
            return zones
        zm = self.zone_meta.tolist()
        eh_id, user_id, resp_id, endresp_id, think_id, endthink_id, call_id, endcall_id, eot_id, ims_id, ime_id, eos_id = zm
        idx = torch.arange(1, T + 1, dtype=torch.long, device=dev)
        doc_s = torch.where(~dk, idx, 0).cummax(0).values

        end_turn = torch.zeros(T, dtype=torch.bool, device=dev)
        if eot_id >= 0:
            end_turn = end_turn | (ids == eot_id)
        if ime_id >= 0:
            end_turn = end_turn | (ids == ime_id)
        if eos_id >= 0:
            end_turn = end_turn | (ids == eos_id)
        turn_e = torch.where(end_turn, idx, 0).cummax(0).values

        if user_id >= 0 and T > 1:
            is_u = torch.zeros(T, dtype=torch.bool, device=dev)
            if eh_id >= 0:
                is_u[1:] = is_u[1:] | (dk[1:] & (ids[1:] == eh_id) & (ids[:-1] == user_id))
            if ims_id >= 0:
                is_u[1:] = is_u[1:] | (dk[1:] & (ids[1:] == user_id) & (ids[:-1] == ims_id))
            usr_s = torch.where(is_u, idx, 0).cummax(0).values
            zones = torch.where((usr_s > turn_e) & (usr_s >= doc_s), 1, zones)

        if resp_id >= 0:
            rs = torch.where(ids == resp_id, idx, 0).cummax(0).values
            re_m = end_turn | (ids == endresp_id) if endresp_id >= 0 else end_turn
            re = torch.where(re_m, idx, 0).cummax(0).values
            zones = torch.where((rs > re) & (rs >= doc_s), 2, zones)

        if think_id >= 0:
            ts = torch.where(ids == think_id, idx, 0).cummax(0).values
            te_m = end_turn | (ids == endthink_id) if endthink_id >= 0 else end_turn
            te = torch.where(te_m, idx, 0).cummax(0).values
            zones = torch.where((ts > te) & (ts >= doc_s), 3, zones)

        if call_id >= 0:
            cs = torch.where(ids == call_id, idx, 0).cummax(0).values
            ce_m = end_turn | (ids == endcall_id) if endcall_id >= 0 else end_turn
            ce = torch.where(ce_m, idx, 0).cummax(0).values
            zones = torch.where((cs > ce) & (cs >= doc_s), 4, zones)

        return zones

    @staticmethod
    def _build_ngram_hashes(seq: torch.Tensor, orders, seg_id: torch.Tensor):
        T = int(seq.shape[0])
        dev = seq.device
        j_idx = torch.arange(T, device=dev)
        out = []
        for n in orders:
            u = seq + 1
            for lag in range(1, n):
                if lag < T:
                    u = u * 1000003 + F.pad(seq[:-lag], (lag, 0)) + 1
                else:
                    u = u * 1000003
            u_prev = F.pad(u[:-1], (1, 0)) if T > 0 else u
            if n <= T:
                seg_shift_k = F.pad(seg_id[:-n], (n, 0))
                valid_k = (j_idx >= n) & (seg_id == seg_shift_k)
            else:
                valid_k = torch.zeros(T, dtype=torch.bool, device=dev)
            if n - 1 == 0:
                valid_q_all = torch.ones(T, dtype=torch.bool, device=dev)
            elif n - 1 < T:
                seg_shift_q = F.pad(seg_id[:-(n - 1)], (n - 1, 0))
                valid_q_all = (j_idx >= (n - 1)) & (seg_id == seg_shift_q)
            else:
                valid_q_all = torch.zeros(T, dtype=torch.bool, device=dev)
            out.append((u, u_prev, valid_q_all, valid_k))
        return out

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, doc_keep: torch.Tensor = None):
        T = int(ids.shape[0])
        dev = ids.device
        hf = h.float()
        if doc_keep is None:
            dk = torch.ones(T, dtype=torch.bool, device=dev)
            if T > 0:
                dk[0] = False
        else:
            dk = doc_keep.to(dtype=torch.bool, device=dev)
            if T > 0:
                dk = dk.clone()
                dk[0] = False
        seg_id = torch.cumsum((~dk).to(torch.long), dim=0)

        prev_k = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) * dk.to(torch.float32).unsqueeze(-1)
        z = self.valkey(hf) + prev_k
        keys = F.normalize(z, dim=-1).to(h.dtype)

        c = self.canon[ids]
        hashes = self._build_ngram_hashes(c, self.NGRAM_ORDERS, seg_id)
        hashes.extend(self._build_ngram_hashes(ids.to(torch.long), self.EXACT_ORDERS, seg_id))

        # Skip-1 gapped canonical 2-gram: query `(c[t-2], c[t-1])` vs key `(c[j-3], c[j-2])`
        j_idx = torch.arange(T, device=dev)
        if T >= 4:
            c2 = (c + 1) * 1000003 + F.pad(c[:-1], (1, 0)) + 1
            gap_q = F.pad(c2[:-1], (1, 0))   # at t: encodes (c[t-1], c[t-2])
            gap_k = F.pad(c2[:-2], (2, 0))   # at j: encodes (c[j-2], c[j-3])
            vq_gap = (j_idx >= 2) & (seg_id == F.pad(seg_id[:-2], (2, 0)))
            vk_gap = (j_idx >= 3) & (seg_id == F.pad(seg_id[:-3], (3, 0)))
        else:
            z_long = torch.zeros(T, dtype=torch.long, device=dev)
            z_bool = torch.zeros(T, dtype=torch.bool, device=dev)
            gap_q, gap_k, vq_gap, vk_gap = z_long, z_long, z_bool, z_bool
        hashes.append((gap_q, gap_k, vq_gap, vk_gap))

        zones = self._compute_causal_zones(ids, dk)
        return keys, hashes, self.emissions[:, ids], seg_id, zones

    def _forward_chunk(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, emissions, seg_id, zones = state
        T = int(ids.shape[0])
        hq = h[pos].float()
        u_hid = self.controls[0](hq)
        f = self.controls[-1](F.silu(u_hid))
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.float().T) * (12.0 + 8.0 * f[:, 11:12].tanh())

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        invalid = (lag < 0) | (seg_id[pos, None] != seg_id[None, :])

        # 6 canonical + 3 exact + 1 skip-1 gapped = 10 lexical features (`f[:, 0..9]`)
        for i, (u, u_prev, valid_q_all, valid_k) in enumerate(hashes):
            same = (u[pos, None] == u_prev[None, :]) & valid_q_all[pos, None] & valid_k[None, :] & (~invalid)
            s = s + f[:, i:i + 1] * same.to(s.dtype)

        # Causal source-zone bias (`f[:, 16..20]` gathered at `zones[j]`)
        z_bias = f[:, 16:21].index_select(1, zones)
        s = s + z_bias - F.softplus(f[:, 10:11]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        probs_lm = lm_lp.exp()
        lm_ent = -(probs_lm * lm_lp).sum(1, keepdim=True)
        features = [F.silu(u_hid), lm_top, lm_ent]
        experts = []

        for i in range(self.NUM_EMIT):
            emit = emissions[i]
            emit_q = emit.unsqueeze(0).expand(len(pos), -1).masked_fill(invalid, 0)
            lm_emit = lm_lp[:, emit].masked_fill(invalid, 0.0)
            sim = (s.masked_fill(invalid, 0.0) + torch.sigmoid(f[:, 12 + i:13 + i]) * lm_emit).masked_fill(invalid, -1e9)
            w = sim.softmax(-1)
            w = w.masked_fill(invalid, 0.0)
            w_sum = w.sum(-1, keepdim=True).clamp_min(1e-12)
            w = w / w_sum
            peak = sim.amax(1, keepdim=True)
            lse_sim = sim.logsumexp(1, keepdim=True)
            features.append(peak - lse_sim)
            if i == 0:
                features.append(peak * 0.1)
                features.append((w * lm_emit).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit_q, w)
            else:
                votes = (w * (target[:, None] == emit_q)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(1)
        if target is None:
            c_prob = sum(gates[:, i + 1:i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c_prob.clamp_min(1e-38).log())
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p_tot = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p_tot.clamp_min(1e-36).log(), -base

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        n_q = int(pos.shape[0])
        if n_q <= self.CHUNK_Q:
            return self._forward_chunk(ids, h, pos, lm, state, target=target)
        if target is None:
            outs = []
            for a in range(0, n_q, self.CHUNK_Q):
                b = min(n_q, a + self.CHUNK_Q)
                outs.append(self._forward_chunk(ids, h, pos[a:b], lm[a:b], state, target=None))
            return torch.cat(outs, dim=0)
        loss_l, base_l = [], []
        for a in range(0, n_q, self.CHUNK_Q):
            b = min(n_q, a + self.CHUNK_Q)
            lp, bp = self._forward_chunk(ids, h, pos[a:b], lm[a:b], state, target=target[a:b])
            loss_l.append(lp)
            base_l.append(bp)
        return torch.cat(loss_l, dim=0), torch.cat(base_l, dim=0)


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos_id: int = -1):
    if enter < 0 or ids.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_mask = (ids == leave)
    if eot >= 0:
        end_mask = end_mask | (ids == eot)
    if eos_id >= 0:
        end_mask = end_mask | (ids == eos_id)
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
