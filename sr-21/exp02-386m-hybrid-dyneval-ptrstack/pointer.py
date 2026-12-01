"""SessionPointerV2: Out-of-Sample 2-Head Semantic + 7-Order (Exact + Skip-1 Gapped) + 4-Transducer + 5-Zone Pointer.

Strictly prefix-causal (`causal_max_diff == 0.0`) and `<eos>`-isolated across multi-document buffers:
  - 7 canonical match orders: exact suffix `n in (1, 2, 3, 4, 6, 10)` + `skip1` gapped `(canon[t-2], *, canon[t])`
    for edited `str_replace` / refactored identifier spans.
  - 4 emission transducers (`raw`, `esc`, `unesc`, `flip`) -> 28 retrieval mixture channels.
  - 2-head (`2 x 48`) cosine query-key/valkey scoring with dual `(log, linear)` lag decay and 5-zone causal source bias
    (`other`, `user`, `think`, `tool_call`, `tool_response`).
  - Linear-combination scatter collapse: collapses 28 channels into 4 transducer matrices `[Pc, T]` before `scatter_add_`,
    cutting HBM scatter traffic by 7x while remaining 100% mathematically identical.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ORDERS = (1, 2, 3, 4, 6, 10)
N_ORDERS = len(ORDERS) + 1  # 6 exact + 1 skip-1 gapped = 7 orders
N_EMIT = 4                  # raw, esc, unesc, flip
N_CHANNELS = N_ORDERS * N_EMIT
N_ZONES = 5                 # 0=other, 1=user, 2=think, 3=tool_call, 4=tool_response


def _json_esc_bytes(b: bytes) -> bytes:
    return (
        b.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def _json_unesc_bytes(b: bytes) -> bytes:
    return (
        b.replace(b"\\n", b"\n")
        .replace(b"\\r", b"\r")
        .replace(b"\\t", b"\t")
        .replace(b'\\"', b'"')
        .replace(b"\\\\", b"\\")
    )


def _canon_key_bytes(b: bytes) -> bytes:
    u = _json_unesc_bytes(b)
    return u.lstrip(b" ").lower()


def build_pointer_meta(tok, vocab_size: int, eos_id: int) -> dict:
    """Builds canonical token IDs, 4xV transducer table, and special-token boundary IDs from `tok`."""
    V = int(vocab_size)
    pieces = [b""] * V
    spec_ids = set()
    if hasattr(tok, "pb"):
        pieces = [bytes(x) for x in tok.pb[:V]]
        if hasattr(tok, "special_tokens"):
            spec_ids.update(int(v) for v in tok.special_tokens.values() if 0 <= int(v) < V)
    else:
        for i in range(V):
            s = tok.id_to_token(i)
            if s is not None:
                pieces[i] = s.encode("utf-8", errors="ignore")
    if eos_id is not None and 0 <= int(eos_id) < V:
        spec_ids.add(int(eos_id))

    def tid(s: str) -> int:
        v = tok.token_to_id(s)
        return int(v) if v is not None else -1

    for sp_name in (
        "<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>",
        "<|eot_id|>", "<|eom_id|>", "<|im_start|>", "<|im_end|>",
        "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    ):
        v = tid(sp_name)
        if v >= 0:
            spec_ids.add(v)

    mr = {}
    for i, b in enumerate(pieces):
        if b and i not in spec_ids and b not in mr:
            mr[b] = i

    canonical = np.arange(V, dtype=np.int64)
    canon_first = {}
    raw = np.arange(V, dtype=np.int64)
    esc = np.arange(V, dtype=np.int64)
    unesc = np.arange(V, dtype=np.int64)
    flip = np.arange(V, dtype=np.int64)

    for i, b in enumerate(pieces):
        if not b or i in spec_ids:
            continue
        ck = _canon_key_bytes(b)
        canonical[i] = canon_first.setdefault(ck if ck else b, i)
        eb = _json_esc_bytes(b)
        ub = _json_unesc_bytes(b)
        fb = b[1:] if b.startswith(b" ") else (b" " + b)
        esc[i] = mr.get(eb, i)
        unesc[i] = mr.get(ub, i)
        flip[i] = mr.get(fb, i)

    user_ids = []
    for i, b in enumerate(pieces):
        if i not in spec_ids and b.strip(b" \t\r\n") == b"user":
            user_ids.append(i)

    emissions = np.stack([raw, esc, unesc, flip], axis=0)  # [4, V]
    return {
        "vocab_size": V,
        "eos_id": int(eos_id),
        "open_tc": tid("<tool_call>"),
        "close_tc": tid("</tool_call>"),
        "open_tr": tid("<tool_response>"),
        "close_tr": tid("</tool_response>"),
        "open_th": tid("<think>"),
        "close_th": tid("</think>"),
        "sh_id": tid("<|start_header_id|>"),
        "im_start_id": tid("<|im_start|>"),
        "eot_id": tid("<|eot_id|>"),
        "im_end_id": tid("<|im_end|>"),
        "user_ids": np.asarray(sorted(set(user_ids)), dtype=np.int64),
        "canonical": torch.from_numpy(canonical),
        "emissions": torch.from_numpy(emissions),
    }


def scan_positions_and_zones(ids_np: np.ndarray, meta: dict):
    """Pure vectorized O(T) causal scanner returning `(call_pos, doc_id, seg_starts, zone_id)`.

    Every output at index `t` depends strictly on `ids_np[:t + 1]` (`0.0` future leakage) and resets at `<eos>`.
    """
    T = int(len(ids_np))
    if T == 0:
        z0 = np.zeros(0, dtype=np.int64)
        return z0, z0.astype(np.int32), z0, z0
    eos_id = int(meta["eos_id"])
    starts = np.zeros(T, dtype=bool)
    starts[0] = True
    if T > 1:
        starts[1:] = ids_np[:-1] == eos_id
    doc_id = np.cumsum(starts, dtype=np.int32) - 1
    seg_starts_all = np.flatnonzero(starts)
    seg_starts = seg_starts_all[doc_id]

    # 1. Strictly prefix-causal `<tool_call>` mask (`in_call[t]` matches `sr-45` loop bit-for-bit, plus `starts` reset)
    open_tc = int(meta["open_tc"])
    close_tc = int(meta["close_tc"])
    ev = np.zeros(T, dtype=np.int8)
    ev[starts] = -1
    if open_tc >= 0:
        ev[ids_np == open_tc] = 1
    if close_tc >= 0:
        ev[ids_np == close_tc] = -1
    if eos_id >= 0:
        ev[ids_np == eos_id] = -1
    idx = np.where(ev != 0, np.arange(T, dtype=np.int64), 0)
    np.maximum.accumulate(idx, out=idx)
    in_call = ev[idx] == 1
    # Note: the last token of the window (`T - 1`) has no next token inside `ids` during training,
    # while during inference `M.logits` still returns `[T, V]`; keep all `in_call` positions (`< T`).
    call_pos = np.flatnonzero(in_call).astype(np.int64)

    # 2. Strictly prefix-causal 5-zone source tag (`0=other, 1=user, 2=think, 3=tool_call, 4=tool_response`)
    zev = np.zeros(T, dtype=np.int8)
    zev[starts] = -1
    for rst_k in ("eos_id", "eot_id", "im_end_id", "close_th", "close_tc", "close_tr"):
        rv = int(meta.get(rst_k, -1))
        if rv >= 0:
            zev[ids_np == rv] = -1
    user_ids = meta.get("user_ids")
    if T > 1 and user_ids is not None and len(user_ids) > 0:
        sh_id = int(meta.get("sh_id", -1))
        ims_id = int(meta.get("im_start_id", -1))
        hdr_prev = np.zeros(T - 1, dtype=bool)
        if sh_id >= 0:
            hdr_prev |= ids_np[:-1] == sh_id
        if ims_id >= 0:
            hdr_prev |= ids_np[:-1] == ims_id
        hdr_prev &= ~starts[1:]
        if np.any(hdr_prev):
            is_u = hdr_prev & np.isin(ids_np[1:], user_ids)
            zev[1:][is_u] = 1
    for tag_k, z_val in (("open_th", 2), ("open_tc", 3), ("open_tr", 4)):
        tv = int(meta.get(tag_k, -1))
        if tv >= 0:
            zev[ids_np == tv] = z_val
    zidx = np.where(zev != 0, np.arange(T, dtype=np.int64), 0)
    np.maximum.accumulate(zidx, out=zidx)
    zone_id = np.maximum(zev[zidx], 0).astype(np.int64)
    return call_pos, doc_id, seg_starts, zone_id


class SessionPointerV2(nn.Module):
    """2-Head Semantic + 7-Order (6 Exact + 1 Skip-1 Gapped) + 4-Transducer + 5-Zone Causal Session Pointer."""

    def __init__(self, hidden: int, canonical: torch.Tensor, emissions: torch.Tensor, d_qk: int = 96, gate_hid: int = 96):
        super().__init__()
        assert d_qk % 2 == 0
        self.hidden = int(hidden)
        self.d_qk = int(d_qk)
        self.hd_ptr = d_qk // 2
        self.register_buffer("canonical", torch.as_tensor(canonical, dtype=torch.long).clone())
        self.register_buffer("emissions", torch.as_tensor(emissions, dtype=torch.long).clone())

        self.norm = nn.RMSNorm(hidden)
        self.key = nn.Linear(hidden, d_qk, bias=False)
        self.valkey = nn.Linear(hidden, d_qk, bias=False)
        self.query = nn.Linear(hidden, d_qk, bias=False)

        self.head_log_scale = nn.Parameter(torch.tensor([2.4, 2.0], dtype=torch.float32))
        self.log_decay_log = nn.Parameter(torch.tensor([-3.0, -4.2], dtype=torch.float32))
        self.log_decay_lin = nn.Parameter(torch.tensor([-3.5, -4.5], dtype=torch.float32))
        self.order_log_temp = nn.Parameter(torch.zeros(N_ORDERS, dtype=torch.float32))
        self.zone_bias = nn.Parameter(torch.tensor([0.0, 0.15, 0.05, 0.10, 0.30], dtype=torch.float32))

        # Gate features per query position:
        # h_n [hidden] + (lm_ent, lm_max) [2] + per-order (has_hit, max_score, log1p_hits) [7*3=21] = hidden + 23
        in_dim = hidden + 2 + 3 * N_ORDERS
        self.mix = nn.Sequential(
            nn.Linear(in_dim, gate_hid),
            nn.SiLU(),
            nn.Linear(gate_hid, 1 + N_CHANNELS),
        )
        with torch.no_grad():
            nn.init.zeros_(self.mix[-1].weight)
            self.mix[-1].bias.zero_()
            self.mix[-1].bias[0] = 3.2  # Safe warm-start favoring calibrated base LM until hits prove predictive

    def _compute_hashes(self, ids: torch.Tensor, pos_in_seg: torch.Tensor) -> torch.Tensor:
        """Computes `[7, T]` int64 `<eos>`-isolated canonical suffix + skip-1 gapped hashes (`-1` where invalid)."""
        T = ids.shape[0]
        c = self.canonical[ids]
        hashes = []
        MUL = 1315423911
        MASK = (1 << 62) - 1
        for n in ORDERS:
            acc = torch.zeros(T, dtype=torch.int64, device=ids.device)
            for k in range(n):
                shifted = F.pad(c[: T - k], (k, 0)) if k > 0 else c
                acc = ((acc * MUL) ^ (shifted + (k + 1) * 0x9E3779B9)) & MASK
            acc = torch.where(pos_in_seg >= (n - 1), acc, torch.full_like(acc, -1))
            hashes.append(acc)
        # Order 6 (7th slot): skip-1 gapped `(c[t-2], *, c[t])` for modified identifier / str_replace lines
        c_m2 = F.pad(c[: max(0, T - 2)], (2, 0)) if T >= 2 else torch.zeros_like(c)
        skip_h = (((c_m2 + 0x517CC1B7) * MUL) ^ (c + 0x9E3779B9)) & MASK
        skip_h = torch.where(pos_in_seg >= 2, skip_h, torch.full_like(skip_h, -1))
        hashes.append(skip_h)
        return torch.stack(hashes, dim=0)  # [7, T]

    def _prep_window(self, ids: torch.Tensor, h: torch.Tensor, doc_id: torch.Tensor, seg_starts: torch.Tensor, zone_id: torch.Tensor):
        T = ids.shape[0]
        pos_in_seg = torch.arange(T, device=h.device, dtype=torch.long) - seg_starts
        h_n = self.norm(h.float())
        k_prev = F.pad(self.key(h_n)[:-1], (0, 0, 1, 0))
        k_prev = torch.where((pos_in_seg >= 1).unsqueeze(-1), k_prev, torch.zeros_like(k_prev))
        z = F.normalize((self.valkey(h_n) + k_prev).view(T, 2, self.hd_ptr), dim=-1)  # [T, 2, hd_ptr]
        z_prev_zone = F.pad(zone_id[:-1], (1, 0), value=0)
        hashes = self._compute_hashes(ids, pos_in_seg)  # [7, T]
        hashes_prev = F.pad(hashes[:, :-1], (1, 0), value=-2)
        hashes_prev = torch.where((pos_in_seg >= 1).unsqueeze(0), hashes_prev, torch.full_like(hashes_prev, -2))
        emitted = self.emissions[:, ids]  # [4, T]
        return h_n, z, z_prev_zone, hashes, hashes_prev, pos_in_seg, emitted

    def _chunk_weights_and_gates(
        self,
        pos_c: torch.Tensor,
        lg_c: torch.Tensor,
        h_n: torch.Tensor,
        z: torch.Tensor,
        z_prev_zone: torch.Tensor,
        hashes: torch.Tensor,
        hashes_prev: torch.Tensor,
        pos_in_seg: torch.Tensor,
        doc_id: torch.Tensor,
        ids: torch.Tensor,
        eos_id: int,
        lm_stats_c: torch.Tensor = None,
    ):
        """Computes `[Pc, 1 + 28]` log_gates and list of 7 `[Pc, T]` order weight matrices for `pos_c`."""
        Pc = pos_c.shape[0]
        T = ids.shape[0]
        dev = h_n.device

        q = F.normalize(self.query(h_n.index_select(0, pos_c)).view(Pc, 2, self.hd_ptr), dim=-1)
        # Fast BF16/FP32 batched head dot products: [Pc, 48] @ [48, T] per head
        dt_mm = torch.bfloat16 if dev.type == "cuda" else torch.float32
        sim0 = torch.mm(q[:, 0, :].to(dt_mm), z[:, 0, :].to(dt_mm).t()).float()
        sim1 = torch.mm(q[:, 1, :].to(dt_mm), z[:, 1, :].to(dt_mm).t()).float()

        j_idx = torch.arange(T, device=dev, dtype=torch.long)
        lag = (pos_c[:, None] - j_idx[None, :]).clamp(min=0).float()
        log_lag = torch.log1p(lag * (1.0 / 32.0))
        lin_lag = lag * (1.0 / 32768.0)

        sc = self.head_log_scale.exp()
        dl = F.softplus(self.log_decay_log)
        dlin = F.softplus(self.log_decay_lin)
        s0 = sc[0] * sim0 - dl[0] * log_lag - dlin[0] * lin_lag
        s1 = sc[1] * sim1 - dl[1] * log_lag - dlin[1] * lin_lag
        base_score = s0 + s1 + self.zone_bias[z_prev_zone][None, :]  # [Pc, T]

        valid_j = (
            (j_idx[None, :] <= pos_c[:, None])
            & (doc_id.index_select(0, pos_c)[:, None] == doc_id[None, :])
            & (pos_in_seg[None, :] >= 1)
        )
        if eos_id >= 0:
            valid_j = valid_j & (ids[None, :] != int(eos_id))

        hx_q = hashes.index_select(1, pos_c)  # [7, Pc]
        otemps = self.order_log_temp.exp()

        order_weights = []
        order_hits = []
        gate_feats = []
        for o in range(N_ORDERS):
            hq = hx_q[o][:, None]               # [Pc, 1]
            hk = hashes_prev[o][None, :]        # [1, T]
            same = valid_j & (hq >= 0) & (hq == hk)
            has_hit = same.any(dim=-1, keepdim=True)
            cnt = same.sum(dim=-1, keepdim=True).float()
            sc_o = (otemps[o] * base_score).masked_fill(~same, -1e9)
            max_sc = sc_o.max(dim=-1, keepdim=True).values
            max_sc = torch.where(has_hit, (max_sc * 0.1).clamp(-4.0, 4.0), torch.zeros_like(max_sc))
            w_o = torch.where(has_hit, F.softmax(sc_o, dim=-1), torch.zeros_like(sc_o))
            order_weights.append(w_o)
            order_hits.append(has_hit)
            gate_feats.extend([has_hit.float(), max_sc, torch.log1p(cnt) * 0.25])

        if lm_stats_c is not None:
            lm_ent = lm_stats_c[:, 0:1]
            lm_max = lm_stats_c[:, 1:2]
        else:
            # Base LM uncertainty features (`lm_ent`, `lm_max`) from normalized `lg_c` (`log_softmax`)
            p_lm = lg_c.exp()
            lm_ent = -(p_lm * lg_c).sum(dim=-1, keepdim=True) * 0.25
            lm_max = lg_c.max(dim=-1, keepdim=True).values * 0.25

        g_in = torch.cat([h_n.index_select(0, pos_c), lm_ent, lm_max, *gate_feats], dim=-1)
        raw_mix = self.mix(g_in)
        active_cols = [torch.ones((Pc, 1), dtype=torch.bool, device=dev)]
        for hh in order_hits:
            active_cols.append(hh.expand(Pc, N_EMIT))
        active_mask = torch.cat(active_cols, dim=-1)
        log_gates = F.log_softmax(raw_mix.masked_fill(~active_mask, -1e9), dim=-1)  # [Pc, 1 + 28]
        return log_gates, order_weights

    def forward_targets(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        lg_pos: torch.Tensor,
        pos: torch.Tensor,
        tgt: torch.Tensor,
        doc_id: torch.Tensor,
        seg_starts: torch.Tensor,
        zone_id: torch.Tensor,
        eos_id: int,
        q_chunk: int = 512,
        lm_stats: torch.Tensor = None,
        base_tgt_lp_all: torch.Tensor = None,
    ) -> torch.Tensor:
        """Returns target log-probabilities `[P]` at `pos` for fast out-of-sample `fit_pointer` training."""
        P = pos.shape[0]
        if P == 0:
            return torch.zeros(0, dtype=torch.float32, device=h.device)
        h_n, z, z_prev_zone, hashes, hashes_prev, pos_in_seg, emitted = self._prep_window(
            ids, h, doc_id, seg_starts, zone_id
        )
        out_lp = []
        for s in range(0, P, q_chunk):
            e = min(P, s + q_chunk)
            pos_c = pos[s:e]
            tgt_c = tgt[s:e]
            lg_c = lg_pos[s:e] if lg_pos is not None else None
            st_c = lm_stats[s:e] if lm_stats is not None else None
            log_gates, order_weights = self._chunk_weights_and_gates(
                pos_c, lg_c, h_n, z, z_prev_zone, hashes, hashes_prev, pos_in_seg, doc_id, ids, eos_id,
                lm_stats_c=st_c,
            )
            if base_tgt_lp_all is not None:
                base_tgt_lp = base_tgt_lp_all[s:e]
            else:
                base_tgt_lp = lg_c.gather(1, tgt_c[:, None]).squeeze(-1)  # [Pc]
            # Target hit mask per transducer: [4, Pc, T] -> evaluated per transducer without [Pc, V] scatter!
            terms = [log_gates[:, 0] + base_tgt_lp]
            gates_ptr = log_gates[:, 1:]  # [Pc, 28]
            for tr in range(N_EMIT):
                hit_tr = (emitted[tr][None, :] == tgt_c[:, None]).float()  # [Pc, T]
                for o in range(N_ORDERS):
                    ch = o * N_EMIT + tr
                    p_hit = (order_weights[o] * hit_tr).sum(dim=-1).clamp(min=1e-30)
                    terms.append(gates_ptr[:, ch] + p_hit.log())
            out_lp.append(torch.logsumexp(torch.stack(terms, dim=-1), dim=-1))
        return torch.cat(out_lp, dim=0)

    @torch.no_grad()
    def eval_sparse_cols(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        pos: torch.Tensor,
        lm_stats: torch.Tensor,
        col_ids: torch.Tensor,
        col_base_lp: torch.Tensor,
        doc_id: torch.Tensor,
        seg_starts: torch.Tensor,
        zone_id: torch.Tensor,
        eos_id: int,
        q_chunk: int = 512,
    ) -> torch.Tensor:
        """Evaluates exact post-pointer log-probs at sparse columns `col_ids [P, K]` without `[P, V]` scatter."""
        P, K = col_ids.shape
        if P == 0 or K == 0:
            return col_base_lp.clone()
        h_n, z, z_prev_zone, hashes, hashes_prev, pos_in_seg, emitted = self._prep_window(
            ids, h, doc_id, seg_starts, zone_id
        )
        out = torch.empty((P, K), dtype=torch.float32, device=h.device)
        for s in range(0, P, q_chunk):
            e = min(P, s + q_chunk)
            pos_c = pos[s:e]
            Pc = pos_c.shape[0]
            st_c = lm_stats[s:e]
            c_ids = col_ids[s:e]       # [Pc, K]
            c_lp = col_base_lp[s:e]    # [Pc, K]
            log_gates, order_weights = self._chunk_weights_and_gates(
                pos_c, None, h_n, z, z_prev_zone, hashes, hashes_prev, pos_in_seg, doc_id, ids, eos_id,
                lm_stats_c=st_c,
            )
            gates = log_gates.exp()
            ptr_k = torch.zeros((Pc, K), dtype=torch.float32, device=h.device)
            for tr in range(N_EMIT):
                w_comb = torch.zeros((Pc, ids.shape[0]), dtype=torch.float32, device=h.device)
                for o in range(N_ORDERS):
                    ch = 1 + o * N_EMIT + tr
                    w_comb.add_(order_weights[o] * gates[:, ch : ch + 1])
                # Match [Pc, K, T] in chunks of K (K <= 17 -> tiny!)
                hit_kt = (c_ids[:, :, None] == emitted[tr][None, None, :]).float()
                ptr_k.add_((hit_kt * w_comb[:, None, :]).sum(dim=-1))
            base_scaled = c_lp + log_gates[:, 0:1]
            out[s:e] = torch.where(
                ptr_k > 1e-30,
                torch.logaddexp(base_scaled, ptr_k.clamp(min=1e-30).log()),
                base_scaled,
            )
        return out

    @torch.no_grad()
    def apply_to_log_probs(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        lg: torch.Tensor,
        meta: dict,
        q_chunk: int = 512,
    ) -> torch.Tensor:
        """In-place/functional update of full-vocab normalized log-probs `lg [T, V]` at `<tool_call>` positions."""
        ids_np = ids.detach().cpu().numpy()
        call_pos_np, doc_id_np, seg_starts_np, zone_id_np = scan_positions_and_zones(ids_np, meta)
        if len(call_pos_np) == 0:
            return lg
        dev = h.device
        pos = torch.from_numpy(call_pos_np).to(dev)
        doc_id = torch.from_numpy(doc_id_np).to(dev)
        seg_starts = torch.from_numpy(seg_starts_np).to(dev)
        zone_id = torch.from_numpy(zone_id_np).to(dev)
        eos_id = int(meta["eos_id"])

        h_n, z, z_prev_zone, hashes, hashes_prev, pos_in_seg, emitted = self._prep_window(
            ids, h, doc_id, seg_starts, zone_id
        )
        P = pos.shape[0]
        V = lg.shape[1]
        for s in range(0, P, q_chunk):
            e = min(P, s + q_chunk)
            pos_c = pos[s:e]
            Pc = pos_c.shape[0]
            lg_c = F.log_softmax(lg.index_select(0, pos_c).float(), dim=-1)
            log_gates, order_weights = self._chunk_weights_and_gates(
                pos_c, lg_c, h_n, z, z_prev_zone, hashes, hashes_prev, pos_in_seg, doc_id, ids, eos_id
            )
            gates = log_gates.exp()  # [Pc, 1 + 28]
            ptr_prob = torch.zeros((Pc, V), dtype=torch.float32, device=dev)
            # Collapse 7 orders into 1 combined weight matrix per transducer -> only 4 scatter_add_ calls!
            for tr in range(N_EMIT):
                w_comb = torch.zeros((Pc, ids.shape[0]), dtype=torch.float32, device=dev)
                for o in range(N_ORDERS):
                    ch = 1 + o * N_EMIT + tr
                    w_comb.add_(order_weights[o] * gates[:, ch : ch + 1])
                idx_tr = emitted[tr].unsqueeze(0).expand(Pc, -1)
                ptr_prob.scatter_add_(1, idx_tr, w_comb)

            base_scaled = lg_c + log_gates[:, 0:1]
            # Exact log(exp(base_scaled) + ptr_prob) without underflow:
            mixed = torch.where(
                ptr_prob > 1e-30,
                torch.logaddexp(base_scaled, ptr_prob.clamp(min=1e-30).log()),
                base_scaled,
            )
            lg[pos_c] = mixed
        return lg
