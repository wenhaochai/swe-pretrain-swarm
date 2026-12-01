"""Causal 5-head dual-depth zone-aware semantic & multi-scale suffix pointer (`PointerV2`).

Builds on `sr-45/scaled-pointer-stack@c63d73f3` & `sr-26/exp01@0a4586a` (Merity et al. 2016;
Grave et al. 2017; Wolpert 1992), upgraded for `sr-26/exp02` (`#0b1ebe0`) with:
  1. Dual-Depth static representation fusion (`[rms_norm(h_static), rms_norm(h_mid)]`, `2*D = 2560`),
     combining mid-stack global-attention lexical features (`mid_idx = L//2 - 1`) with final-layer
     semantic query context without DynEval cross-chunk coordinate drift.
  2. 5 emission experts (`raw`, `esc_exact`, `esc_canon`, `flip`, `unesc`/line-1-indent-strip) with
     5 dedicated 64-dim L2-normalized semantic query heads (`[M_q, 5, 64]`).
  3. 11 causal multi-scale n-gram suffix hashes (`7` canonical case/escape-invariant `1,2,3,4,6,10,16`
     + `4` exact byte-faithful token hashes `1,2,4,8`) computed in a single cumulative pass.
  4. Zero-loop GPU causal 5-zone source bias (`other/user`, `<think>`, `<tool_call>`,
     `<tool_response>`, `system`) via monotonic index-packed `cummax`.
  5. 100% out-of-sample distributed fitting on unseen-repo holdout trajectories (`ptr_holdout_docs=96`)
     plus fixed-128-row FP32 evaluation (`allow_tf32=False`) for strict `causal_check` (`max_diff == 0.0`).
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def build_pointer_tables(tok, canon):
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc_exact = raw.clone()
    esc_canon = raw.clone()
    flip = raw.clone()
    unesc = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = getattr(tok, "mergeable_ranks", None)
    pb = getattr(tok, "pb", None)
    if mr is not None and pb is not None:
        for b, i in mr.items():
            c_idx = int(keys[i])
            src = pb[c_idx]
            e_exact = (
                b.replace(b"\\", b"\\\\")
                .replace(b'"', b'\\"')
                .replace(b"\n", b"\\n")
                .replace(b"\r", b"\\r")
                .replace(b"\t", b"\\t")
            )
            esc_exact[i] = int(mr.get(e_exact, i))

            e_canon = (
                src.replace(b"\\", b"\\\\")
                .replace(b'"', b'\\"')
                .replace(b"\n", b"\\n")
                .replace(b"\r", b"\\r")
                .replace(b"\t", b"\\t")
            )
            esc_canon[i] = int(mr.get(e_canon, int(esc_exact[i])))
            flip[i] = int(mr.get(b[1:] if b.startswith(b" ") else (b" " + b), i))

            # Expert 4 (`unesc`): unescape JSON-escaped tokens (`c_idx != i`), else strip leading
            # `\n` / `\\n` before indentation spaces/tabs for line-1 JSON string conjugation.
            u_id = c_idx if c_idx != i else i
            if u_id == i and len(b) >= 2:
                rest = None
                if len(b) >= 3 and b[0] == 92 and b[1] in (110, 114):
                    rest = b[2:]
                elif b[0] in (10, 13):
                    rest = b[1:]
                if rest and all(ch in (32, 9) for ch in rest):
                    u_id = int(mr.get(rest, i))
            unesc[i] = u_id

            if src.strip():
                keys[i] = int(mr.get(src.strip().lower(), c_idx))

    def _tid(s: str) -> int:
        if hasattr(tok, "token_to_id"):
            t = tok.token_to_id(s)
            return int(t) if t is not None else -1
        return -1

    sys_id = -1
    if hasattr(tok, "encode"):
        try:
            s_enc = tok.encode("system")
            if len(s_enc) == 1:
                sys_id = int(s_enc[0])
        except Exception:
            sys_id = -1

    tag_ids = torch.tensor(
        [
            _tid("<tool_call>"),
            _tid("</tool_call>"),
            _tid("<tool_response>"),
            _tid("</tool_response>"),
            _tid("<think>"),
            _tid("</think>"),
            _tid("<|eot_id|>"),
            _tid("<|end_header_id|>"),
            sys_id,
        ],
        dtype=torch.long,
    )
    return keys, torch.stack((raw, esc_exact, esc_canon, flip, unesc), dim=0), tag_ids


class SessionPointer(nn.Module):
    CANON_NS = (1, 2, 3, 4, 6, 10, 16)
    RAW_NS = (1, 2, 4, 8)
    N_EMIT = 5

    def __init__(
        self,
        d: int,
        canon: torch.Tensor,
        emissions: torch.Tensor,
        tag_ids: torch.Tensor | None = None,
    ):
        super().__init__()
        self.d = int(d)
        in_dim = 2 * self.d
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))
        if tag_ids is None:
            tag_ids = torch.full((9,), -1, dtype=torch.long)
        self.register_buffer("tag_ids", tag_ids.to(torch.long))

        self.key = nn.Linear(in_dim, 64, bias=False)
        self.valkey = nn.Linear(in_dim, 64, bias=False)
        self.query = nn.Linear(in_dim, self.N_EMIT * 64, bias=False)
        # 27 controls: 11 hash weights + 1 lag decay + 5 head temps + 5 lm_emit gates + 5 zone biases
        self.controls = nn.Sequential(nn.Linear(in_dim, 64), nn.SiLU(), nn.Linear(64, 27))
        # 73 features: 64 u_act + 2 (lm_top, lm_ent) + 5 peak_margin + 2 (raw peak*0.1, raw w_lm)
        self.mix = nn.Sequential(nn.Linear(73, 32), nn.SiLU(), nn.Linear(32, 1 + self.N_EMIT))

        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor(
                [
                    # 7 canonical n-gram weights (1, 2, 3, 4, 6, 10, 16)
                    2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.9,
                    # 4 exact raw n-gram weights (1, 2, 4, 8)
                    0.8, 0.8, 0.6, 0.6,
                    # 1 lag decay
                    0.2,
                    # 5 per-head semantic temperatures
                    0.1, 0.1, 0.1, 0.1, 0.1,
                    # 5 per-head lm_emit gates
                    0.0, 0.0, 0.0, 0.0, 0.0,
                    # 5 causal source-zone biases (other, think, tool_call, tool_resp, sys)
                    0.0, -0.2, 0.1, 0.2, -0.3,
                ],
                dtype=torch.float32,
            )
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(
            torch.tensor([2.0, 0.0, -0.7, -1.1, -1.2, -1.5], dtype=torch.float32)
        )

    def _fuse_h(self, h: torch.Tensor, h_mid: torch.Tensor | None = None) -> torch.Tensor:
        """Per-row RMS-normalized dual-depth fusion `[rms_norm(h_static), rms_norm(h_mid)]` (`[T, 2*D]`)."""
        h_top = F.rms_norm(h.float(), (self.d,), eps=1e-6)
        hm_src = h if h_mid is None else h_mid
        h_m = F.rms_norm(hm_src.float(), (self.d,), eps=1e-6)
        return torch.cat((h_top, h_m), dim=-1)

    def _compute_causal_zones(self, ids: torch.Tensor, starts: torch.Tensor | None) -> torch.Tensor:
        """Zero-loop strictly causal 5-zone state tracker (`zone[j]` depends ONLY on `ids[:j+1]`).
        Zones: 0=other/user/reply, 1=<think>, 2=<tool_call>, 3=<tool_response>, 4=system.
        """
        T = int(ids.shape[0])
        if T == 0:
            return torch.empty((0,), dtype=torch.long, device=ids.device)
        t_cpu = self.tag_ids.tolist()
        tc_o, tc_c, tr_o, tr_c, th_o, th_c, eot, eh, sys_tok = (int(x) for x in t_cpu)

        has_ev = torch.zeros(T, dtype=torch.bool, device=ids.device)
        ev_zone = torch.zeros(T, dtype=torch.long, device=ids.device)
        has_ev[0] = True
        if starts is not None:
            has_ev = has_ev | starts

        # Close tags reset zone -> 0
        for cid in (tc_c, tr_c, th_c, eot):
            if cid >= 0:
                m = ids == cid
                has_ev = has_ev | m
                ev_zone = torch.where(m, torch.zeros_like(ev_zone), ev_zone)

        # System header `<|start_header_id|>system<|end_header_id|>` -> zone 4 on `<|end_header_id|>`
        if eh >= 0 and sys_tok >= 0 and T > 1:
            m_sys = torch.zeros(T, dtype=torch.bool, device=ids.device)
            m_sys[1:] = (ids[1:] == eh) & (ids[:-1] == sys_tok)
            if starts is not None:
                m_sys = m_sys & (~starts)
            has_ev = has_ev | m_sys
            ev_zone = torch.where(m_sys, torch.full_like(ev_zone, 4), ev_zone)

        # Open tags enter zones 1 (<think>), 2 (<tool_call>), 3 (<tool_response>)
        for oid, zval in ((th_o, 1), (tc_o, 2), (tr_o, 3)):
            if oid >= 0:
                m = ids == oid
                has_ev = has_ev | m
                ev_zone = torch.where(m, torch.full_like(ev_zone, zval), ev_zone)

        j_idx = torch.arange(T, dtype=torch.long, device=ids.device)
        packed = torch.where(has_ev, (j_idx << 3) | ev_zone, torch.zeros_like(j_idx))
        return packed.cummax(dim=0).values & 7

    def _build_seq_tables(self, ids: torch.Tensor, eos_id: int = -1, bos_id: int = -1):
        """Parameter-free single-pass cumulative polynomial hashes & causal zone tables for `ids`."""
        T = int(ids.shape[0])
        if T > 0 and (eos_id >= 0 or bos_id >= 0):
            starts = torch.zeros(T, dtype=torch.bool, device=ids.device)
            starts[0] = True
            if T > 1 and eos_id >= 0:
                starts[1:] |= (ids[:-1] == int(eos_id))
            if bos_id >= 0:
                starts |= (ids == int(bos_id))
            doc_id = torch.cumsum(starts.to(torch.int32), dim=0)
        else:
            starts = None
            doc_id = None

        ids_clamped = ids.clamp(0, self.canon.shape[0] - 1)
        c_p1 = self.canon.index_select(0, ids_clamped) + 1

        canon_set = set(self.CANON_NS)
        max_cn = max(self.CANON_NS)
        canon_map = {}
        u_c = c_p1
        if 1 in canon_set:
            canon_map[1] = u_c
        for lag in range(1, max_cn):
            if lag < T:
                u_c = u_c * 1000003 + F.pad(c_p1[:-lag], (lag, 0))
            else:
                u_c = u_c * 1000003
            if (lag + 1) in canon_set:
                canon_map[lag + 1] = u_c

        r_tok = ids_clamped + 1
        raw_set = set(self.RAW_NS)
        max_rn = max(self.RAW_NS)
        raw_map = {}
        u_r = r_tok
        if 1 in raw_set:
            raw_map[1] = u_r
        for lag in range(1, max_rn):
            if lag < T:
                u_r = u_r * 1000033 + F.pad(r_tok[:-lag], (lag, 0))
            else:
                u_r = u_r * 1000033
            if (lag + 1) in raw_set:
                raw_map[lag + 1] = u_r

        hashes = [canon_map[n] for n in self.CANON_NS] + [raw_map[n] for n in self.RAW_NS]
        emit_seq = self.emissions.index_select(1, ids.clamp(0, self.emissions.shape[1] - 1))
        zone_id = self._compute_causal_zones(ids, starts)
        return starts, doc_id, hashes, emit_seq, zone_id

    def prepare(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        eos_id: int = -1,
        bos_id: int = -1,
        h_mid: torch.Tensor | None = None,
        seq_tables=None,
    ):
        T = int(ids.shape[0])
        hf = self._fuse_h(h, h_mid)
        if seq_tables is None:
            starts, doc_id, hashes, emit_seq, zone_id = self._build_seq_tables(
                ids, eos_id=eos_id, bos_id=bos_id
            )
        else:
            starts, doc_id, hashes, emit_seq, zone_id = seq_tables

        if T > 0:
            prev_k = self.key(hf)
            shifted_k = F.pad(prev_k[:-1], (0, 0, 1, 0))
            if starts is not None:
                shifted_k = torch.where(starts[:, None], torch.zeros_like(shifted_k), shifted_k)
        else:
            shifted_k = hf.new_zeros((0, 64))

        z = self.valkey(hf) + shifted_k
        keys_norm = F.normalize(z, dim=-1)
        return keys_norm, hashes, emit_seq, doc_id, zone_id, hf

    def forward(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        pos: torch.Tensor,
        lm: torch.Tensor,
        state,
        target: torch.Tensor | None = None,
        lm_is_logprob: bool = False,
    ):
        keys, hashes, emissions, doc_id, zone_id, hf = state
        T = int(ids.shape[0])
        M_q = int(pos.shape[0])
        hq = hf.index_select(0, pos)
        u = self.controls[0](hq)
        u_act = F.silu(u)
        f = self.controls[-1](u_act)

        # 5 emission-specific L2-normalized semantic query heads: [M_q, 5, T]
        qp = F.normalize(self.query(hq).view(M_q, self.N_EMIT, 64), dim=-1)
        temps = 12.0 + 8.0 * f[:, 12:17].tanh()
        s_heads = (qp.reshape(M_q * self.N_EMIT, 64) @ keys.t()).view(M_q, self.N_EMIT, T)
        s_heads = s_heads * temps[:, :, None]

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        valid_hist = lag >= 0
        if doc_id is not None:
            same_doc = doc_id.index_select(0, pos)[:, None] == doc_id[None, :]
            valid_hist = valid_hist & same_doc
            doc_starts = torch.zeros(T, dtype=torch.long, device=ids.device)
            if T > 1:
                chg = torch.nonzero(doc_id[1:] != doc_id[:-1]).flatten() + 1
                if chg.numel() > 0:
                    tmp = torch.zeros(T, dtype=torch.long, device=ids.device)
                    tmp.index_copy_(0, chg, chg)
                    doc_starts = tmp.cummax(0).values
            j_rel = j - doc_starts
            pos_rel = j_rel.index_select(0, pos)
        else:
            j_rel = j
            pos_rel = pos

        # Shared structural prior across all 5 heads: 11 n-gram hashes + lag decay + 5-zone source bias
        s_shared = f[:, 22:27].index_select(1, zone_id) - (
            F.softplus(f[:, 11:12]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        )
        all_ns = self.CANON_NS + self.RAW_NS
        for i, (n, hx) in enumerate(zip(all_ns, hashes)):
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (
                (hx.index_select(0, pos)[:, None] == prev_hx[None, :])
                & (j_rel[None, :] >= n)
                & (pos_rel[:, None] >= (n - 1))
                & valid_hist
            )
            s_shared = s_shared + f[:, i : i + 1] * same.to(s_shared.dtype)

        logp_lm = lm.float() if lm_is_logprob else F.log_softmax(lm.float(), dim=-1)
        lm_top = logp_lm.amax(1, keepdim=True)
        lm_ent = -(logp_lm.exp() * logp_lm).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []

        for i in range(self.N_EMIT):
            emit = emissions[i]
            lm_emit = logp_lm.index_select(1, emit)
            sim = s_heads[:, i, :] + s_shared + torch.sigmoid(f[:, 17 + i : 18 + i]) * lm_emit
            sim = sim.masked_fill(~valid_hist, -1e5)
            w = sim.softmax(-1)
            w = torch.where(valid_hist, w, torch.zeros_like(w))
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                w_lm = torch.where(valid_hist, w * lm_emit, torch.zeros_like(w)).sum(1, keepdim=True)
                features += [peak * 0.1, w_lm]
            if target is None:
                votes = torch.zeros_like(logp_lm).scatter_add_(1, emit.expand(M_q, -1), w)
            else:
                votes = (w * (target[:, None] == emit).to(w.dtype)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(1)
        if target is None:
            c = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(
                logp_lm + gates[:, :1].clamp_min(1e-15).log(),
                c.clamp_min(1e-38).log(),
            )
        base = logp_lm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def eval_pointer_chunked(
    pointer: SessionPointer,
    seq: torch.Tensor,
    hr: torch.Tensor,
    pos_idx: torch.Tensor,
    lm_rows: torch.Tensor,
    eos_id: int = -1,
    bos_id: int = -1,
    lm_is_logprob: bool = False,
    chunk: int = 128,
    h_mid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate `SessionPointer` at `pos_idx` in fixed padded chunks of `chunk` rows under FP32
    (`allow_tf32=False`) so prefix rows are 100% invariant to `len(pos_idx)` changes after `p`.
    """
    M_q = int(pos_idx.numel())
    if M_q == 0:
        return lm_rows.float() if lm_is_logprob else F.log_softmax(lm_rows.float(), dim=-1)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        state = pointer.prepare(seq, hr, eos_id=eos_id, bos_id=bos_id, h_mid=h_mid)
        out_lp = torch.empty((M_q, lm_rows.shape[1]), dtype=torch.float32, device=lm_rows.device)
        for st in range(0, M_q, chunk):
            ed = min(st + chunk, M_q)
            n = ed - st
            ix_c = pos_idx[st:ed]
            lm_c = lm_rows[st:ed]
            if n < chunk:
                ix_c = F.pad(ix_c, (0, chunk - n), value=int(ix_c[0].item()))
                lm_c = torch.cat([lm_c, lm_c[:1].expand(chunk - n, -1)], dim=0)
            m_c = pointer(seq, hr, ix_c, lm_c, state, target=None, lm_is_logprob=lm_is_logprob)
            out_lp[st:ed] = m_c[:n]
        return out_lp
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def fit_session_pointer(
    model,
    ctok,
    toks,
    cats,
    offs,
    tagger,
    rank: int,
    world: int,
    seed: int,
    ptr_unseen_docs,
    cal_holdout_docs,
    out_dir: str,
    doc_boundaries_fn,
    rope_tables_fn,
    smoke_mode: bool = False,
    window_eval_fn=None,
) -> tuple[SessionPointer, dict]:
    """Fit 5-head dual-depth `SessionPointer` (`PointerV2`) across all ranks (`~16s` on 8xH100).
    Samples 100% out-of-sample from `ptr_unseen_docs` (`ptr_holdout_docs=96`) when available, so
    pointer gates see genuine unseen-repo neural entropy matching dev/hidden-test evaluation.
    """
    import os
    import time
    import numpy as np
    import torch.distributed as dist

    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    eos_id = int(model.c.get("eos_id", ctok.eos_id))
    bos_id = int(model.c.get("bos_id", ctok.bos_id))
    et_tok = ctok.token_to_id("<|eot_id|>")
    et = -1 if et_tok is None else int(et_tok)

    head = SessionPointer(dim, *build_pointer_tables(ctok, tagger.canon_lut)).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(
        head.parameters(), lr=0.002, weight_decay=0.005, fused=(device.type == "cuda")
    )
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = rope_tables_fn(T, r_dim, model.c["rope_theta"], device)

    n_total = len(offs)
    cal_set = set(int(x) for x in cal_holdout_docs)
    ptr_unseen = [int(x) for x in ptr_unseen_docs if int(x) not in cal_set]
    excl = cal_set | set(ptr_unseen)
    train_pool = np.asarray(sorted(set(range(n_total)) - excl), dtype=np.int64)
    if len(train_pool) == 0:
        train_pool = np.arange(n_total, dtype=np.int64)
    unseen_pool = np.asarray(ptr_unseen, dtype=np.int64) if ptr_unseen else train_pool
    unseen_prob = 1.0 if len(ptr_unseen) >= 16 else (0.5 if len(ptr_unseen) > 0 else 0.0)

    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    n_iters = 6 if smoke_mode else 180
    n_rounds = 2 if smoke_mode else 3
    q_batch = 32 if smoke_mode else 128
    lr_drop_it = max(1, (n_iters * 3) // 4)

    head.train()
    last_nll = 0.0
    last_base = 0.0
    for it in range(n_iters):
        use_unseen = (len(unseen_pool) > 0) and (rng.random() < unseen_prob)
        pool = unseen_pool if use_unseen else train_pool
        doc = int(rng.choice(pool))
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 4:
            lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)

        ids = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tags = np.array(cats[lo + 1 : hi])
        qi = np.flatnonzero((tags == 6) | (tags == 7) | (tags == 9))
        if len(qi) == 0:
            qi = np.arange(max(1, len(ids) - 1))

        with torch.no_grad():
            seq_tables = head._build_seq_tables(ids, eos_id=eos_id, bos_id=bos_id)
            if window_eval_fn is not None:
                logits_full, h, h_mid = window_eval_fn(ids, return_mid=True)
                h = h.detach()
                h_mid = h_mid.detach()
                logits_full = logits_full.detach()
                W = None
            else:
                cu, _, pos, dk = doc_boundaries_fn(ids[None], eos_id=eos_id)
                lp_pos = torch.log1p(pos.float() * (1.0 / 16.0))
                sk_loc = (~dk) | (ids == et) if et >= 0 else (~dk)
                h, h_mid = model.hidden(
                    ids,
                    rope_cos.index_select(0, pos),
                    rope_sin.index_select(0, pos),
                    dk,
                    cu,
                    len(ids),
                    log_pos=lp_pos,
                    sink_local=sk_loc,
                    return_mid=True,
                )
                h = h.detach()
                h_mid = h_mid.detach()
                logits_full = None
                W = model.lm_head.weight.to(h.dtype)

        for _ in range(n_rounds):
            ix = torch.tensor(
                rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch)),
                dtype=torch.long,
                device=device,
            )
            if logits_full is not None:
                lm = logits_full.index_select(0, ix).float()
            else:
                lm = (h.index_select(0, ix) @ W.t()).float()
            tgt = ids.index_select(0, ix + 1)
            with torch.enable_grad():
                state = head.prepare(
                    ids, h, eos_id=eos_id, bos_id=bos_id, h_mid=h_mid, seq_tables=seq_tables
                )
                nll, base = head(ids, h, ix, lm, state, target=tgt, lm_is_logprob=False)
                loss = nll.mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                if world > 1 and dist.is_initialized():
                    grads = [
                        p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), device=device)
                        for p in head.parameters()
                    ]
                    flat_g = torch.cat(grads)
                    dist.all_reduce(flat_g)
                    flat_g.div_(float(world))
                    for p, g in zip(head.parameters(), flat_g.split([p.numel() for p in head.parameters()])):
                        if p.grad is None:
                            p.grad = g.view_as(p).clone()
                        else:
                            p.grad.copy_(g.view_as(p))
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                if it == lr_drop_it:
                    optim.param_groups[0]["lr"] = 0.00065
                optim.step()
            last_nll = float(nll.mean().item())
            last_base = float(base.mean().item())

    head.eval()
    if rank == 0 and out_dir:
        torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))
    dt = time.perf_counter() - t0
    if rank == 0:
        print(
            f"[pointer_fit] iters={n_iters} wall={dt:.2f}s last_nll={last_nll:.4f} base={last_base:.4f} "
            f"unseen_pool={len(ptr_unseen)}(p={unseen_prob:.2f}) train_pool={len(train_pool)} "
            f"dyn_eval={window_eval_fn is not None}",
            flush=True,
        )
    return head, {
        "fit_s": round(dt, 2),
        "last_nll": round(last_nll, 5),
        "last_base": round(last_base, 5),
        "unseen_pool": len(ptr_unseen),
        "unseen_prob": unseen_prob,
    }
