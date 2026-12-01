"""Dual-Depth 5-Channel <eos>-Safe MultiScaleSessionPointer (`sr-44/exp04`, builds on `sr-30/exp01` & `sr-45/scaled-pointer-stack`).

Strictly causal sparse-query intra-document copy head operating ONLY on `<tool_call>` positions over the full 32K session prefix:
  - Dual-depth hidden fusion: `concat(rms_norm(h_final), rms_norm(h_mid))` (`2*D -> d_ptr=96`), pairing U-Net midpoint
    lexical states (`h_mid`) with final predictive states (`h_final`, unperturbed by SwiGLU TTT!).
  - 10 multi-scale prefix hash orders: 7 canonicalized `(1, 2, 3, 4, 6, 10, 16)` + 3 exact-case/indent `(1, 2, 4)`.
  - 5 deterministic RFC-8259 transduction channels (`raw`, `esc_exact`, `esc_canon`, `unesc`, `flip`).
  - Strict `<eos>` document-boundary isolation (`seg_id`, `pos_in_seg`, zeroed `prev_k` at doc starts -> zero cross-doc bleed).
  - Pre-cached unseen-repo OOS fitting (~1.5s across 8xH100) with pure FP32 `lm_head` projections (zero BF16 ULP cliff).
"""
import math
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
EXACT_ORDERS = (1, 2, 4)


def _json_escape_bytes(src: bytes) -> bytes:
    return (
        src.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def _json_unescape_bytes(src: bytes) -> bytes:
    if b"\\" not in src:
        return src
    return (
        src.replace(b"\\n", b"\n")
        .replace(b"\\r", b"\r")
        .replace(b"\\t", b"\t")
        .replace(b'\\"', b'"')
        .replace(b"\\\\", b"\\")
    )


def build_pointer_tables(tok, canon_lut: np.ndarray):
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc_exact = raw.clone()
    esc_canon = raw.clone()
    unesc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon_lut[:V], dtype=torch.long).clone() if canon_lut is not None else raw.clone()

    mr = getattr(tok, "mergeable_ranks", None)
    pb = getattr(tok, "pb", None)
    if mr is not None and pb is not None:
        for b, i in mr.items():
            if i >= V:
                continue
            esc_exact[i] = mr.get(_json_escape_bytes(b), i)

            c_id = int(keys[i]) if i < len(keys) else i
            src_c = pb[c_id] if 0 <= c_id < len(pb) else b
            esc_canon[i] = mr.get(_json_escape_bytes(src_c), int(esc_exact[i].item()))

            unesc[i] = mr.get(_json_unescape_bytes(b), i)
            flip[i] = mr.get(b[1:] if b.startswith(b" ") else (b" " + b), i)

            if src_c.strip():
                keys[i] = mr.get(src_c.strip().lower(), c_id)

    emissions = torch.stack((raw, esc_exact, esc_canon, unesc, flip), dim=0)
    return keys, emissions


def _prefix_hashes(seq_ids: torch.Tensor, orders, pos_in_seg: torch.Tensor):
    """Strictly causal intra-segment rolling polynomial hashes (0 wraparound, 0 cross-doc bleed)."""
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


class MultiScaleSessionPointer(nn.Module):
    N_CHANNELS = 5

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, d_ptr: int = 96):
        super().__init__()
        self.d = int(d)
        self.d_ptr = int(d_ptr)
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))

        in_dim = 2 * self.d
        self.key = nn.Linear(in_dim, self.d_ptr, bias=False)
        self.valkey = nn.Linear(in_dim, self.d_ptr, bias=False)
        self.query = nn.Linear(in_dim, self.d_ptr, bias=False)

        n_ctrl = len(CANON_ORDERS) + len(EXACT_ORDERS) + 2 + self.N_CHANNELS  # 7 + 3 + 2 + 5 = 17
        self.controls = nn.Sequential(
            nn.Linear(in_dim, self.d_ptr),
            nn.SiLU(),
            nn.Linear(self.d_ptr, n_ctrl),
        )
        n_feat = self.d_ptr + 2 + self.N_CHANNELS + 3
        self.mix = nn.Sequential(
            nn.Linear(n_feat, 48),
            nn.SiLU(),
            nn.Linear(48, 1 + self.N_CHANNELS),
        )

        nn.init.zeros_(self.controls[-1].weight)
        ctrl_bias = torch.tensor(
            [
                1.8, 1.4, 1.0, 1.0, 1.0, 1.0, 1.2,  # 7 canonical prefix orders (1,2,3,4,6,10,16)
                0.5, 0.5, 0.6,                       # 3 exact prefix orders (1,2,4)
                0.2,                                 # log-lag recency slope
                0.0,                                 # semantic cosine temperature
                0.0, 0.0, 0.0, 0.0, 0.0,             # 5 channel LM-prior gates
            ],
            dtype=torch.float32,
        )
        self.controls[-1].bias.data.copy_(ctrl_bias)

        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.2, 0.0, -0.8, -0.8, -1.8, -2.0], dtype=torch.float32))

    def _fuse_states(self, h_final: torch.Tensor, h_mid: torch.Tensor = None) -> torch.Tensor:
        hf = F.rms_norm(h_final.float(), (self.d,), eps=1e-5)
        hm = hf if h_mid is None else F.rms_norm(h_mid.float(), (self.d,), eps=1e-5)
        h_cat = torch.cat((hf, hm), dim=-1)
        if self.training:
            h_cat = F.dropout(h_cat, p=0.15, training=True)
        return h_cat

    def prepare(self, ids: torch.Tensor, h_final: torch.Tensor, h_mid: torch.Tensor = None, eos_id: int = -1):
        T = int(ids.numel())
        dev = ids.device
        h_cat = self._fuse_states(h_final, h_mid)

        doc_start = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 0:
            doc_start[0] = True
        if T > 1 and eos_id >= 0:
            doc_start[1:] = ids[:-1] == int(eos_id)

        seg_id = torch.cumsum(doc_start.to(torch.long), dim=0) - 1
        pos_starts = torch.nonzero(doc_start, as_tuple=False).reshape(-1)
        pos_in_seg = torch.arange(T, dtype=torch.long, device=dev) - pos_starts[seg_id] if T > 0 else seg_id

        k_all = self.key(h_cat)
        prev_k = F.pad(k_all[:-1], (0, 0, 1, 0)) if T > 0 else k_all
        if T > 0:
            prev_k = torch.where(doc_start[:, None], torch.zeros_like(prev_k), prev_k)
        z = F.normalize(self.valkey(h_cat) + prev_k, dim=-1).to(h_final.dtype)

        c_ids = self.canon[ids]
        c_hashes = _prefix_hashes(c_ids, CANON_ORDERS, pos_in_seg)
        e_hashes = _prefix_hashes(ids, EXACT_ORDERS, pos_in_seg)
        emit_seq = self.emissions[:, ids]
        return z, h_cat, c_hashes, e_hashes, emit_seq, seg_id, pos_in_seg

    def forward(self, ids: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target: torch.Tensor = None):
        keys, h_cat, c_hashes, e_hashes, emissions, seg_id, pos_in_seg = state
        T = int(ids.numel())
        hq = h_cat.index_select(0, pos)
        u_hid = F.silu(self.controls[0](hq))
        f = self.controls[-1](u_hid)

        qp = F.normalize(self.query(hq), dim=-1)
        temp = 14.0 + 8.0 * f[:, 11:12].tanh()
        s = (qp @ keys.float().t()) * temp

        j = torch.arange(T, device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = seg_id.index_select(0, pos)[:, None] == seg_id[None, :]
        valid_mask = (lag >= 0) & same_doc

        pos_seg_q = pos_in_seg.index_select(0, pos)[:, None]
        pos_seg_j = pos_in_seg[None, :]

        n_c = len(CANON_ORDERS)
        for idx_o, (n, hx) in enumerate(zip(CANON_ORDERS, c_hashes)):
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (
                (hx.index_select(0, pos)[:, None] == prev_hx[None, :])
                & (pos_seg_j >= n)
                & (pos_seg_q >= n - 1)
                & same_doc
            )
            s = s + f[:, idx_o : idx_o + 1] * same

        for idx_e, (n, hx) in enumerate(zip(EXACT_ORDERS, e_hashes)):
            c_idx = n_c + idx_e
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (
                (hx.index_select(0, pos)[:, None] == prev_hx[None, :])
                & (pos_seg_j >= n)
                & (pos_seg_q >= n - 1)
                & same_doc
            )
            s = s + f[:, c_idx : c_idx + 1] * same

        s = s - F.softplus(f[:, 10:11]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(dim=1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(dim=1, keepdim=True)
        features = [u_hid, lm_top, lm_ent]
        experts = []

        for ch in range(self.N_CHANNELS):
            emit = emissions[ch]
            lm_emit = lm_lp[:, emit]
            sim = s + torch.sigmoid(f[:, 12 + ch : 13 + ch]) * lm_emit
            sim = sim.masked_fill(~valid_mask, -1e5)
            w = sim.softmax(dim=-1)
            peak = sim.amax(dim=1, keepdim=True)
            features.append(peak - sim.logsumexp(dim=1, keepdim=True))
            if ch == 0:
                features.append(peak * 0.1)
                features.append((w * lm_emit).sum(dim=1, keepdim=True))
            elif ch == 2:
                features.append((w * lm_emit).sum(dim=1, keepdim=True))

            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :])).sum(dim=1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            c_prob = sum(gates[:, ch + 1 : ch + 2] * p for ch, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c_prob.clamp_min(1e-38).log())

        base = lm_lp.gather(1, target[:, None])[:, 0]
        p_mix = gates[:, 0] * base.exp() + sum(gates[:, ch + 1] * v for ch, v in enumerate(experts))
        return -p_mix.clamp_min(1e-36).log(), -base


# Backward-compatible alias
SessionPointer = MultiScaleSessionPointer


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    if enter is None or enter < 0 or ids.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device, dtype=torch.long)
    start = torch.where(ids == int(enter), idx, 0).cummax(0).values
    end_mask = ids == int(leave) if (leave is not None and leave >= 0) else torch.zeros_like(ids, dtype=torch.bool)
    if eot is not None and eot >= 0:
        end_mask = end_mask | (ids == int(eot))
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end, as_tuple=False).flatten()


@torch.no_grad()
def apply_pointer_to_logits(
    ptr: MultiScaleSessionPointer,
    ids_1d: torch.Tensor,
    h_1d: torch.Tensor,
    logits_2d: torch.Tensor,
    enter_id: int,
    leave_id: int,
    eot_id: int,
    chunk_q: int = 256,
    h_mid_1d: torch.Tensor = None,
    eos_id: int = -1,
) -> torch.Tensor:
    """Strictly causal chunked inference of MultiScaleSessionPointer on `<tool_call>` positions."""
    pos = call_positions(ids_1d, enter_id, leave_id, eot_id)
    if pos.numel() == 0:
        return logits_2d
    out = logits_2d.clone()
    state = ptr.prepare(ids_1d, h_1d, h_mid_1d, eos_id=eos_id)
    for k in range(0, pos.numel(), chunk_q):
        p_sl = pos[k : k + chunk_q]
        out[p_sl] = ptr(ids_1d, p_sl, out[p_sl], state)
    return out


def fit_session_pointer(
    model,
    ctok,
    toks,
    cats,
    offs: np.ndarray,
    canon_lut: np.ndarray,
    holdout_docs: list,
    rank: int,
    world: int,
    use_ddp: bool,
    seed: int,
    doc_boundaries_fn,
    rope_tables_fn,
    n_train_steps: int = 160,
    ptr_cal_docs: list = None,
    d_ptr: int = 96,
):
    """Fast Pre-Cached Dual-Depth OOS Fitter & Exact Evaluator for MultiScaleSessionPointer (~1.5s on 8xH100).

    1. Extracts frozen `(h_final, h_mid)` ONCE across unseen-repo `ptr_cal_docs` windows per rank
       (falling back to disjoint `train_docs` only on tiny smoke corpora with no `ptr_cal_docs`).
    2. Trains `MultiScaleSessionPointer` for `n_train_steps` distributed cosine-LR AdamW steps with pure FP32 `lm_head`.
    3. Runs exact paired all-`tool_args`-token evaluation (`base_bpb` vs `ptr_bpb`) on disjoint unseen-repo `holdout_docs`.
    """
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    eos_id = int(ctok.eos_id)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eot_i = int(eot_id) if (eot_id is not None and eot_id >= 0) else -1

    canon, emissions = build_pointer_tables(ctok, canon_lut)
    ptr = MultiScaleSessionPointer(dim, canon, emissions, d_ptr=d_ptr).to(device)
    if use_ddp and world > 1:
        for p in ptr.parameters():
            dist.broadcast(p.data, src=0)

    r_dim = int(model.c["rope_dim"])
    rope_cos, rope_sin = rope_tables_fn(T, r_dim, float(model.c["rope_theta"]), device)
    rng = np.random.default_rng((int(seed), 4321, rank))

    ptr_cal_list = [int(i) for i in (ptr_cal_docs or []) if int(offs[int(i), 1] - offs[int(i), 0]) >= 8]
    hold_set = set(int(x) for x in holdout_docs) | set(ptr_cal_list)
    val_docs = list(holdout_docs)[rank::world]
    train_fallback = [
        int(i) for i in range(len(offs))
        if (i not in hold_set) and (int(offs[i, 1] - offs[i, 0]) >= 8)
    ]
    if not train_fallback:
        train_fallback = [int(i) for i in range(len(offs)) if int(offs[i, 1] - offs[i, 0]) >= 4]

    full_oos = len(ptr_cal_list) >= max(world, 16)
    fit_pool = ptr_cal_list if full_oos else (ptr_cal_list + train_fallback)
    if not fit_pool:
        return ptr.eval(), {
            "fit_s": 0.0, "val_tokens": 0, "val_bytes": 0,
            "unseen_cal_docs": 0, "full_oos": False,
            "base_bpb": 0.0, "ptr_bpb": 0.0, "gain_bpb": 0.0, "enabled": False,
        }

    my_fit_docs = fit_pool[rank::world]
    if not my_fit_docs:
        my_fit_docs = [fit_pool[rank % len(fit_pool)]]

    # 1. Pre-extract frozen `(ids, qi, h_final, h_mid)` once per rank (~0.4s on 8xH100)
    # Two-pass window selection: cover ALL distinct fit documents first before taking a second window.
    cached_windows = []
    max_wins_per_rank = 20 if device.type == "cuda" else 4
    doc_win_plan = []
    for doc in my_fit_docs:
        slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        n = shi_ne - slo
        if n < 4:
            continue
        if n > T:
            r_lo = int(rng.integers(1, n - T + 1))
            doc_win_plan.append((slo, n, [r_lo, 0]))
        else:
            doc_win_plan.append((slo, n, [0]))

    with torch.no_grad():
        for w_pass in (0, 1):
            for slo, n, w_starts in doc_win_plan:
                if len(cached_windows) >= max_wins_per_rank:
                    break
                if w_pass >= len(w_starts):
                    continue
                w_lo = w_starts[w_pass]
                w_hi = min(n, w_lo + T)
                ids_np = np.asarray(toks[slo + w_lo : slo + w_hi], dtype=np.int64)
                tags_np = np.asarray(cats[slo + w_lo + 1 : slo + w_hi], dtype=np.uint8)
                qi = np.flatnonzero((tags_np == 6) | (tags_np == 7))
                if len(qi) == 0:
                    qi = np.arange(len(ids_np) - 1, dtype=np.int64)
                ids = torch.from_numpy(ids_np).to(device)
                cu, mx, pos, dk = doc_boundaries_fn(ids[None], eos_id=eos_id)
                sl = (~dk) | (ids == eot_i) if eot_i >= 0 else (~dk)
                hf, hm = model.hidden(
                    ids, rope_cos[pos], rope_sin[pos], dk, cu, max(1, mx),
                    log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                    sink_local=sl,
                    return_mid=True,
                )
                cached_windows.append((ids, qi, hf.detach(), hm.detach()))
            if len(cached_windows) >= max_wins_per_rank:
                break

    if not cached_windows:
        doc0 = fit_pool[0]
        slo, shi = int(offs[doc0, 0]), min(int(offs[doc0, 1]), int(offs[doc0, 0]) + T)
        ids = torch.from_numpy(np.asarray(toks[slo:shi], dtype=np.int64)).to(device)
        with torch.no_grad():
            cu, mx, pos, dk = doc_boundaries_fn(ids[None], eos_id=eos_id)
            sl = (~dk) | (ids == eot_i) if eot_i >= 0 else (~dk)
            hf, hm = model.hidden(
                ids, rope_cos[pos], rope_sin[pos], dk, cu, max(1, mx),
                log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                sink_local=sl,
                return_mid=True,
            )
        cached_windows.append((ids, np.arange(max(1, len(ids) - 1), dtype=np.int64), hf.detach(), hm.detach()))

    # 2. Pre-extract frozen (h_final, h_mid) ONCE for disjoint unseen-repo `val_docs` (fast exact checkpoint eval)
    W_f = model.lm_head.weight.detach().float()
    pb_lens = ctok.pb_lens
    val_cached = []
    val_bytes_local = 0.0
    with torch.no_grad():
        for doc in val_docs:
            slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
            has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
            shi_ne = shi - int(has_eos)
            n = shi_ne - slo
            if n < 2:
                continue
            lo, prev_hi = 0, 0
            while True:
                hi = min(n, lo + T)
                ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
                cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
                score_from = max(1, prev_hi - lo)
                arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
                if np.any(arg_mask):
                    q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                    ids = torch.from_numpy(ids_np).to(device)
                    cu, mx, pos, dk = doc_boundaries_fn(ids[None], eos_id=eos_id)
                    sl = (~dk) | (ids == eot_i) if eot_i >= 0 else (~dk)
                    hf, hm = model.hidden(
                        ids, rope_cos[pos], rope_sin[pos], dk, cu, max(1, mx),
                        log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                        sink_local=sl,
                        return_mid=True,
                    )
                    q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                    tgt_all = ids.index_select(0, q_ix + 1)
                    val_cached.append((ids, hf.detach(), hm.detach(), q_ix, tgt_all))
                    val_bytes_local += float(pb_lens[ids_np[q_pos_np + 1]].sum())
                if hi >= n:
                    break
                prev_hi = hi
                lo += S

    @torch.no_grad()
    def _eval_val():
        ptr.eval()
        st = torch.zeros(4, dtype=torch.float64, device=device)
        st[3] = val_bytes_local
        for ids_v, hf_v, hm_v, q_ix_v, tgt_v in val_cached:
            state_v = ptr.prepare(ids_v, hf_v, hm_v, eos_id=eos_id)
            for c0 in range(0, len(q_ix_v), 256):
                qc = q_ix_v[c0 : c0 + 256]
                tc = tgt_v[c0 : c0 + 256]
                lm_c = F.linear(hf_v.index_select(0, qc).float(), W_f)
                nll_c, base_c = ptr(ids_v, qc, lm_c, state_v, target=tc)
                st[0] += float(nll_c.sum().item())
                st[1] += float(base_c.sum().item())
                st[2] += float(nll_c.numel())
        if use_ddp and world > 1:
            dist.all_reduce(st, op=dist.ReduceOp.SUM)
        nll_s, base_s, tok_c, byte_c = st.tolist()
        ln2_loc = math.log(2.0)
        b_bpb = (base_s / (max(1.0, byte_c) * ln2_loc)) if byte_c > 0 else 0.0
        p_bpb = (nll_s / (max(1.0, byte_c) * ln2_loc)) if byte_c > 0 else 0.0
        ptr.train()
        return b_bpb, p_bpb, int(tok_c), int(byte_c)

    # 3. Fit MultiScaleSessionPointer with dropout=0.15, wd=0.04, cosine LR & best-val early-stop checkpoints
    lr_max, lr_min = 2.5e-3, 2.5e-4
    optim = torch.optim.AdamW(
        ptr.parameters(), lr=lr_max, weight_decay=0.04, fused=(device.type == "cuda")
    )
    q_batch = 192 if device.type == "cuda" else 32
    n_steps = int(n_train_steps)
    eval_steps = set(s for s in (40, 80, 120, n_steps) if 0 < s <= n_steps)
    eval_steps.add(n_steps)
    best_ptr_bpb = float("inf")
    best_base_bpb = 0.0
    best_tok_cnt = 0
    best_byte_cnt = 0
    best_step = n_steps
    best_sd = None
    ptr.train()

    for it in range(n_steps):
        prog = float(it) / float(max(1, n_steps - 1))
        cur_lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        optim.param_groups[0]["lr"] = cur_lr

        ids, qi, hf, hm = cached_windows[int(rng.integers(len(cached_windows)))]
        ix_np = rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch))
        ix = torch.from_numpy(ix_np).to(device=device, dtype=torch.long)
        with torch.no_grad():
            lm = F.linear(hf.index_select(0, ix).float(), W_f)
            tgt = ids.index_select(0, ix + 1)

        state = ptr.prepare(ids, hf, hm, eos_id=eos_id)
        nll, _ = ptr(ids, ix, lm, state, target=tgt)
        optim.zero_grad(set_to_none=True)
        nll.mean().backward()
        if use_ddp and world > 1:
            grad_flat = torch.cat([p.grad.reshape(-1) for p in ptr.parameters()])
            dist.all_reduce(grad_flat, op=dist.ReduceOp.AVG)
            off = 0
            for p in ptr.parameters():
                n_p = p.numel()
                p.grad.copy_(grad_flat[off : off + n_p].view_as(p))
                off += n_p
        torch.nn.utils.clip_grad_norm_(ptr.parameters(), 2.0)
        optim.step()

        if (it + 1) in eval_steps:
            b_bpb, p_bpb, tc_v, bc_v = _eval_val()
            if p_bpb < best_ptr_bpb:
                best_ptr_bpb = p_bpb
                best_base_bpb = b_bpb
                best_tok_cnt = tc_v
                best_byte_cnt = bc_v
                best_step = it + 1
                best_sd = {k: v.detach().cpu().clone() for k, v in ptr.state_dict().items()}

    if best_sd is not None:
        ptr.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    ptr.eval()
    del cached_windows, val_cached

    base_bpb = best_base_bpb
    ptr_bpb = best_ptr_bpb if math.isfinite(best_ptr_bpb) else base_bpb
    tok_cnt = best_tok_cnt
    byte_cnt = best_byte_cnt
    gain_bpb = base_bpb - ptr_bpb
    info = {
        "fit_s": round(time.perf_counter() - t0, 2),
        "val_tokens": int(tok_cnt),
        "val_bytes": int(byte_cnt),
        "unseen_cal_docs": int(len(ptr_cal_list)),
        "full_oos": bool(full_oos),
        "d_ptr": int(d_ptr),
        "best_step": int(best_step),
        "base_bpb": round(base_bpb, 6),
        "ptr_bpb": round(ptr_bpb, 6),
        "gain_bpb": round(gain_bpb, 6),
        "enabled": bool(gain_bpb > 0.0002),
    }
    return ptr.eval(), info
