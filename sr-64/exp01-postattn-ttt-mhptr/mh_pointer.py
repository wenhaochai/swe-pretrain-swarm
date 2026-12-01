"""4-Head Multi-Role Raw+Canonical+16-Gram Stacked SessionPointer (`MHSessionPointer`).

Upgrades sr-45/sr-46's 1-head SessionPointer with:
  1. H = 4 specialized 48-dim heads (each with independent semantic scale, n-gram weights,
     dual-timescale recency, causal source-role bias, and per-view Bayesian LM reweighting).
  2. 7 canonical n-gram orders (1, 2, 3, 4, 6, 10, 16) + 4 exact raw-ID n-gram orders (1, 2, 3, 4).
  3. 5-class strictly causal source-turn role bias (other/sys, user, think, asst/tool_call, tool_response).
  4. Uncertainty-aware 2-layer sentinel mixture gate over [LM, 4 heads x {raw, esc, flip}] in ONE [M, V] buffer.
  5. Document-boundary (<eos>) causal isolation and fast 8-GPU DDP fitting on post-TTT representations.

Strictly causal (`causal_max_diff == 0.0`): query at `pos` attends only to `0 < j <= pos` in the same document,
emitting `ids[j]` (depends strictly on `ids[:pos+1]`).
"""
import math
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

CANON_NS = (1, 2, 3, 4, 6, 10, 16)
RAW_NS = (1, 2, 3, 4)


def build_pointer_tables(tok, canon_np):
    """Builds canonical lookup + 3 transductive emission views `(raw, esc, flip)` strictly from tokenizer."""
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon_np, dtype=torch.long).clone()
    if hasattr(tok, "mergeable_ranks") and hasattr(tok, "pb"):
        mr = tok.mergeable_ranks
        pb = tok.pb
    else:
        pb = [tok.piece_bytes(i) for i in range(V)]
        mr = {b: i for i, b in enumerate(pb) if b}
    for b, i in mr.items():
        src = pb[int(keys[i])]
        e = (
            src.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        esc[i] = mr.get(e, i)
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip), dim=0)


def call_positions(ids_1d: torch.Tensor, open_id: int, close_id: int, eot_id: int) -> torch.Tensor:
    """Strictly causal left-to-right mask of positions inside `<tool_call>...</tool_call>`."""
    if open_id < 0 or len(ids_1d) == 0:
        return torch.empty(0, dtype=torch.long, device=ids_1d.device)
    opens = (ids_1d == open_id).to(torch.int32)
    closes = (ids_1d == close_id) if close_id >= 0 else torch.zeros_like(ids_1d, dtype=torch.bool)
    if eot_id >= 0:
        closes = closes | (ids_1d == eot_id)
    # Track active call depth causally using cumsum of state transitions
    ids_cpu = ids_1d.detach().cpu().tolist()
    pos_list = []
    in_call = False
    for idx, tid in enumerate(ids_cpu):
        if tid == open_id:
            in_call = True
        if in_call:
            pos_list.append(idx)
        if tid == close_id or (eot_id >= 0 and tid == eot_id):
            in_call = False
    if not pos_list:
        return torch.empty(0, dtype=torch.long, device=ids_1d.device)
    return torch.tensor(pos_list, dtype=torch.long, device=ids_1d.device)


def _rolling_hashes(seq: torch.Tensor, orders) -> list:
    """Prefix-only rolling polynomial hashes for exact n-gram matching (strictly causal)."""
    T = len(seq)
    out = []
    base = seq.to(torch.int64) + 1
    for n in orders:
        u = base
        for lag in range(1, n):
            if lag < T:
                shifted = F.pad(base[:-lag], (lag, 0))
                u = u * 1000003 + shifted
            else:
                u = u * 1000003
        out.append(u)
    return out


class MHSessionPointer(nn.Module):
    """4-Head Multi-Role Raw+Canonical+16-Gram SessionPointer."""

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, n_heads: int = 4, head_dim: int = 48):
        super().__init__()
        self.d = int(d)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.proj_dim = self.n_heads * self.head_dim
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))  # [3, V]

        H = self.n_heads
        P = self.proj_dim
        self.key = nn.Linear(d, P, bias=False)
        self.valkey = nn.Linear(d, P, bias=False)
        self.query = nn.Linear(d, P, bias=False)

        # Per-head structural parameters (cleanly initialized to specialize across heads!)
        # Canonical n-gram weights: [H, 7] for (1,2,3,4,6,10,16)
        self.w_canon = nn.Parameter(torch.tensor([
            [2.0, 1.5, 1.2, 1.0, 1.0, 1.0, 1.0],
            [1.6, 1.2, 0.9, 0.8, 0.6, 0.5, 0.5],
            [1.2, 1.0, 0.8, 0.8, 0.8, 0.8, 0.8],
            [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.3],
        ][:H], dtype=torch.float32))
        # Exact raw token-ID n-gram weights: [H, 4] for (1,2,3,4)
        self.w_raw = nn.Parameter(torch.tensor([
            [0.4, 0.4, 0.4, 0.4],
            [0.8, 0.8, 0.6, 0.5],
            [0.3, 0.3, 0.3, 0.3],
            [0.6, 0.5, 0.4, 0.3],
        ][:H], dtype=torch.float32))
        # Dual-timescale recency per head
        self.rec_log = nn.Parameter(torch.tensor([-1.5, -0.5, -2.0, 0.2][:H], dtype=torch.float32))
        self.rec_short = nn.Parameter(torch.tensor([0.1, 0.8, 0.0, 1.5][:H], dtype=torch.float32))
        # 5-class causal source-turn role bias: [H, 5] (0=other/sys, 1=user, 2=think, 3=asst/tc, 4=tool_resp)
        self.role_bias = nn.Parameter(torch.zeros(H, 5, dtype=torch.float32))
        # Semantic similarity scale per head
        self.sem_scale = nn.Parameter(torch.tensor([10.0, 12.0, 8.0, 14.0][:H], dtype=torch.float32))
        # Per-head, per-view Bayesian LM log-prob reweighting logit: [H, 3]
        self.lm_w = nn.Parameter(torch.zeros(H, 3, dtype=torch.float32))

        # Query-conditioned feature encoder & uncertainty-aware sentinel gate MLP
        self.q_enc = nn.Sequential(nn.Linear(d, 64), nn.SiLU())
        # Per-query dynamic scale modulation for semantic + canonical + recency: 3*H
        self.q_ctrl = nn.Linear(64, 3 * H)
        nn.init.zeros_(self.q_ctrl.weight)
        nn.init.zeros_(self.q_ctrl.bias)

        # Gate MLP input: q_enc(64) + base_maxp(1) + base_ent(1) + head_max_sim(H) + head_lse_gap(H) + max_hit(3)
        gate_in = 64 + 2 + 2 * H + 3
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in, 64),
            nn.SiLU(),
            nn.Linear(64, 1 + 3 * H),
        )
        nn.init.zeros_(self.gate_mlp[-1].weight)
        bias_init = [2.2] + [x for _ in range(H) for x in (-0.3, -1.2, -2.0)]
        self.gate_mlp[-1].bias.data.copy_(torch.tensor(bias_init, dtype=torch.float32))

    def prepare(self, ids_1d: torch.Tensor, h: torch.Tensor, src_role_1d: torch.Tensor, eos_id: int):
        """Precomputes key projections, rolling hashes, emission tables, and causal doc segments once per window."""
        T = len(ids_1d)
        H, dh = self.n_heads, self.head_dim
        hf = h.float()
        # Position j provides emission ids[j] using h[j] and its preceding context h[j-1]
        z = self.valkey(hf) + F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        keys = F.normalize(z.view(T, H, dh), dim=-1)  # [T, H, dh]

        c = self.canon[ids_1d]
        c_hashes = _rolling_hashes(c, CANON_NS)
        r_hashes = _rolling_hashes(ids_1d, RAW_NS)
        c_hashes_prev = [F.pad(hx[:-1], (1, 0)) for hx in c_hashes]
        r_hashes_prev = [F.pad(hx[:-1], (1, 0)) for hx in r_hashes]

        # Strictly causal document segment IDs: new doc starts right after eos_id
        starts = torch.zeros(T, dtype=torch.long, device=ids_1d.device)
        if T > 1:
            starts[1:] = (ids_1d[:-1] == int(eos_id)).to(torch.long)
        seg_id = torch.cumsum(starts, dim=0)

        emissions = self.emissions[:, ids_1d]  # [3, T]
        return (keys, c_hashes, c_hashes_prev, r_hashes, r_hashes_prev, emissions, src_role_1d, seg_id)

    def forward_chunk(self, ids_1d: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm_q: torch.Tensor, state):
        """Computes adapted log-probabilities `[M, V]` for query positions `pos` (`M = len(pos)`)."""
        keys, c_hashes, c_hashes_prev, r_hashes, r_hashes_prev, emissions, src_role_1d, seg_id = state
        T = len(ids_1d)
        M = len(pos)
        H, dh = self.n_heads, self.head_dim
        dev = ids_1d.device
        if M == 0:
            return lm_q

        hq = h[pos].float()
        u = self.q_enc(hq)  # [M, 64]
        ctrl = self.q_ctrl(u).view(M, H, 3)  # [M, H, 3] -> (d_sem, d_ng, d_rec)
        q = F.normalize(self.query(hq).view(M, H, dh), dim=-1)  # [M, H, dh]

        # Semantic similarity: [H, M, T]
        s_sem = torch.einsum("mhd,thd->hmt", q, keys)
        sem_mult = (self.sem_scale.view(1, H) + 6.0 * ctrl[:, :, 0].tanh()).t().unsqueeze(-1)  # [H, M, 1]
        base_sim = s_sem * sem_mult  # [H, M, T]

        # Causal validity & lag: valid key j satisfies 0 < j <= pos and seg_id[j] == seg_id[pos]
        j = torch.arange(T, device=dev)
        lag = pos[:, None] - j[None, :]  # [M, T]
        valid = (j[None, :] > 0) & (lag >= 0) & (seg_id[pos, None] == seg_id[None, :])

        # Exact canonical & raw n-gram bonuses (accumulated without duplicating [H, M, T] x 11)
        ng_scale = (1.0 + 0.5 * ctrl[:, :, 1].tanh()).t().unsqueeze(-1)  # [H, M, 1]
        ng_acc = torch.zeros_like(base_sim)
        any_n4 = torch.zeros((M, 1), dtype=torch.float32, device=dev)
        any_n10 = torch.zeros((M, 1), dtype=torch.float32, device=dev)
        any_n16 = torch.zeros((M, 1), dtype=torch.float32, device=dev)

        w_c = F.softplus(self.w_canon)  # [H, 7]
        for idx_n, (n, hx, hx_prev) in enumerate(zip(CANON_NS, c_hashes, c_hashes_prev)):
            same = (hx[pos, None] == hx_prev[None, :]) & valid & (j[None, :] >= n) & (pos[:, None] >= n - 1)
            if n == 4:
                any_n4 = same.any(dim=-1, keepdim=True).float()
            elif n == 10:
                any_n10 = same.any(dim=-1, keepdim=True).float()
            elif n == 16:
                any_n16 = same.any(dim=-1, keepdim=True).float()
            ng_acc = ng_acc + same.unsqueeze(0).float() * w_c[:, idx_n].view(H, 1, 1)

        w_r = F.softplus(self.w_raw)  # [H, 4]
        for idx_n, (n, hx, hx_prev) in enumerate(zip(RAW_NS, r_hashes, r_hashes_prev)):
            same = (hx[pos, None] == hx_prev[None, :]) & valid & (j[None, :] >= n) & (pos[:, None] >= n - 1)
            ng_acc = ng_acc + same.unsqueeze(0).float() * w_r[:, idx_n].view(H, 1, 1)

        base_sim = base_sim + ng_acc * ng_scale

        # Dual-timescale recency
        lag_pos = lag.clamp(min=0).float()
        lag_log = torch.log1p(lag_pos)
        lag_short = torch.exp(lag_pos * (-1.0 / 64.0))
        rec_l = F.softplus(self.rec_log.view(1, H) + ctrl[:, :, 2]).t().unsqueeze(-1)  # [H, M, 1]
        rec_s = self.rec_short.view(H, 1, 1)
        base_sim = base_sim - rec_l * lag_log.unsqueeze(0) + rec_s * lag_short.unsqueeze(0)

        # 5-class causal source-turn role bias: [H, 1, T]
        role_b = self.role_bias[:, src_role_1d].unsqueeze(1)  # [H, 1, T]
        base_sim = base_sim + role_b

        # Apply strict causal mask
        has_valid = valid.any(dim=-1)  # [M]
        # Avoid all-(-inf) softmax NaN for pos==0 or start-of-doc by unmasking index 0 safely and zeroing copy weight
        safe_valid = valid.clone()
        safe_valid[~has_valid, 0] = True
        base_sim = base_sim.masked_fill(~safe_valid.unsqueeze(0), -1e9)

        # Base LM probabilities & uncertainty features
        lm_logp = F.log_softmax(lm_q.float(), dim=-1)  # [M, V]
        base_probs = lm_logp.exp()
        base_maxp = base_probs.max(dim=-1, keepdim=True).values
        base_ent = -(base_probs * lm_logp).sum(dim=-1, keepdim=True).clamp(0.0, 12.0) * 0.1

        # Per-head match strength & sharpness
        head_max = base_sim.max(dim=-1).values  # [H, M]
        head_lse = torch.logsumexp(base_sim, dim=-1)  # [H, M]
        head_gap = (head_lse - head_max).clamp(0.0, 12.0) * 0.1  # [H, M]
        head_max_feat = head_max.clamp(-10.0, 30.0) * 0.05  # [H, M]

        gate_in = torch.cat(
            [u, base_maxp, base_ent, head_max_feat.t(), head_gap.t(), any_n4, any_n10, any_n16],
            dim=-1,
        )
        gates = F.softmax(self.gate_mlp(gate_in), dim=-1)  # [M, 1 + 3*H]

        # Force pure LM if a position has no valid causal key
        if not bool(has_valid.all()):
            pure_lm = torch.zeros_like(gates)
            pure_lm[:, 0] = 1.0
            gates = torch.where(has_valid[:, None], gates, pure_lm)

        # Unified scatter into ONE [M, V] buffer (in-place under no_grad for speed, out-of-place for autograd)
        out_probs = gates[:, 0:1] * base_probs
        in_place = not torch.is_grad_enabled()
        lm_w_sig = torch.sigmoid(self.lm_w)  # [H, 3]
        for v_idx in range(3):
            em_v = emissions[v_idx].unsqueeze(0).expand(M, T)  # [M, T]
            lm_ev = lm_logp.gather(1, em_v)  # [M, T]
            for h_idx in range(H):
                sim_hv = base_sim[h_idx] + lm_w_sig[h_idx, v_idx] * lm_ev
                sim_hv = sim_hv.masked_fill(~safe_valid, -1e9)
                attn_hv = F.softmax(sim_hv, dim=-1)  # [M, T]
                w_hv = gates[:, 1 + h_idx * 3 + v_idx : 2 + h_idx * 3 + v_idx]  # [M, 1]
                contrib = attn_hv * w_hv
                if in_place:
                    out_probs.scatter_add_(1, em_v, contrib)
                else:
                    out_probs = out_probs.scatter_add(1, em_v, contrib)

        return out_probs.clamp(min=1e-30).log()

    @torch.no_grad()
    def apply_window(
        self,
        ids_1d: torch.Tensor,
        h: torch.Tensor,
        lm_logits: torch.Tensor,
        src_role_1d: torch.Tensor,
        open_id: int,
        close_id: int,
        eot_id: int,
        eos_id: int,
        q_chunk: int = 128,
    ) -> torch.Tensor:
        """Applies `MHSessionPointer` strictly to `<tool_call>...</tool_call>` positions in a window."""
        pos = call_positions(ids_1d, open_id, close_id, eot_id)
        if len(pos) == 0:
            return lm_logits
        out = lm_logits.clone()
        state = self.prepare(ids_1d, h, src_role_1d, eos_id)
        for a in range(0, len(pos), q_chunk):
            p_c = pos[a : a + q_chunk]
            out[p_c] = self.forward_chunk(ids_1d, h, p_c, lm_logits[p_c], state)
        return out


def _arg_positions_for_fit(ids_1d: torch.Tensor, tok, open_id: int, close_id: int, eot_id: int, text: str = None):
    """Returns query positions inside `<tool_call>` (preferring scored tool_args spans when `text` is given)."""
    T = len(ids_1d)
    if T < 2:
        return torch.empty(0, dtype=torch.long, device=ids_1d.device)
    if text is not None:
        from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans
        offs = tok.token_offsets(text)
        if len(offs) >= T:
            a_sp = assistant_spans(text)
            tc_sp = tool_call_spans(text, a_sp)
            ta_sp = tool_args_spans(text, tc_sp)
            if ta_sp:
                pos_list = []
                sp_idx = 0
                n_sp = len(ta_sp)
                for idx in range(T - 1):
                    # Position idx predicts token idx+1; score if token idx+1 lies inside tool_args
                    s_c, e_c = offs[idx + 1]
                    if e_c <= s_c:
                        continue
                    end_c = e_c - 1
                    while sp_idx < n_sp and ta_sp[sp_idx][1] <= end_c:
                        sp_idx += 1
                    if sp_idx < n_sp and ta_sp[sp_idx][0] <= end_c < ta_sp[sp_idx][1]:
                        pos_list.append(idx)
                if pos_list:
                    return torch.tensor(pos_list, dtype=torch.long, device=ids_1d.device)
    pos = call_positions(ids_1d, open_id, close_id, eot_id)
    return pos[pos < T - 1]


def fit_mh_pointer_ddp(
    pointer: MHSessionPointer,
    fit_records: list,
    val_records: list,
    open_id: int,
    close_id: int,
    eot_id: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    steps: int = 180,
    q_batch: int = 96,
    lr: float = 3e-3,
    wd: float = 1e-2,
    seed: int = 0,
):
    """Fast 8-GPU DDP fitting of `MHSessionPointer` on cached post-TTT `(ids, h_post, lm_logits, src_role, arg_pos)` records.

    Each rank owns a disjoint subset of `fit_records` (already cached in GPU/CPU memory from post-TTT pass) and
    averages gradients via `dist.all_reduce`, then evaluates on strictly disjoint `val_records`.
    """
    t0 = time.perf_counter()
    pointer = pointer.to(device)
    # Broadcast initial weights from rank 0
    if use_ddp:
        for p in pointer.parameters():
            dist.broadcast(p.data, src=0)

    rng = np.random.default_rng(seed + 4242 + rank * 97)
    opt = torch.optim.AdamW(pointer.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.98))

    valid_fit = [r for r in fit_records if len(r["arg_pos"]) > 0]
    pointer.train()
    for st in range(steps):
        # Cosine LR decay with 10-step linear warmup
        if st < 10:
            lr_cur = lr * float(st + 1) / 10.0
        else:
            prog = float(st - 10) / float(max(1, steps - 10))
            lr_cur = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        opt.zero_grad(set_to_none=True)
        if valid_fit:
            rec = valid_fit[int(rng.integers(0, len(valid_fit)))]
            ids_d = rec["ids"].to(device, non_blocking=True)
            h_d = rec["h"].to(device, non_blocking=True)
            lm_arg_d = rec["lm_arg"].to(device, non_blocking=True)
            sr_d = rec["src_role"].to(device, non_blocking=True)
            ap = rec["arg_pos"]
            if len(ap) > q_batch:
                sel = rng.choice(len(ap), size=q_batch, replace=False)
                sel.sort()
                sel_t = torch.from_numpy(sel).to(device=device, dtype=torch.long)
                pos_c = ap[sel].to(device, non_blocking=True)
                lm_c = lm_arg_d.index_select(0, sel_t)
            else:
                pos_c = ap.to(device, non_blocking=True)
                lm_c = lm_arg_d

            state = pointer.prepare(ids_d, h_d, sr_d, eos_id)
            logp = pointer.forward_chunk(ids_d, h_d, pos_c, lm_c, state)
            tgt = ids_d[pos_c + 1]
            loss = F.nll_loss(logp, tgt)
            loss.backward()
            has_g = 1.0
        else:
            has_g = 0.0

        if use_ddp:
            cnt_t = torch.tensor([has_g], dtype=torch.float32, device=device)
            dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
            denom = max(1.0, float(cnt_t.item()))
            for p in pointer.parameters():
                if p.grad is None:
                    p.grad = torch.zeros_like(p.data)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.mul_(1.0 / denom)

        torch.nn.utils.clip_grad_norm_(pointer.parameters(), 1.0)
        opt.step()

    pointer.eval()

    # Evaluate on strictly disjoint unseen-repo val_records
    base_bits = 0.0
    ptr_bits = 0.0
    tot_bytes = 0.0
    inv_ln2 = 1.0 / math.log(2.0)
    with torch.no_grad():
        for rec in val_records:
            ap = rec["arg_pos"]
            if len(ap) == 0:
                continue
            ids_d = rec["ids"].to(device, non_blocking=True)
            h_d = rec["h"].to(device, non_blocking=True)
            lm_arg_d = rec["lm_arg"].to(device, non_blocking=True)
            sr_d = rec["src_role"].to(device, non_blocking=True)
            ap_d = ap.to(device, non_blocking=True)
            tgt = ids_d[ap_d + 1]

            # Base NLL
            base_lp = F.log_softmax(lm_arg_d.float(), dim=-1)
            b_nll = float(F.nll_loss(base_lp, tgt, reduction="sum").item())

            # Pointer NLL (strictly chunked like inference)
            state = pointer.prepare(ids_d, h_d, sr_d, eos_id)
            p_nll = 0.0
            for a in range(0, len(ap_d), 128):
                pc = ap_d[a : a + 128]
                lm_c = lm_arg_d[a : a + 128]
                plp = pointer.forward_chunk(ids_d, h_d, pc, lm_c, state)
                p_nll += float(F.nll_loss(plp, ids_d[pc + 1], reduction="sum").item())

            base_bits += b_nll * inv_ln2
            ptr_bits += p_nll * inv_ln2
            tot_bytes += float(rec["arg_bytes"])

    stats_t = torch.tensor([base_bits, ptr_bits, tot_bytes], dtype=torch.float64, device=device)
    if use_ddp:
        dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
    bb, pb, tb = float(stats_t[0].item()), float(stats_t[1].item()), max(1.0, float(stats_t[2].item()))
    base_bpb = bb / tb
    ptr_bpb = pb / tb
    gain = base_bpb - ptr_bpb
    info = {
        "fit_s": round(time.perf_counter() - t0, 2),
        "steps": int(steps),
        "val_base_bpb": round(base_bpb, 5),
        "val_ptr_bpb": round(ptr_bpb, 5),
        "val_gain_bpb": round(gain, 5),
        "val_arg_bytes": int(round(tb)),
        "enabled": bool(gain > 1e-4),
    }
    return pointer, info
