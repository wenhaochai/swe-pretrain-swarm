"""Doc-isolated, chunked Dual-Depth (h_final + h_mid) 5-Channel 10-Order SessionPointer.

Synthesizes:
  - sr-45/scaled-pointer-stack (`pointer.py` / `fit_pointer.py`)
  - sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s (`MultiScaleSessionPointer`: dual-depth `h_final + h_mid`,
    7 canonical {1,2,3,4,6,10,16} + 3 exact {1,2,4} prefix orders, 5 transduction channels
    {raw, esc_exact, esc_canon, unesc, flip})
  - Wolpert (1992) Stage-2 out-of-sample `head.mix` gate calibration on unseen singleton-repo holdout docs
  - Strict intra-doc `<eos>` isolation + 512-query chunking + pure-FP32 lm_head parity.
"""
import os
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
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


def tables(tok, canon):
    """Build canonical key LUT and 5 emission views: (raw, esc_exact, esc_canon, unesc, flip)."""
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc_exact = raw.clone()
    esc_canon = raw.clone()
    unesc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    pb = tok.pb
    for b, i in mr.items():
        if i >= V:
            continue
        esc_exact[i] = mr.get(_json_escape_bytes(b), i)
        c_id = int(keys[i])
        src_c = pb[c_id] if 0 <= c_id < len(pb) else b
        esc_canon[i] = mr.get(_json_escape_bytes(src_c), int(esc_exact[i]))
        unesc[i] = mr.get(_json_unescape_bytes(b), i)
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else (b" " + b), i)
        st = src_c.strip()
        if st:
            keys[i] = mr.get(st.lower(), c_id)
    return keys, torch.stack((raw, esc_exact, esc_canon, unesc, flip), dim=0)


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1) -> torch.Tensor:
    """Strictly causal mask of positions inside an open `<tool_call>` block (reset on `</tool_call>`, `<|eot_id|>`, `<eos>`)."""
    if enter < 0 or ids.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, ids.shape[0] + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_mask = (ids == leave) if leave >= 0 else torch.zeros_like(ids, dtype=torch.bool)
    if eot >= 0:
        end_mask = end_mask | (ids == eot)
    if eos >= 0:
        end_mask = end_mask | (ids == eos)
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end, as_tuple=False).flatten()


def _prefix_hashes(seq_ids: torch.Tensor, orders, doc_pos: torch.Tensor):
    """Strictly causal intra-doc rolling polynomial hashes (zero cross-doc bleed)."""
    T = int(seq_ids.numel())
    c = seq_ids.to(torch.int64)
    out = []
    for n in orders:
        u = c + 1
        for lag in range(1, n):
            if lag < T:
                shifted = F.pad(c[:-lag], (lag, 0))[:T] + 1
                shifted = torch.where(doc_pos >= lag, shifted, torch.zeros_like(shifted))
                u = u * 1000003 + shifted
            else:
                u = u * 1000003
        out.append(u)
    return out


class SessionPointer(nn.Module):
    N_CHANNELS = 5

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, d_ptr: int = 96):
        super().__init__()
        self.d = int(d)
        self.d_ptr = int(d_ptr)
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())

        in_dim = 2 * self.d
        self.key = nn.Linear(in_dim, d_ptr, bias=False)
        self.valkey = nn.Linear(in_dim, d_ptr, bias=False)
        self.query = nn.Linear(in_dim, d_ptr, bias=False)

        n_ctrl = len(CANON_ORDERS) + len(EXACT_ORDERS) + 2 + self.N_CHANNELS  # 7 + 3 + 2 + 5 = 17
        self.controls = nn.Sequential(nn.Linear(in_dim, d_ptr), nn.SiLU(), nn.Linear(d_ptr, n_ctrl))
        n_feat = d_ptr + 2 + self.N_CHANNELS + 3  # d_ptr + (lm_top, lm_ent) + 5 peaks + 3 summary stats
        self.mix = nn.Sequential(nn.Linear(n_feat, 48), nn.SiLU(), nn.Linear(48, 1 + self.N_CHANNELS))

        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor(
                [1.8, 1.4, 1.0, 1.0, 1.0, 1.0, 1.2,   # 7 canonical orders (1,2,3,4,6,10,16)
                 0.5, 0.5, 0.6,                         # 3 exact orders (1,2,4)
                 0.2,                                   # log-lag recency slope
                 0.0,                                   # semantic temperature
                 0.0, 0.0, 0.0, 0.0, 0.0],              # 5 channel LM-prior gates
                dtype=torch.float32,
            )
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.2, 0.0, -0.8, -0.8, -1.8, -2.0], dtype=torch.float32))

    def _fuse_states(self, h_final: torch.Tensor, h_mid: torch.Tensor = None) -> torch.Tensor:
        hf = F.rms_norm(h_final.float(), (self.d,), eps=1e-5)
        hm = hf if h_mid is None else F.rms_norm(h_mid.float(), (self.d,), eps=1e-5)
        return torch.cat((hf, hm), dim=-1)

    def prepare(self, ids: torch.Tensor, h_final: torch.Tensor, h_mid: torch.Tensor = None, eos_id: int = -1):
        T = int(ids.shape[0])
        dev = ids.device
        h_cat = self._fuse_states(h_final, h_mid)

        if eos_id >= 0 and T > 1:
            is_new = torch.zeros(T, dtype=torch.bool, device=dev)
            is_new[1:] = ids[:-1] == eos_id
            doc_id = is_new.long().cumsum(0)
            reset_pos = torch.where(is_new, torch.arange(T, device=dev), 0).cummax(0).values
            doc_pos = torch.arange(T, device=dev) - reset_pos
        else:
            doc_id = torch.zeros(T, dtype=torch.long, device=dev)
            doc_pos = torch.arange(T, device=dev)

        k_prev = F.pad(self.key(h_cat)[:-1], (0, 0, 1, 0)) if T > 0 else self.key(h_cat)
        if T > 0:
            k_prev = k_prev.masked_fill(doc_pos[:, None] == 0, 0.0)
        z = F.normalize(self.valkey(h_cat) + k_prev, dim=-1)

        c_hashes = _prefix_hashes(self.canon[ids], CANON_ORDERS, doc_pos)
        e_hashes = _prefix_hashes(ids, EXACT_ORDERS, doc_pos)
        return z, h_cat, c_hashes, e_hashes, self.emissions[:, ids], doc_id, doc_pos

    def forward(self, ids: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, h_cat, c_hashes, e_hashes, emissions, doc_id, doc_pos = state
        T = int(ids.shape[0])
        hq = h_cat.index_select(0, pos)
        u_hid = F.silu(self.controls[0](hq))
        f = self.controls[-1](u_hid)
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.t()) * (14.0 + 8.0 * f[:, 11:12].tanh())

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        same_doc = doc_id[pos, None] == doc_id[None, :]
        valid_mask = (lag >= 0) & same_doc

        pos_dp = doc_pos[pos, None]
        j_dp = doc_pos[None, :]
        n_c = len(CANON_ORDERS)
        for i, (n, hx) in enumerate(zip(CANON_ORDERS, c_hashes)):
            hx_prev = F.pad(hx[:-1], (1, 0))
            same = (hx[pos, None] == hx_prev[None, :]) & (j_dp >= n) & (pos_dp >= (n - 1)) & valid_mask
            s = s + f[:, i:i + 1] * same
        for i, (n, hx) in enumerate(zip(EXACT_ORDERS, e_hashes)):
            hx_prev = F.pad(hx[:-1], (1, 0))
            same = (hx[pos, None] == hx_prev[None, :]) & (j_dp >= n) & (pos_dp >= (n - 1)) & valid_mask
            s = s + f[:, n_c + i:n_c + i + 1] * same

        s = s - F.softplus(f[:, 10:11]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [u_hid, lm_top, lm_ent]
        experts = []
        for ch in range(self.N_CHANNELS):
            emit = emissions[ch]
            lm_emit = lm_lp[:, emit]
            sim = s + torch.sigmoid(f[:, 12 + ch:13 + ch]) * lm_emit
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
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(1)
        if target is None:
            c = sum(gates[:, ch + 1:ch + 2] * p for ch, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, ch + 1] * v for ch, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base

    @torch.no_grad()
    def apply_to_logits(
        self,
        ids: torch.Tensor,
        h_final: torch.Tensor,
        logits: torch.Tensor,
        enter: int,
        leave: int,
        eot: int,
        eos: int = -1,
        chunk: int = 512,
        h_mid: torch.Tensor = None,
    ) -> torch.Tensor:
        """Apply Dual-Depth MultiScale SessionPointer strictly causally at `<tool_call>` positions in chunks of `chunk`."""
        pos = call_positions(ids, enter, leave, eot, eos=eos)
        if pos.numel() == 0:
            return logits
        state = self.prepare(ids, h_final, h_mid=h_mid, eos_id=eos)
        out = logits.clone()
        for q0 in range(0, int(pos.numel()), chunk):
            p_sl = pos[q0:q0 + chunk]
            lm_sl = logits.index_select(0, p_sl)
            out[p_sl] = self(ids, p_sl, lm_sl, state, target=None)
        return out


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
    holdout,
    out_dir: str,
    n_steps: int = 180,
):
    """Fast Cached Unseen-Repo Fitter & Exact All-Arg-Token Evaluator for Dual-Depth 5-Ch 10-Order SessionPointer.

    Fits directly on pre-extracted unseen-repo `hold_fit` windows (`i % 5 != 0`, eliminating post-multi-epoch
    train-memorization gate collapse) and evaluates exact sliding-window `<tool_call>`-gated BPB on strictly
    disjoint unseen-repo `hold_val` (`i % 5 == 0`) with pure IEEE FP32 `lm_head` parity (`allow_tf32=False`).
    """
    import math
    import time
    import model as M

    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    eos_id = int(ctok.eos_id)
    en_tok = ctok.token_to_id("<tool_call>")
    ex_tok = ctok.token_to_id("</tool_call>")
    et_tok = ctok.token_to_id("<|eot_id|>")
    en_id = -1 if en_tok is None else int(en_tok)
    ex_id = -1 if ex_tok is None else int(ex_tok)
    et_id = -1 if et_tok is None else int(et_tok)

    is_cuda = (device.type == "cuda")
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if is_cuda else False
    if is_cuda and prev_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False

    try:
        head = SessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
        use_ddp = dist.is_initialized() and world > 1
        if use_ddp:
            for p in head.parameters():
                dist.broadcast(p.data, src=0)

        rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), float(model.c["rope_theta"]), device)
        rng = np.random.default_rng((int(seed), 4321, int(rank)))
        hold_list = list(holdout)
        hold_fit = [d for i, d in enumerate(hold_list) if (i % 5) != 0]
        hold_val = [d for i, d in enumerate(hold_list) if (i % 5) == 0]
        if not hold_fit:
            hold_fit = hold_list if hold_list else list(range(len(offs)))
        if not hold_val:
            hold_val = hold_fit[:min(8, len(hold_fit))]

        # 1. Pre-extract frozen unseen-repo `(ids, qi, hf, hm)` once per rank (~0.5s on 8xH100)
        my_fit_docs = hold_fit[rank::world]
        if not my_fit_docs:
            my_fit_docs = [hold_fit[rank % len(hold_fit)]]
        max_wins = 20 if is_cuda else 4
        cached_windows = []
        with torch.no_grad():
            for doc in my_fit_docs:
                if len(cached_windows) >= max_wins:
                    break
                slo, shi = int(offs[int(doc), 0]), int(offs[int(doc), 1])
                has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
                shi_ne = shi - int(has_eos)
                n = shi_ne - slo
                if n < 4:
                    continue
                win_starts = [0]
                if n > T:
                    win_starts.append(int(rng.integers(1, n - T + 1)))
                for w_lo in win_starts[:2]:
                    if len(cached_windows) >= max_wins:
                        break
                    w_hi = min(n, w_lo + T)
                    ids_np = np.asarray(toks[slo + w_lo:slo + w_hi], dtype=np.int64)
                    tags_np = np.asarray(cats[slo + w_lo + 1:slo + w_hi], dtype=np.uint8)
                    qi = np.flatnonzero((tags_np == 6) | (tags_np == 7))
                    if len(qi) == 0:
                        qi = np.arange(max(1, len(ids_np) - 1), dtype=np.int64)
                    ids = torch.from_numpy(ids_np).to(device)
                    cu, _, pos_r, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
                    sink_r = (~dk) | (ids == et_id) if et_id >= 0 else (~dk)
                    hf, hm = model.hidden(
                        ids, rope[0].index_select(0, pos_r), rope[1].index_select(0, pos_r),
                        dk, cu, int(ids.shape[0]),
                        log_pos=torch.log1p(pos_r.float() * (1.0 / 16.0)),
                        sink_local=sink_r,
                        return_mid=True,
                    )
                    cached_windows.append((ids, qi, hf.detach(), hm.detach() if hm is not None else None))

        if not cached_windows:
            slo, shi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
            ids = torch.from_numpy(np.asarray(toks[slo:shi], dtype=np.int64)).to(device)
            with torch.no_grad():
                cu, _, pos_r, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
                hf, hm = model.hidden(ids, rope[0].index_select(0, pos_r), rope[1].index_select(0, pos_r), dk, cu, max(1, len(ids)), return_mid=True)
            cached_windows.append((ids, np.arange(max(1, len(ids) - 1), dtype=np.int64), hf.detach(), hm.detach() if hm is not None else None))

        # 2. Fit Dual-Depth 5-Ch 10-Order SessionPointer directly on unseen-repo `hold_fit` with cosine LR
        lr_max, lr_min = 2.5e-3, 2.5e-4
        optim = torch.optim.AdamW(head.parameters(), lr=lr_max, weight_decay=0.01, fused=is_cuda)
        W_lm = model.lm_head.weight.detach().float()
        q_batch = 192 if is_cuda else 32
        head.train()

        for it in range(int(n_steps)):
            prog = float(it) / float(max(1, int(n_steps) - 1))
            optim.param_groups[0]["lr"] = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))

            w_idx = int(rng.integers(len(cached_windows)))
            ids, qi, hf, hm = cached_windows[w_idx]
            k_q = min(q_batch, max(1, len(qi)))
            ix_np = rng.choice(qi, size=k_q, replace=(len(qi) < k_q))
            ix = torch.from_numpy(ix_np).to(device=device, dtype=torch.long)
            with torch.no_grad():
                lm = F.linear(hf.index_select(0, ix).float(), W_lm)
                tgt = ids.index_select(0, ix + 1)

            state = head.prepare(ids, hf, h_mid=hm, eos_id=eos_id)
            nll, base = head(ids, ix, lm, state, target=tgt)
            optim.zero_grad(set_to_none=True)
            nll.mean().backward()
            if use_ddp:
                grad = torch.cat([p.grad.reshape(-1) for p in head.parameters()])
                dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                    p.grad.copy_(g.view_as(p))
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            optim.step()
            if (it % 45 == 0 or it == int(n_steps) - 1) and rank == 0:
                print(f"[pointer] step={it}/{n_steps} nll={nll.detach().mean().item():.4f} base={base.detach().mean().item():.4f}", flush=True)

        del cached_windows
        head.eval()

        # 3. Exact all-argument-token evaluation on strictly disjoint unseen-repo `hold_val` (`i % 5 == 0`)
        my_val = hold_val[rank::world]
        pb_lens = ctok.pb_lens
        tot_ptr_nll = 0.0
        tot_base_nll = 0.0
        tot_bytes = 0
        tot_toks = 0

        with torch.no_grad():
            for doc in my_val:
                slo, shi = int(offs[int(doc), 0]), int(offs[int(doc), 1])
                has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
                shi_ne = shi - int(has_eos)
                n = shi_ne - slo
                if n < 2:
                    continue
                lo, prev_hi = 0, 0
                while True:
                    hi = min(n, lo + T)
                    ids_np = np.asarray(toks[slo + lo:slo + hi], dtype=np.int64)
                    cats_np = np.asarray(cats[slo + lo:slo + hi], dtype=np.uint8)
                    score_from = max(1, prev_hi - lo)
                    arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
                    if np.any(arg_mask):
                        q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                        ids = torch.from_numpy(ids_np).to(device)
                        cu, _, pos_r, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
                        sink_r = (~dk) | (ids == et_id) if et_id >= 0 else (~dk)
                        hf, hm = model.hidden(
                            ids, rope[0].index_select(0, pos_r), rope[1].index_select(0, pos_r),
                            dk, cu, int(ids.shape[0]),
                            log_pos=torch.log1p(pos_r.float() * (1.0 / 16.0)),
                            sink_local=sink_r,
                            return_mid=True,
                        )
                        tc_ix = call_positions(ids, en_id, ex_id, et_id, eos=eos_id)
                        tc_set = set(tc_ix.cpu().tolist())
                        state = head.prepare(ids, hf, h_mid=hm, eos_id=eos_id)

                        q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                        tgt = ids.index_select(0, q_ix + 1)
                        in_tc = torch.tensor([int(p_i) in tc_set for p_i in q_pos_np], dtype=torch.bool, device=device)

                        for c0 in range(0, len(q_ix), 128):
                            qc = q_ix[c0:c0 + 128]
                            tc = tgt[c0:c0 + 128]
                            mc = in_tc[c0:c0 + 128]
                            lm_c = F.linear(hf.index_select(0, qc).float(), W_lm)
                            p_nll, b_nll = head(ids, qc, lm_c, state, target=tc)
                            eff_nll = torch.where(mc, p_nll, b_nll)
                            tot_ptr_nll += float(eff_nll.double().sum().item())
                            tot_base_nll += float(b_nll.double().sum().item())
                        tot_toks += int(len(q_pos_np))
                        tot_bytes += int(pb_lens[ids_np[q_pos_np + 1]].sum())
                    if hi >= n:
                        break
                    prev_hi = hi
                    lo += S

        ev = torch.tensor([tot_ptr_nll, tot_base_nll, float(tot_bytes), float(tot_toks)], dtype=torch.float64, device=device)
        if use_ddp:
            dist.all_reduce(ev, op=dist.ReduceOp.SUM)

        all_ptr_nll, all_base_nll, all_b, all_toks = (
            float(ev[0].item()), float(ev[1].item()), float(ev[2].item()), int(round(float(ev[3].item())))
        )
        ln2 = math.log(2.0)
        base_bpb = (all_base_nll / ln2) / max(1.0, all_b)
        ptr_bpb = (all_ptr_nll / ln2) / max(1.0, all_b)
        gain_bpb = base_bpb - ptr_bpb
        elapsed = time.perf_counter() - t0

        info = {
            "exact_base_bpb": round(base_bpb, 6),
            "exact_ptr_bpb": round(ptr_bpb, 6),
            "exact_gain_bpb": round(gain_bpb, 6),
            "fit_docs": int(len(hold_fit)),
            "val_docs": int(len(hold_val)),
            "val_tokens": int(all_toks),
            "val_bytes": int(round(all_b)),
            "fit_s": round(elapsed, 2),
        }
        if rank == 0:
            print(f"[pointer] unseen_val exact: {info}", flush=True)
            os.makedirs(out_dir, exist_ok=True)
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))
        return head.eval(), info
    finally:
        if is_cuda and prev_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
