"""Group B Schedule, Training-Only `<tool_call>` TF-MTP-{2,3}, Window-Sharded Holdout Evaluation,
Post-Extra SWA/PEMA Holdout Gate + Folded `1/tau*`, and Static Causality + Statelessness Verification (`sr-25`).
"""
import math

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import model as M


class _MTPHorizonHead(torch.nn.Module):
    """Lightweight Teacher-Forced Gated Bilinear Horizon Head (`k=2` or `k=3`, training-only, `0.0 s` inference cost)."""

    def __init__(self, d: int, n_ctx_toks: int, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.n_ctx = int(n_ctx_toks)
        self.eps = float(eps)
        in_dim = self.d * (1 + self.n_ctx)
        self.ln_h = torch.nn.Parameter(torch.ones(self.d))
        self.w_gate = torch.nn.Linear(in_dim, self.d, bias=False)
        self.w_cand = torch.nn.Linear(in_dim, self.d, bias=False)
        self.w_proj = torch.nn.Linear(self.d, self.d, bias=False)
        self.out_ln = torch.nn.Parameter(torch.ones(self.d))

    @torch.no_grad()
    def init_weights(self, gen: torch.Generator):
        self.ln_h.fill_(1.0)
        self.out_ln.fill_(1.0)
        std_in = 0.68 / math.sqrt(self.w_gate.in_features)
        for lin in (self.w_gate, self.w_cand):
            z = torch.empty(lin.weight.shape, dtype=torch.float32)
            torch.nn.init.trunc_normal_(z, mean=0.0, std=std_in, a=-3 * std_in, b=3 * std_in, generator=gen)
            lin.weight.copy_(z.to(lin.weight.device))
        std_out = 0.34 / math.sqrt(self.d)
        zp = torch.empty(self.w_proj.weight.shape, dtype=torch.float32)
        torch.nn.init.trunc_normal_(zp, mean=0.0, std=std_out, a=-3 * std_out, b=3 * std_out, generator=gen)
        self.w_proj.weight.copy_(zp.to(self.w_proj.weight.device))

    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:
        dt = h_sel.dtype
        D = self.d
        parts = [F.rms_norm(h_sel.float(), (D,), weight=self.ln_h.float(), eps=self.eps).to(dt)]
        for e in e_toks:
            parts.append(F.rms_norm(e.float(), (D,), eps=self.eps).to(dt))
        cat_in = torch.cat(parts, dim=-1)
        gated = F.silu(F.linear(cat_in, self.w_gate.weight.to(dt))) * F.linear(cat_in, self.w_cand.weight.to(dt))
        out = h_sel + F.linear(gated, self.w_proj.weight.to(dt))
        return F.rms_norm(out.float(), (D,), weight=self.out_ln.float(), eps=self.eps).to(dt)


class ToolCallMTPAdapter(torch.nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.head2 = _MTPHorizonHead(hidden, n_ctx_toks=1, eps=eps)
        self.head3 = _MTPHorizonHead(hidden, n_ctx_toks=2, eps=eps)

    @torch.no_grad()
    def init_weights(self, seed: int):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 3030)
        self.head2.init_weights(gen)
        self.head3.init_weights(gen)


def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 30,
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.60,
    anneal_min: float = 0.15,
    mom_cooldown: bool = True,
    batch_mult: float = 1.0,
    stage_steps: int = 1,
    crit_batch_exp: float = 0.35,
    sde_ramp_steps: int = 32,
):
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * cd_prog)

    if batch_mult > 1.001 and crit_batch_exp > 0.0:
        ramp = min(1.0, float(max(1, stage_steps)) / float(max(1, sde_ramp_steps)))
        sde_mult = 1.0 + ramp * ((float(batch_mult) ** float(crit_batch_exp)) - 1.0)
        wsd_f = min(1.0, wsd_f * sde_mult)

    lr = peak_lr * min(warm, wsd_f)

    if t_frac <= anneal_start:
        af = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af = 1.0 - (1.0 - anneal_min) * a_prog

    mom_cd_frac = cd_prog if mom_cooldown else 0.0
    return lr, af, mom_cd_frac


def encode_eval_windows(
    texts: list,
    ctok: M.CopyTikTok,
    seq_len: int,
    smoke_mode: bool = False,
    eval_sink_bos: bool = True,
    return_split_bytes: bool = False,
    doc_repo_ids: list = None,
):
    """Pre-encodes `/data/train` holdout sessions into longest-first `(win_ids_i64, sf, sel_idx_i64, doc_fold, repo_id)` windows.

    Sharding by window index after sorting longest-first prevents NCCL collective imbalance (`KNOWN_FAILURES` #2).
    When `eval_sink_bos=True`, matches `/task/nanotb/bpb.py` (`M.bos_id != None`) bit-for-bit (`L = seq_len - 1`,
    prepending `bos_id` to every continuation window `lo > 0`).
    """
    windows = []
    total_bytes = 0.0
    split_bytes = [0.0, 0.0]
    L = max(2, int(seq_len) - (1 if eval_sink_bos else 0))
    S = max(1, L // 2)
    bos_id = int(ctok.bos_id)
    doc_ord = 0
    repo_fold_map = {}
    for t_idx, text in enumerate(texts):
        if not text:
            continue
        if smoke_mode and len(text) > max(seq_len * 24, 24000):
            text = text[:max(seq_len * 24, 24000)]
        ids_list = ctok.encode(text)
        if len(ids_list) < 8:
            continue
        offs_list = ctok.token_offsets(text)
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        if doc_repo_ids is not None and t_idx < len(doc_repo_ids):
            r_id = int(doc_repo_ids[t_idx])
            doc_fold = repo_fold_map.setdefault(r_id, len(repo_fold_map) & 1)
        else:
            r_id = int(doc_ord)
            doc_fold = int(doc_ord & 1)
        doc_ord += 1
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = model_output_mask(text, offs_np, a_spans)
        total_bytes += float(a_bytes)
        split_bytes[doc_fold] += float(a_bytes)
        lo, prev, n_tok = 0, 0, len(ids_list)
        first_id = int(ids_list[0])
        while lo < n_tok:
            hi = min(lo + L, n_tok)
            prepend = bool(eval_sink_bos) and not (lo == 0 and first_id == bos_id)
            if prepend:
                seg_len = hi - lo
                win_ids = np.empty(1 + seg_len, dtype=np.int64)
                win_ids[0] = bos_id
                win_ids[1:] = ids_list[lo:hi]
                win_mask = np.empty(1 + seg_len, dtype=bool)
                win_mask[0] = False
                win_mask[1:] = a_mask[lo:hi]
                s_eff = max(prev, lo)
                sf = (s_eff - lo) + 1
            else:
                sf = max(1, prev - lo)
                win_ids = np.asarray(ids_list[lo:hi], dtype=np.int64)
                win_mask = a_mask[lo:hi]
            if len(win_ids) > sf and bool(win_mask[sf:].any()):
                sel_rel = np.flatnonzero(win_mask[sf:len(win_ids)]).astype(np.int64)
                windows.append((win_ids, int(sf), sel_rel, int(doc_fold), int(r_id)))
            if hi == n_tok:
                break
            prev = hi
            lo += S
    windows.sort(key=lambda w: -len(w[0]))
    if return_split_bytes:
        return windows, float(total_bytes), (float(split_bytes[0]), float(split_bytes[1]))
    return windows, float(total_bytes)


@torch.no_grad()
def eval_windows_fast_bf16(
    model: M.Inkling2Mini,
    windows: list,
    total_bytes: float,
    W_head: torch.Tensor,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
) -> float:
    """Fast `tool_args` BPB evaluator on `Inkling2Mini`."""
    if not windows or total_bytes <= 0.0:
        return float("inf")
    was_training = model.training
    model.eval()
    ln2 = math.log(2.0)
    eos_id = int(model.c.get("eos_id", M.EOS_ID))
    if getattr(model, "_head_surface_rows", None) is not None:
        import lexical
        W_use = lexical.compose_vocab(W_head, model._head_surface_rows, variant=model._surface_variant)
    else:
        W_use = W_head
    hb = getattr(model, "head_bias", None)
    hb_f32 = hb.detach().to(device=device, dtype=torch.float32) if hb is not None else None
    tot_bits = torch.zeros(1, dtype=torch.float64, device=device)
    try:
        for w_i in range(rank, len(windows), world):
            win_ids_np, sf, sel_rel_np = windows[w_i][:3]
            ids_2d = torch.from_numpy(win_ids_np).unsqueeze(0).to(device=device, dtype=torch.long)
            cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
            ids_flat = ids_2d.reshape(-1)
            h = model.hidden(ids_flat, cu, mx)
            sel_rel = torch.from_numpy(sel_rel_np).to(device=device, dtype=torch.long)
            h_sel = h.index_select(0, sel_rel + (sf - 1))
            tgt_sel = ids_flat.index_select(0, sel_rel + sf)
            logits_sel = F.linear(h_sel.to(W_use.dtype), W_use).float()
            if hb_f32 is not None:
                logits_sel.add_(hb_f32)
            nll_bits = F.cross_entropy(logits_sel, tgt_sel, reduction="sum") / ln2
            tot_bits[0] += float(nll_bits.double().item())
        if use_ddp and world > 1:
            dist.all_reduce(tot_bits, op=dist.ReduceOp.SUM)
    finally:
        if was_training:
            model.train()
    return float(tot_bits[0].item() / total_bytes)


@torch.no_grad()
def eval_windows_wrapper_bpb(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    windows: list,
    total_bytes: float,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    split_bytes: tuple = None,
):
    """Exact end-of-training `M._M` wrapper BPB evaluation (optionally returning `(tot_bpb, split_a_bpb, split_b_bpb)`)."""
    if not windows or total_bytes <= 0.0:
        if split_bytes is not None:
            return float("inf"), float("inf"), float("inf")
        return float("inf")
    was_training = model.training
    model.eval()
    ln2 = math.log(2.0)
    tot_bits = torch.zeros(2, dtype=torch.float64, device=device)
    try:
        w_wrap = M._M(model, ctok, device, seq_len)
        for w_i in range(rank, len(windows), world):
            w_tup = windows[w_i]
            win_ids_np, sf, sel_rel_np = w_tup[:3]
            d_fold = int(w_tup[3]) if len(w_tup) > 3 else 0
            ids_2d = torch.from_numpy(win_ids_np).unsqueeze(0).to(device=device, dtype=torch.long)
            logits = w_wrap.logits(ids_2d)[0]
            sel_rel = torch.from_numpy(sel_rel_np).to(device=device, dtype=torch.long)
            logits_sel = logits.index_select(0, sel_rel + (sf - 1)).float()
            tgt_sel = ids_2d[0].index_select(0, sel_rel + sf)
            nll_bits = F.cross_entropy(logits_sel, tgt_sel, reduction="sum") / ln2
            tot_bits[d_fold & 1] += float(nll_bits.double().item())
        if use_ddp and world > 1:
            dist.all_reduce(tot_bits, op=dist.ReduceOp.SUM)
    finally:
        if was_training:
            model.train()
    sum_bits = float((tot_bits[0] + tot_bits[1]).item())
    tot_bpb = float(sum_bits / total_bytes)
    if split_bytes is not None:
        b_a, b_b = float(split_bytes[0]), float(split_bytes[1])
        bpb_a = float(tot_bits[0].item() / b_a) if b_a > 0.0 else tot_bpb
        bpb_b = float(tot_bits[1].item() / b_b) if b_b > 0.0 else tot_bpb
        return tot_bpb, bpb_a, bpb_b
    return tot_bpb


def _build_fold_repo_x_counts(windows: list) -> tuple:
    """Counts per-`(repo_id, x_id)` occurrences within each disjoint fold across all holdout windows."""
    counts = ({}, {})
    for w_i, w_tup in enumerate(windows):
        win_ids_np, sf, sel_rel_np = w_tup[:3]
        if len(sel_rel_np) == 0:
            continue
        f_idx = (int(w_tup[3]) if len(w_tup) > 3 else 0) & 1
        r_id = int(w_tup[4]) if len(w_tup) > 4 else int(w_i)
        cf = counts[f_idx]
        x_np = win_ids_np[sel_rel_np + (sf - 1)]
        vals, cnts = np.unique(x_np, return_counts=True)
        for tok_id, c in zip(vals.tolist(), cnts.tolist()):
            k_rx = (r_id, int(tok_id))
            cf[k_rx] = cf.get(k_rx, 0) + int(c)
    return counts


def _obs_weights_np(fold_counts_f: dict, r_id: int, x_np: np.ndarray, rcap: float = 8.0) -> np.ndarray:
    """Caps effective observation count per `(repo_id, x_id)` at `rcap` (`GROUP_B.md` `#4f1a7f2` / `#1cedc5f`)."""
    w_np = np.ones(len(x_np), dtype=np.float32)
    rc = float(rcap)
    for tok_id in np.unique(x_np).tolist():
        c = fold_counts_f.get((r_id, int(tok_id)), 1)
        if c > rc:
            w_np[x_np == tok_id] = rc / float(c)
    return w_np


@torch.no_grad()
def _accum_newton_id_stats_(
    z_f32: torch.Tensor,
    x_in: torch.Tensor,
    tgt: torch.Tensor,
    w_obs: torch.Tensor,
    g_buf: torch.Tensor,
    h_buf: torch.Tensor,
    chunk: int = 1024,
) -> tuple:
    """Exact 1-step Newton-Raphson gradient & Hessian of `NLL(beta * z)` at `beta = 1.0` per input token `x_in`."""
    n = int(z_f32.shape[0])
    V = int(g_buf.shape[0])
    tok_tot = 0.0
    h_tot = 0.0
    for i in range(0, n, chunk):
        z = z_f32[i : i + chunk].float()
        xi = x_in[i : i + chunk].clamp(0, V - 1)
        yi = tgt[i : i + chunk]
        wi = w_obs[i : i + chunk].to(torch.float64)
        p = F.softmax(z, dim=-1)
        ez = (p * z).sum(dim=-1)
        z_diff = z - ez.unsqueeze(-1)
        var = (p * z_diff * z_diff).sum(dim=-1)
        zy = z.gather(1, yi.unsqueeze(1)).squeeze(1)
        g = (ez - zy).to(torch.float64) * wi
        h = var.clamp_min(0.0).to(torch.float64) * wi
        g_buf.scatter_add_(0, xi, g)
        h_buf.scatter_add_(0, xi, h)
        tok_tot += float(wi.sum().item())
        h_tot += float(h.sum().item())
    return tok_tot, h_tot


@torch.no_grad()
def _solve_eb_id_inv_tau(
    g_buf: torch.Tensor,
    h_buf: torch.Tensor,
    tok_tot: float,
    h_tot: float,
    beta0: float = 1.0,
    prior_n: float = 64.0,
    beta_min: float = 0.55,
    beta_max: float = 1.55,
) -> torch.Tensor:
    """Empirical-Bayes shrinkage of per-input-token inverse temperature toward `beta0 = 1.0`."""
    mean_h = h_tot / max(1.0, tok_tot)
    prior_h = max(1e-6, float(prior_n) * mean_h)
    step = g_buf / (h_buf + prior_h)
    beta = torch.clamp(float(beta0) - step, min=float(beta_min), max=float(beta_max))
    return beta.to(torch.float32)


@torch.no_grad()
def calibrate_folded_head_temp(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    windows: list,
    total_bytes: float,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    min_gain_bpb: float = 1e-4,
    split_bytes: tuple = None,
    rcap: float = 8.0,
    prior_n: float = 64.0,
):
    """Single-pass 2-fold repo-disjoint CV `lm_head` calibration (`J8` MAP `(1/tau*, db*)` + Flat-EB `id_inv_tau[x_t]`)."""
    if not windows or total_bytes <= 0.0:
        return 1.0, float("nan"), float("nan"), False
    taus = (
        0.90, 0.92, 0.94, 0.96, 0.98, 1.00, 0.0 + 1.02, 1.04, 1.06, 1.08,
        1.10, 1.12, 1.14, 1.16, 1.18, 1.20, 1.22, 1.24, 1.26, 1.28,
        1.30, 1.33, 1.36, 1.40, 1.45,
    )
    inv_taus = [1.0 / t for t in taus]
    idx_100 = taus.index(1.00)
    was_training = model.training
    model.eval()
    ln2 = math.log(2.0)
    V = int(model.c["vocab"])
    fold_rx_counts = _build_fold_repo_x_counts(windows)
    tot_bits = torch.zeros((2, len(taus)), dtype=torch.float64, device=device)
    cnt_fold = torch.zeros((2, V), dtype=torch.float64, device=device)
    exp_fold = torch.zeros((2, V), dtype=torch.float64, device=device)
    cached_sel = []
    try:
        w_wrap = M._M(model, ctok, device, seq_len)
        for w_i in range(rank, len(windows), world):
            w_tup = windows[w_i]
            win_ids_np, sf, sel_rel_np = w_tup[:3]
            d_fold = int(w_tup[3]) if len(w_tup) > 3 else 0
            r_id = int(w_tup[4]) if len(w_tup) > 4 else int(w_i)
            f_idx = d_fold & 1
            ids_2d = torch.from_numpy(win_ids_np).unsqueeze(0).to(device=device, dtype=torch.long)
            logits = w_wrap.logits(ids_2d)[0]
            sel_rel = torch.from_numpy(sel_rel_np).to(device=device, dtype=torch.long)
            q_idx = sel_rel + (sf - 1)
            logits_sel = logits.index_select(0, q_idx).float()
            xin_sel = ids_2d[0].index_select(0, q_idx)
            tgt_sel = ids_2d[0].index_select(0, sel_rel + sf)
            row_f = tot_bits[f_idx]
            for k_t, inv_t in enumerate(inv_taus):
                l_scaled = logits_sel if k_t == idx_100 else (logits_sel * inv_t)
                nll_b = F.cross_entropy(l_scaled, tgt_sel, reduction="sum") / ln2
                row_f[k_t] += float(nll_b.double().item())
            if logits_sel.shape[0] > 0 and logits_sel.shape[1] == V:
                probs_1 = F.softmax(logits_sel, dim=-1)
                exp_fold[f_idx].add_(probs_1.sum(dim=0, dtype=torch.float64))
                cnt_fold[f_idx].scatter_add_(
                    0, tgt_sel, torch.ones_like(tgt_sel, dtype=torch.float64)
                )
                x_np = win_ids_np[sel_rel_np + (sf - 1)]
                w_np = _obs_weights_np(fold_rx_counts[f_idx], r_id, x_np, rcap=rcap)
                cached_sel.append((
                    logits_sel.to(dtype=torch.bfloat16).cpu(),
                    tgt_sel.cpu(),
                    xin_sel.cpu(),
                    torch.from_numpy(w_np),
                    f_idx,
                ))
        if use_ddp and world > 1:
            dist.all_reduce(tot_bits, op=dist.ReduceOp.SUM)
            dist.all_reduce(cnt_fold, op=dist.ReduceOp.SUM)
            dist.all_reduce(exp_fold, op=dist.ReduceOp.SUM)

        bits_np = tot_bits.cpu().numpy()
        bpbs_tot = ((bits_np[0] + bits_np[1]) / float(total_bytes)).tolist()
        base_bpb = float(bpbs_tot[idx_100])
        has_two_folds = (
            split_bytes is not None
            and float(split_bytes[0]) > 0.0
            and float(split_bytes[1]) > 0.0
        )
        if has_two_folds:
            b0, b1 = float(split_bytes[0]), float(split_bytes[1])
            bpbs_a = (bits_np[0] / b0).tolist()
            bpbs_b = (bits_np[1] / b1).tolist()
            best_i_a = int(np.argmin(bpbs_a))
            best_i_b = int(np.argmin(bpbs_b))
            oos_gain_b = float(bpbs_b[idx_100] - bpbs_b[best_i_a])
            oos_gain_a = float(bpbs_a[idx_100] - bpbs_a[best_i_b])
            best_i = int(np.argmin(bpbs_tot)) if (oos_gain_b >= 5e-5 and oos_gain_a >= 5e-5) else best_i_a
            best_tau = float(taus[best_i])
            best_bpb = float(bpbs_tot[best_i])
            temp_applied = bool(
                oos_gain_b >= 5e-5
                and (base_bpb - best_bpb) >= float(min_gain_bpb)
                and abs(best_tau - 1.0) >= 0.015
            )
            temp_cv_bits = float(bits_np[1, best_i_a] + bits_np[0, best_i_b])
            temp_cv_bpb = temp_cv_bits / float(total_bytes)

            # Step A: 2-fold repo-disjoint CV `J8` MAP Dirichlet-shrinkage bias calibration `(1/tau*, db*)`,
            # strictly gated against BOTH uncalibrated `tau=1.0` and scalar `1/tau*` on BOTH folds.
            inv_t_a = float(inv_taus[best_i_a]) if temp_applied else 1.0
            inv_t_b = float(inv_taus[best_i_b]) if temp_applied else 1.0
            inv_t_full = float(1.0 / best_tau) if temp_applied else 1.0
            map_grid = (
                (256.0, 0.25), (256.0, 0.50),
                (128.0, 0.25), (128.0, 0.50),
                (64.0, 0.25), (64.0, 0.50),
            )
            dbs_f0 = []  # fit on fold 0 -> eval OOS on fold 1
            dbs_f1 = []  # fit on fold 1 -> eval OOS on fold 0
            for prior_s, eta in map_grid:
                db0 = eta * torch.log((cnt_fold[0] + prior_s) / (exp_fold[0] + prior_s))
                db0 = (db0 - db0.mean()).to(dtype=torch.float32)
                db1 = eta * torch.log((cnt_fold[1] + prior_s) / (exp_fold[1] + prior_s))
                db1 = (db1 - db1.mean()).to(dtype=torch.float32)
                dbs_f0.append(db0)
                dbs_f1.append(db1)
            map_oos_bits = torch.zeros((2, len(map_grid)), dtype=torch.float64, device=device)
            for l_cpu, t_cpu, _x_cpu, _w_cpu, f_idx in cached_sel:
                l_gpu = l_cpu.to(device=device, dtype=torch.float32)
                t_gpu = t_cpu.to(device=device, dtype=torch.long)
                if f_idx == 1:
                    l_base = l_gpu * inv_t_a
                    for m_i, db0 in enumerate(dbs_f0):
                        nll_m = F.cross_entropy(l_base + db0, t_gpu, reduction="sum") / ln2
                        map_oos_bits[1, m_i] += float(nll_m.double().item())
                else:
                    l_base = l_gpu * inv_t_b
                    for m_i, db1 in enumerate(dbs_f1):
                        nll_m = F.cross_entropy(l_base + db1, t_gpu, reduction="sum") / ln2
                        map_oos_bits[0, m_i] += float(nll_m.double().item())
            if use_ddp and world > 1:
                dist.all_reduce(map_oos_bits, op=dist.ReduceOp.SUM)
            map_np = map_oos_bits.cpu().numpy()
            cv_bpbs_map = ((map_np[0] + map_np[1]) / float(total_bytes)).tolist()
            best_m = int(np.argmin(cv_bpbs_map))
            map_cv_bpb = float(cv_bpbs_map[best_m])
            ref_f0_bpb = min(float(bpbs_a[idx_100]), float(bits_np[0, best_i_b] / b0))
            ref_f1_bpb = min(float(bpbs_b[idx_100]), float(bits_np[1, best_i_a] / b1))
            gain_f0 = ref_f0_bpb - float(map_np[0, best_m] / b0)
            gain_f1 = ref_f1_bpb - float(map_np[1, best_m] / b1)
            ref_cv_bpb = min(base_bpb, temp_cv_bpb)
            if gain_f0 >= 5e-5 and gain_f1 >= 5e-5 and (ref_cv_bpb - map_cv_bpb) >= 2e-4:
                prior_s, eta = map_grid[best_m]
                cnt_tot = cnt_fold[0] + cnt_fold[1]
                exp_tot = exp_fold[0] + exp_fold[1]
                db_full = eta * torch.log((cnt_tot + 2.0 * prior_s) / (exp_tot + 2.0 * prior_s))
                db_full = (db_full - db_full.mean()).to(device=device, dtype=torch.float32)
                if inv_t_full != 1.0:
                    model.lm_head.weight.mul_(inv_t_full)
                hb = getattr(model, "head_bias", None)
                if hb is not None:
                    hb.data.mul_(inv_t_full).add_(db_full.to(dtype=hb.dtype))
                else:
                    model.register_buffer("head_bias", db_full, persistent=True)
                    model.c["head_bias_mode"] = "fixed_lse0"
                model.mark_weights_dirty()
                fit0_inv, fit0_db = inv_t_a, dbs_f0[best_m]
                fit1_inv, fit1_db = inv_t_b, dbs_f1[best_m]
                full_inv, full_db = inv_t_full, db_full
                eff_tau = float(1.0 / inv_t_full)
                cur_bpb = map_cv_bpb
                any_applied = True
            elif temp_applied:
                model.lm_head.weight.mul_(1.0 / best_tau)
                if getattr(model, "head_bias", None) is not None:
                    model.head_bias.mul_(1.0 / best_tau)
                model.mark_weights_dirty()
                fit0_inv, fit0_db = inv_t_a, None
                fit1_inv, fit1_db = inv_t_b, None
                full_inv, full_db = float(1.0 / best_tau), None
                eff_tau = best_tau
                cur_bpb = best_bpb
                any_applied = True
            else:
                fit0_inv, fit0_db = 1.0, None
                fit1_inv, fit1_db = 1.0, None
                full_inv, full_db = 1.0, None
                eff_tau = 1.0
                cur_bpb = base_bpb
                any_applied = False

            # Step B: Stage-1 2-fold repo-disjoint OOS-gated Flat-EB `id_inv_tau[x_t]` (`rcap=8.0, prior_n=64.0`)
            g1_all = torch.zeros((3, V), dtype=torch.float64, device=device)
            h1_all = torch.zeros((3, V), dtype=torch.float64, device=device)
            m1_all = torch.zeros((3, 2), dtype=torch.float64, device=device)
            for l_cpu, t_cpu, x_cpu, w_cpu, f_idx in cached_sel:
                l_gpu = l_cpu.to(device=device, dtype=torch.float32)
                t_gpu = t_cpu.to(device=device, dtype=torch.long)
                x_gpu = x_cpu.to(device=device, dtype=torch.long)
                w_gpu = w_cpu.to(device=device, dtype=torch.float32)
                if f_idx == 0:
                    z_f = l_gpu * fit0_inv if fit0_inv != 1.0 else l_gpu
                    if fit0_db is not None:
                        z_f = z_f + fit0_db
                    tt_f, ht_f = _accum_newton_id_stats_(z_f, x_gpu, t_gpu, w_gpu, g1_all[0], h1_all[0])
                    m1_all[0, 0] += tt_f
                    m1_all[0, 1] += ht_f
                else:
                    z_f = l_gpu * fit1_inv if fit1_inv != 1.0 else l_gpu
                    if fit1_db is not None:
                        z_f = z_f + fit1_db
                    tt_f, ht_f = _accum_newton_id_stats_(z_f, x_gpu, t_gpu, w_gpu, g1_all[1], h1_all[1])
                    m1_all[1, 0] += tt_f
                    m1_all[1, 1] += ht_f
                z_full = l_gpu * full_inv if full_inv != 1.0 else l_gpu
                if full_db is not None:
                    z_full = z_full + full_db
                tt_tot, ht_tot = _accum_newton_id_stats_(z_full, x_gpu, t_gpu, w_gpu, g1_all[2], h1_all[2])
                m1_all[2, 0] += tt_tot
                m1_all[2, 1] += ht_tot
            if use_ddp and world > 1:
                dist.all_reduce(g1_all, op=dist.ReduceOp.SUM)
                dist.all_reduce(h1_all, op=dist.ReduceOp.SUM)
                dist.all_reduce(m1_all, op=dist.ReduceOp.SUM)

            tau1_f0 = _solve_eb_id_inv_tau(
                g1_all[0], h1_all[0], float(m1_all[0, 0].item()), float(m1_all[0, 1].item()),
                beta0=1.0, prior_n=prior_n, beta_min=0.55, beta_max=1.55,
            )
            tau1_f1 = _solve_eb_id_inv_tau(
                g1_all[1], h1_all[1], float(m1_all[1, 0].item()), float(m1_all[1, 1].item()),
                beta0=1.0, prior_n=prior_n, beta_min=0.55, beta_max=1.55,
            )
            tau1_full = _solve_eb_id_inv_tau(
                g1_all[2], h1_all[2], float(m1_all[2, 0].item()), float(m1_all[2, 1].item()),
                beta0=1.0, prior_n=prior_n, beta_min=0.55, beta_max=1.55,
            )

            s1_bits = torch.zeros((2, 2), dtype=torch.float64, device=device)
            for l_cpu, t_cpu, x_cpu, _w_cpu, f_idx in cached_sel:
                l_gpu = l_cpu.to(device=device, dtype=torch.float32)
                t_gpu = t_cpu.to(device=device, dtype=torch.long)
                x_gpu = x_cpu.to(device=device, dtype=torch.long).clamp(0, V - 1)
                if f_idx == 0:
                    z_oof = l_gpu * fit1_inv if fit1_inv != 1.0 else l_gpu
                    if fit1_db is not None:
                        z_oof = z_oof + fit1_db
                    t_oof = tau1_f1.index_select(0, x_gpu).unsqueeze(-1)
                else:
                    z_oof = l_gpu * fit0_inv if fit0_inv != 1.0 else l_gpu
                    if fit0_db is not None:
                        z_oof = z_oof + fit0_db
                    t_oof = tau1_f0.index_select(0, x_gpu).unsqueeze(-1)
                nll_pre = F.cross_entropy(z_oof, t_gpu, reduction="sum") / ln2
                nll_s1 = F.cross_entropy(z_oof * t_oof, t_gpu, reduction="sum") / ln2
                s1_bits[f_idx, 0] += float(nll_pre.double().item())
                s1_bits[f_idx, 1] += float(nll_s1.double().item())
            if use_ddp and world > 1:
                dist.all_reduce(s1_bits, op=dist.ReduceOp.SUM)

            s1_np = s1_bits.cpu().numpy()
            s1_g0 = float((s1_np[0, 0] - s1_np[0, 1]) / b0)
            s1_g1 = float((s1_np[1, 0] - s1_np[1, 1]) / b1)
            s1_gt = float(((s1_np[0, 0] + s1_np[1, 0]) - (s1_np[0, 1] + s1_np[1, 1])) / float(total_bytes))
            if s1_g0 >= 1.0e-4 and s1_g1 >= 1.0e-4 and s1_gt >= 2.0e-4:
                model.set_id_inv_tau_(tau1_full)
                cur_bpb = float(cur_bpb - s1_gt)
                any_applied = True
            return eff_tau, base_bpb, cur_bpb, any_applied
        else:
            best_i = int(np.argmin(bpbs_tot))
            best_tau = float(taus[best_i])
            best_bpb = float(bpbs_tot[best_i])
            applied = bool((base_bpb - best_bpb) >= float(min_gain_bpb) and abs(best_tau - 1.0) >= 0.015)
    finally:
        del cached_sel
        if was_training:
            model.train()

    if applied:
        model.lm_head.weight.mul_(1.0 / best_tau)
        if getattr(model, "head_bias", None) is not None:
            model.head_bias.mul_(1.0 / best_tau)
        model.mark_weights_dirty()
        return best_tau, base_bpb, best_bpb, True
    return 1.0, base_bpb, base_bpb, False


@torch.no_grad()
def verify_static_causality_and_stateless(
    model: M.Inkling2Mini, ctok: M.CopyTikTok, device: torch.device, seq_len: int
):
    """Verifies both `causal_check <= 1e-3` (with `<eos>` boundary) and `stateless_check <= 1e-3` across calls."""
    was_training = model.training
    model.eval()
    try:
        T_chk = min(int(seq_len), 640)
        if T_chk < 16:
            return 0.0, 0.0
        w_wrap = M._M(model, ctok, device, seq_len)
        g = torch.Generator(device="cpu").manual_seed(4242)
        V = int(model.c["vocab"])
        x = torch.randint(0, max(2, V - 8), (1, T_chk), generator=g, dtype=torch.long)
        if T_chk > 96:
            x[0, T_chk // 3] = int(model.c["eos_id"])
        y = x.clone()
        cut = T_chk // 2 + 17
        y[:, cut:] = torch.randint(0, max(2, V - 8), (1, T_chk - cut), generator=g, dtype=torch.long)
        lx1 = w_wrap.logits(x)
        ly = w_wrap.logits(y)
        lx2 = w_wrap.logits(x)
        causal_diff = float((lx1[:, :cut] - ly[:, :cut]).abs().max().item())
        stateless_diff = float((lx1 - lx2).abs().max().item())
        return causal_diff, stateless_diff
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def verify_loaded_causality_and_stateless(loaded, device: torch.device, seq_len: int):
    """Verifies `causal_check <= 1e-3`, `stateless_check <= 1e-3`, and roundtrip on `M.load(out_dir, device)`."""
    sample_txt = (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\nFix repo bug\n<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n<think>Check files</think>"
        '<tool_call>{"k": "v", "p": {"n": 1}}</tool_call><|eot_id|>'
    )
    rt_ok = (loaded.detokenize(loaded.tokenize(sample_txt)) == sample_txt)
    assert rt_ok, "Tokenizer roundtrip check failed on loaded model!"
    T_chk = min(int(seq_len), 512)
    if T_chk < 16:
        return 0.0, 0.0
    g = torch.Generator(device="cpu").manual_seed(4242)
    eos_id = int(getattr(loaded, "eos_id", M.EOS_ID))
    if hasattr(loaded, "model") and hasattr(loaded.model, "c"):
        V = int(loaded.model.c["vocab"])
    else:
        V = int(getattr(getattr(loaded, "tok", None), "vocab_size", 32768))
    x = torch.randint(0, max(16, V - 8), (1, T_chk), generator=g, dtype=torch.long)
    if T_chk > 96 and eos_id < V:
        x[0, T_chk // 3] = eos_id
    y = x.clone()
    cut = T_chk // 2 + 17
    y[:, cut:] = torch.randint(0, max(16, V - 8), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx1 = loaded.logits(x)
    ly = loaded.logits(y)
    lx2 = loaded.logits(x)
    causal_diff = float((lx1[:, :cut] - ly[:, :cut]).abs().max().item())
    stateless_diff = float((lx1 - lx2).abs().max().item())
    return causal_diff, stateless_diff


def _build_simplex_grid(k: int, step: float = 0.05) -> list:
    """Generates exact probability-simplex candidates at resolution `step` plus uniform `1/K`."""
    n_units = max(1, int(round(1.0 / float(step))))
    grid = []

    def _rec(idx: int, rem: int, cur: list):
        if idx == k - 1:
            cur.append(rem / float(n_units))
            grid.append(tuple(cur))
            cur.pop()
            return
        for u in range(rem + 1):
            cur.append(u / float(n_units))
            _rec(idx + 1, rem - u, cur)
            cur.pop()

    _rec(0, n_units, [])
    unif = tuple([1.0 / float(k)] * k)
    if all(sum(abs(a - b) for a, b in zip(g, unif)) > 1e-6 for g in grid):
        grid.append(unif)
    return grid


@torch.no_grad()
def cache_sharded_member_logprobs(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    windows: list,
    seq_len: int,
    device: torch.device,
    rank: int = 0,
    world: int = 1,
) -> torch.Tensor:
    """Computes sharded `float16` log-probabilities `[N_loc, V]` on CPU over `windows[rank::world]` (`0 B` GPU carry)."""
    V = int(model.c["vocab"])
    if not windows:
        return torch.empty((0, V), dtype=torch.float16)
    was_training = model.training
    model.eval()
    chunks = []
    try:
        w_wrap = M._M(model, ctok, device, seq_len)
        for w_i in range(rank, len(windows), world):
            win_ids_np, sf, sel_rel_np = windows[w_i][:3]
            if len(sel_rel_np) == 0:
                continue
            ids_2d = torch.from_numpy(win_ids_np).unsqueeze(0).to(device=device, dtype=torch.long)
            logits = w_wrap.logits(ids_2d)[0]
            sel_rel = torch.from_numpy(sel_rel_np).to(device=device, dtype=torch.long)
            logits_sel = logits.index_select(0, sel_rel + (sf - 1)).float()
            lp_sel = F.log_softmax(logits_sel, dim=-1).to(dtype=torch.float16).cpu()
            chunks.append(lp_sel)
    finally:
        if was_training:
            model.train()
    if not chunks:
        return torch.empty((0, V), dtype=torch.float16)
    return torch.cat(chunks, dim=0).contiguous()


@torch.no_grad()
def calibrate_ensemble_2fold_oos(
    member_lp_shards: list,
    windows: list,
    split_bytes: tuple,
    device: torch.device,
    rank: int = 0,
    world: int = 1,
    use_ddp: bool = False,
    step: float = 0.05,
    beta_grid: tuple = (0.0, 0.05, 0.10, 0.16, 0.22, 0.30),
    min_gain_bpb: float = 5e-5,
    rcap: float = 8.0,
    prior_n: float = 64.0,
) -> dict:
    """2-fold repo-disjoint OOS calibration of `(weights, beta_geo)` + Stage-2 Flat-EB `ens_id_inv_tau[x_t]`."""
    k = len(member_lp_shards)
    assert k >= 1
    if k == 1 or not windows:
        return {
            "weights": [1.0] * k if k == 1 else [1.0 / k] * k,
            "beta_geo": 0.0,
            "unif_bpb": float("nan"),
            "oos_bpb": float("nan"),
            "full_bpb": float("nan"),
            "member_bpbs": [],
            "ens_id_inv_tau": None,
            "s2_report": {"accepted": False},
        }

    b0, b1 = float(split_bytes[0]), float(split_bytes[1])
    tot_bytes = max(1e-9, b0 + b1)
    ln2 = math.log(2.0)
    fold_rx_counts = _build_fold_repo_x_counts(windows)

    tgt_chunks = []
    xin_chunks = []
    wobs_chunks = []
    fold_chunks = []
    for w_i in range(rank, len(windows), world):
        w_tup = windows[w_i]
        win_ids_np, sf, sel_rel_np = w_tup[:3]
        d_fold = int(w_tup[3]) if len(w_tup) > 3 else 0
        r_id = int(w_tup[4]) if len(w_tup) > 4 else int(w_i)
        f_idx = d_fold & 1
        if len(sel_rel_np) == 0:
            continue
        t_np = win_ids_np[sel_rel_np + sf].astype(np.int64, copy=False)
        x_np = win_ids_np[sel_rel_np + (sf - 1)].astype(np.int64, copy=False)
        w_np = _obs_weights_np(fold_rx_counts[f_idx], r_id, x_np, rcap=rcap)
        tgt_chunks.append(torch.from_numpy(t_np))
        xin_chunks.append(torch.from_numpy(x_np))
        wobs_chunks.append(torch.from_numpy(w_np))
        fold_chunks.append(torch.full((len(t_np),), f_idx, dtype=torch.long))

    if tgt_chunks:
        tgts_cpu = torch.cat(tgt_chunks, dim=0)
        xins_cpu = torch.cat(xin_chunks, dim=0)
        wobs_cpu = torch.cat(wobs_chunks, dim=0)
        folds_cpu = torch.cat(fold_chunks, dim=0)
    else:
        tgts_cpu = torch.empty((0,), dtype=torch.long)
        xins_cpu = torch.empty((0,), dtype=torch.long)
        wobs_cpu = torch.empty((0,), dtype=torch.float32)
        folds_cpu = torch.empty((0,), dtype=torch.long)

    n_loc = int(tgts_cpu.numel())
    w_grid = _build_simplex_grid(k, step=step)
    betas = tuple(float(b) for b in beta_grid)
    combos = [(wi, bi) for wi in range(len(w_grid)) for bi in range(len(betas))]
    n_c = len(combos)

    unif_w = tuple([1.0 / float(k)] * k)
    unif_wi = min(range(len(w_grid)), key=lambda i: sum(abs(a - b) for a, b in zip(w_grid[i], unif_w)))
    beta0_bi = min(range(len(betas)), key=lambda i: abs(betas[i] - 0.0))
    unif_ci = combos.index((unif_wi, beta0_bi))

    mem_bits = torch.zeros((2, k), dtype=torch.float64, device=device)
    grid_bits = torch.zeros((2, n_c), dtype=torch.float64, device=device)

    if n_loc > 0:
        w_mat = torch.tensor(w_grid, dtype=torch.float32, device=device)
        log_w_mat = torch.log(w_mat.clamp(min=1e-12))
        tok_blk = 1024
        for s in range(0, n_loc, tok_blk):
            e = min(n_loc, s + tok_blk)
            m_len = e - s
            t_b = tgts_cpu[s:e].to(device=device, dtype=torch.long)
            f_b = folds_cpu[s:e].to(device=device, dtype=torch.long)
            m0 = (f_b == 0)
            m1 = ~m0
            lp_k = torch.stack(
                [sh[s:e].to(device=device, dtype=torch.float32) for sh in member_lp_shards],
                dim=0,
            )
            ar_m = torch.arange(m_len, device=device)
            lp_tgt_k = lp_k[:, ar_m, t_b]
            nll_k = (-lp_tgt_k / ln2).to(dtype=torch.float64)
            if m0.any():
                mem_bits[0].add_(nll_k[:, m0].sum(dim=1))
            if m1.any():
                mem_bits[1].add_(nll_k[:, m1].sum(dim=1))

            for wi in range(len(w_grid)):
                lw = log_w_mat[wi].view(k, 1, 1)
                wv = w_mat[wi].view(k, 1, 1)
                wv_1d = w_mat[wi].view(k, 1)
                lp_lin = torch.logsumexp(lp_k + lw, dim=0)
                z_lin = torch.logsumexp(lp_lin, dim=-1)
                lse_tgt = torch.logsumexp(lp_tgt_k + lw.squeeze(-1), dim=0)
                lp_lin_tgt = lse_tgt - z_lin
                poe_raw_tgt = (lp_tgt_k * wv_1d).sum(dim=0)
                poe_raw = (lp_k * wv).sum(dim=0)
                for bi, b_val in enumerate(betas):
                    ci = wi * len(betas) + bi
                    if b_val <= 0.0:
                        nll_c = (-lp_lin_tgt / ln2).to(dtype=torch.float64)
                    else:
                        mix_raw = (1.0 - b_val) * lp_lin + b_val * poe_raw
                        z_mix = torch.logsumexp(mix_raw, dim=-1)
                        mix_tgt = (1.0 - b_val) * lse_tgt + b_val * poe_raw_tgt - z_mix
                        nll_c = (-mix_tgt / ln2).to(dtype=torch.float64)
                    if m0.any():
                        grid_bits[0, ci] += nll_c[m0].sum()
                    if m1.any():
                        grid_bits[1, ci] += nll_c[m1].sum()

    if use_ddp and world > 1:
        dist.all_reduce(mem_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(grid_bits, op=dist.ReduceOp.SUM)

    mem_np = mem_bits.cpu().numpy()
    grid_np = grid_bits.cpu().numpy()
    member_bpbs = [round(float((mem_np[0, i] + mem_np[1, i]) / tot_bytes), 6) for i in range(k)]
    unif_bpb = float((grid_np[0, unif_ci] + grid_np[1, unif_ci]) / tot_bytes)

    has_two_folds = (b0 > 0.0 and b1 > 0.0)
    if has_two_folds:
        best_c0 = int(np.argmin(grid_np[0]))
        best_c1 = int(np.argmin(grid_np[1]))
        oos_bits = float(grid_np[1, best_c0] + grid_np[0, best_c1])
        oos_bpb = oos_bits / tot_bytes
        wi0, bi0 = combos[best_c0]
        wi1, bi1 = combos[best_c1]
        if (unif_bpb - oos_bpb) >= float(min_gain_bpb):
            w_avg = [0.5 * (w_grid[wi0][j] + w_grid[wi1][j]) for j in range(k)]
            wi_final = min(
                range(len(w_grid)),
                key=lambda i: sum(abs(a - b) for a, b in zip(w_grid[i], w_avg)),
            )
            w_final = list(w_grid[wi_final])
            b_avg = 0.5 * (betas[bi0] + betas[bi1])
            bi_final = min(range(len(betas)), key=lambda i: abs(betas[i] - b_avg))
            b_final = float(betas[bi_final])
            final_ci = combos.index((wi_final, bi_final))
            full_bpb = float((grid_np[0, final_ci] + grid_np[1, final_ci]) / tot_bytes)
            fit0_w, fit0_b = list(w_grid[wi0]), float(betas[bi0])
            fit1_w, fit1_b = list(w_grid[wi1]), float(betas[bi1])
        else:
            w_final = list(unif_w)
            b_final = 0.0
            oos_bpb = unif_bpb
            full_bpb = unif_bpb
            fit0_w, fit0_b = list(unif_w), 0.0
            fit1_w, fit1_b = list(unif_w), 0.0
    else:
        best_ci = int(np.argmin(grid_np[0] + grid_np[1]))
        full_bpb = float((grid_np[0, best_ci] + grid_np[1, best_ci]) / tot_bytes)
        if (unif_bpb - full_bpb) >= float(min_gain_bpb):
            wi, bi = combos[best_ci]
            w_final = list(w_grid[wi])
            b_final = float(betas[bi])
        else:
            w_final = list(unif_w)
            b_final = 0.0
            full_bpb = unif_bpb
        oos_bpb = full_bpb
        fit0_w, fit0_b = list(w_final), float(b_final)
        fit1_w, fit1_b = list(w_final), float(b_final)

    ens_id_inv_tau = None
    s2_report = {"accepted": False}
    V = int(member_lp_shards[0].shape[1]) if (member_lp_shards and member_lp_shards[0].ndim == 2) else 0
    if has_two_folds and V > 0:
        def _prep_wb(w_lst, b_val):
            wt = torch.tensor(w_lst, dtype=torch.float32, device=device).view(k, 1, 1)
            lwt = torch.log(wt.clamp(min=1e-12))
            return lwt, wt, float(b_val)

        def _fuse_z(lp_k_f32, wb_tup):
            lwt, wt, b_v = wb_tup
            lp_lin = torch.logsumexp(lp_k_f32 + lwt, dim=0)
            if b_v > 0.0:
                return (1.0 - b_v) * lp_lin + b_v * (lp_k_f32 * wt).sum(dim=0)
            return lp_lin

        wb0 = _prep_wb(fit0_w, fit0_b)
        wb1 = _prep_wb(fit1_w, fit1_b)
        wbf = _prep_wb(w_final, b_final)
        g2_all = torch.zeros((3, V), dtype=torch.float64, device=device)
        h2_all = torch.zeros((3, V), dtype=torch.float64, device=device)
        m2_all = torch.zeros((3, 2), dtype=torch.float64, device=device)
        tok_blk = 1024
        for s in range(0, n_loc, tok_blk):
            e = min(n_loc, s + tok_blk)
            t_b = tgts_cpu[s:e].to(device=device, dtype=torch.long)
            x_b = xins_cpu[s:e].to(device=device, dtype=torch.long)
            w_b = wobs_cpu[s:e].to(device=device, dtype=torch.float32)
            f_b = folds_cpu[s:e].to(device=device, dtype=torch.long)
            m0 = (f_b == 0)
            m1 = ~m0
            lp_k = torch.stack(
                [sh[s:e].to(device=device, dtype=torch.float32) for sh in member_lp_shards],
                dim=0,
            )
            if m0.any():
                z0 = _fuse_z(lp_k[:, m0], wb0)
                tt0, ht0 = _accum_newton_id_stats_(z0, x_b[m0], t_b[m0], w_b[m0], g2_all[0], h2_all[0])
                m2_all[0, 0] += tt0
                m2_all[0, 1] += ht0
            if m1.any():
                z1 = _fuse_z(lp_k[:, m1], wb1)
                tt1, ht1 = _accum_newton_id_stats_(z1, x_b[m1], t_b[m1], w_b[m1], g2_all[1], h2_all[1])
                m2_all[1, 0] += tt1
                m2_all[1, 1] += ht1
            zf = _fuse_z(lp_k, wbf)
            ttf, htf = _accum_newton_id_stats_(zf, x_b, t_b, w_b, g2_all[2], h2_all[2])
            m2_all[2, 0] += ttf
            m2_all[2, 1] += htf
        if use_ddp and world > 1:
            dist.all_reduce(g2_all, op=dist.ReduceOp.SUM)
            dist.all_reduce(h2_all, op=dist.ReduceOp.SUM)
            dist.all_reduce(m2_all, op=dist.ReduceOp.SUM)

        tau2_f0 = _solve_eb_id_inv_tau(
            g2_all[0], h2_all[0], float(m2_all[0, 0].item()), float(m2_all[0, 1].item()),
            beta0=1.0, prior_n=prior_n, beta_min=0.55, beta_max=1.55,
        )
        tau2_f1 = _solve_eb_id_inv_tau(
            g2_all[1], h2_all[1], float(m2_all[1, 0].item()), float(m2_all[1, 1].item()),
            beta0=1.0, prior_n=prior_n, beta_min=0.55, beta_max=1.55,
        )
        tau2_full = _solve_eb_id_inv_tau(
            g2_all[2], h2_all[2], float(m2_all[2, 0].item()), float(m2_all[2, 1].item()),
            beta0=1.0, prior_n=prior_n, beta_min=0.55, beta_max=1.55,
        )

        s2_bits = torch.zeros((2, 2), dtype=torch.float64, device=device)
        full_s2_bits = torch.zeros(1, dtype=torch.float64, device=device)
        for s in range(0, n_loc, tok_blk):
            e = min(n_loc, s + tok_blk)
            t_b = tgts_cpu[s:e].to(device=device, dtype=torch.long)
            x_b = xins_cpu[s:e].to(device=device, dtype=torch.long).clamp(0, V - 1)
            f_b = folds_cpu[s:e].to(device=device, dtype=torch.long)
            m0 = (f_b == 0)
            m1 = ~m0
            lp_k = torch.stack(
                [sh[s:e].to(device=device, dtype=torch.float32) for sh in member_lp_shards],
                dim=0,
            )
            if m0.any():
                z_oof0 = _fuse_z(lp_k[:, m0], wb1)
                t_oof0 = tau2_f1.index_select(0, x_b[m0]).unsqueeze(-1)
                s2_bits[0, 0] += float((F.cross_entropy(z_oof0, t_b[m0], reduction="sum") / ln2).double().item())
                s2_bits[0, 1] += float((F.cross_entropy(z_oof0 * t_oof0, t_b[m0], reduction="sum") / ln2).double().item())
            if m1.any():
                z_oof1 = _fuse_z(lp_k[:, m1], wb0)
                t_oof1 = tau2_f0.index_select(0, x_b[m1]).unsqueeze(-1)
                s2_bits[1, 0] += float((F.cross_entropy(z_oof1, t_b[m1], reduction="sum") / ln2).double().item())
                s2_bits[1, 1] += float((F.cross_entropy(z_oof1 * t_oof1, t_b[m1], reduction="sum") / ln2).double().item())
            zf = _fuse_z(lp_k, wbf)
            tf = tau2_full.index_select(0, x_b).unsqueeze(-1)
            full_s2_bits[0] += float((F.cross_entropy(zf * tf, t_b, reduction="sum") / ln2).double().item())
        if use_ddp and world > 1:
            dist.all_reduce(s2_bits, op=dist.ReduceOp.SUM)
            dist.all_reduce(full_s2_bits, op=dist.ReduceOp.SUM)

        s2_np = s2_bits.cpu().numpy()
        s2_g0 = float((s2_np[0, 0] - s2_np[0, 1]) / b0)
        s2_g1 = float((s2_np[1, 0] - s2_np[1, 1]) / b1)
        s2_gt = float(((s2_np[0, 0] + s2_np[1, 0]) - (s2_np[0, 1] + s2_np[1, 1])) / tot_bytes)
        full_s2_bpb = float(full_s2_bits[0].item() / tot_bytes)
        acc2 = (s2_g0 >= 1.0e-4) and (s2_g1 >= 1.0e-4) and (s2_gt >= 2.0e-4) and (full_s2_bpb < full_bpb)
        s2_report = {
            "accepted": bool(acc2),
            "oof_gain": round(s2_gt, 6),
            "fold0_gain": round(s2_g0, 6),
            "fold1_gain": round(s2_g1, 6),
            "tau_min": round(float(tau2_full.min().item()), 4),
            "tau_max": round(float(tau2_full.max().item()), 4),
        }
        if acc2:
            ens_id_inv_tau = tau2_full.detach().cpu()
            oos_bpb = float(oos_bpb - s2_gt)
            full_bpb = float(full_s2_bpb)

    return {
        "weights": [round(float(x), 6) for x in w_final],
        "beta_geo": round(float(b_final), 4),
        "unif_bpb": round(float(unif_bpb), 6),
        "oos_bpb": round(float(oos_bpb), 6),
        "full_bpb": round(float(full_bpb), 6),
        "member_bpbs": member_bpbs,
        "ens_id_inv_tau": ens_id_inv_tau,
        "s2_report": s2_report,
    }
