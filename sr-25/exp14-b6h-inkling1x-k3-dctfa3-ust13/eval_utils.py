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
):
    """Pre-encodes `/data/train` holdout sessions into longest-first `(win_ids_i64, sf, sel_idx_i64, doc_fold)` windows.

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
    for text in texts:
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
                windows.append((win_ids, int(sf), sel_rel, doc_fold))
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
):
    """Single-pass 2-fold repo-disjoint CV `lm_head` calibration (`J8` MAP `(1/tau*, db*)` gated vs `1/tau*` & `1.0`)."""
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
            f_idx = d_fold & 1
            ids_2d = torch.from_numpy(win_ids_np).unsqueeze(0).to(device=device, dtype=torch.long)
            logits = w_wrap.logits(ids_2d)[0]
            sel_rel = torch.from_numpy(sel_rel_np).to(device=device, dtype=torch.long)
            logits_sel = logits.index_select(0, sel_rel + (sf - 1)).float()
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
                cached_sel.append((
                    logits_sel.to(dtype=torch.bfloat16).cpu(),
                    tgt_sel.cpu(),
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

            # 2-fold repo-disjoint CV `J8` MAP Dirichlet-shrinkage bias calibration `(1/tau*, db*)`,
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
            for l_cpu, t_cpu, f_idx in cached_sel:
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
                model.mark_weights_dirty()
                eff_tau = float(1.0 / inv_t_full)
                return eff_tau, base_bpb, map_cv_bpb, True
            applied = temp_applied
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
        '<tool_call>{"name": "bash", "arguments": {"cmd": "ls -la"}}</tool_call><|eot_id|>'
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
) -> dict:
    """2-fold session/repo-disjoint out-of-sample calibration of `(weights, beta_geo)` on `val_unseen`."""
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
        }

    b0, b1 = float(split_bytes[0]), float(split_bytes[1])
    tot_bytes = max(1e-9, b0 + b1)
    ln2 = math.log(2.0)

    tgt_chunks = []
    fold_chunks = []
    for w_i in range(rank, len(windows), world):
        w_tup = windows[w_i]
        win_ids_np, sf, sel_rel_np = w_tup[:3]
        d_fold = int(w_tup[3]) if len(w_tup) > 3 else 0
        if len(sel_rel_np) == 0:
            continue
        t_np = win_ids_np[sel_rel_np + sf].astype(np.int64, copy=False)
        tgt_chunks.append(torch.from_numpy(t_np))
        fold_chunks.append(torch.full((len(t_np),), d_fold & 1, dtype=torch.long))

    if tgt_chunks:
        tgts_cpu = torch.cat(tgt_chunks, dim=0)
        folds_cpu = torch.cat(fold_chunks, dim=0)
    else:
        tgts_cpu = torch.empty((0,), dtype=torch.long)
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
        else:
            w_final = list(unif_w)
            b_final = 0.0
            oos_bpb = unif_bpb
            full_bpb = unif_bpb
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

    return {
        "weights": [round(float(x), 6) for x in w_final],
        "beta_geo": round(float(b_final), 4),
        "unif_bpb": round(float(unif_bpb), 6),
        "oos_bpb": round(float(oos_bpb), 6),
        "full_bpb": round(float(full_bpb), 6),
        "member_bpbs": member_bpbs,
    }
